import torch

from torch.utils.data import Dataset as TorchDataset
from datasets import Dataset as HFDataset
from datasets import load_dataset
from tokenizers import Tokenizer

from typing import Any, Dict, List, Optional, Tuple


class BilingualDataset(TorchDataset):
    """
    Wrapper class of Torch Dataset.

    Each underlying row is a dictionary with two string fields:
        "question": the English natural language question (source)
        "sql":      the SQL query string (target)
    """

    def __init__(
            self,
            dataset: HFDataset,
            source_tokenizer: Tokenizer,
            target_tokenizer: Tokenizer,
            source_language: str,
            target_language: str,
            context_size: int
        ) -> None:
        """Initializing the BilingualDataset object.

        Args:
            dataset (HFDataset): HuggingFace dataset with columns "question" and "sql".
            source_tokenizer (Tokenizer): Tokenizer for the English questions.
            target_tokenizer (Tokenizer): Tokenizer for the SQL queries.
            source_language (str): Source language code (kept for reference, "en").
            target_language (str): Target language code (kept for reference, "sql").
            context_size (int): Maximum allowed length of a sequence (in tokens).
        """
        super().__init__()

        self.context_size = context_size
        self.dataset = dataset

        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer

        self.source_language = source_language
        self.target_language = target_language

        # Special tokens. They are identical across both tokenizers.
        self.sos_token = torch.tensor([source_tokenizer.token_to_id('[SOS]')], dtype=torch.int64)
        self.eos_token = torch.tensor([source_tokenizer.token_to_id('[EOS]')], dtype=torch.int64)
        self.pad_token = torch.tensor([source_tokenizer.token_to_id('[PAD]')], dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(
            self,
            index: int
        ) -> Dict[str, Any]:
        """Build the encoder/decoder tensors for one (question, sql) pair."""
        pair = self.dataset[index]

        # Source = English question, target = SQL query.
        source_text = pair['question']
        target_text = pair['sql']

        encoder_input_tokens = self.source_tokenizer.encode(source_text).ids
        decoder_input_tokens = self.target_tokenizer.encode(target_text).ids

        # Padding counts. Encoder uses SOS + tokens + EOS, decoder uses SOS + tokens.
        encoder_num_padding_tokens = self.context_size - len(encoder_input_tokens) - 2
        decoder_num_padding_tokens = self.context_size - len(decoder_input_tokens) - 1

        if encoder_num_padding_tokens < 0 or decoder_num_padding_tokens < 0:
            raise ValueError("Sentence is too long!")

        encoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(encoder_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * encoder_num_padding_tokens, dtype=torch.int64)
            ],
            dim=0
        )

        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(decoder_input_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token] * decoder_num_padding_tokens, dtype=torch.int64)
            ],
            dim=0
        )

        label = torch.cat(
            [
                torch.tensor(decoder_input_tokens, dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * decoder_num_padding_tokens, dtype=torch.int64)
            ],
            dim=0
        )

        assert encoder_input.size(0) == self.context_size
        assert decoder_input.size(0) == self.context_size
        assert label.size(0) == self.context_size

        return {
            "encoder_input": encoder_input,
            "decoder_input": decoder_input,
            "encoder_mask": (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(),
            "decoder_mask": (decoder_input != self.pad_token).unsqueeze(0).int() & causal_mask(decoder_input.size(0)),
            "label": label,
            "source_text": source_text,
            "target_text": target_text
        }


def causal_mask(size: int) -> torch.Tensor:
    """
    Generate a causal mask of shape (1, size, size). Position i may only attend
    to positions <= i.
    """
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0


# --------------------------------------------------------------------------- #
#  WikiSQL loading
# --------------------------------------------------------------------------- #
def _extract_sql_text(example: Dict[str, Any]) -> str:
    """
    Extract the SQL query text from a WikiSQL example.

    WikiSQL stores the query both in a structured form and, conveniently, as a
    ready made string under sql["human_readable"]. We use that string whenever
    it is available.
    """
    sql_field = example.get("sql", {})
    if isinstance(sql_field, dict):
        human_readable = sql_field.get("human_readable", "")
        if human_readable:
            return human_readable
    # Fallback: nothing usable.
    return ""


def _load_wikisql_split(split: str):
    """
    Load one split of WikiSQL robustly.

    Older versions of the `datasets` library cannot run the legacy WikiSQL
    loading script (they fail trying to read a gzip-compressed file as UTF-8).
    The dataset's auto-generated *parquet export* works fine, so we try that
    first and only fall back to the standard call.

    Args:
        split (str): "train", "validation" or "test".

    Returns:
        A HuggingFace dataset for the requested split.
    """
    try:
        return load_dataset(
            "Salesforce/wikisql",
            revision="refs/convert/parquet", split=split
        )
    except Exception:
        # Fall back to the default loading path (newer datasets versions).
        return load_dataset("Salesforce/wikisql", split=split)


# Token that separates the question from each column name in the encoder input.
SEP = "[SEP]"


def build_source(question: str, header: List[str]) -> str:
    """
    Build the encoder input: the question followed by the table columns.

    Example:
        question = "What is the age of John?"
        header   = ["name", "age", "salary"]
        result   = "what is the age of john? [SEP] name [SEP] age [SEP] salary"

    Putting the column names into the input lets the model SEE which columns
    exist, instead of having to guess them. Everything is lowercased so the
    model sees one consistent casing (the [SEP] token stays uppercase).
    """
    parts = [question.strip().lower()]
    for column in header:
        column = (column or "").strip().lower()
        if column:
            parts.append(SEP)
            parts.append(column)
    return " ".join(parts)


def _build_split(hf_split) -> HFDataset:
    """
    Convert one raw WikiSQL split into an HFDataset of {"question", "sql"} rows.

    The "question" field is now the question PLUS the table schema, so the
    encoder receives both the natural language and the available columns.
    """
    questions: List[str] = []
    sqls: List[str] = []

    for example in hf_split:
        question = (example.get("question") or "").strip()
        sql_text = _extract_sql_text(example).strip()

        # Skip rows that do not have both a question and a query.
        if not question or not sql_text:
            continue

        # Read the table columns and attach them to the question.
        header = (example.get("table", {}) or {}).get("header", []) or []
        source = build_source(question, header)

        questions.append(source)
        sqls.append(sql_text.lower())

    return HFDataset.from_dict({"question": questions, "sql": sqls})


def load_data() -> Tuple[HFDataset, HFDataset, HFDataset]:
    """
    Load the WikiSQL dataset and convert it into question/SQL pairs.

    Uses the official train / validation / test splits.

    Each produced row has the form:
        {
            "question": "<english question>",
            "sql":      "<sql query string>"
        }

    Returns:
        (train_dataset, validation_dataset, test_dataset) as HFDatasets.
    """
    train_dataset = _build_split(_load_wikisql_split("train"))
    validation_dataset = _build_split(_load_wikisql_split("validation"))
    test_dataset = _build_split(_load_wikisql_split("test"))

    return train_dataset, validation_dataset, test_dataset


def load_test_with_tables(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load the WikiSQL test split keeping the table description and the structured
    SQL fields.

    The table description and the structured query (sel / agg / conds) are
    required to compute the Execution Accuracy metric: we build an in-memory
    SQLite table per example, run the gold query built from the structured
    fields, and compare it with the result of the model-generated query string.

    Args:
        limit (int | None): Maximum number of examples to load (None = all).

    Returns:
        List of dictionaries with keys "question", "sql", "table" and
        "sql_struct".
    """
    raw = _load_wikisql_split("test")

    data: List[Dict[str, Any]] = []
    for index, example in enumerate(raw):
        if limit is not None and index >= limit:
            break

        question = (example.get("question") or "").strip()
        sql_text = _extract_sql_text(example).strip()
        if not question or not sql_text:
            continue

        table = example.get("table", {}) or {}
        header = table.get("header", []) or []

        # Same schema-augmented source as during training, so the test input
        # looks exactly like what the model was trained on.
        source = build_source(question, header)

        data.append({
            "question": source,
            "sql": sql_text.lower(),
            "table": table,
            "sql_struct": example.get("sql", {}) or {}
        })

    return data
