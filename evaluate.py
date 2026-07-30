"""
Evaluation for the English -> SQL Transformer.

Functions used by train.py:
    greedy_decode            - generate one SQL query, token by token
    translate_sentence       - turn one source string into a SQL string
    run_validation_loss      - average cross-entropy loss on the validation set
    run_validation_metrics   - BLEU + syntax validity on the validation set
    compute_bleu             - BLEU between generated and reference SQL
    compute_syntax_validity  - % of generated SQL that parses (sqlparse)
    compute_execution_accuracy - % of predictions whose result matches the gold
    run_test                 - full test-split evaluation (all three metrics)
"""

import json
import re
import sqlite3
from pathlib import Path

import torch
from tqdm import tqdm

from dataset import causal_mask, load_test_with_tables


# WikiSQL uses small integer codes for aggregations and operators.
# These lists turn those codes back into SQL text.
AGG_OPS = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
COND_OPS = ["=", ">", "<", "OP"]


# =========================================================================== #
#  Decoding (turning the model output into a SQL string)
# =========================================================================== #
def greedy_decode(model, source, source_mask, source_tokenizer, target_tokenizer, max_len, device):
    """
    Generate a SQL query for one input, always picking the most likely token.

    We run the encoder once, then grow the decoder output one token at a time
    until we either produce [EOS] or reach max_len.
    """
    sos_id = target_tokenizer.token_to_id("[SOS]")
    eos_id = target_tokenizer.token_to_id("[EOS]")

    # Encode the source once; we reuse it for every decoding step.
    encoder_output = model.encode(source, source_mask)

    # Start the SQL with just the [SOS] token.
    decoder_input = torch.empty(1, 1).fill_(sos_id).type_as(source).to(device)

    while decoder_input.size(1) < max_len:
        # The decoder may only look at tokens it has already produced.
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        # Look only at the last position and pick the most likely next token.
        probabilities = model.project(out[:, -1])
        _, next_token = torch.max(probabilities, dim=1)

        # Append the chosen token to the decoder input.
        next_token_tensor = torch.empty(1, 1).type_as(source).fill_(next_token.item()).to(device)
        decoder_input = torch.cat([decoder_input, next_token_tensor], dim=1)

        if next_token.item() == eos_id:
            break

    return decoder_input.squeeze(0)


def ids_to_text(ids, tokenizer):
    """Turn a list of token ids into a clean string (without special tokens)."""
    special_ids = {
        tokenizer.token_to_id("[SOS]"),
        tokenizer.token_to_id("[EOS]"),
        tokenizer.token_to_id("[PAD]"),
    }
    real_ids = [int(i) for i in ids if int(i) not in special_ids]
    return tokenizer.decode(real_ids).strip()


def translate_sentence(source_text, model, source_tokenizer, target_tokenizer, config, device):
    """
    Turn one source string ("question [SEP] col1 [SEP] col2 ...") into SQL.

    Note: the source is already lowercased and already contains the schema, so
    here we only strip it. We must NOT lowercase again, otherwise "[SEP]" would
    become "[sep]" and the tokenizer would no longer recognise it.
    """
    model.eval()
    context_size = config["context_size"]

    sos_id = source_tokenizer.token_to_id("[SOS]")
    eos_id = source_tokenizer.token_to_id("[EOS]")
    pad_id = source_tokenizer.token_to_id("[PAD]")

    # Encode the source and cut it if it is longer than the context window.
    tokens = source_tokenizer.encode(source_text.strip()).ids
    tokens = tokens[: context_size - 2]
    num_padding = context_size - len(tokens) - 2

    encoder_input = torch.cat(
        [
            torch.tensor([sos_id], dtype=torch.int64),
            torch.tensor(tokens, dtype=torch.int64),
            torch.tensor([eos_id], dtype=torch.int64),
            torch.tensor([pad_id] * num_padding, dtype=torch.int64),
        ],
        dim=0,
    ).unsqueeze(0).to(device)

    encoder_mask = (encoder_input != pad_id).unsqueeze(0).unsqueeze(0).int().to(device)

    with torch.no_grad():
        generated_ids = greedy_decode(
            model, encoder_input, encoder_mask,
            source_tokenizer, target_tokenizer, context_size, device
        )

    return ids_to_text(generated_ids.tolist(), target_tokenizer)


# =========================================================================== #
#  Validation
# =========================================================================== #
def run_validation_loss(model, validation_dataloader, loss_function, target_tokenizer, device):
    """Average cross-entropy loss over the whole validation set."""
    model.eval()
    vocab_size = target_tokenizer.get_vocab_size()

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in validation_dataloader:
            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch["decoder_mask"].to(device)
            label = batch["label"].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            output = model.project(decoder_output)

            loss = loss_function(output.view(-1, vocab_size), label.view(-1))
            total_loss += loss.item()
            num_batches += 1

    return total_loss / max(num_batches, 1)


def run_validation_metrics(model, validation_dataloader, source_tokenizer, target_tokenizer,
                           config, device, num_examples=None):
    """
    BLEU and SQL syntax validity on a sample of the validation set.

    We decode up to `num_examples` questions and compare them with the
    reference SQL. Run every epoch so we can watch the model improve.
    """
    model.eval()

    predictions = []
    references = []
    count = 0

    for batch in validation_dataloader:
        for source_text, target_text in zip(batch["source_text"], batch["target_text"]):
            if num_examples is not None and count >= num_examples:
                break
            prediction = translate_sentence(
                source_text, model, source_tokenizer, target_tokenizer, config, device
            )
            predictions.append(prediction)
            references.append(target_text)
            count += 1
        if num_examples is not None and count >= num_examples:
            break

    bleu = compute_bleu(predictions, references)
    syntax_validity = compute_syntax_validity(predictions)
    return bleu, syntax_validity


# =========================================================================== #
#  Metric 1: BLEU
# =========================================================================== #
def compute_bleu(predictions, references):
    """
    Corpus BLEU between predicted and reference SQL, returned on a 0-100 scale.
    """
    if not predictions:
        return 0.0

    from torchmetrics.text import BLEUScore

    # torchmetrics wants: predictions = list of strings,
    #                     references  = list of lists of strings.
    references_wrapped = [[reference] for reference in references]
    bleu = BLEUScore()
    score = bleu(predictions, references_wrapped).item()
    return 100.0 * score


# =========================================================================== #
#  Metric 2: SQL syntax validity
# =========================================================================== #
def compute_syntax_validity(queries):
    """
    Percentage of queries that sqlparse can parse into a known statement type.
    """
    if not queries:
        return 0.0

    import sqlparse

    valid = 0
    for query in queries:
        query = (query or "").strip()
        if not query:
            continue

        parsed = sqlparse.parse(query)
        if not parsed:
            continue

        statement = parsed[0]
        # "UNKNOWN" means sqlparse could not recognise it as real SQL.
        if statement.get_type() != "UNKNOWN" and len(statement.tokens) > 0:
            valid += 1

    return 100.0 * valid / len(queries)


# =========================================================================== #
#  Metric 3: Execution accuracy
# =========================================================================== #
#
# Idea: build a small SQLite table from the WikiSQL example, run the correct
# (gold) query and the predicted query, and check whether they return the same
# rows. We normalise the results first so small formatting differences (casing,
# extra spaces, "3" vs "3.0") do not count as wrong answers.
# =========================================================================== #
def normalize_value(value):
    """
    Make one returned cell comparable.

    - Numbers: "3", "3.0" and 3 all become "3" (and 3.5 stays "3.5").
    - Text:    lowercased, with extra spaces removed.
    """
    # Try to treat the value as a number first.
    try:
        number = float(value)
        if number == int(number):
            return str(int(number))     # 3.0 -> "3"
        return str(number)              # 3.5 -> "3.5"
    except (ValueError, TypeError):
        # Not a number, so treat it as text.
        return " ".join(str(value).strip().lower().split())


def normalize_results(rows):
    """Normalise every cell of every row, then sort so row order does not matter."""
    normalized = []
    for row in rows:
        normalized.append(tuple(normalize_value(cell) for cell in row))
    return sorted(normalized)


def make_column_name(name, index):
    """Turn a messy column header into a safe SQLite column name."""
    safe = re.sub(r"\W+", "_", (name or "").strip().lower()).strip("_")
    if not safe:
        safe = f"col{index}"
    if safe[0].isdigit():
        safe = f"col_{safe}"
    return safe


def build_database(table):
    """
    Create an in-memory SQLite table from a WikiSQL table description.

    Returns the open connection and the list of safe column names (in order).
    """
    header = table.get("header") or []
    rows = table.get("rows") or []
    types = table.get("types") or (["text"] * len(header))

    connection = sqlite3.connect(":memory:")
    cursor = connection.cursor()

    # Build safe, unique column names.
    columns = []
    used = set()
    for index, name in enumerate(header):
        column = make_column_name(name, index)
        while column in used:
            column = column + "_"
        used.add(column)
        columns.append(column)

    # Real numbers get REAL columns, everything else TEXT.
    # TEXT columns use "COLLATE NOCASE" so a WHERE comparison matches regardless
    # of letter case. The model is trained on lowercased SQL, so it predicts
    # WHERE player = 'terrence ross', but the stored cell is 'Terrence Ross'.
    # Without NOCASE that comparison fails and a correct prediction returns no
    # rows -> it would be wrongly counted as incorrect. This is the single most
    # important fix for execution accuracy.
    types = list(types) + ["text"] * (len(columns) - len(types))
    column_defs = ", ".join(
        f'"{column}" REAL' if column_type == "real" else f'"{column}" TEXT COLLATE NOCASE'
        for column, column_type in zip(columns, types)
    )
    cursor.execute(f"CREATE TABLE tbl ({column_defs})")

    # Insert all rows. Skip a row if it does not fit (defensive).
    placeholders = ",".join("?" * len(columns))
    for row in rows:
        try:
            cursor.execute(f"INSERT INTO tbl VALUES ({placeholders})", list(row))
        except Exception:
            pass

    connection.commit()
    return connection, columns


def build_gold_query(sql_struct, columns):
    """
    Build the correct query from WikiSQL's structured fields (sel/agg/conds).

    These fields point at columns by index, so they always run correctly. We
    return (query, params) and pass the values as parameters to stay safe.
    """
    sel = sql_struct.get("sel", 0)
    agg = sql_struct.get("agg", 0)

    sel_column = f'"{columns[sel]}"'
    agg_op = AGG_OPS[agg] if 0 <= agg < len(AGG_OPS) else ""
    select_part = f"{agg_op}({sel_column})" if agg_op else sel_column

    query = f"SELECT {select_part} FROM tbl"

    conds = sql_struct.get("conds", {}) or {}
    condition_columns = conds.get("column_index", []) or []
    condition_ops = conds.get("operator_index", []) or []
    condition_values = conds.get("condition", []) or []

    clauses = []
    params = []
    for column_index, op_index, value in zip(condition_columns, condition_ops, condition_values):
        if not (0 <= column_index < len(columns)):
            continue
        op = COND_OPS[op_index] if 0 <= op_index < len(COND_OPS) else "="
        clauses.append(f'"{columns[column_index]}" {op} ?')
        params.append(value)

    if clauses:
        query += " WHERE " + " AND ".join(clauses)

    return query, params


def quote_value(value):
    """Put single quotes around a WHERE value, unless it is a plain number."""
    value = value.strip()
    if value == "":
        return "''"
    if re.fullmatch(r"-?\d+(\.\d+)?", value):
        return value
    return "'" + value.replace("'", "''") + "'"


def rewrite_predicted_query(query, columns, header):
    """
    Make the model's SQL runnable against our SQLite table.

    The model writes queries like "select age from table where name = john".
    We need to: point "table" at "tbl", turn the column words into the safe
    column names, and quote the WHERE values.
    """
    query = re.sub(r"\bfrom\s+table\b", "from tbl", query)

    # Replace real header words ("current slogan") with safe names.
    # Longest names first so we do not replace a short name inside a long one.
    name_to_column = {(h or "").strip().lower(): c for h, c in zip(header, columns)}
    for original_name in sorted(name_to_column, key=len, reverse=True):
        if original_name:
            # Lookarounds (not \b) so headers ending in "." like "No." still match.
            query = re.sub(
                r"(?<!\w)" + re.escape(original_name) + r"(?!\w)",
                f'"{name_to_column[original_name]}"',
                query,
            )

    # Replace "col0", "col1", ... placeholders with the matching safe name.
    def replace_placeholder(match):
        index = int(match.group(1))
        if 0 <= index < len(columns):
            return f'"{columns[index]}"'
        return match.group(0)

    query = re.sub(r"\bcol(\d+)\b", replace_placeholder, query)

    # Quote the values inside the WHERE clause.
    where = re.search(r"\bwhere\b", query, flags=re.IGNORECASE)
    if where:
        before_where = query[: where.end()]
        after_where = query[where.end():]

        rebuilt_clauses = []
        for clause in re.split(r"\s+and\s+", after_where, flags=re.IGNORECASE):
            match = re.match(r'\s*("[^"]+"|col\d+|\S+)\s*(=|>|<|>=|<=)\s*(.+)\s*$', clause)
            if match:
                column, op, value = match.group(1), match.group(2), match.group(3)
                rebuilt_clauses.append(f"{column} {op} {quote_value(value)}")
            else:
                rebuilt_clauses.append(clause.strip())
        query = before_where + " " + " AND ".join(rebuilt_clauses)

    return query


def run_query(connection, query, params=None):
    """Run a query and return its rows (already normalised for comparison)."""
    cursor = connection.cursor()
    cursor.execute(query, params or [])
    return normalize_results(cursor.fetchall())


def compute_execution_accuracy(predictions, references, tables=None, sql_structs=None):
    """
    Percentage of predicted queries that return the same rows as the gold query.

    For every example:
      1. Build a SQLite table from the WikiSQL table.
      2. Run the gold query (built from the structured fields).
      3. Run the predicted query and compare the (normalised) results.

    Only examples where the gold query runs are counted (standard WikiSQL rule).
    If we have no table info, we fall back to a simple text match.
    """
    if not predictions:
        return 0.0

    # Fallback: no tables -> compare the SQL text directly.
    if tables is None or sql_structs is None:
        matches = 0
        for prediction, reference in zip(predictions, references):
            if " ".join(prediction.split()) == " ".join(reference.split()):
                matches += 1
        return 100.0 * matches / len(predictions)

    correct = 0
    total = 0
    for prediction, table, sql_struct in zip(predictions, tables, sql_structs):
        # Step 1: build the table.
        try:
            connection, columns = build_database(table)
        except Exception:
            continue

        # Step 2: run the gold query. If it fails, skip this example.
        try:
            gold_query, gold_params = build_gold_query(sql_struct, columns)
            gold_result = run_query(connection, gold_query, gold_params)
        except Exception:
            connection.close()
            continue

        total += 1

        # Step 3: run the predicted query and compare.
        try:
            predicted_query = rewrite_predicted_query(prediction, columns, table.get("header") or [])
            predicted_result = run_query(connection, predicted_query)
            if predicted_result == gold_result:
                correct += 1
        except Exception:
            # A query that does not run is simply counted as wrong.
            pass
        finally:
            connection.close()

    return 100.0 * correct / total if total > 0 else 0.0


# =========================================================================== #
#  Debugging: inspect what the model actually predicts
# =========================================================================== #
def extract_where_column_and_value(sql):
    """
    Pull the first WHERE "column = value" out of a SQL string.

    Very simple on purpose: we only need it to look at the WHERE binding while
    debugging. Returns (column, value) as lowercase strings, or (None, None).
    """
    where = re.search(r"\bwhere\b(.*)$", sql, flags=re.IGNORECASE)
    if not where:
        return None, None

    first_clause = re.split(r"\s+and\s+", where.group(1).strip(), flags=re.IGNORECASE)[0]
    match = re.match(r'\s*(.+?)\s*(=|>=|<=|>|<)\s*(.+?)\s*$', first_clause)
    if not match:
        return None, None

    column = match.group(1).strip().strip('"').lower()
    value = match.group(3).strip().strip('"\'').lower()
    return column, value


def write_debug_samples(model, validation_dataloader, source_tokenizer, target_tokenizer,
                        config, device, num_examples=20):
    """
    Write a human-readable debug report for a few validation examples.

    For each example we log the input (question + schema), the gold SQL, the
    predicted SQL, the WHERE column/value the model produced, and two simple
    checks: does that column exist in the schema, and does that value actually
    appear somewhere in the table. This makes it obvious whether the model is
    choosing wrong columns, hallucinating values, or doing fine.

    Output: output/debug_samples.txt
    """
    model.eval()

    # We need the tables/values, so load them straight from the test loader data.
    samples = load_test_with_tables(limit=num_examples)

    lines = []
    for i, sample in enumerate(samples):
        source = sample["question"]           # question [SEP] col [SEP] col ...
        gold_sql = sample["sql"]
        table = sample["table"]
        header = [(h or "").lower() for h in (table.get("header") or [])]

        prediction = translate_sentence(
            source, model, source_tokenizer, target_tokenizer, config, device
        )

        pred_column, pred_value = extract_where_column_and_value(prediction)

        # Does the predicted WHERE column exist in the schema?
        column_in_schema = pred_column in header if pred_column else None

        # Does the predicted WHERE value appear anywhere in the table cells?
        all_cells = {str(cell).strip().lower() for row in (table.get("rows") or []) for cell in row}
        value_in_table = pred_value in all_cells if pred_value else None

        lines.append(f"===== Example {i + 1} =====")
        lines.append(f"INPUT (question + schema): {source}")
        lines.append(f"SCHEMA COLUMNS           : {header}")
        lines.append(f"GOLD SQL                 : {gold_sql}")
        lines.append(f"PREDICTED SQL            : {prediction}")
        lines.append(f"WHERE column (predicted) : {pred_column}")
        lines.append(f"WHERE value  (predicted) : {pred_value}")
        lines.append(f"column exists in schema? : {column_in_schema}")
        lines.append(f"value exists in table?   : {value_in_table}")
        lines.append("")

    debug_path = Path(config["log_dir"]) / "debug_samples.txt"
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    with open(debug_path, "w", encoding="utf-8") as fout:
        fout.write("\n".join(lines))

    print(f"Wrote {len(samples)} debug samples to {debug_path}")


# =========================================================================== #
#  Full test-split evaluation
# =========================================================================== #
def run_test(model, source_tokenizer, target_tokenizer, config, device, limit=None):
    """
    Evaluate on the WikiSQL test split and return all three metrics.

    Also saves every (question, reference, prediction) to a JSON file so the
    results are easy to inspect by hand.
    """
    model.eval()

    if limit is None:
        limit = config.get("max_test_examples", None)

    data = load_test_with_tables(limit=limit)

    predictions = []
    references = []
    tables = []
    sql_structs = []

    for example in tqdm(data, desc="Evaluating test split"):
        prediction = translate_sentence(
            example["question"], model, source_tokenizer, target_tokenizer, config, device
        )
        predictions.append(prediction)
        references.append(example["sql"])
        tables.append(example["table"])
        sql_structs.append(example["sql_struct"])

    bleu = compute_bleu(predictions, references)
    syntax_validity = compute_syntax_validity(predictions)
    execution_accuracy = compute_execution_accuracy(predictions, references, tables, sql_structs)

    # Write a small human-readable debug report (20 examples) for inspection.
    try:
        write_debug_samples(model, None, source_tokenizer, target_tokenizer, config, device, num_examples=20)
    except Exception as error:
        print(f"(debug samples skipped: {error})")

    # Save predictions so we can read what the model actually produced.
    predictions_path = Path(config["predictions_dir"]) / "test_predictions.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with open(predictions_path, "w", encoding="utf-8") as fout:
        json.dump(
            [
                {"question": example["question"], "reference": reference, "prediction": prediction}
                for example, reference, prediction in zip(data, references, predictions)
            ],
            fout, indent=2, ensure_ascii=False,
        )

    return {
        "bleu": bleu,
        "syntax_validity": syntax_validity,
        "execution_accuracy": execution_accuracy,
    }
