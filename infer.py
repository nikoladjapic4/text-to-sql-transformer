"""
Inference / live demo for the English -> SQL Transformer.

Loads the trained best.pt checkpoint and the two saved tokenizers, takes an
English question (plus the table's column names), and prints the SQL query.

Examples:
    # With explicit schema columns (best results — matches how it was trained):
    python infer.py "How many players are from Serbia?" --columns player country age

    # Without columns (still works, but the model cannot see the schema):
    python infer.py "How many players are from Serbia?"

    # No arguments -> interactive mode (type questions until you quit):
    python infer.py
"""

import argparse

import torch

from config import get_config
from model import get_model
from dataset import build_source
from evaluate import translate_sentence
from tokenizers import Tokenizer
from pathlib import Path


def load_everything():
    """Load config, both tokenizers and the trained model (best.pt)."""
    config = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the two tokenizers saved during training.
    source_tokenizer_path = config["tokenizer_file"].format(config["source_language"])
    target_tokenizer_path = config["tokenizer_file"].format(config["target_language"])
    source_tokenizer = Tokenizer.from_file(source_tokenizer_path)
    target_tokenizer = Tokenizer.from_file(target_tokenizer_path)

    # Rebuild the model with the SAME vocab sizes, then load the weights.
    model = get_model(
        config,
        source_tokenizer.get_vocab_size(),
        target_tokenizer.get_vocab_size(),
    ).to(device)

    best_path = Path(config["checkpoint_dir"]) / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(
            f"Could not find {best_path}. Train the model first (or download "
            f"best.pt into output/checkpoints/)."
        )

    state = torch.load(str(best_path), map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    print(f"Loaded model from {best_path} (device: {device}).")
    return model, source_tokenizer, target_tokenizer, config, device


def predict_sql(question, columns, model, source_tokenizer, target_tokenizer, config, device):
    """Turn one question (+ optional columns) into a SQL string."""
    # Build the exact same "question [SEP] col [SEP] col ..." input used in training.
    source = build_source(question, columns or [])
    return translate_sentence(source, model, source_tokenizer, target_tokenizer, config, device)


def main():
    parser = argparse.ArgumentParser(description="English question -> SQL query.")
    parser.add_argument("question", nargs="?", default=None, help="The English question.")
    parser.add_argument("--columns", nargs="*", default=None,
                        help="Table column names (schema). Strongly recommended.")
    args = parser.parse_args()

    model, source_tokenizer, target_tokenizer, config, device = load_everything()

    # ---- one-shot mode (question given on the command line) -----------------
    if args.question:
        sql = predict_sql(args.question, args.columns, model,
                          source_tokenizer, target_tokenizer, config, device)
        print(f"\nQuestion : {args.question}")
        print(f"Columns  : {args.columns or '(none provided)'}")
        print(f"SQL      : {sql}")
        return

    # ---- interactive mode (no question given) -------------------------------
    print("\nInteractive mode. Type a question and press Enter (empty line quits).")
    print("Tip: set columns first with e.g.  columns: name age country")
    columns = []
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        if line.lower().startswith("columns:"):
            columns = line.split(":", 1)[1].split()
            print(f"(schema columns set to: {columns})")
            continue

        sql = predict_sql(line, columns, model,
                          source_tokenizer, target_tokenizer, config, device)
        print(f"SQL: {sql}")


if __name__ == "__main__":
    main()
