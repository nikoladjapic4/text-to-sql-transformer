# Torch stuff
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Other files stuff
from dataset import BilingualDataset, load_data
from model import get_model
from config import (
    get_config,
    get_weights_file_path,
    get_latest_weights,
    ensure_directories,
)
from evaluate import run_validation_loss, run_validation_metrics, run_test

# HuggingFace stuff
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from datasets import Dataset as HFDataset

# Easy access stuff
import csv
import json
import warnings
from pathlib import Path
from tqdm import tqdm

# Set the random seed for this project, for reproducibility.
import random
SEED = get_config()["seed"]
torch.manual_seed(SEED)
random.seed(SEED)


def get_all_sentences(
        dataset: HFDataset,
        column: str
    ):
    """
    Yields every string of a given column of the dataset.

    Args:
        dataset (HFDataset): Dataset with columns "question" and "sql".
        column (str): Which column to iterate ("question" or "sql").

    Yields:
        str: A sentence from the requested column.
    """
    for item in dataset:
        yield item[column]


def get_or_build_tokenizer(
        config,
        dataset: HFDataset,
        language: str,
        column: str,
        force_rewrite: bool = False,
        min_frequency: int = 2,
        vocab_size: int = 1000000
    ) -> Tokenizer:
    """
    Build (or load) a WordLevel tokenizer for one column of the dataset.

    Args:
        config: Config dictionary.
        dataset (HFDataset): Dataset to build the vocabulary from.
        language (str): Language code, used only for the tokenizer file name.
        column (str): Dataset column to train on ("question" or "sql").
        force_rewrite (bool): Rebuild even if a saved tokenizer exists.
        min_frequency (int): Minimum frequency for a token to be kept.
        vocab_size (int): Maximum vocabulary size.

    Returns:
        Tokenizer: A trained WordLevel tokenizer.
    """
    tokenizer_path = Path(config['tokenizer_file'].format(language))
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)

    if not tokenizer_path.exists() or force_rewrite:
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        # Whitespace splits on spaces AND punctuation, which is helpful for SQL
        # (parentheses, commas, operators become their own tokens).
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordLevelTrainer(
            # [SEP] is added so it gets its own id in the vocabulary. It is used
            # to separate the question from the table columns in the input.
            special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]", "[SEP]"],
            min_frequency=min_frequency,
            vocab_size=vocab_size
        )
        tokenizer.train_from_iterator(get_all_sentences(dataset, column), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # Register [SEP] as a special token so encode() keeps it as one token
    # instead of splitting it into "[", "SEP", "]" with the Whitespace splitter.
    tokenizer.add_special_tokens(["[SEP]"])

    print(f"Number of tokens for '{language}' ({column}) is {tokenizer.get_vocab_size()}.")
    return tokenizer


def _filter_by_length(dataset: HFDataset, source_tokenizer, target_tokenizer, context_size: int) -> HFDataset:
    """
    Drop rows whose question or SQL would not fit inside the context window.
    This avoids the ValueError raised by BilingualDataset for over-long rows.
    """
    def keep(example):
        source_len = len(source_tokenizer.encode(example['question']).ids)
        target_len = len(target_tokenizer.encode(example['sql']).ids)
        return source_len <= context_size - 2 and target_len <= context_size - 1

    return dataset.filter(keep)


def get_dataset(config):
    """
    Load WikiSQL, build tokenizers, filter over-long rows and create dataloaders.

    Returns:
        (training_dataloader, validation_dataloader, test_dataloader,
         source_tokenizer, target_tokenizer)
    """
    # Official WikiSQL train / validation / test splits.
    train_raw, validation_raw, test_raw = load_data()

    # Build the two separate WordLevel tokenizers (English questions and SQL).
    source_tokenizer = get_or_build_tokenizer(config, train_raw, config['source_language'], "question", force_rewrite=True)
    target_tokenizer = get_or_build_tokenizer(config, train_raw, config['target_language'], "sql", force_rewrite=True)

    context_size = config['context_size']

    # Remove rows that are too long for the context window.
    train_raw = _filter_by_length(train_raw, source_tokenizer, target_tokenizer, context_size)
    validation_raw = _filter_by_length(validation_raw, source_tokenizer, target_tokenizer, context_size)
    test_raw = _filter_by_length(test_raw, source_tokenizer, target_tokenizer, context_size)

    print(f"Train / Val / Test sizes after filtering: {len(train_raw)} / {len(validation_raw)} / {len(test_raw)}")

    training_dataset = BilingualDataset(train_raw, source_tokenizer, target_tokenizer, config['source_language'], config['target_language'], context_size)
    validation_dataset = BilingualDataset(validation_raw, source_tokenizer, target_tokenizer, config['source_language'], config['target_language'], context_size)
    test_dataset = BilingualDataset(test_raw, source_tokenizer, target_tokenizer, config['source_language'], config['target_language'], context_size)

    training_dataloader = DataLoader(training_dataset, batch_size=config['batch_size'], shuffle=True)
    validation_dataloader = DataLoader(validation_dataset, batch_size=config['batch_size'], shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    return training_dataloader, validation_dataloader, test_dataloader, source_tokenizer, target_tokenizer


def train_model(config):
    """
    Train the transformer (English question -> SQL query).

    For each epoch:
        1. Train normally (with gradient clipping).
        2. Compute the average training loss.
        3. Compute the validation loss.
        4. Print a summary (epoch, train loss, validation loss).
        5. Append the metrics to metrics.csv.
        6. Save a checkpoint (en_to_sql_000.pt, en_to_sql_001.pt, ...).
        7. Save best.pt whenever the validation loss improves.

    After training, evaluate on the test split and write final_metrics.json.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device {device}.')

    # Create the full output/ directory structure.
    ensure_directories(config)

    # Save the exact configuration used for this run (reproducibility / report).
    with open(Path(config['output_dir']) / "config.json", "w", encoding="utf-8") as fout:
        json.dump(config, fout, indent=2)

    # Data + model.
    training_dataloader, validation_dataloader, test_dataloader, source_tokenizer, target_tokenizer = get_dataset(config)
    model = get_model(config, source_tokenizer.get_vocab_size(), target_tokenizer.get_vocab_size()).to(device)

    # Tensorboard writer (logs into the log dir).
    writer = SummaryWriter(config['experiment_name'])

    # Adam optimizer.
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps=1e-9)

    # Optionally preload a checkpoint.
    initial_epoch = 0
    global_step = 0
    preload = config['preload']
    model_filename = get_latest_weights(config) if preload == 'latest' else get_weights_file_path(config, preload) if preload else None

    if model_filename:
        print(f"Preloading model {model_filename}.")
        state = torch.load(model_filename)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
    else:
        print("No model to preload, starting from the beginning.")

    # CrossEntropyLoss, ignoring the padding token.
    loss_function = nn.CrossEntropyLoss(
        ignore_index=source_tokenizer.token_to_id('[PAD]'),
        label_smoothing=0.1
    ).to(device)

    target_vocab_size = target_tokenizer.get_vocab_size()

    # Prepare metrics.csv (write the header once, at the start of a fresh run).
    metrics_path = Path(config['log_dir']) / "metrics.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if initial_epoch == 0 or not metrics_path.exists():
        with open(metrics_path, "w", newline="", encoding="utf-8") as fout:
            csv.writer(fout).writerow(
                ["epoch", "train_loss", "val_loss", "val_bleu", "val_syntax_validity"]
            )

    best_val_loss = float('inf')

    # ---- training loop ----------------------------------------------------
    for epoch in range(initial_epoch, config['num_epochs']):

        model.train()
        running_loss = 0.0
        num_batches = 0

        batch_iterator = tqdm(training_dataloader, desc=f"Processing epoch {epoch:02d}")
        for batch in batch_iterator:
            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)
            label = batch['label'].to(device)

            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
            transformer_output = model.project(decoder_output)

            loss = loss_function(transformer_output.view(-1, target_vocab_size), label.view(-1))
            batch_iterator.set_postfix({"loss": f"{loss.item():6.3f}"})

            writer.add_scalar('train_loss', loss.item(), global_step)
            writer.flush()

            loss.backward()

            # Gradient clipping for training stability.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            optimizer.zero_grad()

            running_loss += loss.item()
            num_batches += 1
            global_step += 1

        # 2. Average training loss.
        avg_train_loss = running_loss / max(num_batches, 1)

        # 3. Validation loss.
        val_loss = run_validation_loss(model, validation_dataloader, loss_function, target_tokenizer, device)

        # 3b. Validation BLEU + SQL syntax validity (on a capped sample).
        val_bleu, val_syntax = run_validation_metrics(
            model, validation_dataloader,
            source_tokenizer, target_tokenizer, config, device,
            num_examples=config.get("max_val_eval_examples", 300)
        )

        # 4. Summary.
        print(
            f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Val BLEU: {val_bleu:.2f} | Val Syntax: {val_syntax:.2f}%"
        )
        writer.add_scalar('epoch_train_loss', avg_train_loss, epoch)
        writer.add_scalar('epoch_val_loss', val_loss, epoch)
        writer.add_scalar('epoch_val_bleu', val_bleu, epoch)
        writer.add_scalar('epoch_val_syntax_validity', val_syntax, epoch)
        writer.flush()

        # 5. Append the metrics to metrics.csv.
        with open(metrics_path, "a", newline="", encoding="utf-8") as fout:
            csv.writer(fout).writerow([
                epoch,
                f"{avg_train_loss:.6f}",
                f"{val_loss:.6f}",
                f"{val_bleu:.4f}",
                f"{val_syntax:.4f}",
            ])

        # 6. Save a checkpoint after EVERY epoch (en_to_sql_000.pt, ...).
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step
        }
        torch.save(checkpoint, get_weights_file_path(config, f"{epoch:03d}"))

        # 7. Save best.pt whenever the validation loss improves.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = Path(config['checkpoint_dir']) / "best.pt"
            torch.save(checkpoint, str(best_path))
            print(f"New best validation loss ({val_loss:.4f}) -> saved {best_path}")

    # ---- final evaluation on the test split -------------------------------
    print("\nRunning final evaluation on the test split...")
    metrics = run_test(model, source_tokenizer, target_tokenizer, config, device)

    final_metrics = {
        "bleu": metrics["bleu"],
        "syntax_validity": metrics["syntax_validity"],
        "execution_accuracy": metrics["execution_accuracy"],
    }

    final_metrics_path = Path(config['output_dir']) / "final_metrics.json"
    with open(final_metrics_path, "w", encoding="utf-8") as fout:
        json.dump(final_metrics, fout, indent=2)

    print("\nFinal test metrics:")
    print(json.dumps(final_metrics, indent=2))
    print(f"Saved final metrics to {final_metrics_path}")

    return final_metrics


if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)
