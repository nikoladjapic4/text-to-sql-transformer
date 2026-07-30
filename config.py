from pathlib import Path


def get_config():
    """
    Returns:
        A static dictionary of model configuration variables:
            batch_size (int): batch size of the model
            num_epochs (int): number of epochs to actually train for
            num_epochs_debug (int): small number of epochs for quick debugging
            num_epochs_final (int): number of epochs for the final run
            learning_rate (float): learning rate of the model
            context_size (int): maximum allowed sentence length (in tokens)
            model_dimension (int): dimension of the embedding vector space
            source_language (str): source "language" code (English question)  -> "en"
            target_language (str): target "language" code (SQL query)         -> "sql"
            model_basename (str): name prefix of the saved checkpoints
            preload (int | str | None): epoch from which to load the weights
            seed (int | None): seed of the model

            output_dir (str):       root folder for every artefact produced
            checkpoint_dir (str):   folder for model checkpoints
            tokenizer_dir (str):    folder for the saved tokenizers
            log_dir (str):          folder for logs / tensorboard / metrics.csv
            predictions_dir (str):  folder for generated predictions

            model_folder (str):     alias of checkpoint_dir (backwards compat)
            tokenizer_file (str):   template path for tokenizer files
            experiment_name (str):  tensorboard experiment folder
    """
    output_dir = "output"
    checkpoint_dir = str(Path(output_dir) / "checkpoints")
    tokenizer_dir = str(Path(output_dir) / "tokenizers")
    log_dir = str(Path(output_dir) / "logs")
    predictions_dir = str(Path(output_dir) / "predictions")

    return {
        # ---- training hyper parameters -------------------------------------
        "batch_size": 32,
        "num_epochs": 50,            # active number of epochs (final run)
        "num_epochs_debug": 10,
        "num_epochs_final": 50,
        "learning_rate": 3 * 10**-4,
        # Increased from 128 to 192: the encoder input is now the question PLUS
        # the table columns (schema injection), so the source sequence is longer.
        "context_size": 192,
        "model_dimension": 128,

        # ---- task definition (English question -> SQL query) ---------------
        "source_language": "en",
        "target_language": "sql",
        "model_basename": "en_to_sql_",
        "preload": None,
        "seed": 561,

        # ---- evaluation ----------------------------------------------------
        # Greedy decoding is slow, so we cap the number of evaluated examples.
        # Set either to None to evaluate every example.
        #   max_test_examples     -> final test-split evaluation (BLEU, syntax,
        #                            execution accuracy). None = full test set
        #                            (all 15,878 examples) for defensible numbers.
        #   max_val_eval_examples -> per-epoch validation BLEU + syntax validity.
        "max_test_examples": None,
        "max_val_eval_examples": 300,

        # ---- output directory structure ------------------------------------
        "output_dir": output_dir,
        "checkpoint_dir": checkpoint_dir,
        "tokenizer_dir": tokenizer_dir,
        "log_dir": log_dir,
        "predictions_dir": predictions_dir,

        # ---- backwards compatible aliases ----------------------------------
        "model_folder": checkpoint_dir,
        "tokenizer_file": str(Path(tokenizer_dir) / "tokenizer_{0}.json"),
        "experiment_name": log_dir,
    }


def ensure_directories(config) -> None:
    """
    Create every output directory declared in the config (if missing).

    Args:
        config: Config dictionary returned by get_config().
    """
    for key in ["output_dir", "checkpoint_dir", "tokenizer_dir", "log_dir", "predictions_dir"]:
        Path(config[key]).mkdir(parents=True, exist_ok=True)


def get_weights_file_path(
        config,
        epoch: str
    ) -> str:
    """
    Build the path to a checkpoint for a given epoch.

    Args:
        config: Config dictionary.
        epoch (str): Epoch identifier, e.g. "000".

    Returns:
        str: Path to the checkpoint file, e.g. output/checkpoints/en_to_sql_000.pt.
    """
    model_folder = config['checkpoint_dir']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"

    return str(Path(model_folder) / model_filename)


def get_latest_weights(config):
    """
    Find the latest epoch checkpoint inside the checkpoint folder.

    Args:
        config: Config dictionary.

    Returns:
        str | None: Path to the latest checkpoint, or None if there is none.
    """
    model_folder = config['checkpoint_dir']
    model_basename = config['model_basename']
    model_filenames = list(Path(model_folder).glob(f"{model_basename}*"))

    # Keep only files whose suffix is a number (skip e.g. best.pt).
    numbered = []
    for filename in model_filenames:
        suffix = filename.stem.split('_')[-1]
        if suffix.isdigit():
            numbered.append(filename)

    if len(numbered) == 0:
        return None

    numbered.sort(key=lambda f: int(f.stem.split('_')[-1]))
    return str(numbered[-1])
