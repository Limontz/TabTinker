"""Generate a synthetic corpus and pretrain NanoTabICL on it."""

import argparse
import json
from pathlib import Path

from TabTinker.prior.corpus import DEFAULT_SEED as DEFAULT_CORPUS_SEED
from TabTinker.prior.corpus import generate_corpus
from TabTinker.pretrain import DEFAULT_SEED as DEFAULT_TRAIN_SEED
from TabTinker.pretrain import (
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_MICROBATCH,
    train,
    validate_training_options,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Parent directory for corpus/ and train/",
    )
    parser.add_argument("--tables", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument(
        "--steps", type=int, required=True, help="Total optimizer updates"
    )
    parser.add_argument("--corpus-seed", type=int, default=DEFAULT_CORPUS_SEED)
    parser.add_argument("--train-seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--microbatch", type=int, default=DEFAULT_MICROBATCH)
    parser.add_argument(
        "--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY
    )
    args = parser.parse_args()

    corpus_dir = args.output_dir / "corpus"
    train_dir = args.output_dir / "train"
    for path in (corpus_dir, train_dir):
        if path.exists() or path.is_symlink():
            parser.error(f"output path already exists: {path}")

    try:
        validate_training_options(
            args.steps, args.tables, args.microbatch, args.checkpoint_every
        )
        manifest = generate_corpus(corpus_dir, args.tables, seed=args.corpus_seed)
        print(json.dumps(manifest, indent=2), flush=True)
        train(
            corpus_dir,
            train_dir,
            device=args.device,
            steps=args.steps,
            microbatch=args.microbatch,
            seed=args.train_seed,
            checkpoint_every=args.checkpoint_every,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
