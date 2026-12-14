"""Pretrain NanoTabICL on a saved synthetic corpus."""

import argparse
from pathlib import Path

from TabTinker.pretrain import (
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_MICROBATCH,
    DEFAULT_SEED,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="Total optimizer updates, including resumed steps",
    )
    parser.add_argument("--microbatch", type=int, default=DEFAULT_MICROBATCH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY
    )
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    try:
        train(
            args.corpus,
            args.output_dir,
            device=args.device,
            steps=args.steps,
            microbatch=args.microbatch,
            seed=args.seed,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
