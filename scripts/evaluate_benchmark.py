"""Evaluate a NanoTabICL checkpoint on the BeyondArena pilot."""

import argparse
from pathlib import Path

import torch

from TabTinker.benchmark.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("artifacts/beyondarena-cache")
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--task", help="Run a diagnostic on just this task")
    parser.add_argument(
        "--query-limit", type=int, help="Cap queries for a diagnostic run"
    )
    parser.add_argument(
        "--query-batch-size", type=int, help="Split inference into query blocks"
    )
    args = parser.parse_args()
    if args.query_limit is not None and args.query_limit < 2:
        parser.error("--query-limit must be at least 2")
    if args.query_batch_size is not None and args.query_batch_size < 1:
        parser.error("--query-batch-size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    report = evaluate(
        args.manifest,
        args.checkpoint,
        args.output_dir,
        args.cache_dir,
        torch.device(args.device),
        selected_task=args.task,
        query_limit=args.query_limit,
        query_batch_size=args.query_batch_size,
    )
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
