"""Generate CPU-only synthetic episodes for NanoTabICL pretraining."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from prior import rand_cat_sizes, rand_dataset_filtered


TABLE_ROWS = 200
CONTEXT_ROWS = 160
FEATURE_COUNT = 5
CHUNK_SIZE = 256


def split_context_and_queries(
    labels: torch.Tensor, context_rows: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return stratified row indices, or None if either class is absent."""
    shuffled_rows = torch.randperm(len(labels))
    shuffled_labels = labels[shuffled_rows]
    class_zero = shuffled_rows[shuffled_labels == 0]
    class_one = shuffled_rows[shuffled_labels == 1]
    if not len(class_zero) or not len(class_one):
        return None

    # Allocate context rows proportionally while keeping both classes in context.
    zero_context = round(context_rows * len(class_zero) / len(labels))
    minimum = max(1, context_rows - len(class_one))
    maximum = min(len(class_zero), context_rows - 1)
    zero_context = min(maximum, max(minimum, zero_context))
    one_context = context_rows - zero_context
    context = torch.cat((class_zero[:zero_context], class_one[:one_context]))
    queries = torch.cat((class_zero[zero_context:], class_one[one_context:]))
    return context[torch.randperm(len(context))], queries[torch.randperm(len(queries))]


def generate_episode() -> tuple[torch.Tensor, torch.Tensor]:
    while True:
        table = rand_dataset_filtered(rand_cat_sizes(FEATURE_COUNT), [2], TABLE_ROWS)
        labels = table["y_0"].flatten().long()
        split = split_context_and_queries(labels, CONTEXT_ROWS)
        if split is not None:
            break

    row_order = torch.cat(split)
    features = torch.cat([table[f"x_{column}"].float() for column in range(FEATURE_COUNT)], dim=1)
    return features[row_order], labels[row_order]


def generate_corpus(output_dir: Path, tables: int, *, seed: int = 0) -> dict[str, str | int | float]:
    if tables < 1:
        raise ValueError("--tables must be positive")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    output_dir.mkdir(parents=True)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]

    started = time.perf_counter()
    for first_table in range(0, tables, CHUNK_SIZE):
        count = min(CHUNK_SIZE, tables - first_table)
        episodes = [generate_episode() for _ in range(count)]
        features, labels = zip(*episodes)
        torch.save((torch.stack(features), torch.stack(labels)), output_dir / f"{first_table:06d}.pt")

    manifest = {
        "corpus_id": str(uuid4()),
        "commit": commit,
        "seed": seed,
        "tables": tables,
        "rows": TABLE_ROWS,
        "context_rows": CONTEXT_ROWS,
        "features": FEATURE_COUNT,
        "chunk_size": CHUNK_SIZE,
        "generation_seconds": time.perf_counter() - started,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tables", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        manifest = generate_corpus(args.output_dir, args.tables, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
