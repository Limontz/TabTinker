"""Pretrain NanoTabICL on a saved synthetic corpus."""

import argparse
import json
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from model import NanoTabICLv2


TABLES_PER_STEP = 32
LEARNING_RATE = 3e-4
DEFAULT_MICROBATCH = 1
DEFAULT_SEED = 1
DEFAULT_CHECKPOINT_EVERY = 100


class TrainingProgress(NamedTuple):
    tables_seen: int = 0
    training_seconds: float = 0.0


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def read_batches(
    corpus: Path, chunk_size: int, tables_seen: int, stop_at: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    first_chunk = tables_seen // chunk_size * chunk_size
    for chunk_start in range(first_chunk, stop_at, chunk_size):
        features, labels = torch.load(corpus / f"{chunk_start:06d}.pt", weights_only=True)
        start = max(0, tables_seen - chunk_start)
        stop = min(len(labels), stop_at - chunk_start)
        for offset in range(start, stop, TABLES_PER_STEP):
            yield features[offset:offset + TABLES_PER_STEP], labels[offset:offset + TABLES_PER_STEP]


def train_step(
    model: NanoTabICLv2,
    optimizer: torch.optim.AdamW,
    features: torch.Tensor,
    labels: torch.Tensor,
    context_rows: int,
    microbatch: int,
    device: torch.device,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    batch_loss = torch.zeros((), device=device)
    microbatches = TABLES_PER_STEP // microbatch
    for start in range(0, TABLES_PER_STEP, microbatch):
        batch_features = features[start:start + microbatch].to(device)
        batch_labels = labels[start:start + microbatch].to(device)
        context_labels = batch_labels[:, :context_rows]
        query_labels = batch_labels[:, context_rows:]

        logits = model(batch_features, context_labels)
        loss = F.cross_entropy(logits.flatten(0, 1), query_labels.flatten()) / microbatches
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        batch_loss += loss.detach()
    optimizer.step()  # pyright: ignore[reportUnknownMemberType]
    return batch_loss


def accelerator_rng(device: torch.device) -> torch.Tensor | None:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "mps":
        return torch.mps.get_rng_state()
    return None


def restore_accelerator_rng(device: torch.device, state: torch.Tensor) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state)


def resume_training(
    path: Path,
    model: NanoTabICLv2,
    optimizer: torch.optim.AdamW,
    device: torch.device,
    corpus_id: str,
    config: dict[str, object],
    stop_at: int,
) -> TrainingProgress:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["corpus_id"] != corpus_id or checkpoint["config"] != config:
        raise ValueError("--resume requires the original corpus and training configuration")
    if checkpoint["tables_seen"] >= stop_at:
        raise ValueError("--steps must exceed the checkpoint step")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    if checkpoint["accelerator_rng"] is not None:
        restore_accelerator_rng(device, checkpoint["accelerator_rng"])
    return TrainingProgress(checkpoint["tables_seen"], checkpoint["training_seconds"])


def save_checkpoint(
    path: Path,
    model: NanoTabICLv2,
    optimizer: torch.optim.AdamW,
    device: torch.device,
    mps_peak: int,
    metadata: dict[str, object],
) -> None:
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory = {"process_peak_rss_bytes": peak_rss * (1 if sys.platform == "darwin" else 1024)}
    if device.type == "cuda":
        memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    elif device.type == "mps":
        memory["mps_max_sampled_driver_bytes"] = mps_peak

    checkpoint_metadata = {**metadata, "checkpoint": path.name, "memory": memory}
    state = {
        **checkpoint_metadata,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "accelerator_rng": accelerator_rng(device),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    path.with_suffix(".json").write_text(json.dumps(checkpoint_metadata, indent=2) + "\n")


def train(
    corpus_dir: Path,
    output_dir: Path,
    *,
    device: str | torch.device,
    steps: int,
    microbatch: int = DEFAULT_MICROBATCH,
    seed: int = DEFAULT_SEED,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    resume: Path | None = None,
) -> Path:
    if microbatch <= 0 or TABLES_PER_STEP % microbatch:
        raise ValueError("--microbatch must be a positive divisor of 32")
    if checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")

    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    stop_at = steps * TABLES_PER_STEP
    if not 0 < stop_at <= manifest["tables"]:
        raise ValueError("--steps must request at least one full batch and fit in the corpus")

    device = torch.device(device)
    config: dict[str, object] = {
        "device": device.type,
        "precision": "float32",
        "seed": seed,
        "microbatch": microbatch,
        "batch_size": TABLES_PER_STEP,
        "learning_rate": LEARNING_RATE,
        "model": {"max_classes": 2, "out_dim": 2},
    }
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    model = NanoTabICLv2(max_classes=2, out_dim=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    progress = TrainingProgress()
    if resume is not None:
        progress = resume_training(resume, model, optimizer, device, manifest["corpus_id"], config, stop_at)

    output_dir.mkdir(parents=True, exist_ok=resume is not None)
    run_metadata = {"commit": commit, "corpus_id": manifest["corpus_id"], "config": config}
    tables_seen, training_seconds = progress
    batches = read_batches(corpus_dir, manifest["chunk_size"], tables_seen, stop_at)
    model.train()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    mps_peak = 0
    started = time.perf_counter()
    for features, labels in batches:
        loss = train_step(model, optimizer, features, labels, manifest["context_rows"], microbatch, device)
        loss_value = loss.item()
        synchronize(device)
        training_seconds += time.perf_counter() - started
        tables_seen += TABLES_PER_STEP
        step = tables_seen // TABLES_PER_STEP
        if device.type == "mps":
            mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())

        metrics = {
            "step": step,
            "loss": loss_value,
            "tables_seen": tables_seen,
            "training_seconds": training_seconds,
            "tables_per_second": tables_seen / training_seconds,
        }
        print(json.dumps(metrics), flush=True)
        periodic_checkpoint_due = step % checkpoint_every == 0
        final_step = step == steps
        if periodic_checkpoint_due or final_step:
            path = output_dir / f"step-{step:06d}.pt"
            save_checkpoint(path, model, optimizer, device, mps_peak, {**metrics, **run_metadata})
        started = time.perf_counter()
    return output_dir / f"step-{steps:06d}.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer updates, including resumed steps")
    parser.add_argument("--microbatch", type=int, default=DEFAULT_MICROBATCH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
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
