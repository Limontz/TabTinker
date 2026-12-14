"""Profile one NanoTabICL case in a fresh process."""

import argparse
import json
import math
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from TabTinker.model import NanoTabICLv2
from TabTinker.pretrain import synchronize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--phase", choices=("train", "inference"), required=True)
    parser.add_argument("--context", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.context < 2:
        parser.error("--context must be at least 2 to include both classes")
    if args.batch_size < 1 or args.steps < 1 or args.warmup < 0:
        parser.error(
            "--batch-size and --steps must be positive and --warmup nonnegative"
        )
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be in [0, 2**64)")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    device = torch.device(args.device)
    feature_count, query_count, class_count = 5, 40, 2
    torch.manual_seed(args.seed)  # pyright: ignore[reportUnknownMemberType]
    model = NanoTabICLv2(max_classes=class_count, out_dim=class_count)
    model.to(device=device, dtype=torch.float32)
    features = torch.randn(
        args.batch_size, args.context + query_count, feature_count, dtype=torch.float32
    ).to(device)
    labels = torch.randint(class_count, (args.batch_size, args.context + query_count))
    labels[:, :class_count] = torch.arange(class_count)
    labels = labels.to(device)
    context_labels = labels[:, : args.context]
    query_labels = labels[:, args.context :]

    training = args.phase == "train"
    model.train(training)
    learning_rate = 3e-4
    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=learning_rate) if training else None
    )
    elapsed_seconds: list[float] = []
    mps_driver_bytes: list[int] = []
    expected_shape = (args.batch_size, query_count, class_count)
    final_loss = None

    with torch.inference_mode(not training):
        for step in range(args.warmup + args.steps):
            loss: torch.Tensor | None = None
            synchronize(device)
            if device.type == "cuda" and step == args.warmup:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features, context_labels)
            if optimizer is not None:
                loss = F.cross_entropy(logits.flatten(0, 1), query_labels.flatten())
                loss.backward()  # pyright: ignore[reportUnknownMemberType]
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
            synchronize(device)
            duration = time.perf_counter() - start

            if logits.shape != expected_shape:
                raise RuntimeError(
                    f"Expected logits shape {expected_shape}, got {tuple(logits.shape)}"
                )
            if loss is not None:
                final_loss = loss.item()
                if not math.isfinite(final_loss):
                    raise RuntimeError(f"Nonfinite training loss at step {step + 1}")
            if step >= args.warmup:
                elapsed_seconds.append(duration)
                if device.type == "mps":
                    mps_driver_bytes.append(torch.mps.driver_allocated_memory())
            del logits

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    # macOS reports bytes, while Linux reports KiB.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory = {
        "process_peak_rss_bytes": peak_rss * (1 if sys.platform == "darwin" else 1024)
    }
    if device.type == "cuda":
        memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    elif mps_driver_bytes:
        memory["mps_max_sampled_driver_bytes"] = max(mps_driver_bytes)

    result = {
        "commit": commit,
        "pytorch_version": torch.__version__,
        "device": device.type,
        "phase": args.phase,
        "precision": "float32",
        "cpu_threads": torch.get_num_threads(),
        "batch_size": args.batch_size,
        "context_rows": args.context,
        "query_rows": query_count,
        "features": feature_count,
        "logits_shape": expected_shape,
        "seed": args.seed,
        "warmup": args.warmup,
        "steps": args.steps,
        "step_seconds": elapsed_seconds,
        "median_step_seconds": statistics.median(elapsed_seconds),
        "memory": memory,
    }
    if final_loss is not None:
        result.update(learning_rate=learning_rate, final_loss=final_loss)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
