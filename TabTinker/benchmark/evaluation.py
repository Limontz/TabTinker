"""Evaluate NanoTabICL checkpoints on frozen BeyondArena episodes."""

import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch
from sklearn.metrics import roc_auc_score  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from TabTinker.benchmark.data import (
    CONTEXTS,
    DTYPES,
    PANEL,
    REVISION,
    TABLE,
    cached_file,
    digest,
    encode_labels,
    file_digest,
    read_features,
    stratified_sample,
    validate_task,
    write_json,
)
from TabTinker.model import NanoTabICLv2
from TabTinker.pretrain import synchronize


def episode_features(
    features: list[dict[str, str]],
    values: dict[str, list[Any]],
    context: list[int],
    test: list[int],
) -> torch.Tensor:
    rows = context + test
    matrix = np.empty((len(rows), len(features)), dtype=np.float32)
    for position, feature in enumerate(features):
        column = values[feature["name"]]
        if feature["kind"] == "categorical":
            categories = sorted({column[index] for index in context})
            codes = {category: code for code, category in enumerate(categories)}
            matrix[:, position] = [
                codes.get(column[index], len(codes)) for index in rows
            ]
        else:
            matrix[:, position] = [column[index] for index in rows]
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite features after conversion to float32")
    return torch.from_numpy(matrix)  # pyright: ignore[reportUnknownMemberType]


@torch.inference_mode()
def query_scores(
    model: torch.nn.Module,
    features: torch.Tensor,
    context_labels: torch.Tensor,
    query_batch_size: int | None,
) -> tuple[torch.Tensor, int | None]:
    n_context = context_labels.shape[1]
    queries = features[:, n_context:]
    size = query_batch_size or queries.shape[1]
    scores: list[torch.Tensor] = []
    mps_memory = None
    for start in range(0, queries.shape[1], size):
        block = queries[:, start : start + size]
        inputs = torch.cat((features[:, :n_context], block), dim=1)
        logits = model(inputs, context_labels)
        # Log odds rank examples exactly as positive-class probabilities.
        scores.append((logits[0, :, 1] - logits[0, :, 0]).cpu())
        if inputs.device.type == "mps":
            mps_memory = max(mps_memory or 0, torch.mps.driver_allocated_memory())
    return torch.cat(scores), mps_memory


def evaluate_episode(
    model: NanoTabICLv2,
    task: dict[str, Any],
    values: dict[str, list[Any]],
    labels: list[int],
    context_size: int,
    test: list[int],
    device: torch.device,
    query_batch_size: int | None,
) -> dict[str, Any]:
    preparation_started = time.perf_counter()
    context = task["contexts"][str(context_size)]
    features = (
        episode_features(task["features"], values, context, test)
        .unsqueeze(0)
        .to(device)
    )
    context_labels = torch.tensor([[labels[index] for index in context]], device=device)
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    preparation_seconds = started - preparation_started
    scores, mps_memory = query_scores(model, features, context_labels, query_batch_size)
    synchronize(device)
    seconds = time.perf_counter() - started
    memory = {
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024)
    }
    if device.type == "cuda":
        memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if mps_memory is not None:
        memory["mps_max_sampled_driver_bytes"] = mps_memory
    return {
        "context": context_size,
        "test_rows": len(test),
        "roc_auc": float(
            cast(Callable[[list[int], Any], float], roc_auc_score)(
                [labels[index] for index in test], scores.numpy()
            )
        ),
        "inference_seconds": seconds,
        "preprocessing_seconds": preparation_seconds,
        "memory": memory,
        "status": "ok",
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {
        "all": results,
        "up_to_5": [row for row in results if row["feature_count"] <= 5],
        "6_to_20": [row for row in results if row["feature_count"] > 5],
    }
    summary: dict[str, Any] = {}
    for name, group in groups.items():
        by_task: dict[str, dict[int, list[float]]] = {}
        for row in group:
            if row["status"] == "ok":
                by_task.setdefault(row["task"], {}).setdefault(
                    row["context"], []
                ).append(row["roc_auc"])
        paired = [
            scores
            for scores in by_task.values()
            if all(size in scores for size in CONTEXTS)
        ]
        summary[name] = {
            "paired_tasks": len(paired),
            "expected_tasks": len({row["task"] for row in group}),
            "roc_auc": {
                str(size): mean(mean(scores[size]) for scores in paired)
                if paired
                else None
                for size in CONTEXTS
            },
            "delta_1000_minus_160": (
                mean(mean(scores[1_000]) - mean(scores[160]) for scores in paired)
                if paired
                else None
            ),
        }
    return summary


def evaluate(
    manifest_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    cache: Path,
    device: torch.device,
    *,
    selected_task: str | None = None,
    query_limit: int | None = None,
    query_batch_size: int | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    manifest = json.loads(manifest_path.read_text())
    manifest_id = manifest.pop("id")
    if (
        manifest_id != digest(manifest)
        or manifest["revision"] != REVISION
        or manifest["version"] != 1
    ):
        raise ValueError("Invalid manifest ID, version, or BeyondArena revision")
    if [task["directory"] for task in manifest["tasks"]] != list(PANEL):
        raise ValueError("Manifest does not cover the frozen pilot panel")
    tasks = [task for task in manifest["tasks"] if selected_task in (None, task["id"])]
    if not tasks:
        raise ValueError(f"Unknown task: {selected_task}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = NanoTabICLv2(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    metadata = {
        "manifest_id": manifest_id,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": file_digest(checkpoint_path),
        "training_commit": checkpoint.get("commit"),
        "evaluation_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "evaluation_worktree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "corpus_id": checkpoint.get("corpus_id"),
        "training_config": checkpoint["config"],
        "device": str(device),
        "torch": torch.__version__,
        "precision": "float32",
        "query_limit": query_limit,
        "query_batch_size": query_batch_size,
        "diagnostic": selected_task is not None or query_limit is not None,
    }
    preparation = time.perf_counter() - started
    results: list[dict[str, Any]] = []
    for task in tasks:
        task_started = time.perf_counter()
        try:
            files = {
                name: cached_file(cache, f"{task['directory']}/{name}", checksum)[0]
                for name, checksum in task["files"].items()
            }
            features, values = read_features(
                files[TABLE], task["target"], json.loads(files[DTYPES].read_text())
            )
            if features != task["features"]:
                raise ValueError("Feature definitions differ from the manifest")
            labels = encode_labels(values[task["target"]], task["classes"])
            validate_task(task, labels)
            test = task["test"]
            if query_limit is not None:
                test = stratified_sample(
                    labels,
                    test,
                    min(query_limit, len(test)),
                    task["id"],
                    "diagnostic_test",
                )
        except Exception as error:
            preparation += time.perf_counter() - task_started
            for context in CONTEXTS:
                results.append(
                    {
                        "task": task["id"],
                        "feature_count": len(task["features"]),
                        "context": context,
                        "status": "error",
                        "error": str(error),
                    }
                )
            print(f"{task['id']}: {error}", flush=True)
            continue
        preparation += time.perf_counter() - task_started
        for context in CONTEXTS:
            row = {
                "task": task["id"],
                "feature_count": len(task["features"]),
                "split": task["split"],
                "context": context,
            }
            try:
                row.update(
                    evaluate_episode(
                        model,
                        task,
                        values,
                        labels,
                        context,
                        test,
                        device,
                        query_batch_size,
                    )
                )
            except Exception as error:
                row.update(status="error", error=str(error))
            results.append(row)
            print(json.dumps(row), flush=True)
    complete = len(results) == len(tasks) * len(CONTEXTS) and all(
        row["status"] == "ok" for row in results
    )
    report: dict[str, Any] = {
        **metadata,
        "complete": complete,
        "results": results,
        "summary": summarize(results),
        "preparation_seconds": preparation,
        "inference_seconds": sum(row.get("inference_seconds", 0) for row in results),
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output_dir / "report.json", report)
    return report
