"""Prepare and verify the frozen BeyondArena pilot data."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Protocol, cast
from urllib.request import urlopen

import numpy as np
from pyarrow.parquet import read_table  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

REVISION = "2ecfe882ccfb814fc27c4de10a64ceefd5d7655c"  # pragma: allowlist secret
SOURCE = "https://huggingface.co/datasets/TabArena/BeyondArena/resolve"
SEED = 42
TEST_CAP = 1_000
CONTEXTS = (160, 1_000)
PANEL = (
    "amazon_employee_access/019d7366-58b8-7e97-bf34-83c96a915561",
    "bad_customer_detection/019d7366-8875-7ee1-8f3b-5ad96bdd2324",
    "bank_customer_churn/019d7366-99cc-77cc-8d41-5c3ccc8eff96",
    "bank_marketing/019d7366-abe0-7dcc-a9fb-069bfb233c78",
    "churn/019d7366-eb2d-72f9-9998-72dfc5b6cc79",
    "ecommerce_shipping/019d7367-8a04-7bf2-8ab2-68d1726cf31e",
    "iranian_churn/019d7374-7b3c-7eed-940f-e8ac3c68e2f4",
    "online_shoppers_purchasing_intention_dataset/019d7445-801c-7a91-831e-5f6725779505",
    "seismic_bumps/019d7369-a6b4-7060-a145-dc996b59cf1b",
    "sepsis_survival_minimal_clinical_records/019d7373-e475-7208-bd58-accca4615b01",
)
TABLE = "dataset.parquet"
DTYPES = "dtypes.json"
TASK = "task_metadata.predictive-ml-task-mold-v1.json"
SPLITS = "experiment_metadata.predictive-ml-splits-mold-v1.json"


class ParquetField(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def type(self) -> object: ...


class ParquetTable(Protocol):
    @property
    def schema(self) -> Sequence[ParquetField]: ...
    def to_pydict(self) -> dict[str, list[Any]]: ...


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_file(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    write_file(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def cached_file(
    cache: Path, relative: str, expected_hash: str | None = None
) -> tuple[Path, str]:
    path = cache / REVISION / relative
    checksum = path.with_suffix(path.suffix + ".sha256")
    recorded = checksum.read_text().strip() if checksum.exists() else None
    if recorded and expected_hash and recorded != expected_hash:
        raise ValueError(f"Cache checksum disagrees with manifest for {path}")
    expected = expected_hash or recorded
    if path.exists() and expected:
        if file_digest(path) != expected:
            raise ValueError(f"Cache checksum mismatch for {path}")
        return path, expected
    # An unrecorded file can be left by an interrupted initial download.
    with urlopen(f"{SOURCE}/{REVISION}/{relative}", timeout=60) as response:
        payload = response.read()
    actual = hashlib.sha256(payload).hexdigest()
    if expected and actual != expected:
        raise ValueError(f"Downloaded checksum mismatch for {path}")
    write_file(path, payload)
    write_file(checksum, (actual + "\n").encode())
    return path, actual


def validate_indices(indices: Sequence[int], rows: int) -> set[int]:
    unique = set(indices)
    if len(unique) != len(indices) or any(
        type(index) is not int or not 0 <= index < rows for index in unique
    ):
        raise ValueError("Invalid or duplicate row indices")
    return unique


def class_counts(labels: Sequence[int], indices: Sequence[int]) -> list[int]:
    counts = Counter(labels[index] for index in indices)
    if counts.keys() != {0, 1}:
        raise ValueError("Each split and context must contain both classes")
    return [counts[0], counts[1]]


def stratified_sample(
    labels: Sequence[int], pool: Sequence[int], size: int, task: str, operation: str
) -> list[int]:
    negative, positive = class_counts(labels, pool)
    if not 2 <= size <= len(pool):
        raise ValueError(f"{task}: cannot sample {size} rows from {len(pool)}")
    if size == len(pool):
        return sorted(pool)
    count_positive = min(
        positive, size - 1, max(1, size - negative, round(size * positive / len(pool)))
    )
    rng = np.random.default_rng(int(digest([SEED, task, operation]), 16))
    selected: list[int] = []
    for label, count in ((0, size - count_positive), (1, count_positive)):
        candidates = [index for index in pool if labels[index] == label]
        selected.extend(
            int(index) for index in rng.choice(candidates, size=count, replace=False)
        )
    return sorted(selected)


def encode_labels(raw: Sequence[Any], classes: Sequence[Any]) -> list[int]:
    if len(classes) != 2 or set(raw) != set(classes) or None in classes:
        raise ValueError("Expected complete binary targets")
    mapping = {value: index for index, value in enumerate(classes)}
    return [mapping[value] for value in raw]


def read_features(
    table_path: Path, target: str, dtypes: dict[str, str]
) -> tuple[list[dict[str, str]], dict[str, list[Any]]]:
    table = cast(ParquetTable, read_table(table_path))
    values = table.to_pydict()
    features: list[dict[str, str]] = []
    for field in table.schema:
        if field.name == target:
            continue
        column = values[field.name]
        if any(
            value is None or (isinstance(value, float) and not math.isfinite(value))
            for value in column
        ):
            raise ValueError(f"Missing or non-finite value in {field.name}")
        kind = (
            "categorical"
            if dtypes[field.name] in {"category", "bool", "boolean"}
            else "numeric"
        )
        if kind == "numeric" and not all(
            isinstance(value, (int, float)) for value in column
        ):
            raise ValueError(f"Unsupported feature type for {field.name}: {field.type}")
        features.append({"name": field.name, "kind": kind, "type": str(field.type)})
    if not 1 <= len(features) <= 20 or target not in values:
        raise ValueError("Expected target and 1–20 native features")
    return features, values


def validate_task(task: dict[str, Any], labels: Sequence[int]) -> None:
    test = validate_indices(task["test"], len(labels))
    if not 2 <= len(test) <= TEST_CAP:
        raise ValueError("Invalid test size")
    contexts = task["contexts"]
    short, long = (
        validate_indices(contexts[str(size)], len(labels)) for size in CONTEXTS
    )
    if (len(short), len(long)) != CONTEXTS or not short <= long or test & long:
        raise ValueError("Expected nested contexts disjoint from test")
    actual_counts = {
        "test": class_counts(labels, task["test"]),
        **{size: class_counts(labels, rows) for size, rows in contexts.items()},
    }
    if actual_counts != task["class_counts"]:
        raise ValueError("Manifest class counts do not match the data")


def prepare_task(cache: Path, directory: str) -> dict[str, Any]:
    task_id = directory.split("/")[0]
    files = {
        name: cached_file(cache, f"{directory}/{name}")
        for name in (TABLE, TASK, SPLITS, DTYPES)
    }
    metadata = json.loads(files[TASK][0].read_text())
    if (
        metadata["problem_type"] != "binary_classification"
        or metadata["time_on"]
        or metadata["group_on"]
    ):
        raise ValueError(f"{task_id}: expected an IID binary task")
    target = metadata["target_column_name"]
    features, values = read_features(
        files[TABLE][0], target, json.loads(files[DTYPES][0].read_text())
    )
    classes = sorted(set(values[target]), key=lambda value: str(value))
    labels = encode_labels(values[target], classes)
    train, official_test = json.loads(files[SPLITS][0].read_text())["splits"]["0"]["0"]
    if validate_indices(train, len(labels)) & validate_indices(
        official_test, len(labels)
    ):
        raise ValueError(f"{task_id}: overlapping official train/test splits")
    test_set_ids = stratified_sample(
        labels, official_test, min(TEST_CAP, len(official_test)), task_id, "test"
    )
    long_context_ids = stratified_sample(labels, train, 1_000, task_id, "context_1000")
    short_context_ids = stratified_sample(
        labels, long_context_ids, 160, task_id, "context_160"
    )
    task = {
        "id": task_id,
        "directory": directory,
        "split": [0, 0],
        "files": {name: checksum for name, (_, checksum) in files.items()},
        "target": target,
        "classes": classes,
        "features": features,
        "test": test_set_ids,
        "contexts": {"160": short_context_ids, "1000": long_context_ids},
        "class_counts": {
            "test": class_counts(labels, test_set_ids),
            "160": class_counts(labels, short_context_ids),
            "1000": class_counts(labels, long_context_ids),
        },
    }
    validate_task(task, labels)
    return task


def prepare_manifest(output: Path, cache: Path) -> Path:
    manifest = {
        "version": 1,
        "revision": REVISION,
        "seed": SEED,
        "test_cap": TEST_CAP,
        "preprocessing": "native_numeric_context_ordinal_v1",
        "tasks": [prepare_task(cache, directory) for directory in PANEL],
    }
    path = output / "manifest.json"
    write_json(path, {**manifest, "id": digest(manifest)})
    return path
