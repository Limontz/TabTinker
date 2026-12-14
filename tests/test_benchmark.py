import hashlib
import json
from io import BytesIO
from pathlib import Path

import pytest
from pyarrow import table  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
from pyarrow.parquet import write_table  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from TabTinker.benchmark import data
from TabTinker.benchmark.data import encode_labels, stratified_sample


_CACHE_RELATIVE = "toy/dataset.parquet"


@pytest.fixture
def sampling_data() -> tuple[list[int], list[int]]:
    labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1]
    pool = [13, 3, 11, 1, 15, 7, 5, 9]
    return labels, pool


def test_stratified_sample_preserves_class_proportions(
    sampling_data: tuple[list[int], list[int]],
) -> None:
    labels, pool = sampling_data
    sample = stratified_sample(labels, pool, size=4, task="toy", operation="test")

    assert len(sample) == len(set(sample)) == 4
    assert set(sample) <= set(pool)
    assert sample == sorted(sample)
    assert sorted(labels[index] for index in sample) == [0, 0, 0, 1]
    assert sample == stratified_sample(
        labels, pool, size=4, task="toy", operation="test"
    )


@pytest.mark.parametrize("size", [1, 9])
def test_stratified_sample_rejects_invalid_size(
    sampling_data: tuple[list[int], list[int]], size: int
) -> None:
    labels, pool = sampling_data

    with pytest.raises(ValueError, match="cannot sample"):
        stratified_sample(labels, pool, size=size, task="toy", operation="test")


def test_stratified_sample_returns_sorted_pool_at_full_size(
    sampling_data: tuple[list[int], list[int]],
) -> None:
    labels, pool = sampling_data

    sample = stratified_sample(
        labels, pool, size=len(pool), task="toy", operation="test"
    )

    assert sample == [1, 3, 5, 7, 9, 11, 13, 15]


def test_encode_labels_uses_declared_class_order() -> None:
    classes = ["sì", "no"]
    raw = ["no", "sì", "no"]

    assert encode_labels(raw, classes) == [1, 0, 1]


@pytest.mark.parametrize(
    ("raw", "classes"),
    [
        pytest.param(["sì", "sì"], ["sì"], id="one-declared-class"),
        pytest.param(["sì", "sì"], ["sì", "no"], id="missing-class"),
        pytest.param(["sì", "no", "forse"], ["sì", "no"], id="unknown-label"),
        pytest.param(["sì", None], ["sì", None], id="null-label"),
    ],
)
def test_encode_labels_rejects_invalid_targets(
    raw: list[str | None], classes: list[str | None]
) -> None:
    with pytest.raises(ValueError):
        encode_labels(raw, classes)


def test_prepare_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = "toy/task-id"
    labels = ["sì", "no", "no", "no"] * 300 + ["sì", "no", "no", "no", "no"] * 220
    train = list(range(1_200))
    official_test = list(range(1_200, len(labels)))
    checksums = _write_prepare_task_fixture(
        tmp_path / data.REVISION / directory, labels, train, official_test
    )

    def reject_download(url: str, *, timeout: int) -> None:
        pytest.fail(f"Unexpected download for cached fixture: {url}")

    monkeypatch.setattr(data, "urlopen", reject_download)

    task = data.prepare_task(tmp_path, directory)

    assert task["id"] == "toy"
    assert task["directory"] == directory
    assert task["split"] == [0, 0]
    assert task["target"] == "target"
    assert task["classes"] == ["no", "sì"]
    assert task["features"] == [
        {"name": "amount", "kind": "numeric", "type": "int64"},
        {"name": "region", "kind": "categorical", "type": "string"},
    ]
    assert task["files"] == checksums

    test_rows: list[int] = task["test"]
    short_context: list[int] = task["contexts"]["160"]
    long_context: list[int] = task["contexts"]["1000"]
    assert set(test_rows) <= set(official_test)
    assert set(long_context) <= set(train)
    assert set(short_context) <= set(long_context)

    expected_counts = {"test": [800, 200], "160": [120, 40], "1000": [750, 250]}
    for split, rows in (
        ("test", test_rows),
        ("160", short_context),
        ("1000", long_context),
    ):
        assert len(rows) == len(set(rows)) == sum(expected_counts[split])
        selected_labels = [labels[index] for index in rows]
        assert [selected_labels.count("no"), selected_labels.count("sì")] == (
            expected_counts[split]
        )
    assert task["class_counts"] == expected_counts


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        pytest.param(
            {"test_rows": [1_000, 1_001, 1_000, 1_003]},
            "Invalid or duplicate row indices",
            id="duplicate-index",
        ),
        pytest.param(
            {"test_rows": [2_004, 1_001, 1_002, 1_003]},
            "Invalid or duplicate row indices",
            id="out-of-range-index",
        ),
        pytest.param(
            {"test_rows": [1_000], "test_counts": [1, 0]},
            "Invalid test size",
            id="test-below-minimum",
        ),
        pytest.param(
            {"test_rows": list(range(1_000, 2_001)), "test_counts": [501, 500]},
            "Invalid test size",
            id="test-above-cap",
        ),
        pytest.param(
            {"short_rows": list(range(159)), "short_counts": [80, 79]},
            "Expected nested contexts disjoint from test",
            id="short-context-wrong-size",
        ),
        pytest.param(
            {"short_rows": [1_004, *range(1, 160)]},
            "Expected nested contexts disjoint from test",
            id="short-context-not-nested",
        ),
        pytest.param(
            {"test_rows": [160, 1_001, 1_002, 1_003]},
            "Expected nested contexts disjoint from test",
            id="test-overlaps-long-context",
        ),
        pytest.param(
            {"test_rows": [1_000, 1_002, 1_004, 1_006], "test_counts": [4, 0]},
            "Each split and context must contain both classes",
            id="single-class-test",
        ),
        pytest.param(
            {"test_counts": [3, 1]},
            "Manifest class counts do not match the data",
            id="incorrect-class-counts",
        ),
    ],
)
def test_validate_task_rejects_invalid_manifest(
    overrides: dict[str, list[int]], error: str
) -> None:
    labels = [0, 1] * 1_002
    task = {
        "test": overrides.get("test_rows", [1_000, 1_001, 1_002, 1_003]),
        "contexts": {
            "160": overrides.get("short_rows", list(range(160))),
            "1000": list(range(1_000)),
        },
        "class_counts": {
            "test": overrides.get("test_counts", [2, 2]),
            "160": overrides.get("short_counts", [80, 80]),
            "1000": [500, 500],
        },
    }

    with pytest.raises(ValueError, match=error):
        data.validate_task(task, labels)


@pytest.mark.parametrize(
    "existing_payload",
    [
        pytest.param(None, id="empty-cache"),
        pytest.param(b"incomplete file", id="file-without-checksum"),
    ],
)
def test_cached_file_downloads_and_records_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_payload: bytes | None
) -> None:
    path = tmp_path / data.REVISION / _CACHE_RELATIVE
    payload = b"downloaded file"
    expected_hash = hashlib.sha256(payload).hexdigest()
    if existing_payload is not None:
        _write_cached_file(path, existing_payload)
    _stub_download(monkeypatch, payload)

    result = data.cached_file(tmp_path, _CACHE_RELATIVE)

    assert result == (path, expected_hash)
    assert path.read_bytes() == payload
    assert path.with_suffix(".parquet.sha256").read_text().strip() == expected_hash


def test_cached_file_rejects_modified_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / data.REVISION / _CACHE_RELATIVE
    recorded_hash = hashlib.sha256(b"original file").hexdigest()
    _write_cached_file(path, b"modified file", recorded_hash)
    _stub_download(monkeypatch)

    with pytest.raises(ValueError, match="Cache checksum mismatch"):
        data.cached_file(tmp_path, _CACHE_RELATIVE)


def test_cached_file_rejects_checksum_conflict_with_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / data.REVISION / _CACHE_RELATIVE
    payload = b"local file"
    recorded_hash = hashlib.sha256(payload).hexdigest()
    expected_hash = hashlib.sha256(b"manifest file").hexdigest()
    _write_cached_file(path, payload, recorded_hash)
    _stub_download(monkeypatch)

    with pytest.raises(ValueError, match="Cache checksum disagrees with manifest"):
        data.cached_file(tmp_path, _CACHE_RELATIVE, expected_hash=expected_hash)


def test_cached_file_rejects_download_with_wrong_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / data.REVISION / _CACHE_RELATIVE
    expected_hash = hashlib.sha256(b"manifest file").hexdigest()
    _stub_download(monkeypatch, b"wrong file")

    with pytest.raises(ValueError, match="Downloaded checksum mismatch"):
        data.cached_file(tmp_path, _CACHE_RELATIVE, expected_hash=expected_hash)

    assert not path.exists()
    assert not path.with_suffix(".parquet.sha256").exists()


def test_prepare_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    output = tmp_path / "output"
    panel = ("second/task-id", "first/task-id")
    labels = ["no", "sì"] * 600
    train = list(range(1_100))
    official_test = list(range(1_100, len(labels)))
    for directory in panel:
        _write_prepare_task_fixture(
            cache / data.REVISION / directory, labels, train, official_test
        )
    monkeypatch.setattr(data, "PANEL", panel)
    _stub_download(monkeypatch)

    path = data.prepare_manifest(output, cache)

    assert path == output / "manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["version"] == 1
    assert manifest["revision"] == data.REVISION
    assert manifest["seed"] == data.SEED
    assert manifest["test_cap"] == data.TEST_CAP
    assert manifest["preprocessing"] == "native_numeric_context_ordinal_v1"
    assert [(task["id"], task["directory"]) for task in manifest["tasks"]] == [
        ("second", "second/task-id"),
        ("first", "first/task-id"),
    ]
    contents = {key: value for key, value in manifest.items() if key != "id"}
    assert manifest["id"] == data.digest(contents)

    repeated_path = data.prepare_manifest(tmp_path / "repeated-output", cache)

    assert json.loads(repeated_path.read_text()) == manifest


def _write_cached_file(path: Path, payload: bytes, checksum: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    if checksum is not None:
        path.with_suffix(".parquet.sha256").write_text(checksum + "\n")


def _stub_download(
    monkeypatch: pytest.MonkeyPatch, payload: bytes | None = None
) -> None:
    def open_download(url: str, *, timeout: int) -> BytesIO:
        if payload is None:
            pytest.fail(f"Unexpected download: {url}")
        assert url == f"{data.SOURCE}/{data.REVISION}/{_CACHE_RELATIVE}"
        return BytesIO(payload)

    monkeypatch.setattr(data, "urlopen", open_download)


def _write_prepare_task_fixture(
    task_path: Path, labels: list[str], train: list[int], official_test: list[int]
) -> dict[str, str]:
    task_path.mkdir(parents=True)

    write_table(
        table(  # pyright: ignore[reportUnknownArgumentType]
            {
                "amount": list(range(len(labels))),
                "region": ["north", "south"] * (len(labels) // 2),
                "target": labels,
            }
        ),
        task_path / data.TABLE,
    )
    metadata = {
        data.TASK: {
            "problem_type": "binary_classification",
            "time_on": None,
            "group_on": None,
            "target_column_name": "target",
        },
        data.SPLITS: {"splits": {"0": {"0": [train, official_test]}}},
        data.DTYPES: {"amount": "int64", "region": "category", "target": "category"},
    }
    for name, contents in metadata.items():
        (task_path / name).write_text(json.dumps(contents))

    checksums: dict[str, str] = {}
    for name in (data.TABLE, *metadata):
        checksum = hashlib.sha256((task_path / name).read_bytes()).hexdigest()
        (task_path / f"{name}.sha256").write_text(checksum + "\n")
        checksums[name] = checksum

    return checksums
