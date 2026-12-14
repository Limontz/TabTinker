import json
from pathlib import Path

import numpy as np
import pytest
import torch

from TabTinker.prior import corpus
from TabTinker.prior.corpus import split_context_and_queries


@pytest.mark.parametrize(
    ("class_counts", "expected_context_counts"),
    [
        pytest.param((150, 50), (120, 40), id="150-50"),
        pytest.param((199, 1), (159, 1), id="199-1"),
    ],
)
def test_split_context_and_queries_preserves_rows_and_stratifies_context(
    class_counts: tuple[int, int],
    expected_context_counts: tuple[int, int],
) -> None:
    zeros, ones = class_counts
    labels = torch.tensor([0] * zeros + [1] * ones)

    split = split_context_and_queries(labels, context_rows=160)

    assert split is not None
    context, queries = split
    assert context.shape == (160,)
    assert queries.shape == (40,)
    all_rows = torch.cat((context, queries)).sort().values
    torch.testing.assert_close(all_rows, torch.arange(200), rtol=0, atol=0)
    counts = torch.bincount(labels[context], minlength=2)
    assert (counts[0].item(), counts[1].item()) == expected_context_counts


def test_split_context_and_queries_rejects_single_class() -> None:
    labels = torch.zeros(200, dtype=torch.long)

    assert split_context_and_queries(labels, context_rows=160) is None


def test_generate_episode_retries_single_class_and_keeps_rows_aligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row_ids = torch.arange(200)
    original_features = row_ids[:, None] + 200 * torch.arange(5)
    original_labels = (row_ids >= 100).long()
    single_class_table = {
        f"x_{column}": original_features[:, column : column + 1] + 1000
        for column in range(5)
    }
    single_class_table["y_0"] = torch.zeros_like(original_labels[:, None])
    valid_table = {
        f"x_{column}": original_features[:, column : column + 1] for column in range(5)
    }
    valid_table["y_0"] = original_labels[:, None]
    tables = iter((single_class_table, valid_table))

    def next_table(
        x_cat_sizes: list[int],
        y_cat_sizes: list[int],
        n_samples: int,
    ) -> dict[str, torch.Tensor]:
        return next(tables)

    monkeypatch.setattr(corpus, "rand_dataset_filtered", next_table)

    features, labels = corpus.generate_episode()

    assert next(tables, None) is None
    assert features.shape == (200, 5)
    returned_row_ids = features[:, 0].long()
    torch.testing.assert_close(returned_row_ids.sort().values, row_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        features, original_features[returned_row_ids].float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        labels, original_labels[returned_row_ids], rtol=0, atol=0
    )
    context_counts = torch.bincount(labels[:160], minlength=2)
    assert (context_counts[0].item(), context_counts[1].item()) == (80, 80)


def test_generate_corpus_writes_real_prior_episodes(tmp_path: Path) -> None:
    output_dir = tmp_path / "corpus"
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    try:
        corpus.generate_corpus(output_dir, tables=2, seed=0)
    finally:
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)

    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["seed"] == 0
    assert manifest["tables"] == 2
    assert manifest["rows"] == 200
    assert manifest["context_rows"] == 160
    assert manifest["features"] == 5

    features, labels = torch.load(
        output_dir / "000000.pt", map_location="cpu", weights_only=True
    )
    assert features.shape == (
        manifest["tables"],
        manifest["rows"],
        manifest["features"],
    )
    assert labels.shape == (manifest["tables"], manifest["rows"])
    assert features.dtype == torch.float32
    assert labels.dtype == torch.long
    assert torch.isfinite(features).all().item()
    assert ((labels == 0) | (labels == 1)).all().item()

    context_labels = labels[:, : manifest["context_rows"]]
    for label in (0, 1):
        assert (context_labels == label).any(dim=1).all().item()
