import json
import math
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch import nn

from TabTinker.prior.corpus import generate_corpus
from TabTinker.model import NanoTabICLv2
from TabTinker.pretrain import LEARNING_RATE, TABLES_PER_STEP, train, train_step


@pytest.fixture
def single_threaded_torch() -> Iterator[None]:
    original_threads = torch.get_num_threads()
    original_rng = torch.get_rng_state()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original_threads)
        torch.set_rng_state(original_rng)


class SmallEpisodeModel(nn.Module):
    def __init__(self, max_classes: int, out_dim: int) -> None:
        super().__init__()
        self.label_embedding = nn.Embedding(max_classes, 2)
        self.dropout = nn.Dropout(p=0.25)
        self.classifier = nn.Linear(2, out_dim)

    def forward(
        self, features: torch.Tensor, context_labels: torch.Tensor
    ) -> torch.Tensor:
        context = cast(torch.Tensor, self.label_embedding(context_labels)).mean(
            dim=1, keepdim=True
        )
        queries = features[:, context_labels.shape[1] :]
        return cast(torch.Tensor, self.classifier(self.dropout(queries + context)))


def write_corpus(corpus: Path) -> None:
    corpus.mkdir()
    labels = torch.tensor([0, 1, 0, 1]).repeat(128, 1)
    features = torch.arange(128 * 4 * 2, dtype=torch.float32).reshape(128, 4, 2) / 1024
    for start in (0, 64):
        torch.save(
            (features[start : start + 64], labels[start : start + 64]),
            corpus / f"{start:06d}.pt",
        )
    (corpus / "manifest.json").write_text(
        json.dumps(
            {
                "corpus_id": "resume-test",
                "tables": 128,
                "chunk_size": 64,
                "context_rows": 2,
            }
        )
    )


def test_resumed_run_matches_continuous_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    single_threaded_torch: None,
) -> None:
    monkeypatch.setattr("TabTinker.pretrain.NanoTabICLv2", SmallEpisodeModel)

    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    interrupted_run = tmp_path / "interrupted"

    continuous = train(
        corpus, tmp_path / "continuous", device="cpu", steps=4, microbatch=8
    )
    continuous_log = capsys.readouterr().out
    checkpoint = train(corpus, interrupted_run, device="cpu", steps=1, microbatch=8)
    capsys.readouterr()
    resumed = train(
        corpus, interrupted_run, device="cpu", steps=4, microbatch=8, resume=checkpoint
    )
    resumed_log = capsys.readouterr().out

    continuous_metrics = [json.loads(line) for line in continuous_log.splitlines()]
    resumed_metrics = [json.loads(line) for line in resumed_log.splitlines()]
    assert [entry["step"] for entry in resumed_metrics] == [2, 3, 4]
    assert [entry["tables_seen"] for entry in resumed_metrics] == [64, 96, 128]
    assert [entry["loss"] for entry in resumed_metrics] == [
        entry["loss"] for entry in continuous_metrics[1:]
    ]

    expected = torch.load(continuous, map_location="cpu", weights_only=True)
    actual = torch.load(resumed, map_location="cpu", weights_only=True)
    assert actual["tables_seen"] == expected["tables_seen"] == 128
    for key in ("model", "optimizer", "cpu_rng"):
        torch.testing.assert_close(
            {key: actual[key]}, {key: expected[key]}, rtol=0, atol=0
        )


def test_microbatch_accumulation_matches_full_batch(
    single_threaded_torch: None,
) -> None:
    torch.manual_seed(7)  # pyright: ignore[reportUnknownMemberType]
    device = torch.device("cpu")
    features = torch.randn(TABLES_PER_STEP, 6, 2, dtype=torch.float32, device=device)
    labels = torch.tensor([0, 1, 0, 1, 0, 1], device=device).repeat(TABLES_PER_STEP, 1)
    labels[1::2, 2:] = 1 - labels[1::2, 2:]

    full_batch_model = NanoTabICLv2(
        max_classes=2,
        out_dim=2,
        embed_dim=8,
        col_num_blocks=1,
        row_num_blocks=1,
        icl_num_blocks=1,
        col_nhead=1,
        row_nhead=1,
        icl_nhead=1,
        n_cls_cols=2,
        n_cls_rows=4,
    ).to(device=device, dtype=torch.float32)
    accumulated_model = deepcopy(full_batch_model)
    full_batch_optimizer = torch.optim.AdamW(
        full_batch_model.parameters(), lr=LEARNING_RATE
    )
    accumulated_optimizer = torch.optim.AdamW(
        accumulated_model.parameters(), lr=LEARNING_RATE
    )

    with patch.object(
        full_batch_optimizer, "step", wraps=full_batch_optimizer.step
    ) as full_step:  # pyright: ignore[reportUnknownMemberType]
        full_batch_loss = train_step(
            full_batch_model,
            full_batch_optimizer,
            features,
            labels,
            context_rows=2,
            microbatch=32,
            device=device,
        )
    with patch.object(
        accumulated_optimizer, "step", wraps=accumulated_optimizer.step
    ) as accumulated_step:  # pyright: ignore[reportUnknownMemberType]
        accumulated_loss = train_step(
            accumulated_model,
            accumulated_optimizer,
            features,
            labels,
            context_rows=2,
            microbatch=8,
            device=device,
        )

    assert full_step.call_count == 1
    assert accumulated_step.call_count == 1
    torch.testing.assert_close(accumulated_loss, full_batch_loss, rtol=1e-5, atol=1e-7)
    full_batch_gradients = {
        name: parameter.grad for name, parameter in full_batch_model.named_parameters()
    }
    accumulated_gradients = {
        name: parameter.grad for name, parameter in accumulated_model.named_parameters()
    }
    assert all(gradient is not None for gradient in full_batch_gradients.values())
    torch.testing.assert_close(
        accumulated_gradients, full_batch_gradients, rtol=1e-5, atol=1e-7
    )


def test_train_step_uses_context_labels_for_model_and_query_labels_for_loss(
    single_threaded_torch: None,
) -> None:
    device = torch.device("cpu")
    features = torch.arange(TABLES_PER_STEP * 5, dtype=torch.float32).reshape(
        TABLES_PER_STEP, 5, 1
    )
    labels = torch.tensor([0, 1, 1, 1, 0]).repeat(TABLES_PER_STEP, 1)
    query_logits = nn.Parameter(torch.tensor([[0.0, 3.0], [0.0, 1.0], [2.0, 0.0]]))
    expected_loss = nn.functional.cross_entropy(
        query_logits.detach(), torch.tensor([1, 1, 0])
    )

    model = Mock(
        spec=NanoTabICLv2, return_value=query_logits.expand(TABLES_PER_STEP, -1, -1)
    )
    optimizer = torch.optim.AdamW([query_logits], lr=LEARNING_RATE)
    loss = train_step(
        cast(NanoTabICLv2, model),
        optimizer,
        features,
        labels,
        context_rows=2,
        microbatch=TABLES_PER_STEP,
        device=device,
    )

    assert model.call_count == 1
    assert model.call_args is not None
    model_features, model_labels = model.call_args.args
    torch.testing.assert_close(model_features, features, rtol=0, atol=0)
    expected_context_labels = torch.tensor([0, 1]).repeat(TABLES_PER_STEP, 1)
    torch.testing.assert_close(model_labels, expected_context_labels, rtol=0, atol=0)
    torch.testing.assert_close(loss, expected_loss)


def test_training_integration(
    tmp_path: Path,
    single_threaded_torch: None,
) -> None:
    corpus_dir = tmp_path / "corpus"
    numpy_rng = np.random.get_state()
    try:
        manifest = generate_corpus(corpus_dir, tables=32, seed=0)
    finally:
        np.random.set_state(numpy_rng)

    initial_parameters: dict[str, torch.Tensor] = {}

    def capture_parameters_before_step(*args: Any, **kwargs: Any) -> torch.Tensor:
        model: nn.Module = args[0]
        initial_parameters.update(
            {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            }
        )
        return train_step(*args, **kwargs)

    with patch(
        "TabTinker.pretrain.train_step", side_effect=capture_parameters_before_step
    ) as observed_step:
        checkpoint_path = train(
            corpus_dir, tmp_path / "training", device="cpu", steps=1
        )

    assert observed_step.call_count == 1
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 1
    assert checkpoint["tables_seen"] == 32
    assert checkpoint["corpus_id"] == manifest["corpus_id"]
    assert math.isfinite(checkpoint["loss"])
    assert any(
        not torch.equal(checkpoint["model"][name], initial)
        for name, initial in initial_parameters.items()
    ), "No trainable parameter changed in the checkpoint"
