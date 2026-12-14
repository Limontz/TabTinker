# Experiment log

The [specification](TabTinker-Specification-v0.15.md) defines the protocols. This log records completed experiments, their results, and the decisions they informed. For each experiment, record the question and criterion, setup, results, and decision. Raw results, corpora, and checkpoints are stored in [`artifacts/`](../artifacts/), which Git ignores.

| Experiment | Question | Result |
| --- | --- | --- |
| [Profiling at 160 and 1,600 rows](#profiling-at-160-and-1600-rows) | How much does a longer context cost? | On CPU, training time rises from 116 to 760 ms per step. |
| [Pretraining on 3,200 tables](#pretraining-on-3200-tables) | How long does a short run take, and how does the loss change? | 7 min 37 s total. Mean loss falls from 0.757 to 0.566. |
| [Evaluation on held-out synthetic tables](#evaluation-on-held-out-synthetic-tables) | Does the improvement carry over to tables held out from training? | Loss falls from 0.649 to 0.601 to 0.484 at steps 25, 50, and 100. The uniform baseline is 0.693. |
| [BeyondArena pilot](#beyondarena-pilot) | Do the exploratory checkpoints improve on real data? | Mean ROC AUC rises from 0.535 to 0.625 at 160 context rows and from 0.537 to 0.649 at 1,000. |

## Profiling at 160 and 1600 rows

**Question and criterion.** How much does increasing the context length by a factor of ten cost? Compare median step time and peak process RAM with the other settings held constant.

**Setup.** CPU, PyTorch 2.15.0, FP32, 5 threads, seed 0, and a batch of one table with 5 features and 40 queries. Each configuration ran in a separate process with one warm-up step and three measured steps. The JSON files record base commit `8eb801fd1b09ba1bd3fe58998dcfba58478ad6dc`. The profiler was a local change.

```sh
for phase in train inference; do
  for context in 160 1600; do
    uv run python profile_nanotabicl.py --device cpu --phase "$phase" --context "$context"
  done
done
```

**Results.**

| Metric | 160 rows | 1,600 rows |
| --- | ---: | ---: |
| Training, median step time | 116 ms | 760 ms |
| Training, peak RAM | 839 MiB | 2,034 MiB |
| Inference, median step time | 30 ms | 230 ms |
| Inference, peak RAM | 325 MiB | 430 MiB |

[JSON files for all four measurements](../artifacts/profiling-160-1600/).

**Decision.** Use 160 context rows for the first pretraining run. The 1,600-row case quantifies the cost of a longer context on CPU.

## Pretraining on 3200 tables

**Question and criterion.** Measure throughput of the full training loop on CPU, verify checkpoint resumption, and track the loss over 100 updates.

**Setup.** Base commit `6d1a22dbc65e25db6665f61f66b13c5aad636cd5`, with the corpus generator and training loop as local changes. Corpus `075640c5-f62b-4ece-a3c5-008c1ee981fd` was generated with seed 0. Each binary classification table has 5 features, 160 context rows, and 40 queries. Training used seed 1, the default NanoTabICL architecture in FP32, AdamW at `3e-4`, an effective batch size of 32, and a microbatch size of 1. After each of the first two segments, training resumed from the saved checkpoint.

```sh
uv run python generate_corpus.py --output-dir "$run/corpus" --tables 3200 --seed 0
uv run python train.py --corpus "$run/corpus" --output-dir "$run/train" --device cpu --steps 25
uv run python train.py --corpus "$run/corpus" --output-dir "$run/train" --device cpu --steps 50 --resume "$run/train/step-000025.pt"
uv run python train.py --corpus "$run/corpus" --output-dir "$run/train" --device cpu --steps 100 --resume "$run/train/step-000050.pt"
```

Set `$run` to a new working directory under `artifacts/`.

**Results.** Corpus generation took 2 min 28 s. The training loop took 5 min 01 s at 10.6 tables/s. Total elapsed time through the final checkpoint was about 7 min 37 s, including saves and restarts.

| Updates | Mean loss |
| --- | ---: |
| 1–25 | 0.757 |
| 26–50 | 0.617 |
| 51–75 | 0.598 |
| 76–100 | 0.566 |

[Corpus and manifest](../artifacts/pretraining-cpu-3200/corpus/) · [Per-step log](../artifacts/pretraining-cpu-3200/training.jsonl) · Checkpoints at [25](../artifacts/pretraining-cpu-3200/train/step-000025.pt), [50](../artifacts/pretraining-cpu-3200/train/step-000050.pt), and [100](../artifacts/pretraining-cpu-3200/train/step-000100.pt) updates · [Final metrics](../artifacts/pretraining-cpu-3200/train/step-000100.json).

**Decision.** Evaluate all three checkpoints on a separate synthetic corpus to see whether the loss also falls on new tables.

## Evaluation on held-out synthetic tables

**Question and criterion.** Measure cross-entropy on the same held-out episodes for all three checkpoints. A predictor that assigns equal probability to both classes has a baseline loss of `ln(2) ≈ 0.693`.

**Setup.** Base commit `6d1a22dbc65e25db6665f61f66b13c5aad636cd5`, with the corpus generator as a local change. Corpus `3f222bc4-f44b-4696-90f0-51f2993ab8c1` was generated with `uv run python generate_corpus.py --output-dir "$run/corpus" --tables 128 --seed 42`. An inline Python script evaluated each checkpoint on CPU in inference mode, in batches of 4 tables. Each checkpoint received features for all rows and labels for the 160 context rows. Cross-entropy was averaged over the same 5,120 queries.

**Results.**

| Checkpoint | Cross-entropy | Reduction from the 0.693 baseline |
| --- | ---: | ---: |
| Step 25 | 0.649 | 0.044 |
| Step 50 | 0.601 | 0.092 |
| Step 100 | 0.484 | 0.209 |

Corpus generation took 6.85 s. Inference took 3.05 s, 3.27 s, and 3.08 s, respectively. The JSON retains the original checkpoint paths. Links to the archived copies are in the pretraining section. [Corpus and manifest](../artifacts/synthetic-holdout/corpus/) · [JSON results](../artifacts/synthetic-holdout/evaluation.json).

**Decision.** Evaluate the same checkpoints on the real-data splits defined in the specification before choosing a longer training budget.

## BeyondArena pilot

**Question and criterion.** Check that the exploratory checkpoints rank real examples above chance and measure the cost of evaluating two context lengths on the same real-data splits.

**Setup.** Ten binary IID tasks from BeyondArena revision `2ecfe882ccfb814fc27c4de10a64ceefd5d7655c`, first official split, seed 42, nested contexts of 160 and 1,000 rows, and up to 1,000 shared test rows per task. The [manifest](../artifacts/beyondarena-pilot/manifest.json) was regenerated byte for byte from the cache. Evaluation ran in FP32 on MPS with the benchmark implementation as local changes on base commit `e32386d1a71a85217d233a1532beea915b457674`. The per-checkpoint reports record training commit, corpus ID and checkpoint hash. The two-context CPU smoke test also passed.

**Results.** All 60 evaluation cases completed. The first preparation took 23.30 s including download. Rebuilding the manifest with the verified cache took 0.79 s. Inference times below sum the 20 forward measurements for each checkpoint. MPS driver memory is sampled after forward passes and includes cached allocations.

| Training updates | Mean ROC AUC, 160 | Mean ROC AUC, 1,000 | Inference total | Max sampled MPS driver memory |
| --- | ---: | ---: | ---: | ---: |
| 25 | 0.5346 | 0.5365 | 2.64 s | 2.12 GiB |
| 50 | 0.5451 | 0.5502 | 2.58 s | 2.12 GiB |
| 100 | 0.6254 | 0.6492 | 2.65 s | 2.12 GiB |

On `churn` (19 features), each configuration used one warm-up and three timed forwards with checkpoint 100. The 100 queries are a stratified subset of the 1,000. The timings measure combined context and query inference.

| Context rows | Queries | Median inference |
| --- | ---: | ---: |
| 160 | 100 | 32.7 ms |
| 160 | 1000 | 92.3 ms |
| 1000 | 100 | 116.1 ms |
| 1000 | 1000 | 199.6 ms |

[Step 25 report](../artifacts/beyondarena-pilot/step-000025/report.json) · [Step 50 report](../artifacts/beyondarena-pilot/step-000050/report.json) · [Step 100 report](../artifacts/beyondarena-pilot/step-000100/report.json) · [Warm timing measurements](../artifacts/beyondarena-pilot/churn-warm-timing.json)

**Decision.** The exploratory checkpoints show predictive signal on the pilot. Keep the 1,000-query cap for this pilot. Measure variation across official splits and pretraining seeds before fixing regression margins or interpreting the context-length difference.
