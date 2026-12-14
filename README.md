# TabTinker

TabTinker studies tabular foundation models through small, repeatable experiments. It uses [NanoTabICL](https://github.com/soda-inria/nanotabicl) as the starting point for pretraining on synthetic tables and testing changes one at a time.

See the [project specification](docs/TabTinker-Specification-v0.15.md) for the training and benchmark protocols and the [experiment log](docs/experiments.md) for completed runs.

## Setup

You need Git and `uv`. If you don't have `uv`, follow the [installation instructions](https://docs.astral.sh/uv/getting-started/installation/) for your operating system. Open a new terminal and run `uv --version` to confirm it is available.

```sh
git clone https://github.com/Limontz/TabTinker.git
cd TabTinker
uv sync --locked
```

TabTinker requires Python 3.12 or newer. `uv sync --locked` creates the project's `.venv`, installs the dependencies from `uv.lock`, and installs `TabTinker` in editable mode. Scripts using that environment can import `TabTinker` from any working directory.

## Pretraining smoke test

From the repository root, generate 64 synthetic tables and run two optimizer updates on CPU. The combined command starts training after writing the corpus manifest.

```sh
mkdir -p artifacts
run_dir=$(mktemp -d artifacts/smoke.XXXXXX)
uv run python -m scripts.generate_and_train --output-dir "$run_dir" --tables 64 --device cpu --steps 2
```

To run each stage separately, use a fresh run directory and pass the saved corpus to the training command.

```sh
run_dir=$(mktemp -d artifacts/smoke.XXXXXX)
uv run python -m scripts.generate_corpus --output-dir "$run_dir/corpus" --tables 64
uv run python -m scripts.train --corpus "$run_dir/corpus" --output-dir "$run_dir/train" --device cpu --steps 2
```

The corpus manifest is in `$run_dir/corpus`. The final checkpoint and its JSON metrics are in `$run_dir/train`. Git ignores `artifacts/`.

Use `--device mps` or `--device cuda` on a machine with that backend available. To resume, use the training launcher with the same corpus and training settings, pass the checkpoint to `--resume`, and set `--steps` to the new total number of updates. This command resumes from step 2 and requires a corpus of at least 96 tables.

```sh
uv run python -m scripts.train --corpus "$run_dir/corpus" --output-dir "$run_dir/train" --device cpu --steps 3 --resume "$run_dir/train/step-000002.pt"
```

## BeyondArena pilot

Prepare the frozen 10-task panel once, then reuse the manifest for each checkpoint. The first run downloads the public files into `artifacts/beyondarena-cache/`. Later runs verify and reuse that cache. The manifest uses seed 42, nested contexts of 160 and 1,000 rows, and up to 1,000 test rows per task.

```sh
uv run python -m scripts.prepare_benchmark --output-dir artifacts/beyondarena-pilot
uv run python -m scripts.evaluate_benchmark \
  --manifest artifacts/beyondarena-pilot/manifest.json \
  --checkpoint artifacts/pretraining-cpu-3200/train/step-000100.pt \
  --output-dir artifacts/beyondarena-pilot/step-000100 --device mps
```

Set `--checkpoint` to a local NanoTabICL checkpoint and use `--device cpu` or `--device cuda` on those backends. Each `report.json` includes the 20 task/context results, paired ROC AUC, feature slices, timings, and memory. Use `--task churn --query-limit 100` for a diagnostic. Both commands accept `--cache-dir` to use a shared cache. [Benchmark plan](docs/piano-benchmark.md)

## Code map

- [TabTinker/prior/sampling.py](TabTinker/prior/sampling.py) samples synthetic tables and filters them for predictive signal.
- [TabTinker/prior/corpus.py](TabTinker/prior/corpus.py) splits each table into context and query rows and saves the corpus.
- [TabTinker/pretrain.py](TabTinker/pretrain.py) trains from a saved corpus. Read `train_step()` for the forward pass, query loss, backward pass, and weight update.
- [TabTinker/model.py](TabTinker/model.py) implements feature and label embeddings, attention, and query prediction.
- [scripts/](scripts/) contains the generation, training, combined, and profiling launchers.
- [scripts/profile_nanotabicl.py](scripts/profile_nanotabicl.py) measures time and memory for a fixed synthetic batch. Run it with `uv run python -m scripts.profile_nanotabicl --device cpu --phase train --context 160`.
