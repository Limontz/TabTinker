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

TabTinker requires Python 3.12 or newer. `uv sync --locked` creates the project's `.venv` and installs the dependencies from `uv.lock`. If needed, `uv` can download a compatible Python version.

## Pretraining smoke test

From the repository root, use `uv` to generate 64 synthetic tables and run two optimizer updates on CPU.

```sh
mkdir -p artifacts
run_dir=$(mktemp -d artifacts/smoke.XXXXXX)
uv run python generate_corpus.py --output-dir "$run_dir/corpus" --tables 64
uv run python train.py --corpus "$run_dir/corpus" --output-dir "$run_dir/train" --device cpu --steps 2
```

The corpus manifest is in `$run_dir/corpus`. The final checkpoint and its JSON metrics are in `$run_dir/train`. Git ignores `artifacts/`.

Use `--device mps` or `--device cuda` on a machine with that backend available. To resume, pass `--resume` with the checkpoint path, use the same corpus and training settings, and set `--steps` to the new total number of updates.

## Code map

- [prior.py](prior.py) samples synthetic tables and filters them for predictive signal.
- [generate_corpus.py](generate_corpus.py) exposes `generate_corpus()`, which splits each table into context and query rows and saves the corpus.
- [train.py](train.py) exposes `train()`, which trains from a saved corpus. Read `train_step()` for the forward pass, query loss, backward pass, and weight update.
- [model.py](model.py) implements feature and label embeddings, attention, and query prediction.
- [profile_nanotabicl.py](profile_nanotabicl.py) measures time and memory for a fixed synthetic batch.
