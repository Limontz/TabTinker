# TabTinker agent instructions

Read the [TabTinker project specification](docs/TabTinker-Specification-v0.15.md) before proposing or implementing project changes. Use it as the reference for requirements and bring decisions that change the evaluation protocol to the user before implementing them.

## Repository starting point

The checkout derives from [NanoTabICL](https://github.com/soda-inria/nanotabicl). The [README](README.md) maps the model, synthetic prior, corpus generation, pretraining, and profiling entry points. Benchmark tooling is planned work.

Keep reusable code in `TabTinker/` and command-line launchers for corpus generation, pretraining, and profiling in `scripts/`. Run those launchers from the repository root with `uv run python -m scripts.<name>`.

## Code readability

- Use clear names and keep the main steps visible in execution order. Make it easy to locate the forward pass, embedding, attention, loss, and weight updates.
- Extract a function or class when it makes the flow easier to follow. Keep checks that protect correctness or prevent invalid results.

## Developing ideas and experiments

- Help turn each idea into a hypothesis, a small implementation, and a comparison with a stated success criterion. Establish the reproducible NanoTabICL baseline first. Test ECDF and learned Fourier features separately.
- Reuse the corpus, batch order, and context/query splits for architecture-only comparisons. Reuse the benchmark manifest across variants and fit preprocessing using only the context available for prediction.
- Record the commit, configuration, seeds, synthetic corpus and checkpoint identifiers, and evaluation manifest where applicable. Keep ROC AUC, table generation time, training time, evaluation time, and memory measurements traceable to the run. Keep weights and prior dumps outside Git.
- Use measurements to resolve open choices such as pretraining duration and regression margins. Surface choices that change the agreed benchmark protocol or research scope to the user.

## Maintaining these instructions

When an approved decision or a repository change makes these instructions outdated or incomplete, propose a focused change to `AGENTS.md` or `CLAUDE.md` in your task summary. Identify the file, the change to make, and why it is needed.
