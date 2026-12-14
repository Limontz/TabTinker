# TabTinker

Project specification · v0.15 · 8 December 2026

## Goal

Understand how components of recent tabular foundation models work through isolated, repeatable experiments. TabTinker starts from NanoTabICL, with pretraining fast enough to repeat frequently. The v1 release can consist of a reproducible baseline ready for experiments on embeddings, architecture, the prior, and pretraining.

Benchmarks guide iteration and detect regressions against the baseline. The first techniques to port are ECDF and learned Fourier features, each in a separate experiment.

## Starting point

- Start with the **NanoTabICL** classification configuration and the synthetic prior included in the repository. Use the repository's default model size for the first run. Consider a smaller model if timing or memory measurements warrant it.
- Pretrain from scratch on synthetic binary classification. Use tables with 200 rows and 5 features for the first run. Evaluate the same checkpoint on both TabTinker benchmarks before deciding whether to try a mix of context lengths.
- Add a pretraining loop based on the nanoTabPFN loop. Save the baseline configuration, seeds, and model checkpoint.
- Measure table generation, pretraining, and evaluation times separately. Also record peak VRAM and predictive performance during training. The roughly 60 seconds reported by nanoTabPFN on an RTX 2080 Ti cover pretraining that model from a previously generated data dump.

[NanoTabICL](https://github.com/soda-inria/nanotabicl) · [nanoTabPFN paper](https://arxiv.org/abs/2511.03634)

### Related repositories

- TabRun measures how quickly a tabular foundation model trained from scratch on synthetic data can match default CatBoost on TabArena. Its evaluation code and run records are references for tracking time to a target score. [TabRun](https://github.com/m-herre/tabrun)
- The nanoTabPFN speedrun explores faster pretraining for tabular foundation models. Its training scripts and run records are references for implementing and measuring pretraining. [modded-nanotabpfn](https://github.com/borawhocodess/modded-nanotabpfn)

### Initial pretraining recipe

| Item | Proposed first run |
| --- | --- |
| Model | Use the NanoTabICL encoder and ICL stack defaults. Set `max_classes=2` and `out_dim=2` for the binary task. |
| Generation | Use the filtered prior shown in the repository example, with cardinalities for the 5 features sampled from the prior and a binary target. Generate and save tables in chunks, using a generation seed separate from the training seed. Measure the cost of filtering before generating the full corpus. |
| Episode | In the first run, use 160 context rows and 40 query rows per 200-row table. Stratify the split to keep both classes in the context. Pass features for all rows and labels for the context rows only to the model. |
| Optimization | Use cross-entropy on the query logits. Start with AdamW and a provisional learning rate of `3e-4`. Start with an effective batch size of 32 tables, using gradient accumulation if needed to fit in VRAM. |
| Duration and measurements | Measure throughput on an initial chunk. Use 80,000 tables as a provisional comparison horizon drawn from the nanoTabPFN paper, then confirm it after measuring throughput. Save intermediate checkpoints and report ROC AUC, tables seen, training time, and VRAM. |

Reuse the synthetic corpus, batch order, and context/query splits in comparisons that change only the architecture. Measure throughput for this recipe on the reference machine before setting the pretraining duration.

[NanoTabICL model](https://github.com/soda-inria/nanotabicl/blob/main/model.py) · [NanoTabICL prior](https://github.com/soda-inria/nanotabicl/blob/main/prior.py)

### Reference machine and backup GPU

- **Iteration budget.** Aim for about one hour from the start of training to results for both TabTinker benchmarks, with the synthetic tables already generated, on the reference machine or backup GPU. Record training time, each benchmark's runtime, and corpus generation time separately. If the optional nanoTabPFN replication is run, time it separately.
- **Local.** Use a MacBook Pro M3 with 36 GB of unified memory, PyTorch with MPS for training, and the CPU for prior generation.
- **CUDA backup.** Use Kaggle Notebooks as the first free option, starting with a single NVIDIA T4 with 16 GB of VRAM if available. Use free Colab as the second option. Check the assigned GPU and available quota in the runtime before starting a run.
- **Comparisons.** Use the same training loop on MPS and CUDA and save resumable checkpoints. When comparing runtimes for two models, run both on the same GPU type and at the same precision.

[PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html) · [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Google Colab limits](https://research.google.com/colaboratory/intl/it/faq.html)

### Using the codebase in notebooks

- Keep the model, prior, configurations, dependencies, and training and evaluation commands in the same Git repository. Work in the repository on the Mac. Have the notebook fetch a specific commit, install dependencies, and launch the same command with `cuda` and an output directory. Record the commit in the metrics and checkpoints.
- For a private repository with internet access, fetch the code using a read-only GitHub credential stored in the notebook's secrets. For an offline Kaggle run, attach a source snapshot exported from a commit as a private input, along with any data and dependencies needed offline.
- On Colab, write checkpoints to Drive. On Kaggle, write them to `/kaggle/working` and keep them in the outputs of a saved version or download them during the session. For local runs, store model weights and prior dumps in the Git-ignored `artifacts/` directory.

[Files and GitHub in Colab](https://colab.research.google.com/notebooks/snippets/accessing_files.ipynb) · [Kaggle Notebook inputs and outputs](https://www.kaggle.com/docs/notebooks) · [Read-only access to GitHub repository archives](https://docs.github.com/en/rest/repos/contents#download-a-repository-archive-tar)

## Benchmarks

Evaluate checkpoints on real data with frozen weights. For each split, pass the labeled rows as context and predict labels for the test rows.

### Optional replication of the nanoTabPFN protocol

If running the replication, follow the published nanoTabPFN protocol for binary TabArena tasks with no missing values, at most 10 features, and 200 sampled rows per task. Use stratified 5-fold cross-validation with 20 repetitions. Pin the reference notebook commit and reproduce its task selection, sampling, seeds, and preprocessing.

Evaluate **nanoTabPFN** and **NanoTabICL pretrained from scratch** on the same splits. Compare nanoTabPFN results with the published results to verify the evaluation and check that the NanoTabICL checkpoint has predictive value on real data. Record ROC AUC per task and the panel mean. NanoTabPFN provides the external reference. The NanoTabICL checkpoint produced by our pretraining is the baseline for the ports.

[nanoTabPFN paper, Appendix A](https://arxiv.org/html/2511.03634#A1) · [nanoTabPFN notebook](https://github.com/automl/nanoTabPFN/blob/main/experiment.ipynb) · [TabArena](https://arxiv.org/abs/2506.16791)

### TabTinker benchmarks at 160 and 1,000 context rows

| Item | Protocol |
| --- | --- |
| Datasets | Use one panel of binary IID BeyondArena tasks with at most 20 native features and no missing values. Each task must support a held-out stratified test set and a training pool from which at least 1,000 context rows can be sampled. |
| Context | For each split, draw a stratified context of 1,000 rows from the training pool alone, then draw a stratified context of 160 rows from within that context. Verify that both classes are present in each context. |
| Test | Use the same test rows at both context lengths. For the pilot, retain at most 1,000 rows from the official test split, using stratified sampling with base seed 42 when the split exceeds that limit. The 40 queries in the initial run are for synthetic episodes and profiling. |
| Preprocessing | Freeze the procedure before evaluating checkpoints. Fit any categorical encoding using only the context rows used for prediction. |
| Quality | Compute ROC AUC for each split, then average per dataset. Report separate means for 160 and 1,000 rows, weighting datasets equally. Keep per-task scores to diagnose differences. |
| Manifest | Pin the data version, task IDs, columns, seeds, test indices, and indices for both contexts. Reuse the manifest for the baseline and ports. |

Evaluate the same NanoTabICL checkpoint at both lengths before deciding whether to experiment with pretraining on a mix of context lengths. If the mix warrants an experiment, start with the original architecture and measure predictive performance at the same budget. Freeze the recipe, checkpoint, and manifest before testing ports.

Start with the first official split of each of the 10 eligible tasks. Report slices for up to 5 and for 6–20 native features. The smaller slice contains one dataset. The choice of BeyondArena and the dataset inventory are recorded in the [benchmark implementation plan](piano-benchmark.md#1-decisione-sul-pannello-iniziale).

### Profiling across context lengths

Profile NanoTabICL with 5 features, 40 queries, and 160 or 1,000 labeled context rows. Use 4,000 and 10,000 rows for exploratory scaling measurements when resources permit. Time synthetic data generation, inference, and a few training steps that include forward and backward passes. Measure peak RAM and VRAM and record batch size and precision. Use the same microbatch size wherever it fits in memory and record configurations that exceed available resources.

TabICLv2 uses a curriculum over context lengths and reports that later stages yield the largest gains on large datasets. TabTinker will use its own measurements to decide whether to extend pretraining lengths. [TabICLv2, Appendix B.1](https://arxiv.org/html/2602.11139v2#A2.SS1)

#### First runnable measurement

`scripts/profile_nanotabicl.py` loads NanoTabICL from `TabTinker/model.py` and runs one case per process. For the first measurement, use `uv run python -m scripts.profile_nanotabicl --device mps --phase train --context 160`. Repeat with `--phase inference` to measure inference. The script uses fixed synthetic data to isolate model cost. Measure prior cost and predictive performance separately. On MPS, the script samples driver memory at the end of each step, so the recorded value may underestimate the actual peak.

## Porting and release

1. **Reproducible baseline.** The starting point is complete when the NanoTabICL checkpoint pretrained from scratch shows predictive value on the TabTinker benchmark and the comparison can be reconstructed from the commit, configuration, seeds, corpus, checkpoint, manifest, and measurements of ROC AUC, time, and memory. Before testing ports, measure the same checkpoint at both TabTinker context lengths and record baseline variability.
2. **Isolated experiments.** Try ECDF and Fourier features separately, in whichever order is more practical. For comparisons with matched episodes, reuse the corpus, batch order, and context/query splits. Also compare predictive performance and cost at the same total runtime, using intermediate checkpoints when needed.
3. **TabTinker v1.** Freeze the checkpoint, pretraining recipe, and evaluation protocol. A reproducible baseline is sufficient for v1. Include a port if it meets the target budget and keeps both mean ROC AUC scores within the agreed regression margins.

Set the margins after measuring baseline variability and before evaluating ports. Repeat inconclusive comparisons with additional seeds shared between the baseline and the variant. If performance at the short context length drops beyond the margin while performance at the long context length holds, keep the port as an experimental variant. A measurable gain at the longer length can justify inclusion only if it is worth the loss at the shorter length. If the variant takes longer to reach the same predictive performance, check whether an earlier checkpoint reaches the result within budget. A longer runtime requires a measurable benefit.

### Candidate techniques

| Area | Technique and source | Why try it at nano scale | When to evaluate it |
| --- | --- | --- | --- |
| Embedding | **Per-column ECDF rank**, TabPFN-3.5 | Add a signal to the standardized value that indicates where it falls in the distribution of the context rows. This is a focused change that can be compared using the same data dump. | Compute ranks using only context rows and measure cost and predictive performance at both lengths. As a diagnostic, compare the change in ROC AUC after a nonlinear monotonic transformation of the numerical features. |
| Embedding | **Learned Fourier features**, TabFM and TabPFN-3.5 | Apply sine and cosine to the standardized value at frequencies learned during pretraining. A nano variant can use a few shared frequencies and preserve the output embedding width. | Use the planned benchmarks to compare with the linear encoder using the same prior and data dump. Measure predictive performance, time, and memory. Evaluate Fourier features and ECDF separately before combining them. |
| Architecture | **Alternating column and row attention**, Kumo Tabular | This architecture change produced the largest gain in Kumo's ablation sequence. It allows studying block order at comparable depth and capacity. | Use the planned benchmarks. Check memory use as well, since the change affects where rows are aggregated. |
| Prior | **Correlated feature blocks**, Kumo Tabular | Add a shared factor across a few columns in some tables. This is a change to the generator that can be isolated and tested with 5 features. | Use the planned benchmarks. Measure generation cost and the change in the filter acceptance rate. The paper evaluates the Kumo prior as a whole. |
| Pretraining | **Muon**, TabICLv2 | The paper's ablation reports a gain over AdamW. At nano scale, compare the predictive performance reached in the same amount of time. | Once the AdamW learning curve is stable, compare using the same data dump and measure cost on the chosen backend. |
| Prior and embedding | **Synthetic missingness and a missing-cell indicator**, Kumo Tabular | The prior exposes the model to missing values, and the embedding makes the pattern visible to the model. | Add a panel with missing values and retain the benchmark on complete tables as a control. |
| Attention | **QK-norm and revised scaling**, Kumo Tabular | Both changes are part of a stability modification worth considering if long-context or mixed-precision training is unstable. | After profiling, if there is a reproducible stability or cost problem. Kumo's ablation combines several changes, so verify each component's contribution. |

Learned Fourier features and ECDF have equal priority among embedding candidates. Fourier features transform the standardized value using learned periodic functions. ECDF represents the value's position in the context distribution. TabFM uses Fourier features as a component of its published model. Their isolated contribution at nano scale remains to be measured. Choose the first port based on the baseline and measured cost.

[TabFM architecture](https://arxiv.org/abs/2609.37959) · [TabPFN-3.5, §3.1](https://arxiv.org/html/2609.17895v4#S3.SS1) · [Kumo Tabular](https://arxiv.org/html/2611.23001v1) · [TabICLv2 ablations](https://arxiv.org/html/2602.11139v2#S7)

## Open decisions

- **Optional nanoTabPFN replication.** If undertaken, pin the notebook version and reproduce task selection, sampling, and splits. Verify the reference results against the published results.
- **TabTinker panel.** Use pilot measurements to decide the number of splits and whether to retain the pilot test cap for the baseline.
- **Recipe and duration.** Measure prior cost, throughput, memory use, and both benchmark runtimes. Confirm batch size, learning rate, and training horizon. Consider a mix of pretraining lengths if the results at 1,000 rows warrant it.
- **Quality thresholds.** Measure variability at each context length and set regression margins before evaluating the first port.
