# Frugal Forecast
A Raspberry Pi benchmark for historical scientific time-series prediction, not a general-purpose language model. The first task is direct rolling forecasts of monthly sunspot counts at 1 and 12 month horizons, against classical baselines. No claim of operational space-weather forecasting.

## Common Lisp implementation

An alternative CPU-only implementation uses Roswell, system SBCL, ASDF, and
[OCICL](https://github.com/ocicl/ocicl) with [Lisp-Stat](https://lisp-stat.dev/)
for numerical statistics. The CLI loads the standalone Statistics and Num-Utils
components of Lisp-Stat; the ASDF system `frugal-forecast/workbench` also
loads the full interactive Lisp-Stat environment. This avoids unrelated HTTP/CSV
and workbench initialization in the long-running learner. The recurrent graph and masked backpropagation use
specialized `double-float` arrays and explicit loops so the hobbyist can
inspect every parameter and training step. No NumPy, GPU, or transformer is
needed by the Lisp implementation. The original Python version remains in this
repository for comparison and for reading the historical Python checkpoints.

From the repository directory, install Roswell, SBCL, OCICL (with `ocicl setup`),
a C toolchain if using the full workbench (Lisp-Stat's Cephes dependency builds a small C library), and
`flock` / `sha256sum` (Linux utilities). Restore the project-local pinned
dependencies and download the data:

```sh
ocicl install
mkdir -p data
curl -fL -o data/sunspots.csv https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv
curl -fL -o data/sunspots-daily.csv https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.csv
./run-forecast test
./run-forecast baselines --dataset monthly --horizon 12
./run-forecast baselines --dataset weekly
```

The launcher uses Roswell's `sbcl/system` and disables Quicklisp,
honors the normal Roswell init file, and explicitly configures the local
OCICL manifest. Do not change the global dotfiles for this project. Cold
Lisp-Stat compilation can be slower than subsequent invocations.

```sh
nice -n 15 ./run-forecast fixed --dataset monthly --horizon 12   --run results/lisp-rnn-8-seed7 --seed 7 --width 8 --epochs 1000 --seconds 3600
nice -n 15 ./run-forecast evolve --dataset weekly --run results/lisp-evolution   --population 4 --max-width 16 --epochs 60 --patience 15 --growth-patience 15   --generations 100 --seconds 3600
```

Repeat the exact command to resume; epochs/generations and seconds are additional
budgets. Fixed runs save the optimizer and PRNG state, weights and best-so-far
champion after each epoch. Evolution saves the completed generation, inherited
learned recurrent graph, PRNG state, raw-RMSE champion and EWMA plateau growth
bonus. Set `--growth-patience 0` for no growth bonus. A partial generation is
replayed on restart. The wrapper obtains an advisory `flock` lock for the run and
checkpoint/progress S-expressions are replaced atomically on completion of
each epoch or generation. Read them with `*read-eval* = NIL`. The Lisp checkpoint
format is intentionally independent of Python's NPZ/JSON and the RNG is
deterministic but not NumPy's RNG. Training never scores held-out targets.

The Lisp default excludes development origins earlier than the training-target
cutoff; this corrects the overlapping-origin problem in the original exploratory
benchmark (for direct legacy parity use `--legacy-split yes`). Daily observations
produce the same causal weekly windows as the Python version. Ridge hyperparameters
are selected on the development targets and no held-out performance is claimed.
The Lisp implementation covers the fixed recurrent learner, sparse Lamarckian
evolution with plateau-sensitive growth, monthly/weekly preprocessing,
persistence/seasonal/ridge and echo-state reservoir baselines, and the
dedicated 150–200-parameter frozen-parent lineage. The original Python
benchmark and historical result formats remain as references. This is not a
full NEAT implementation.

### Echo-state network (Lisp)

```sh
nice -n 15 ./run-forecast reservoir --dataset monthly --horizon 1 --width 64 --seed 7
nice -n 15 ./run-forecast reservoir --dataset monthly --horizon 12 --width 64 --seed 7
```

The reservoir matches the original architecture: 15% sparse Gaussian recurrent
weights scaled by their spectral radius (0.85 with a 0.01 floor), uniform
input/bias weights, 0.3 leaky updates over the same causal 24-value input window,
zero internal state at each origin, and a ridge readout (66 trained coefficients
for 64 reservoir units, including the intercept and latest input; 4,224 fixed
weights). The readout chooses alpha on normalized development error and reports
clipped raw-unit RMSE. Initialization uses the Lisp PRNG and therefore produces
different individual weights from NumPy's identical-seed runs.

The optional ESN uses the standard native LAPACKE eigensolver through SBCL FFI.
Install `liblapacke` or OpenBLAS with `LAPACKE_dgeev` (already available on the
tested laptop), or specify `FRUGAL_LAPACK_LIBRARY=/path/to/liblapacke.so`.
The wrapper pins BLAS/OpenMP threads to one. There is no LAPACK dependency for
the fixed or evolved recurrent learners. Native library presence is verified
only when the reservoir is invoked; the optional eigensolver test is explicitly
skipped when it is not installed.

### Dedicated frozen-parent lineage (Lisp)

```sh
# A champion from the weekly Lisp evolution command above:
nice -n 15 ./run-forecast lineage --source results/lisp-evolution/checkpoint.sexp \
  --run results/lisp-large-lineage --population 4 --epochs 180 --patience 40 \
  --trials 1000 --seconds 3600

# Or import a frozen champion from the existing Python weekly checkpoint:
nice -n 15 ./run-forecast lineage --source results/growth-weekly/checkpoint.json \
  --run results/lisp-large-lineage-from-python --seconds 3600
```

The standalone lineage always uses strict weekly data and verifies the source's
dataset and raw SILSO SHA-256 before importing. Both Lisp S-expression and
Python JSON champions are supported; the Python import uses the local OCICL
Yason parser, not a Python runtime. The source file hash is part of the run
configuration, so do not overwrite the frozen checkpoint if planning to resume.
The first three 16-unit candidates expand the frozen parent to exactly 150, 175
and 200 active parameters. Newly connected nodes cannot affect the old network
or readout initially, giving numerically identical predictions. If a source
already has too many edges to achieve unchanged predictions in the smallest
candidate it is rejected rather than silently cut. Later trials explore
bounded mutations, fresh random graphs and periodic disruptive rewiring; raw
error and distinct wiring select survivors. The frozen model is scored but
never retrained. Every completed candidate atomically checkpoints the
population, training epoch count, source hash, development scores and PRNG.
Partial candidates are replayed. The same command resumes additional trials.

All results are development scores. The original exposed test split is not used
by continual training or these development baseline commands. The historical
Python reservoir and lineage implementations remain available for checking
algorithmic behavior, not for tuning the previous test data.

## The hobbyist ratchet

Inspired by Daniel Haskin's [The Open Source Ratchet](https://blog.djhaskin.com/blog/the-open-source-ratche/): when commercial deadlines favor large bursts of compute, a hobbyist can let inexpensive hardware work steadily for days or weeks. Frugal Forecast explores what small scientific predictors can learn if throughput is scarce but elapsed time is plentiful.

The goal is not to claim faster training or guaranteed daily improvements. A trial can continue on a fixed RAM budget, with recoverable checkpoints and a permanent best-so-far model. The development score must never be represented as an independent test result. Show actual learning curves, plateaus, and new configurations even when the champion stays unchanged. Long training may overfit finite data; independent datasets and fresh holdouts are essential to measure genuine progress.

### Resumable training

```sh
FRUGAL_THREADS=1 nice -n 15 python3 ratchet.py --run results/solar-rnn-16-seed7 --width 16 --seed 7 --horizon 12 --epochs 2000 --seconds 3600
```

Repeat the exact command to continue from the same checkpoint. It saves weights, optimizer moments, RNG state, the champion and history at improvements and every 25 epochs; Ctrl-C or SIGTERM saves after the current epoch. A lock prevents two workers writing the same run. See each run's `progress.json` for the real learning curve. Default plateau patience is 250 epochs; use `--patience 0` for a fixed-budget run. The trainer sees only training and development targets, never the already-reported pilot test. Start a new run directory for changed settings. Local checkpoints and raw data are excluded from Git. Workloads are domain-specific scientific time series, CPU-only, and separate from general language modeling.

## Run
Python 3 with NumPy. CPU only. From this directory:
```sh
mkdir -p data results
curl -fL -o data/sunspots.csv https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv
FRUGAL_THREADS=1 nice -n 10 python3 benchmark.py --epochs 20
```

Data: WDC-SILSO, Royal Observatory of Belgium, Brussels, DOI https://doi.org/10.24414/qnza-ac80 (CC BY-NC 4.0). Source https://www.sidc.be/SILSO/datafiles. Raw data is excluded from version control. Use monthly unsmoothed counts only through Dec 2023; no future-centered smoothing. Input scaling fit only on pre-2000 values. Training targets before Jan 2000, validation Jan 2000–Dec 2013, held-out test Jan 2014–Dec 2023. Every forecast is direct from observed history up to the forecast origin; later observed test months may be used for later rolling origins. Hyperparameters and early stopping use validation only, all results generated together. Don't tune on this test set in later experiments; reserve a fresh holdout before extending the work.

Methods: persistence; seasonal naive 132-month lag; ridge regression 24-month window; fixed 64-unit echo-state reservoir with fitted ridge readout; 16-unit vanilla recurrent network with explicit truncated backpropagation over each 24-month input window, Adam, gradient clipping. Reservoir states reset per window for comparable inputs. Both recurrent approaches use fixed seeds; future experiments should repeat seeds, include real and simulated domains, and not assume one dataset generalizes. This pilot uses one seed. RMSE/MAE measured in original sunspot count units; trainable and fixed weight counts reported separately. Timings include model fitting, hyperparameter search and scoring, exclude imports and data loading; peak RSS collected per isolated subprocess includes Python, NumPy and data. CPU time is a compute proxy, not measured power; report actual joules only with externally measured power.

Results are atomically checkpointed after each method/horizon, with SHA-256 of original downloaded data. An interruption may leave a partial result; do not treat as complete unless there are 10 rows. Default is sequential with one BLAS thread. No background scheduling or automatic external interactions.

### Lamarckian sunspot evolution

```sh
FRUGAL_THREADS=1 nice -n 15 python3 evolve_sunspots.py --run results/solar-evolution --generations 100 --seconds 3600
```

This intentionally small, sunspot-only experiment searches sparse recurrent connectivity and inherited weights. Offspring can add/remove hidden nodes, toggle directed recurrent edges (including self-loops and cycles through time), or perturb weights. Every offspring undergoes masked backpropagation through the same 24-month windows before its 12-month development RMSE is scored. Training-loss plateau detection approximates convergence under a finite per-child epoch budget; this is not a proof of steady-state convergence. Surviving parents retain their learned weights; the next offspring begins from a mutated copy with fresh optimizer moments. Tournament selection and elitism keep the best model across generations. This is inspired by [NEAT](https://doi.org/10.1162/106365602320169811) and [EXAMM weight inheritance](https://arxiv.org/abs/2009.09644), not a full implementation of either.

The hard population and hidden-width bounds limit memory; training is sequential. A complete generation atomically checkpoints the population, RNG and real progress history. Repeating a command with the same structural and training settings resumes from the last complete generation; a partially completed generation after interruption is replayed. The time budget is checked at generation boundaries, so allow enough time for one generation. All metrics are development scores, not independent generalization evidence. Repeated selection can overfit development data; a later evaluation must use a genuinely untouched holdout, not the exposed pilot test.

### Plateau-sensitive growth and denser solar observations

```sh
# Same monthly dataset and original evolutionary champion (local checkpoint only).
FRUGAL_THREADS=1 python3 growth_sunspots.py --dataset monthly --run results/growth-monthly \
  --seed-checkpoint results/solar-evolution/checkpoint.json --seconds 7200
# Denser forecast origins from the daily public archive.
curl -fL -o data/sunspots-daily.csv https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.csv
FRUGAL_THREADS=1 python3 growth_sunspots.py --dataset weekly --run results/growth-weekly --seconds 14400
```

Selection tracks the exponentially weighted moving average (EWMA, alpha=0.1) of the lowest raw development RMSE. Once the relative EWMA gap is below 0.1% and at least 15 generations have passed without a 0.1% improvement, a bounded bonus ramps up for larger parameter counts, reaching at most 20% of the champion's raw error multiplied by normalized log parameter count. One slot always retains the unpenalized champion; other slots favor bonus-adjusted scores and distinct wiring. Raw error and selection bonus are reported separately. The reward is experimental, not evidence that larger models generalize better.

The weekly experiment uses only WDC-SILSO daily total sunspot observations through 2013, with origins seven days apart. Each input comprises 24 causal, disjoint trailing 30-day means; the target is the trailing 30-day mean ending 365 days after the origin. Require at least 25 observed days per mean; negative missing observations are excluded. Split by target end (pre-2000 training, 2000–2013 development), standardize from training inputs; all later observations are excluded. This produces more overlapping examples, not independent solar cycles, and its scores are not directly comparable with calendar-month forecasts. It prints ridge and persistence baselines on the same development origins. Data credit: WDC-SILSO, Royal Observatory of Belgium, Brussels, DOI 10.24414/qnza-ac80, CC BY-NC 4.0. Do not tune on held-out post-2013 data.

### Dedicated larger-network lineage

```sh
FRUGAL_THREADS=1 python3 lineage_sunspots.py --run results/large-lineage \
  --source results/growth-weekly/checkpoint.json --seconds 14100
```

This separate, bounded scientific experiment preserves the earlier weekly champion as a frozen baseline. The first three candidates expand its recurrent graph to 150, 175 and 200 trainable parameters with unchanged initial predictions. A 16-unit lineage is kept between 150 and 200 parameters; selection uses raw development RMSE within that lineage rather than a size bonus. Every sixth trial explores a fresh graph, and periodic disruptive rewiring broadens exploration. Each candidate receives up to 180 backpropagation epochs (training-loss plateau patience 40), and a four-candidate population retains distinct wiring. A checkpoint after each completed candidate permits resumption with the same settings. The frozen small champion is not retrained, so this compares against the previous checkpoint, not an equal-compute controlled ablation.

The chronological split excludes the 52 early development origins preceding January 2000, leaving 678 development examples with all training targets available before the first development forecast origin. Both frozen and new models are scored on this same split. The earlier frozen champion's post-2013 outcomes were spot-checked in December 2026; those outcomes are no longer an untouched holdout and must not be used to select this lineage. No test targets are ingested by this experiment.
