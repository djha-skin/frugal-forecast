# Frugal Forecast
A Raspberry Pi benchmark for historical scientific time-series prediction, not a general-purpose language model. The first task is direct rolling forecasts of monthly sunspot counts at 1 and 12 month horizons, against classical baselines. No claim of operational space-weather forecasting.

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
