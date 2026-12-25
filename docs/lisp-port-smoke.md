# Common Lisp port validation, 2026-12-24
Personal laptop (x86-64), one logical CPU, nice 15, Roswell 26.02.116,
system SBCL 2.6.8, ASDF 3.3.7 and OCICL 2.16.5. The learner loaded the
local-only Lisp-Stat Statistics/Num-Utils components with Quicklisp disabled.
The full interactive Lisp-Stat workbench is optional and its cold compilation
was not completed for this check. Raw SILSO files and run checkpoints are
ignored; Python code and previous Python results are preserved.

## Numerical compatibility
Independent NumPy reference versus Lisp on legacy splits, in sunspot units.

| Dataset | Score | Python | Lisp |
|---|---|---:|---:|
| Monthly +12 months | Persistence | 41.42942579168303 | 41.42942579168305 |
| Monthly +12 months | Seasonal | 67.22968581483856 | 67.22968581483855 |
| Monthly +12 months | Ridge | 33.41998118785975 | 33.41998118785972 |
| Weekly +365 days | Persistence | 40.85424492959236 | 40.85424492959236 (within 1e-7) |
| Weekly +365 days | Ridge | 33.90570199799995 | 33.90570199799995 (within 1e-7) |

Both ridge selections were alpha=100. The legacy split counts are 2,869
monthly training / 168 development; 7,728 weekly training / 730 development.
The default cutoff-respecting splits retain 156 monthly and 678 weekly
development examples, with training counts unchanged. Monthly legacy has
120 held-out indices; strict has 108. Weekly loads no post-2013 targets.
Monthly data SHA256 89f7a2e6044d4b5f50d1d5fad1a0987d971b3bef5861b8244586319d5bfc1e79;
daily data SHA256 8c91c4c4f736b729584966e02db8ec4134be44d9939c1fbd0a64054cccef020a.
SILSO archival revisions can affect exact numerical parity.

## Bounded real-data smoke run
Strict 12-month development split, seed 2026, no evaluation on held-out data.
Not a controlled benchmark or a strength claim.

| Run | Start / finish | Best dev RMSE | Parameters | Wall seconds incl startup | Peak RSS |
|---|---|---:|---:|---:|---:|
| Fixed width 4 | epochs 1–2 | 35.299694 | 29 | 2.72 | 103.7 MiB |
| Fixed resume | epoch 3 | 34.991572 | 29 | 2.68 | 103.7 MiB |
| Evolve pop 2, max width 6, 1 epoch/child | generations 1–2 | 35.100911 | 38 | 3.21 | 104.9 MiB |
| Evolve resume | generation 3 | 34.639778 | 30 | 2.87 | 104.9 MiB |

The fixed learner's first epoch had 42.159680 RMSE. Evolution's first
generation had 49.947772 RMSE. These tiny budgets validate entrypoints and
continuations, not convergence or accuracy versus the Python champions.

Reproduction:

```sh
./run-forecast test
./run-forecast baselines --legacy-split yes
./run-forecast baselines --dataset weekly
./run-forecast fixed --run results/example-fixed --width 4 --epochs 2 --seconds 120
./run-forecast fixed --run results/example-fixed --width 4 --epochs 1 --seconds 120
./run-forecast evolve --run results/example-evolve --population 2 --max-width 6 --epochs 1 --generations 2 --seconds 120
./run-forecast evolve --run results/example-evolve --population 2 --max-width 6 --epochs 1 --generations 1 --seconds 120
```

Test suite: masked analytic gradients versus central finite differences,
topology mutation and disconnected-node transplant invariants, exact serialized
optimizer/PRNG continuation, exact fixed-run and complete-evolution-run
checkpoint equivalence, daily/monthly split counts plus comparison against
independently calculated Python baselines.

No Raspberry Pi deployment or overnight training has been launched. The
original Python reservoir and dedicated larger-lineage scripts remained
reference-only in this initial smoke pass; the follow-up below covers them.

## Follow-up: reservoir and frozen-parent lineage

The remaining variants were ported and tested on the same laptop, single
low-priority CPU. The expanded suite now passes all eight test groups. The
hand-calculated reservoir recurrence, state reset, real and complex eigenvalues
and initialized spectral radius 0.85 were verified. The frozen-source tests
check that disabled recurrent edges stay zero, transplanting to 150/175/200
parameters leaves the source prediction untouched, 100 structural/weight
mutations stay within bounds, and legacy JSON and Lisp source formats agree.
A synthetic full six-trial lineage matches a resumed 2+4-trial run exactly,
including expansion, fresh candidate, mutation and disruptive rewiring.

Short development-only real-data smoke runs:

| Experiment | Result | Elapsed | Peak RSS |
|---|---|---:|---:|
| Monthly legacy ESN, horizon 1, width 64, seed 7 | dev RMSE 20.958911; ridge alpha 0.1, 66 trainable and 4,224 fixed weights | 27.21 s | 114.8 MiB |
| Strict weekly source, population 2, 1 epoch per child, generation 1 | frozen parent RMSE 34.232340, 34 params | 4.43 s | 107.8 MiB |
| Strict weekly 150/175/200-param lineage, trials 1–3, 1 epoch each | best larger candidate 35.540137 (150 params) | 13.00 s | 112.1 MiB |
| Resume lineage trial 4 (fresh 169 params) | 35.604262; best remains 35.540137 (150 params) | 6.75 s | 112.3 MiB |

The frozen parent (34.232340) and ridge alpha=1 (33.566364) were scored on
the same 678 development origins. These minimum-budget smoke runs are not
evidence for/against convergence of the larger networks; the seed forecasts
and their parameter counts are only proof of working real-data entrypoints.
The ESN RNG differs from the original NumPy algorithm, so individual random
reservoir scores need not coincide.

```sh
./run-forecast reservoir --dataset monthly --horizon 1 --width 64 --seed 7 --legacy-split yes
./run-forecast evolve --dataset weekly --run results/example-source --population 2 --max-width 6 --epochs 1 --generations 1 --seconds 120
./run-forecast lineage --run results/example-lineage --source results/example-source/checkpoint.sexp --population 2 --epochs 1 --trials 3 --seconds 120
./run-forecast lineage --run results/example-lineage --source results/example-source/checkpoint.sexp --population 2 --epochs 1 --trials 1 --seconds 120
```

No background forecast training was launched. The Lisp core no longer requires
a Python runtime for any learner, baseline or frozen-parent migration. The
optional ESN benchmark needs a LAPACKE-capable native numerical library.
