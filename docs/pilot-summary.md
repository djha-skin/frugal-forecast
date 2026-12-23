# First Pi pilot — 2026-12-23
Historical monthly sunspot forecast (WDC-SILSO, Royal Observatory of Belgium, Brussels, DOI https://doi.org/10.24414/qnza-ac80). 3300 monthly values, data through December 2023. One seed, 20 RNN epochs, one BLAS thread. Test January 2014–December 2023.

| Method | 1-month RMSE | 12-month RMSE | fit + score time (1-month) | peak RSS (1-month) |
|---|---:|---:|---:|---:|
| Persistence | 15.17 | 34.60 | <0.01 s | 32.4 MiB |
| Seasonal naive (132-month lag) | 22.88 | 22.88 | <0.01 s | 32.4 MiB |
| Ridge | 14.09 | 28.96 | 0.04 s | 33.6 MiB |
| Echo state reservoir | 13.81 | 27.63 | 1.50 s | 42.2 MiB |
| RNN | 14.12 | 25.24 | 7.69 s | 46.3 MiB |

Reservoir narrowly won at 1 month and was about 5x faster than RNN here. Seasonal naive happened to win at 12 months on this holdout, but its 12-month validation RMSE was 67.23, worse than every fitted method and persistence. The test period is only a single solar cycle. No claim of statistical superiority; do not tune on this test window. Next: replicated rolling-origin validation and separate scientific data, plot quality vs CPU seconds and memory, keep test sets sealed once chosen. Joules not measured.
