# Experiment results

Every run with its settings and results, failures included, newest last. Raw outputs go to
`experiments/out/` (not committed).

## 2026-12-02: the data and the split

- **Command.** `python scripts/prepare.py` (DuckDB, memory limit 1 GB, 4 threads).
- **Result.** 6,362,620 rows to Parquet in 2.0 s; 186 MB against the CSV's 494 MB; peak memory
  1.1 GB.

| part | steps | rows (TRANSFER, CASH_OUT) | fraud | fraud rate |
|---|---|---|---|---|
| train | 1 to 400 | 2,529,536 | 4,477 | 0.18% |
| val | 401 to 550 | 158,652 | 1,588 | 1.00% |
| test | 551 to 743 | 82,221 | 2,148 | 2.61% |

**Reading.** Fraud only occurs in TRANSFER and CASH_OUT (8,213 rows; the other three types have
none). Honest volume collapses after step 400 while fraud stays near 1,100 per 100 steps, so
the fraud rate in the test window is 14 times the training rate. Any score calibrated on one
window will be miscalibrated on the next; the drift checks have a real shift to find.
