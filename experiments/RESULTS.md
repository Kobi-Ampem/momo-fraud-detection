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

## 2026-12-02: experiment 1a, baselines (validation window only)

- **Command.** `python scripts/baselines.py`. Train steps 1 to 400 (2,529,536 rows), validation
  steps 401 to 550 (158,652 rows, 1,588 fraud, 1.00%). Deployable features only. Logistic
  regression: signed log of amounts and balances, standardised, `class_weight="balanced"`.
  5.5 s, peak memory 1.0 GB.

| model | val PR-AUC | recall at 0.5 | precision at 0.5 | flagged at 0.5 |
|---|---|---|---|---|
| no model (allow all) | 0.0100 | 0.000 | 0.000 | 0 |
| PaySim flag rule | 0.0113 | 0.001 | 1.000 | 2 |
| logistic regression | 0.8792 | 0.983 | 0.236 | 6,614 |

**Reading.** PR-AUC of "no model" equals the fraud rate (0.0100): that is the floor. PaySim's
own rule (transfers over 200,000 flagged) catches 2 of 1,588 frauds. A linear model on the
decision-time features already ranks fraud well (0.879), mostly from "empties the payer" and
the hour: in PaySim, fraud drains whole balances at any hour, honest transfers rarely do. With
balanced class weights its 0.5 threshold flags 6,614 transfers to catch 1,561: the threshold
needs choosing by cost, not left at 0.5.

## 2026-12-02: experiment 1b, LightGBM (validation window only)

- **Command.** `python scripts/train.py`. Deployable features; `num_leaves` 31, learning rate
  0.05, `min_child_samples` 100, no class weighting; early stopping on validation PR-AUC with
  patience 100.
- **Result.** Best iteration 62; **validation PR-AUC 0.9805** (logistic regression 0.8792);
  trained in 5 s, peak memory 1.0 GB.
- **Gain share by feature.** hour 60.6%, amount_share 22.6%, amount 9.8%, payee_balance 5.2%,
  payer_balance 0.9%, payee_empty 0.4%, is_transfer 0.3%, empties_payer 0.1%.

**Reading.** Trees beat the linear model by 0.10 PR-AUC. But most of the gain is the hour:
PaySim spreads fraud evenly over the day while honest transfers almost stop between 01:00 and
07:00 (hour 4: 512 transfers, 274 of them fraud). That is partly how the simulator was built,
so experiment 2 also trains without the hour, to show how much of the result depends on it.
(`empties_payer` has little gain because `amount_share` already carries the same split.)
