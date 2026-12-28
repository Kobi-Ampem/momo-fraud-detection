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

**Correction (same day).** The 0.9805 above came from an unstable model: see experiment 3a and
`docs/LOG.md`. Rerun with the fix: see below.

## 2026-12-02: experiment 3a, LightGBM stability (regularisation)

- **Command.** `python scripts/stability.py`. Deployable features; for each setting, three
  trainings on the training window in different row orders, 400 rounds, validation PR-AUC by
  scikit-learn at 50 to 400 rounds (mean, and spread = max - min across the three orders).
  5 min 38 s, peak memory 1.0 GB.

| setting | val PR-AUC at 50 | val PR-AUC at 100 | val PR-AUC at 200 | val PR-AUC at 400 | largest leaf | val scores = 1.0 |
|---|---|---|---|---|---|---|
| defaults (lambda_l2 0, min hessian 0.001) | 0.9485 (spread 0.0406) | 0.9097 (spread 0.1806) | 0.6803 (spread 0.7394) | 0.6053 (spread 0.6107) | 2,446,473 | 0.70% |
| lambda_l2 1 | 0.9986 (spread 0.0024) | 0.9992 (spread 0.0023) | 0.9992 (spread 0.0023) | 0.9992 (spread 0.0023) | 14 | 0.00% |
| lambda_l2 10 | 0.9989 (spread 0.0023) | 0.9989 (spread 0.0022) | 0.9992 (spread 0.0022) | 0.9992 (spread 0.0023) | 6 | 0.00% |
| min hessian 1 | 0.9968 (spread 0.0015) | 0.9986 (spread 0.0025) | 0.9983 (spread 0.0023) | 0.9982 (spread 0.0024) | 22 | 0.00% |
| lambda_l2 10, min hessian 1 | 0.9990 (spread 0.0023) | 0.9990 (spread 0.0021) | 0.9989 (spread 0.0022) | 0.9987 (spread 0.0021) | 6 | 0.00% |
| max_delta_step 2 | 0.9879 (spread 0.0363) | 0.9992 (spread 0.0025) | 0.9992 (spread 0.0023) | 0.9992 (spread 0.0025) | 6 | 0.00% |

**Reading.** With LightGBM's defaults the model is unusable here: the mean PR-AUC falls from
0.949 at 50 trees to 0.605 at 400, and the three row orders disagree by up to 0.74. Every
regularised setting fixes it: leaves stay at 6 to 22, no score saturates, PR-AUC is 0.998 to
0.999 with a spread near 0.002, flat with more trees (`max_delta_step` 2 is slower to get
there). **Chosen: `lambda_l2` 10, 200 rounds.** The remaining 0.002 spread from row order alone
is the noise floor for comparing models below.

## 2026-12-02: experiment 1b rerun, LightGBM with the fix

- **Command.** `python scripts/train.py` (`lambda_l2` 10, 200 rounds, no early stopping).
- **Result.** **Validation PR-AUC 0.9999**; trained in 8 s.
- **Gain share.** amount_share 34.5%, payer_balance 30.0%, empties_payer 20.8%, amount 10.6%,
  hour 3.5%, payee_balance 0.6%, is_transfer 0.0%, payee_empty 0.0%.

**Reading.** The first run's "hour carries 60% of the gain" was an artefact of the exploding
model, not a property of the data. The stable model relies on how the transfer relates to the
payer's balance: PaySim's fraud takes the whole balance (often exactly). A PR-AUC this close to
1 says PaySim's fraud is easy to recognise from decision-time data, not that real mobile-money
fraud is: the simulator gives every fraud the same signature.

## 2026-12-02: experiment 2, the after-balance leak, and the hour

- **Command.** `python scripts/leakage.py` (stable LightGBM settings from experiment 3a; logistic
  regression as in 1a). Validation window. Then the after-balance LightGBM is given validation
  rows as ledgr describes a transfer: after = before - amount for both parties, so both
  balance errors are 0.

| features | logistic val PR-AUC | LightGBM val PR-AUC |
|---|---|---|
| with after-balances | 0.9964 | 1.0000 |
| deployable | 0.8792 | 0.9977 |
| deployable without hour | 0.8510 | 0.9960 |

The after-balance LightGBM, given the same validation transfers two ways:

| input | PR-AUC | share of honest transfers scored >= 0.5 | recall at 0.5 |
|---|---|---|---|
| PaySim's after-balances | 1.0000 | 0.00% | 1.000 |
| ledgr's after = before - amount | 0.6827 | 89.31% | 0.978 |

**Reading.**
- With PaySim's after-balances, both models are near perfect (LightGBM 1.0000). The leak is
  the "balance error": PaySim's books add up for 98.5% of fraud and 6% of honest transfers.
- Given the same transfers the way ledgr would send them, that model flags **89.31% of honest
  transfers** as fraud (PR-AUC 0.68): every ledgr transfer has error 0, which the model learnt
  means fraud. It would be worse than useless in production.
- The deployable features, without the leak, reach 0.9977 (LightGBM); dropping the hour as
  well costs 0.0017, inside the 0.002 noise floor from row order (experiment 3a). The served
  model keeps the hour: it is honest decision-time data, but it does not carry the result.
- The deployable LightGBM here (0.9977) and in experiment 1b (0.9999) differ only by the order
  the training rows were loaded in: the noise floor again.

## 2026-12-02: experiment 3b, imbalance handling

- **Command.** `python scripts/imbalance.py`. Stable LightGBM (experiment 3a), deployable
  features, each setting trained in two row orders. Brier score and mean score from the first.
  Validation fraud rate 1.00%; training 0.18%.

| setting | training rows | val PR-AUC (2 orders) | Brier | mean score | seconds |
|---|---|---|---|---|---|
| no weighting | 2,529,536 | 0.9984 to 0.9999 | 0.00003 | 0.0099 | 8 |
| class weight 564 (neg/pos) | 2,529,536 | 0.9984 to 0.9999 | 0.00004 | 0.0103 | 10 |
| class weight 10 | 2,529,536 | 0.9984 to 1.0000 | 0.00002 | 0.0100 | 9 |
| undersample honest to 10% | 256,865 | 1.0000 to 1.0000 | 0.00001 | 0.0101 | 1 |

**Reading.** Every setting is inside the noise floor of the others: PR-AUC 0.998 to 1.000,
Brier scores near zero. The usual advice for rare classes (weight them, or resample) matters
when the model struggles to separate them; here it separates PaySim's fraud almost perfectly, so
there is nothing for weighting to fix. Class weights also distort probabilities in general (each
fraud counts 564 times), which then needs undoing by calibration. Undersampling trains 8 times
faster on a tenth of the rows. **Chosen: no weighting** (simplest, no distortion); training takes
8 s, so speed does not decide it. A harder, real dataset could change this answer.

## 2026-12-02: experiment 5, calibration

- **Command.** `python scripts/calibrate.py`. Stable LightGBM; isotonic regression on its raw
  score (log-odds), fitted on validation steps 401 to 475 (104,344 rows, 0.80% fraud) and checked
  on steps 476 to 550 (54,308 rows, 1.38% fraud). 14 breakpoints. ECE: expected calibration
  error, 10 equal-width bins.

| score | ECE | mean score | observed fraud rate |
|---|---|---|---|
| model probability | 0.00089 | 0.0129 | 0.0138 |
| isotonic | 0.00028 | 0.0137 | 0.0138 |

Reliability on the check half, model probability then isotonic:

| predicted range | rows | mean predicted | observed |
|---|---|---|---|
| 0 to 0.001 | 53,530 | 0.0000 | 0.0000 |
| 0.001 to 0.01 | 4 | 0.0021 | 0.0000 |
| 0.1 to 0.5 | 74 | 0.3397 | 0.7703 |
| 0.5 to 0.9 | 55 | 0.7093 | 0.9091 |
| 0.9 to 0.99 | 199 | 0.9718 | 0.9899 |
| 0.99 to 1 | 446 | 0.9968 | 1.0000 |

| predicted range | rows | mean predicted | observed |
|---|---|---|---|
| 0 to 0.001 | 53,515 | 0.0000 | 0.0000 |
| 0.01 to 0.1 | 19 | 0.0296 | 0.0000 |
| 0.1 to 0.5 | 18 | 0.4615 | 0.7778 |
| 0.5 to 0.9 | 106 | 0.7912 | 0.8302 |
| 0.99 to 1 | 650 | 1.0000 | 0.9969 |

**Reading.** The model's own probabilities are already close (ECE 0.00089): almost every honest
transfer scores below 0.001, almost every fraud above 0.9. Their weakness is the middle: scores
between 0.1 and 0.5 are fraud 77% of the time, so the model is too timid there. Isotonic
calibration cuts the ECE to 0.00028 and raises that band, at the cost of coarseness: 14
breakpoints, and the top band says 1.0000 for transfers that were fraud 99.69% of the time.
**Chosen: isotonic on the raw score.** The thresholds are chosen on calibrated scores of the
check half; the test window is still untouched. The fraud rate shifts between windows (0.80% to
1.38% here, 2.61% in test), so calibration will drift; the drift checks watch for it.

## 2026-12-02: experiment 4, decision thresholds (three attempts)

- **Command.** `python scripts/thresholds.py` (stable, reproducible LightGBM; validation window).
- **Cost model (assumptions).** A missed fraud costs its amount; a review costs 20 GHS (about 10
  minutes of an analyst); blocking needs 99.9% precision because blocking an honest customer is
  worse than reviewing one. Review cost swept from 1 to 1,000.

**Attempt 1 (failed): thresholds on the calibrated probability, edge of the cost minimum.** On
the second half of validation the cost-optimal review threshold was 0.9965 at every review cost
from 1 to 1,000, catching all 750 frauds with one false alarm, and equal to the block threshold:
no review band at all. Swapping the halves, the isotonic levels moved (about 0.06 and 1.0 in one
direction; 0.98 and 1.0 in the other), so the chosen threshold jumped from about 0.99 to 0.98
depending on which half was used: the calibrated probability has only 3 to 14 levels and is too
coarse to place thresholds on.

**Attempt 2 (failed): raw score, edge of the cost minimum.** Validation is perfectly separable:
every fraud with a non-zero amount scores at least 3.52 (raw log-odds), every honest transfer at
most -4.63. The cost is flat across that gap, and taking the edge put the review threshold on
the lowest fraud (3.52). The 0.99-precision block threshold (-6.36) fell below it.

**Attempt 3 (chosen): raw score, middle of the gap, block above review.**

validation: 158,652 transfers over 6.25 days, 1,588 fraud worth 2,451,003,230; frauds with amount 0: 2
lowest raw score of a fraud with amount > 0: 3.52; highest raw score of an honest transfer: -4.63

| review cost | review threshold (raw) | stopped per day (review or block) | recall | money caught | honest stopped per day |
|---|---|---|---|---|---|
| 1 | -0.56 | 254 | 0.9987 | 100.0000% | 0.0 |
| 5 | -0.56 | 254 | 0.9987 | 100.0000% | 0.0 |
| 20 | -0.56 | 254 | 0.9987 | 100.0000% | 0.0 |
| 50 | -0.56 | 254 | 0.9987 | 100.0000% | 0.0 |
| 200 | -0.56 | 254 | 0.9987 | 100.0000% | 0.0 |
| 1000 | -0.56 | 254 | 0.9987 | 100.0000% | 0.0 |

(blocking starts at or above the review threshold, -0.56)
| block precision target | block threshold (raw) | blocked per day | precision | recall | honest blocked |
|---|---|---|---|---|---|
| 0.9 | 3.52 | 254 | 1.0000 | 0.9987 | 0 |
| 0.95 | 3.52 | 254 | 1.0000 | 0.9987 | 0 |
| 0.99 | 3.52 | 254 | 1.0000 | 0.9987 | 0 |
| 0.999 | 3.52 | 254 | 1.0000 | 0.9987 | 0 |

Stability (review cost 20, block precision 0.999): chosen on one half, applied to the other
| chosen on | review | block | other half: recall | money caught | stopped per day | honest blocked |
|---|---|---|---|---|---|---|
| steps 401-475 | -0.51 | 3.62 | 1.0000 | 100.0000% | 240 | 0 |
| steps 476-550 | -1.29 | 3.52 | 0.9976 | 100.0000% | 268 | 0 |

**Reading.** On PaySim's validation window the review cost does not matter at all (the same
threshold from 1 to 1,000 GHS): fraud and honest transfers do not overlap. The middle of the gap
(-0.56) is the robust choice; thresholds chosen on either half and applied to the other lose
nothing (100% of fraud money caught, 0 honest blocked). Blocking starts at the lowest fraud
score (3.52). On validation the review band between them is empty: it is exactly the region the
model has not seen, which is where a person should decide. The test window, with 2.6 times the
fraud rate, shows whether anything lands there.
**Chosen: review from raw -0.56, block from raw 3.52 (computed by `fraud.policy` on validation).**

## 2026-12-02: the test window (steps 551 to 743), used once

- **Command.** `python scripts/evaluate.py`. The served model is built by `fraud.pipeline`:
  LightGBM on the training window; isotonic calibration and both thresholds from the validation
  window. Nothing was tuned on the test window before this run.

test: 82,221 transfers over 8.0 days, 2,148 fraud (2.61%) worth 3,321,969,136
served thresholds (raw): review -0.56, block 3.52

| model | test PR-AUC |
|---|---|
| no model (allow all) | 0.0261 |
| PaySim flag rule | 0.0307 |
| logistic regression | 0.9166 |
| LightGBM, deployable (served) | 0.9999 |
| LightGBM, with after-balances (not servable) | 1.0000 |

| decision | transfers | per day | fraud | honest | fraud money |
|---|---|---|---|---|---|
| allow | 80,084 | 9959 | 11 | 80,073 | 399,045 |
| review | 0 | 0 | 0 | 0 | 0 |
| block | 2,137 | 266 | 2,137 | 0 | 3,321,570,091 |

recall 0.9949, fraud money stopped 99.9880%, honest customers blocked 0
calibration on test: ECE 0.00012, mean probability 0.0260 against fraud rate 0.0261

**Reading.**
- The served model (decision-time features only) stops 99.49% of frauds and 99.988% of fraud
  money in a window it never saw, where fraud is 2.6 times as common as in validation, and
  blocks no honest customer. PaySim makes this easy: the simulator's fraud almost always
  drains the payer's balance.
- Of the 11 frauds allowed, 10 have amount 0 (a known PaySim quirk: "fraud" that moves no
  money, from accounts with balance 0). The one real miss took 399,045 from a balance of
  10,399,045 (3.8%) at 22:00, unlike PaySim's usual fraud.
- The review band (raw -0.56 to 3.52) stayed empty again: no test transfer scored in the gap the
  model never saw. With PaySim, the review queue only matters when the scorer fails.
- Calibration fitted on validation still holds on test despite the prior shift (ECE 0.00012;
  mean probability 0.0260 against a fraud rate of 0.0261), because nearly every score is
  close to 0 or 1.
- The after-balance model's 1.0000 would not survive production (experiment 2).

## 2026-12-02: reasons on the test window

- **Command.** The served model; TreeSHAP contributions from LightGBM (`pred_contrib`), first
  reason = largest positive contribution (`fraud.reasons.top`). Contributions plus bias equal
  the raw score exactly (tested).

**Blocked transfers (2,137, all fraud), first reason:**

| reason | transfers | share |
|---|---|---|
| empties the payer's account | 2,031 | 95.0% |
| amount | 55 | 2.6% |
| payer's balance before the transfer | 51 | 2.4% |

**The 1% of allowed honest transfers that scored highest (813), first reason:**

| reason | transfers | share |
|---|---|---|
| time of day | 308 | 37.9% |
| amount | 252 | 31.0% |
| payee's balance before the transfer | 219 | 26.9% |
| empties the payer's account | 27 | 3.3% |
| takes a large share of the payer's balance | 7 | 0.9% |

**Reading.** For 95% of blocked transfers the main reason is "empties the payer's account",
which is what an analyst would check first. Honest transfers that came closest are pushed up
by time of day, amount or the payee's balance: weaker signals, which is why they stayed allowed.

## 2026-12-02: experiment 6, drift alerts (PSI)

- **Command.** `python scripts/drift_check.py`. Reference: training steps 1 to 200. PSI of every
  deployable feature and of the served model's raw score, per 50-step window. Null windows:
  training steps 201 to 400 (nothing changed on purpose). Real windows: validation and test.
  Simulated: steps 351 to 400 with amounts multiplied (features recomputed) or the clock moved.
  Alert statistic: the largest PSI across features and score.

| window | rows | is_transfer | amount | payer_balance | payee_balance | amount_share | empties_payer | payee_empty | hour | raw score | max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| null 201-250 | 377,431 | 0.000 | 0.004 | 0.002 | 0.001 | 0.000 | 0.000 | 0.000 | 0.036 | 0.001 | 0.036 |
| null 251-300 | 357,785 | 0.000 | 0.019 | 0.002 | 0.001 | 0.002 | 0.000 | 0.000 | 0.062 | 0.003 | 0.062 |
| null 301-350 | 380,409 | 0.000 | 0.012 | 0.002 | 0.010 | 0.002 | 0.000 | 0.000 | 0.030 | 0.004 | 0.030 |
| null 351-400 | 368,583 | 0.000 | 0.003 | 0.002 | 0.006 | 0.001 | 0.000 | 0.001 | 0.029 | 0.001 | 0.029 |
| real 401-450 | 96,619 | 0.000 | 0.022 | 0.001 | 0.006 | 0.004 | 0.000 | 0.001 | 1.714 | 0.038 | 1.714 |
| real 451-500 | 19,624 | 0.016 | 0.014 | 0.018 | 0.015 | 0.022 | 0.015 | 0.011 | 0.616 | 0.014 | 0.616 |
| real 501-550 | 42,409 | 0.007 | 0.008 | 0.007 | 0.008 | 0.008 | 0.007 | 0.004 | 0.739 | 0.012 | 0.739 |
| real 551-600 | 38,671 | 0.007 | 0.007 | 0.022 | 0.012 | 0.024 | 0.015 | 0.009 | 0.271 | 0.013 | 0.271 |
| real 601-650 | 9,265 | 0.012 | 0.013 | 0.060 | 0.033 | 0.089 | 0.034 | 0.035 | 0.243 | 0.050 | 0.243 |
| real 651-700 | 29,068 | 0.014 | 0.001 | 0.019 | 0.010 | 0.021 | 0.017 | 0.012 | 0.750 | 0.015 | 0.750 |
| real 701-743 | 5,217 | 0.002 | 0.006 | 0.649 | 0.232 | 0.732 | 0.527 | 0.189 | 1.086 | 0.201 | 1.086 |
| sim amounts x1.05 | 368,583 | 0.000 | 0.003 | 0.002 | 0.006 | 0.001 | 0.000 | 0.001 | 0.029 | 0.001 | 0.029 |
| sim amounts x1.1 | 368,583 | 0.000 | 0.007 | 0.002 | 0.006 | 0.002 | 0.001 | 0.001 | 0.029 | 0.002 | 0.029 |
| sim amounts x1.25 | 368,583 | 0.000 | 0.043 | 0.002 | 0.006 | 0.007 | 0.002 | 0.001 | 0.029 | 0.007 | 0.043 |
| sim amounts x1.5 | 368,583 | 0.000 | 0.150 | 0.002 | 0.006 | 0.020 | 0.004 | 0.001 | 0.029 | 0.025 | 0.150 |
| sim clock +1 h | 368,583 | 0.000 | 0.003 | 0.002 | 0.006 | 0.001 | 0.000 | 0.001 | 0.153 | 0.003 | 0.153 |
| sim clock +3 h | 368,583 | 0.000 | 0.003 | 0.002 | 0.006 | 0.001 | 0.000 | 0.001 | 0.745 | 0.120 | 0.745 |

| alert level | null windows alerting (false alarms) | real windows alerting | simulated shifts caught |
|---|---|---|---|
| 0.05 | 1 of 4 | 7 of 7 | 3 of 6 |
| 0.1 | 0 of 4 | 7 of 7 | 3 of 6 |
| 0.2 | 0 of 4 | 7 of 7 | 1 of 6 |
| 0.25 | 0 of 4 | 6 of 7 | 1 of 6 |
| 0.5 | 0 of 4 | 5 of 7 | 1 of 6 |

**Reading.**
- Inside the training period the largest PSI is 0.062 (the hour, day to day). Every later window
  is above 0.24, mostly in the hour: PaySim's later days have a different daily shape. The last
  window (701 to 743) has also moved in balances (PSI 0.65 to 0.73).
- **Chosen alert level: 0.1**, above the largest null value (0.062): no false alarm on the null
  windows, all 7 real windows flagged. It happens to match the usual rule of thumb; here it is
  backed by the null distribution.
- Blind spot: amount inflation of 25% or less is not detected (amount PSI 0.043 at x1.25). Decile
  bins over amounts spanning six orders of magnitude are blunt for small scale changes. The
  model's score barely moves under inflation (score PSI 0.007 at x1.25), because its main
  signal, the share of the payer's balance, does not depend on scale.
- The score's own PSI stays below 0.05 in every window but the last: monitoring the score alone
  would miss the hour shifts the features show.

## 2026-12-02: the exported model

- **Command.** `python scripts/export.py`.
- **Bundle.** `lgbm-62498ddf5c`: 200 trees, 0.41 MB of JSON, largest leaf 6.38 (a test keeps it
  under 50). Thresholds (raw log-odds): review -0.555, block 3.523; the calibrated probability at
  the review threshold is 0.543.
- **Parity set.** 1,000 test-window transfers written as ledgr events (300 fraud, 600 random
  honest, the 100 honest transfers the model found most suspicious): decisions 701 allow,
  0 review, 299 block. A plain-Python walk of the exported trees matches LightGBM's raw score on
  all 1,000 within 1e-9, and features computed from the ledgr events equal those computed from
  PaySim's columns.

## 2026-12-02: experiment 7a, Rust against LightGBM (parity)

- **Command.** `cargo test -- --nocapture` in `scorer/` (tests/parity.rs), on the 1,000 cases of
  `model/parity.json`, from the ledgr events alone.

| quantity | cases | largest difference from Python and LightGBM |
|---|---|---|
| 8 features from the ledgr event | 1,000 | 0 (bit for bit) |
| raw score (sum of 200 trees) | 1,000 | 0 |
| calibrated probability | 1,000 | 0 |
| decision (allow, review, block) | 1,000 | all equal |
| TreeSHAP contributions (8 per case) | 1,000 | 0 |
| bias (expected raw score) | 1,000 | 0 |
| top three reasons | 1,000 | all equal |

**Reading.** Exact equality, not just closeness: the Rust code does the same floating-point
operations in the same order as LightGBM and NumPy. It took one fix to get there (serde_json's
default parser misread 48 feature values by one bit; `docs/LOG.md`). The deep plan's fallback
(simpler path attributions if TreeSHAP parity failed) was not needed.

## 2026-12-02: experiment 7b, scorer latency (first version)

- **Commands.** `cargo run --release --bin bench` in `scorer/` (in process, the 1,000 parity
  events x 20 rounds); then the release binary with `python scripts/http_bench.py` (keep-alive
  clients in threads, 16,000 requests in total). Laptop, 12 threads, scorer and client on the
  same machine; the Python client adds its own overhead to every request.

| step | p50 us | p95 us | p99 us | max us |
|---|---|---|---|---|
| features + raw score | 3.7 | 8.2 | 14.5 | 50.6 |
| TreeSHAP contributions | 1009.7 | 1081.6 | 1286.2 | 2542.7 |
| whole answer (features, score, SHAP, reasons) | 1005.8 | 1081.1 | 1267.8 | 2641.2 |

| clients | requests | requests/s | p50 ms | p95 ms | p99 ms | max ms |
| 1 | 16,000 | 796 | 1.22 | 1.59 | 2.12 | 4.24 |
| 8 | 16,000 | 2,351 | 2.95 | 6.65 | 8.05 | 11.45 |
| 32 | 16,000 | 2,571 | 12.30 | 19.25 | 22.30 | 34.29 |

**Reading.** The model itself is cheap: features and 200 trees in 3.7 us. TreeSHAP costs about
1 ms per event, 270 times more, and sets the throughput: about 2,600 requests/s whatever the
concurrency. Over HTTP the p95 is 1.6 ms for one client and 19 ms for 32 at once, inside the
50 ms target and the 200 ms ledgr allows. The SHAP code copies the path into a new vector at
every node it visits (thousands of allocations per event); that is the next thing to fix.

## 2026-12-02: experiment 7b again, TreeSHAP without an allocation per node

- **Change.** One buffer per event, each recursion level working in its own slice of it
  (LightGBM's layout), instead of a new vector at every node. Same arithmetic in the same
  order: the parity tests still show 0 difference from LightGBM. Trees: depth up to 15, mean
  8.5 (LightGBM grows leaf-wise, so 31 leaves can be deep; TreeSHAP's cost grows with depth
  squared).

| step | p50 us | p95 us | p99 us | max us |
|---|---|---|---|---|
| features + raw score | 3.0 | 5.7 | 10.1 | 44.2 |
| TreeSHAP contributions | 501.5 | 564.2 | 954.1 | 2179.1 |
| whole answer (features, score, SHAP, reasons) | 493.5 | 559.8 | 956.8 | 2420.6 |

| clients | requests | requests/s | p50 ms | p95 ms | p99 ms | max ms |
| 1 | 16,000 | 1,368 | 0.71 | 0.86 | 1.56 | 3.12 |
| 8 | 16,000 | 8,204 | 0.92 | 1.41 | 2.10 | 4.64 |
| 32 | 16,000 | 8,133 | 3.41 | 7.67 | 10.20 | 18.70 |

| clients | requests/s before | after | p95 ms before | after |
|---|---|---|---|---|
| 1 | 796 | 1,368 | 1.59 | 0.86 |
| 8 | 2,351 | 8,204 | 6.65 | 1.41 |
| 32 | 2,571 | 8,133 | 19.25 | 7.67 |

**Reading.** In process, TreeSHAP went from 1,010 to 494 us (2 times). Over HTTP with several
clients the gain is 3.2 times: thousands of small allocations per request from many threads
were also contending in the allocator. The p95 for 32 concurrent clients is 7.7 ms, against a
50 ms target and ledgr's 200 ms limit.

## 2026-12-02: experiment 7c, ledgr calling the scorer, end to end

- **Command.** `scripts/e2e_ledgr.sh ../ledgr 10000`: a fresh PostgreSQL (fsync on), ledgr's
  `serve` and `loadgen` (10,000 TRANSFERs between 1,000 funded users, 50 clients), first without
  a scorer, then with `-scorer-url` pointing at the release scorer. Then one transfer shaped like
  PaySim fraud: 250,000 GHS, the whole balance of a funded account, to a new empty account.
  Everything on this laptop.

| run | transfers/s | p50 ms | p95 ms | p99 ms | max ms | non-201 |
|---|---|---|---|---|---|---|
| ledgr alone | 5,418 | 8.2 | 14.3 | 20.7 | 45.7 | 0 |
| ledgr with the scorer | 3,630 | 13.3 | 19.2 | 25.2 | 43.8 | 0 |

- Scorer answers stored by ledgr: 11,000 allow (the 10,000 transfers and the 1,000 funding
  cash-ins); all 22,000 transfers across both runs posted.
- The draining transfer: ledgr status **rejected**, scorer decision block, score 1.0000, reasons
  "empties the payer's account", "takes a large share of the payer's balance", "payer's balance
  before the transfer". The victim's balance stayed 25,000,000 pesewas. `ledgr reconcile`: ok.

**Reading.** Scoring every transfer costs ledgr about 5 ms at p95 under this load (one extra
HTTP call, with TreeSHAP), well inside the 200 ms limit, and a third of its throughput on a
laptop where the database, ledgr, the scorer and the load generator all share 12 threads.
The interface works as agreed: an allow posts, a block is recorded as rejected and no money
moves. The first version of the script hung: a background server started inside `$(...)` kept
the capture pipe open (fixed by starting it outside).
