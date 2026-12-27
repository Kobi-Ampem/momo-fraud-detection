# 0001: split by time, and model only TRANSFER and CASH_OUT

Date: 2 Dec 2026

## Context

PaySim simulates 743 hours (steps) of mobile-money activity: 6.36 million rows, 8,213 of them
fraud. A model is trained on the past and used on the future; the evaluation has to reproduce
that.

## Options

1. **Random split** of rows into train and test (the common Kaggle approach).
2. **Split by account**, so no account appears on both sides.
3. **Split by time**: train on the earliest steps, choose thresholds on the next, test on the
   last.

And for scope: model all five transaction types, or only those with fraud.

## Choice

Time split: train steps 1 to 400, validation 401 to 550, test 551 to 743. Model only TRANSFER
and CASH_OUT; the scorer allows the other types with the reason "type not modelled".

## Why

- A random split lets the model learn from transactions after the ones it is tested on, and it
  hides the shift that matters most here: the fraud rate is 0.18% in training, 1.00% in
  validation and 2.61% in test (experiments/RESULTS.md). A deployed model meets exactly that
  kind of change.
- Account overlap is negligible in PaySim (most accounts appear once), so a split by account
  adds little on top of time.
- CASH_IN, PAYMENT and DEBIT contain no fraud at all in PaySim. A model would learn "these
  types are always honest", which is a property of the simulator, not of real fraud. Saying
  "not modelled" is more honest than a score near zero.

## Trade-off accepted

- The validation and test windows are small (158,652 and 82,221 rows) because volume collapses
  after step 400, but they hold 1,588 and 2,148 frauds, enough for stable PR-AUC.
- Anyone using the scorer for CASH_IN, PAYMENT or DEBIT gets no protection from it; the README
  and the reason text say so.
