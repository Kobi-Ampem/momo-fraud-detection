# 0002: serve a model on decision-time features only

Date: 2 Dec 2026

## Context

PaySim records each transaction's balances before and after. Published PaySim models reach
near-perfect scores, mostly from the "after" balances. ledgr, the system this model serves,
sends balances before and after in its `transaction.created` event too, but its "after" is
always computed as before minus amount: the transfer has not happened yet.

## Options

1. Serve the model on all PaySim columns (best offline score).
2. Serve it on the decision-time features only: type, amount, both balances before, derived
   shares, hour.
3. Ask ledgr to send something else.

## Choice

Option 2. The after-balance model is kept as a reported comparison and never exported.

## Why

Experiment 2: the after-balance LightGBM scores PR-AUC 1.0000 on PaySim's validation window, and
flags 89.31% of honest transfers when given the same transfers as ledgr describes them. In
PaySim, "the books add up after the transfer" is true for 98.5% of fraud and 6% of honest
transfers: a quirk of the simulator, and a feature that is constant in production. The
decision-time model scores 0.9977 with nothing that production cannot supply.

Option 3 cannot help: no real system knows the "after" of a transfer it has not made.

## Trade-off accepted

A lower offline number than the famous PaySim results, stated next to the reason. The served
model's 0.998 is still high because PaySim's fraud always drains the payer's balance; real fraud
is less uniform, and the README says so.
