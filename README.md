# momo-fraud-detection

Fraud detection for mobile-money transfers. A LightGBM model trained in Python on PaySim
(6.4 million simulated mobile-money transactions), served by a Rust service that
[ledgr](https://github.com/Kobi-Ampem/ledgr) calls before moving any money. The service answers
allow, review or block, with a calibrated probability and the top three reasons, and its every
number is tested equal to LightGBM's.

Mobile-money fraud mostly moves a stolen balance out through a transfer or a cash-out. Blocking
too much hurts honest customers; blocking too little loses money. A fraud analyst needs a
score, a reason, and a queue sized to the team.

## Results

On the test window (the last 193 hours of PaySim, never used for any choice; 82,221 transfers,
2,148 fraud):

| Measure | Result |
|---|---|
| PR-AUC, served model (decision-time features) | 0.9999 (logistic regression 0.9166; PaySim's own rule 0.0307) |
| Fraud stopped | 99.49% of cases, 99.988% of the money |
| Honest customers blocked | 0 |
| Calibration (mean probability against fraud rate) | 0.0260 against 0.0261 |
| Rust against LightGBM, 1,000 held-out transfers | identical scores, probabilities, decisions, SHAP values and reasons |
| Scorer latency over HTTP, 32 concurrent clients | p95 7.7 ms, about 8,100 requests/s |
| Cost to ledgr of scoring every transfer (p95) | about 5 ms |

**Read these numbers with PaySim in mind.** PaySim is a simulation, and its fraud nearly always
drains the payer's whole balance, which makes it easy to recognise. Real fraud is less uniform;
these results say the pipeline works, not that real-world fraud is this easy.

Every run, failures included, is in [experiments/RESULTS.md](experiments/RESULTS.md); bugs and
failed ideas in [docs/LOG.md](docs/LOG.md).

## What the experiments decided

| Question | Answer | Where |
|---|---|---|
| How to split | by time: train hours 1 to 400, validate 401 to 550, test 551 to 743 | decision 0001 |
| Which types to model | TRANSFER and CASH_OUT (the only ones with fraud); others "not modelled" | decision 0001 |
| Use PaySim's after-balances? | no: that model flags 89% of honest transfers when fed ledgr's events | experiment 2, decision 0002 |
| LightGBM settings | L2 penalty 10; without it leaves reached 2.4 million and scores saturated | experiment 3a |
| Class weights or resampling | neither: no difference beyond noise here | experiment 3b |
| Thresholds | on the raw score, review at the middle of the gap between fraud and honest scores, block from the lowest fraud score | experiment 4 |
| Calibration | isotonic on the raw score; used for the reported probability, not for deciding | experiment 5 |
| Drift alert | PSI above 0.1 on any feature or the score | experiment 6 |
| Serving | Rust, own tree walk and TreeSHAP, proven equal to LightGBM | experiment 7, decision 0003 |

## Run it

```
pip install -e ".[dev]"
scripts/get_data.sh                 # PaySim from Kaggle (needs a Kaggle API token)
python scripts/prepare.py           # CSV to Parquet with DuckDB, about 2 s
python scripts/evaluate.py          # build the model, evaluate on the test window
python scripts/export.py            # write model/bundle.json and model/parity.json

cd scorer && cargo run --release    # serves model/bundle.json on 127.0.0.1:8000
```

The repository already contains the exported model, so the scorer runs without the data:

```
cd scorer && SCORER_BUNDLE=../model/bundle.json cargo run --release
curl -s -XPOST localhost:8000/v1/score -d @event.json
```

With ledgr: `ledgr serve -scorer-url http://127.0.0.1:8000/v1/score`, or
`scripts/e2e_ledgr.sh <path to ledgr>` for the whole end-to-end run.

## The scoring interface

ledgr's `transaction.created` event in, a decision out (the contract is ledgr's
`docs/INTERFACE.md`):

```json
{"txn_id": "9b1e...", "score": 1.0, "decision": "block", "threshold": 0.543,
 "model_version": "lgbm-62498ddf5c",
 "reasons": ["empties the payer's account", "takes a large share of the payer's balance",
             "payer's balance before the transfer"]}
```

Malformed JSON gets 400, an event the model cannot score 422; ledgr treats any non-200 as
"scorer unavailable" and holds the transfer for review. CASH_IN, PAYMENT and DEBIT are always
allowed with the reason "type not modelled": PaySim has no fraud of those types to learn from.

## Tests

25 Python tests (on synthetic data and the committed model, so they never need the 494 MB CSV)
and 14 Rust tests, including the parity tests that compare the Rust scorer with LightGBM on
1,000 held-out transfers. CI runs both, plus `cargo clippy` and `cargo fmt`.

## Limits, stated plainly

- PaySim is simulated, and its fraud has one dominant signature; real data would be harder.
- The validation and test windows are perfectly separable for this model, so the review band
  (between the two thresholds) never filled; it exists for what the model has not seen.
- The cost model (20 GHS per review) and the drift alert level come from stated assumptions
  and PaySim's own windows, not from a real fraud team.
- PSI misses amount inflation of 25% or less (experiment 6).
- The scorer explains with TreeSHAP, which costs about 0.5 ms per transfer, 170 times the score.

## Layout

```
fraud/          Python: data, features, models, calibration, policy, reasons, drift, export
scripts/        one script per step and experiment
model/          the exported model and the parity set (committed)
scorer/         Rust: event, features, model, TreeSHAP, scoring, HTTP service
tests/          pytest
experiments/    RESULTS.md
docs/           decisions, LOG.md
```

## Licence

MIT. PaySim: E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money
simulator for fraud detection", EMSS 2016; data on Kaggle (ealaxi/paysim1), CC BY-SA 4.0, not
included here.
