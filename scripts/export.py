"""Build the served model and write model/bundle.json and model/parity.json.

parity.json holds 1,000 test-window transfers written as ledgr transaction.created events,
with LightGBM's own raw score, TreeSHAP contributions, calibrated probability, decision and
reasons for each. The Rust scorer's tests must reproduce them from the bundle alone.
"""
import json
from pathlib import Path

import numpy as np

from fraud import bundle, calibration, data, features, pipeline, reasons

ROOT = Path(__file__).resolve().parent.parent


def event(row, i) -> dict:
    hour = int(row["step"]) % 24
    return {
        "event_id": f"00000000-0000-4000-8000-{i:012d}",
        "txn_id": f"00000000-0000-4000-9000-{i:012d}",
        "created_at": f"2026-12-21T{hour:02d}:30:00Z",
        "type": row["type"],
        "amount_minor": int(round(row["amount"] * 100)),
        "currency": "GHS",
        "payer": {"account_id": row["nameOrig"],
                  "balance_before_minor": int(round(row["oldbalanceOrg"] * 100)),
                  "balance_after_minor": int(round((row["oldbalanceOrg"] - row["amount"]) * 100))},
        "payee": {"account_id": row["nameDest"],
                  "balance_before_minor": int(round(row["oldbalanceDest"] * 100)),
                  "balance_after_minor": int(round((row["oldbalanceDest"] + row["amount"]) * 100))},
    }


def main():
    pq = ROOT / "data/paysim.parquet"
    m = pipeline.build(pq)
    b = bundle.build(m)
    bundle.save(b, ROOT / "model/bundle.json")

    con = data.connect()
    test = con.execute(f"SELECT * FROM ({data.part(pq, 'test')}) "
                       "ORDER BY step, nameOrig, nameDest, amount").fetchnumpy()
    is_fraud = np.asarray(test["isFraud"])
    rng = np.random.default_rng(7)
    fraud_rows = rng.choice(np.flatnonzero(is_fraud == 1), 300, replace=False)
    honest_rows = rng.choice(np.flatnonzero(is_fraud == 0), 600, replace=False)
    # The 100 honest transfers the model found most suspicious: the hardest cases.
    raw_all = m.raw(features.from_paysim(test))
    honest_idx = np.flatnonzero(is_fraud == 0)
    close = honest_idx[np.argsort(-raw_all[honest_idx])[:100]]
    picks = np.unique(np.r_[fraud_rows, honest_rows, close])

    cases = []
    for n, i in enumerate(picks):
        ev = event({k: v[i] for k, v in test.items()}, n)
        x = features.from_event(ev)[None, :]
        raw = float(m.raw(x)[0])
        contrib = reasons.contributions(m.booster, x)[0]
        p = float(calibration.apply(m.calib_x, m.calib_y, [raw])[0])
        cases.append({"event": ev, "features": x[0].tolist(), "raw": raw,
                      "contributions": contrib[:-1].tolist(), "bias": float(contrib[-1]),
                      "probability": p, "decision": str(m.decide(x)[0]),
                      "reasons": reasons.top(contrib), "is_fraud": int(is_fraud[i])})
    (ROOT / "model/parity.json").write_text(json.dumps({"model_version": b["model_version"], "cases": cases}))
    size = (ROOT / "model/bundle.json").stat().st_size
    print(f"bundle {b['model_version']}: {len(b['trees'])} trees, {size / 1e6:.2f} MB, "
          f"largest leaf {bundle.max_leaf(b):.2f}; thresholds {b['thresholds']}")
    print(f"parity: {len(cases)} cases, {sum(c['is_fraud'] for c in cases)} fraud; decisions "
          + str({d: sum(c['decision'] == d for c in cases) for d in ('allow', 'review', 'block')}))


if __name__ == "__main__":
    main()
