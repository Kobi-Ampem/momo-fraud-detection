import numpy as np
import pytest

from fraud import features


def test_deployable_values():
    x = features.deployable(
        ["TRANSFER", "CASH_OUT", "TRANSFER", "CASH_OUT"],
        [100.0, 50.0, 10.0, 0.0],
        [100.0, 200.0, 0.0, -5.0],
        [0.0, 30.0, 0.0, 1.0],
        [3, 14, 0, 23],
    )
    assert x.shape == (4, len(features.DEPLOYABLE))
    col = {n: x[:, i] for i, n in enumerate(features.DEPLOYABLE)}
    assert col["is_transfer"].tolist() == [1, 0, 1, 0]
    assert col["amount_share"].tolist() == [1.0, 0.25, -1.0, -1.0]  # no money: -1, no division
    assert col["empties_payer"].tolist() == [1, 0, 0, 0]            # an empty account cannot be emptied
    assert col["payee_empty"].tolist() == [1, 0, 1, 0]
    assert col["hour"].tolist() == [3, 14, 0, 23]


def test_after_balance_features():
    cols = {"type": np.array(["TRANSFER"]), "amount": np.array([100.0]),
            "oldbalanceOrg": np.array([100.0]), "oldbalanceDest": np.array([0.0]),
            "step": np.array([25]), "newbalanceOrig": np.array([0.0]),
            "newbalanceDest": np.array([0.0])}
    x = features.from_paysim(cols, features.AFTER_BALANCE)
    row = dict(zip(features.AFTER_BALANCE, x[0]))
    assert row["hour"] == 1
    assert row["payer_error"] == 0      # 100 - 100 - 0
    assert row["payee_error"] == 100    # 0 + 100 - 0: the money never shows up (PaySim quirk)


def test_from_event_matches_paysim_units():
    event = {"type": "CASH_OUT", "amount_minor": 125_000, "created_at": "2026-12-02T09:41:30Z",
             "payer": {"balance_before_minor": 500_000}, "payee": {"balance_before_minor": 0}}
    row = dict(zip(features.DEPLOYABLE, features.from_event(event)))
    assert row == pytest.approx({"is_transfer": 0, "amount": 1250, "payer_balance": 5000,
                                 "payee_balance": 0, "amount_share": 0.25, "empties_payer": 0,
                                 "payee_empty": 1, "hour": 9})
