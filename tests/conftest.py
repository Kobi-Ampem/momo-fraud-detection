import csv
import random
from pathlib import Path

import pytest

HEADER = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
          "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]


def synthetic_rows(n: int = 3000, seed: int = 1, steps: int = 743):
    """PaySim-shaped rows. Fraud empties the payer into an empty account, at any hour; honest
    transfers take part of a balance, mostly in daytime. Only for tests: no real data."""
    rng = random.Random(seed)
    types = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
    for i in range(n):
        step = 1 + i * steps // n
        t = rng.choice(types)
        fraud = t in ("TRANSFER", "CASH_OUT") and rng.random() < 0.05
        old = round(rng.uniform(0, 200_000), 2)
        if fraud:
            amount, dest_old = old, 0.0
            step = step - step % 24 + rng.randrange(24)
        else:
            amount, dest_old = round(old * rng.uniform(0, 0.6), 2), round(rng.uniform(0, 1e6), 2)
            step = step - step % 24 + rng.randrange(8, 20)
        step = max(1, min(steps, step))
        yield [step, t, amount, f"C{i}", old, round(old - amount, 2), f"C{i + n}", dest_old,
               round(dest_old + amount, 2), int(fraud), 0]


@pytest.fixture
def paysim_csv(tmp_path: Path) -> Path:
    path = tmp_path / "paysim.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(synthetic_rows())
    return path
