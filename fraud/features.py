"""Features, defined once here and once in the Rust scorer (scorer/src/features.rs).

DEPLOYABLE features use only what ledgr's transaction.created event gives at decision time:
the type, the amount, both balances before, and the time. AFTER_BALANCE features add PaySim's
after-balances, which leak the label (decision 0002) and which ledgr cannot supply honestly:
ledgr's "after" is always before minus amount.
"""
import numpy as np

DEPLOYABLE = [
    "is_transfer",    # 1 for TRANSFER, 0 for CASH_OUT
    "amount",
    "payer_balance",  # payer's balance before
    "payee_balance",  # payee's balance before
    "amount_share",   # amount / payer_balance; -1 when the payer's balance is 0 or less
    "empties_payer",  # 1 when the payer has money and the amount takes all of it
    "payee_empty",    # 1 when the payee's balance is exactly 0
    "hour",           # hour of day, 0 to 23 (PaySim: step mod 24; ledgr: created_at UTC)
]

AFTER_BALANCE = DEPLOYABLE + [
    "payer_after",
    "payee_after",
    "payer_error",    # payer_balance - amount - payer_after: 0 when PaySim's books add up
    "payee_error",    # payee_balance + amount - payee_after
]

COLUMNS = ["type", "amount", "oldbalanceOrg", "oldbalanceDest", "step", "newbalanceOrig",
           "newbalanceDest"]


def deployable(type_, amount, payer_balance, payee_balance, hour) -> np.ndarray:
    """Feature matrix (rows, 8) from arrays; the reference for the Rust implementation."""
    amount = np.asarray(amount, dtype=np.float64)
    payer = np.asarray(payer_balance, dtype=np.float64)
    payee = np.asarray(payee_balance, dtype=np.float64)
    has_money = payer > 0
    share = np.where(has_money, amount / np.where(has_money, payer, 1.0), -1.0)
    return np.column_stack([
        (np.asarray(type_) == "TRANSFER").astype(np.float64),
        amount,
        payer,
        payee,
        share,
        (has_money & (amount >= payer)).astype(np.float64),
        (payee == 0).astype(np.float64),
        np.asarray(hour, dtype=np.float64),
    ])


def from_paysim(cols: dict, names: list[str] = DEPLOYABLE) -> np.ndarray:
    """Feature matrix from PaySim columns (a dict of arrays, as DuckDB's fetchnumpy returns)."""
    x = deployable(cols["type"], cols["amount"], cols["oldbalanceOrg"], cols["oldbalanceDest"],
                   np.asarray(cols["step"]) % 24)
    if names == DEPLOYABLE:
        return x
    payer_after = np.asarray(cols["newbalanceOrig"], dtype=np.float64)
    payee_after = np.asarray(cols["newbalanceDest"], dtype=np.float64)
    amount = np.asarray(cols["amount"], dtype=np.float64)
    return np.column_stack([
        x,
        payer_after,
        payee_after,
        np.asarray(cols["oldbalanceOrg"]) - amount - payer_after,
        np.asarray(cols["oldbalanceDest"]) + amount - payee_after,
    ])


def from_event(event: dict) -> np.ndarray:
    """One feature row from a ledgr transaction.created event (amounts in pesewas, converted
    to cedis to match PaySim's units)."""
    hour = int(event["created_at"][11:13])
    return deployable([event["type"]], [event["amount_minor"] / 100],
                      [event["payer"]["balance_before_minor"] / 100],
                      [event["payee"]["balance_before_minor"] / 100], [hour])[0]
