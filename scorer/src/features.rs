//! The model's features, computed exactly as fraud/features.py does (`deployable`), so a score
//! here equals LightGBM's score in Python. Amounts arrive in pesewas and are converted to
//! cedis, PaySim's unit.

use crate::event::Event;

pub const NAMES: [&str; 8] = [
    "is_transfer",
    "amount",
    "payer_balance",
    "payee_balance",
    "amount_share",
    "empties_payer",
    "payee_empty",
    "hour",
];

pub fn from_event(e: &Event) -> Result<[f64; 8], String> {
    let amount = e.amount_minor as f64 / 100.0;
    let payer = e.payer.balance_before_minor as f64 / 100.0;
    let payee = e.payee.balance_before_minor as f64 / 100.0;
    let has_money = payer > 0.0;
    Ok([
        if e.kind == "TRANSFER" { 1.0 } else { 0.0 },
        amount,
        payer,
        payee,
        if has_money { amount / payer } else { -1.0 },
        if has_money && amount >= payer {
            1.0
        } else {
            0.0
        },
        if payee == 0.0 { 1.0 } else { 0.0 },
        f64::from(e.utc_hour()?),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::Party;

    pub(crate) fn event(kind: &str, amount: i64, payer: i64, payee: i64, at: &str) -> Event {
        let party = |b| Party {
            account_id: "a".into(),
            balance_before_minor: b,
            balance_after_minor: b,
        };
        Event {
            event_id: "e".into(),
            txn_id: "t".into(),
            created_at: at.into(),
            kind: kind.into(),
            amount_minor: amount,
            currency: "GHS".into(),
            payer: party(payer),
            payee: party(payee),
        }
    }

    #[test]
    fn matches_the_python_definitions() {
        // The same cases as tests/test_features.py, in pesewas.
        let f = |k, a, p, q, h: &str| from_event(&event(k, a, p, q, h)).unwrap();
        assert_eq!(
            f("TRANSFER", 10_000, 10_000, 0, "2026-12-02T03:00:00Z"),
            [1.0, 100.0, 100.0, 0.0, 1.0, 1.0, 1.0, 3.0]
        );
        assert_eq!(
            f("CASH_OUT", 5_000, 20_000, 3_000, "2026-12-02T14:00:00Z"),
            [0.0, 50.0, 200.0, 30.0, 0.25, 0.0, 0.0, 14.0]
        );
        assert_eq!(
            f("TRANSFER", 1_000, 0, 0, "2026-12-02T00:59:59.123Z")[4..6],
            [-1.0, 0.0]
        );
        assert_eq!(
            f("CASH_OUT", 0, -500, 100, "2026-12-02T23:00:00+00:00")[4..],
            [-1.0, 0.0, 0.0, 23.0]
        );
    }

    #[test]
    fn rejects_times_that_are_not_utc() {
        for at in [
            "2026-12-02T10:00:00+01:00",
            "2026-12-02 10:00:00Z",
            "yesterday",
            "2026-12-02T25:00:00Z",
            "",
        ] {
            assert!(from_event(&event("TRANSFER", 1, 1, 1, at)).is_err(), "{at}");
        }
    }
}
