//! One request: check the event, score it, and answer in the shape ledgr expects
//! (docs/INTERFACE.md in ledgr).

use serde::Serialize;

use crate::{event::Event, features, model::Bundle, shap};

const TYPES: [&str; 5] = ["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"];
pub const NOT_MODELLED: &str = "type not modelled: PaySim has no fraud of this type to learn from";

#[derive(Debug, Serialize, PartialEq)]
pub struct Answer {
    pub txn_id: String,
    /// Calibrated probability of fraud.
    pub score: f64,
    pub decision: &'static str,
    /// The probability at which transfers go to review.
    pub threshold: f64,
    pub model_version: String,
    pub reasons: Vec<String>,
}

/// Checks what the model relies on. ledgr never sends these mistakes; anything else that calls
/// the scorer might.
pub fn validate(e: &Event) -> Result<(), String> {
    if e.txn_id.is_empty() || e.txn_id.len() > 64 {
        return Err("txn_id must be 1 to 64 characters".into());
    }
    if !TYPES.contains(&e.kind.as_str()) {
        return Err(format!("unknown type {:?}", e.kind));
    }
    if e.currency != "GHS" {
        return Err(format!("currency {:?}: only GHS", e.currency));
    }
    // ledgr never sends 0, but PaySim has a few zero-amount records and scoring them is
    // harmless; a negative amount is always a mistake.
    if e.amount_minor < 0 {
        return Err("amount_minor must not be negative".into());
    }
    e.utc_hour()?;
    Ok(())
}

pub fn score(b: &Bundle, e: &Event) -> Result<Answer, String> {
    validate(e)?;
    let threshold = b.thresholds.review_probability;
    if !b.scored_types.contains(&e.kind) {
        return Ok(Answer {
            txn_id: e.txn_id.clone(),
            score: 0.0,
            decision: "allow",
            threshold,
            model_version: b.model_version.clone(),
            reasons: vec![NOT_MODELLED.into()],
        });
    }
    let x = features::from_event(e)?;
    let raw = b.raw(&x);
    let (phi, _) = shap::contributions(b, &x);
    Ok(Answer {
        txn_id: e.txn_id.clone(),
        score: b.probability(raw),
        decision: b.decide(raw).as_str(),
        threshold,
        model_version: b.model_version.clone(),
        reasons: shap::top_reasons(b, &phi, 3),
    })
}
