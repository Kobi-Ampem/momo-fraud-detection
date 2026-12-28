//! The Rust scorer against LightGBM, on the 1,000 cases in model/parity.json.

use momo_scorer::{
    event::Event,
    features,
    model::{Bundle, Decision},
    shap,
};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Case {
    pub event: Event,
    pub features: Vec<f64>,
    pub raw: f64,
    pub probability: f64,
    pub decision: String,
    pub contributions: Vec<f64>,
    pub bias: f64,
    pub reasons: Vec<String>,
}

#[derive(Deserialize)]
pub struct Parity {
    pub cases: Vec<Case>,
}

pub fn bundle() -> Bundle {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/bundle.json");
    Bundle::from_json(&std::fs::read_to_string(path).expect("model/bundle.json")).unwrap()
}

pub fn parity() -> Parity {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/parity.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("model/parity.json")).unwrap()
}

#[test]
fn features_equal_pythons_bit_for_bit() {
    let p = parity();
    assert_eq!(p.cases.len(), 1000);
    for c in &p.cases {
        let got = features::from_event(&c.event).unwrap();
        assert_eq!(got.to_vec(), c.features, "txn {}", c.event.txn_id);
    }
}

#[test]
fn raw_scores_probabilities_and_decisions_match() {
    let b = bundle();
    let mut worst = 0.0f64;
    for c in &parity().cases {
        let x = features::from_event(&c.event).unwrap();
        let raw = b.raw(&x);
        worst = worst.max((raw - c.raw).abs());
        assert!(
            (raw - c.raw).abs() < 1e-9,
            "txn {}: {raw} against {}",
            c.event.txn_id,
            c.raw
        );
        assert_eq!(b.probability(raw), c.probability, "txn {}", c.event.txn_id);
        let want = match c.decision.as_str() {
            "allow" => Decision::Allow,
            "review" => Decision::Review,
            _ => Decision::Block,
        };
        assert_eq!(b.decide(raw), want);
    }
    println!("largest raw score difference from LightGBM: {worst:e}");
}

#[test]
fn treeshap_matches_lightgbm() {
    let b = bundle();
    let (mut worst_phi, mut worst_bias) = (0.0f64, 0.0f64);
    for c in &parity().cases {
        let x = features::from_event(&c.event).unwrap();
        let (phi, bias) = shap::contributions(&b, &x);
        worst_bias = worst_bias.max((bias - c.bias).abs());
        for (got, want) in phi.iter().zip(&c.contributions) {
            worst_phi = worst_phi.max((got - want).abs());
        }
        let sum: f64 = phi.iter().sum::<f64>() + bias;
        assert!(
            (sum - b.raw(&x)).abs() < 1e-9,
            "txn {}: contributions do not add up",
            c.event.txn_id
        );
        assert_eq!(
            shap::top_reasons(&b, &phi, 3),
            c.reasons,
            "txn {}",
            c.event.txn_id
        );
    }
    println!("largest contribution difference {worst_phi:e}, bias difference {worst_bias:e}");
    assert!(worst_phi < 1e-9 && worst_bias < 1e-9);
}
