//! The Rust scorer against LightGBM, on the 1,000 cases in model/parity.json.

use momo_scorer::{event::Event, features};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Case {
    pub event: Event,
    pub features: Vec<f64>,
}

#[derive(Deserialize)]
pub struct Parity {
    pub cases: Vec<Case>,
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
