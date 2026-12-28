//! Experiment 7b: time to score one event inside the process, on the 1,000 parity events.
//! Run with `cargo run --release --bin bench`.

use std::time::Instant;

use momo_scorer::{event::Event, features, model::Bundle, score, shap};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    event: Event,
}
#[derive(Deserialize)]
struct Parity {
    cases: Vec<Case>,
}

fn percentiles(mut ns: Vec<u128>) -> String {
    ns.sort_unstable();
    let p = |q: f64| ns[((ns.len() - 1) as f64 * q) as usize] as f64 / 1000.0;
    format!(
        "| {:.1} | {:.1} | {:.1} | {:.1} |",
        p(0.5),
        p(0.95),
        p(0.99),
        p(1.0)
    )
}

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/");
    let b =
        Bundle::from_json(&std::fs::read_to_string(format!("{root}bundle.json")).unwrap()).unwrap();
    let p: Parity =
        serde_json::from_str(&std::fs::read_to_string(format!("{root}parity.json")).unwrap())
            .unwrap();
    let rounds = 20;
    let (mut raw_ns, mut shap_ns, mut full_ns) = (vec![], vec![], vec![]);
    let mut sink = 0.0;
    for _ in 0..rounds {
        for c in &p.cases {
            let t = Instant::now();
            let x = features::from_event(&c.event).unwrap();
            sink += b.raw(&x);
            raw_ns.push(t.elapsed().as_nanos());
            let t = Instant::now();
            sink += shap::contributions(&b, &x).1;
            shap_ns.push(t.elapsed().as_nanos());
            let t = Instant::now();
            sink += score::score(&b, &c.event).unwrap().score;
            full_ns.push(t.elapsed().as_nanos());
        }
    }
    println!(
        "{} events x {rounds} rounds, {} trees (checksum {sink:.3})",
        p.cases.len(),
        b.trees.len()
    );
    println!("| step | p50 us | p95 us | p99 us | max us |\n|---|---|---|---|---|");
    println!("| features + raw score {}", percentiles(raw_ns));
    println!("| TreeSHAP contributions {}", percentiles(shap_ns));
    println!(
        "| whole answer (features, score, SHAP, reasons) {}",
        percentiles(full_ns)
    );
}
