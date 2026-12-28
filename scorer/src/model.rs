//! The exported model (model/bundle.json): trees, calibration, thresholds and reason texts.

use serde::Deserialize;
use std::collections::HashMap;

use crate::features::NAMES;

/// One tree as flat arrays (see fraud/bundle.py). Node `i` is a leaf when `left[i] < 0`.
#[derive(Debug, Deserialize)]
pub struct Tree {
    pub feature: Vec<i32>,
    pub threshold: Vec<f64>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub value: Vec<f64>,
    pub count: Vec<f64>,
}

#[derive(Debug, Deserialize)]
pub struct Calibration {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

#[derive(Debug, Deserialize, Clone, Copy)]
pub struct Thresholds {
    pub review_raw: f64,
    pub block_raw: f64,
    pub review_probability: f64,
}

#[derive(Debug, Deserialize)]
pub struct Bundle {
    pub model_version: String,
    pub features: Vec<String>,
    pub scored_types: Vec<String>,
    pub trees: Vec<Tree>,
    pub calibration: Calibration,
    pub thresholds: Thresholds,
    pub reasons: HashMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Review,
    Block,
}

impl Decision {
    pub fn as_str(self) -> &'static str {
        match self {
            Decision::Allow => "allow",
            Decision::Review => "review",
            Decision::Block => "block",
        }
    }
}

impl Tree {
    /// The leaf a feature row reaches: left when x <= threshold, as LightGBM's "<=" splits.
    pub fn leaf(&self, x: &[f64; 8]) -> usize {
        let mut i = 0;
        while self.left[i] >= 0 {
            let f = self.feature[i] as usize;
            i = if x[f] <= self.threshold[i] {
                self.left[i]
            } else {
                self.right[i]
            } as usize;
        }
        i
    }
}

impl Bundle {
    /// Parses and checks a bundle: the feature list must be this build's, every tree must be
    /// well formed, and the calibration strictly increasing, so scoring can never index out of
    /// bounds or loop.
    pub fn from_json(json: &str) -> Result<Bundle, String> {
        let b: Bundle = serde_json::from_str(json).map_err(|e| format!("bundle: {e}"))?;
        if b.features != NAMES {
            return Err(format!(
                "bundle features {:?} are not {:?}",
                b.features, NAMES
            ));
        }
        for (t, tree) in b.trees.iter().enumerate() {
            let n = tree.feature.len();
            let lens = [
                tree.threshold.len(),
                tree.left.len(),
                tree.right.len(),
                tree.value.len(),
                tree.count.len(),
            ];
            if n == 0 || lens.iter().any(|&l| l != n) {
                return Err(format!("tree {t}: arrays of different lengths"));
            }
            for i in 0..n {
                let (l, r) = (tree.left[i], tree.right[i]);
                if l < 0 {
                    continue;
                }
                // Children come after their parent in the flattening, so walks always end.
                let ok = |c: i32| c as usize > i && (c as usize) < n;
                if !ok(l)
                    || !ok(r)
                    || tree.feature[i] < 0
                    || tree.feature[i] as usize >= NAMES.len()
                {
                    return Err(format!("tree {t}: node {i} is malformed"));
                }
            }
        }
        let c = &b.calibration;
        if c.x.is_empty() || c.x.len() != c.y.len() || c.x.windows(2).any(|w| w[0] >= w[1]) {
            return Err("calibration points must be strictly increasing".into());
        }
        if NAMES.iter().any(|n| !b.reasons.contains_key(*n)) {
            return Err("a feature has no reason text".into());
        }
        Ok(b)
    }

    /// Sum of the leaves reached: LightGBM's raw score (log-odds).
    pub fn raw(&self, x: &[f64; 8]) -> f64 {
        self.trees.iter().map(|t| t.value[t.leaf(x)]).sum()
    }

    /// Isotonic calibration, with numpy.interp's arithmetic so results match Python exactly.
    pub fn probability(&self, raw: f64) -> f64 {
        let (xs, ys) = (&self.calibration.x, &self.calibration.y);
        let last = xs.len() - 1;
        if raw <= xs[0] {
            return ys[0];
        }
        if raw >= xs[last] {
            return ys[last];
        }
        let j = xs.partition_point(|&v| v <= raw) - 1; // xs[j] <= raw < xs[j + 1]
        let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
        slope * (raw - xs[j]) + ys[j]
    }

    pub fn decide(&self, raw: f64) -> Decision {
        let t = self.thresholds;
        if raw >= t.block_raw {
            Decision::Block
        } else if raw >= t.review_raw {
            Decision::Review
        } else {
            Decision::Allow
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny(trees: &str, calib: &str) -> Result<Bundle, String> {
        let names = serde_json::to_string(&NAMES).unwrap();
        let reasons: HashMap<_, _> = NAMES
            .iter()
            .map(|n| (n.to_string(), n.to_string()))
            .collect();
        let reasons = serde_json::to_string(&reasons).unwrap();
        Bundle::from_json(&format!(
            r#"{{"model_version":"t","features":{names},"scored_types":["TRANSFER"],"trees":{trees},
            "calibration":{calib},"thresholds":{{"review_raw":0.0,"block_raw":2.0,"review_probability":0.5}},
            "reasons":{reasons}}}"#
        ))
    }

    // One split on amount (feature 1) at 10: left leaf -1, right leaf 3.
    const SPLIT: &str = r#"[{"feature":[1,-1,-1],"threshold":[10.0,0,0],"left":[1,-1,-1],"right":[2,-1,-1],"value":[0,-1.0,3.0],"count":[10,6,4]}]"#;
    const CALIB: &str = r#"{"x":[-1.0,1.0,3.0],"y":[0.0,0.5,1.0]}"#;

    #[test]
    fn walks_splits_with_less_or_equal() {
        let b = tiny(SPLIT, CALIB).unwrap();
        let x = |amount| [0.0, amount, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(b.raw(&x(10.0)), -1.0); // equal goes left
        assert_eq!(b.raw(&x(10.000001)), 3.0);
        assert_eq!(b.decide(-1.0), Decision::Allow);
        assert_eq!(b.decide(0.0), Decision::Review);
        assert_eq!(b.decide(2.0), Decision::Block);
    }

    #[test]
    fn calibration_interpolates_and_clips() {
        let b = tiny(SPLIT, CALIB).unwrap();
        assert_eq!(b.probability(-5.0), 0.0);
        assert_eq!(b.probability(0.0), 0.25);
        assert_eq!(b.probability(1.0), 0.5);
        assert_eq!(b.probability(2.0), 0.75);
        assert_eq!(b.probability(9.0), 1.0);
    }

    #[test]
    fn refuses_malformed_bundles() {
        let cycle = r#"[{"feature":[1,-1],"threshold":[1.0,0],"left":[0,-1],"right":[1,-1],"value":[0,1],"count":[1,1]}]"#;
        let short =
            r#"[{"feature":[1],"threshold":[],"left":[-1],"right":[-1],"value":[1],"count":[1]}]"#;
        let bad_feature = r#"[{"feature":[9,-1,-1],"threshold":[1,0,0],"left":[1,-1,-1],"right":[2,-1,-1],"value":[0,1,2],"count":[1,1,1]}]"#;
        for t in [cycle, short, bad_feature] {
            assert!(tiny(t, CALIB).is_err(), "{t}");
        }
        assert!(tiny(SPLIT, r#"{"x":[1.0,1.0],"y":[0.0,1.0]}"#).is_err());
    }
}
