//! TreeSHAP: each feature's exact Shapley contribution to a tree ensemble's raw score
//! (Lundberg, Erion and Lee, 2018, Algorithm 2), following LightGBM's implementation
//! (src/io/tree.cpp) so the numbers match `predict(pred_contrib=True)`.
//!
//! A contribution answers: averaged over every order in which the features could be revealed,
//! how much did learning this feature move the prediction? Paths are weighted by how many
//! training rows went each way at a split (`count`), which stands in for "the feature is
//! unknown". Contributions plus the bias (the expected raw score) sum to the raw score.

use crate::model::{Bundle, Tree};

#[derive(Clone, Copy)]
struct PathElement {
    feature: i32,
    zero_fraction: f64,
    one_fraction: f64,
    pweight: f64,
}

fn extend(path: &mut Vec<PathElement>, zero_fraction: f64, one_fraction: f64, feature: i32) {
    let d = path.len();
    path.push(PathElement {
        feature,
        zero_fraction,
        one_fraction,
        pweight: if d == 0 { 1.0 } else { 0.0 },
    });
    for i in (0..d).rev() {
        path[i + 1].pweight += one_fraction * path[i].pweight * (i + 1) as f64 / (d + 1) as f64;
        path[i].pweight = zero_fraction * path[i].pweight * (d - i) as f64 / (d + 1) as f64;
    }
}

fn unwind(path: &mut Vec<PathElement>, index: usize) {
    let d = path.len() - 1;
    let (one, zero) = (path[index].one_fraction, path[index].zero_fraction);
    let mut next_one_portion = path[d].pweight;
    for i in (0..d).rev() {
        if one != 0.0 {
            let tmp = path[i].pweight;
            path[i].pweight = next_one_portion * (d + 1) as f64 / ((i + 1) as f64 * one);
            next_one_portion = tmp - path[i].pweight * zero * (d - i) as f64 / (d + 1) as f64;
        } else {
            path[i].pweight = (path[i].pweight * (d + 1) as f64) / (zero * (d - i) as f64);
        }
    }
    for i in index..d {
        path[i].feature = path[i + 1].feature;
        path[i].zero_fraction = path[i + 1].zero_fraction;
        path[i].one_fraction = path[i + 1].one_fraction;
    }
    path.pop();
}

fn unwound_sum(path: &[PathElement], index: usize) -> f64 {
    let d = path.len() - 1;
    let (one, zero) = (path[index].one_fraction, path[index].zero_fraction);
    let mut next_one_portion = path[d].pweight;
    let mut total = 0.0;
    for i in (0..d).rev() {
        if one != 0.0 {
            let tmp = next_one_portion * (d + 1) as f64 / ((i + 1) as f64 * one);
            total += tmp;
            next_one_portion = path[i].pweight - tmp * zero * ((d - i) as f64 / (d + 1) as f64);
        } else if zero != 0.0 {
            total += (path[i].pweight / zero) / ((d - i) as f64 / (d + 1) as f64);
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn recurse(
    tree: &Tree,
    x: &[f64; 8],
    phi: &mut [f64; 8],
    node: usize,
    parent: &[PathElement],
    zero_fraction: f64,
    one_fraction: f64,
    feature: i32,
) {
    let mut path = parent.to_vec();
    extend(&mut path, zero_fraction, one_fraction, feature);
    if tree.left[node] < 0 {
        for i in 1..path.len() {
            let w = unwound_sum(&path, i);
            let el = path[i];
            phi[el.feature as usize] += w * (el.one_fraction - el.zero_fraction) * tree.value[node];
        }
        return;
    }
    let f = tree.feature[node];
    let (l, r) = (tree.left[node] as usize, tree.right[node] as usize);
    let (hot, cold) = if x[f as usize] <= tree.threshold[node] {
        (l, r)
    } else {
        (r, l)
    };
    let w = tree.count[node];
    let (hot_zero, cold_zero) = (tree.count[hot] / w, tree.count[cold] / w);
    let (mut in_zero, mut in_one) = (1.0, 1.0);
    // A feature split on again further down: undo its earlier split, so it counts once.
    if let Some(k) = path.iter().position(|p| p.feature == f) {
        in_zero = path[k].zero_fraction;
        in_one = path[k].one_fraction;
        unwind(&mut path, k);
    }
    recurse(tree, x, phi, hot, &path, hot_zero * in_zero, in_one, f);
    recurse(tree, x, phi, cold, &path, cold_zero * in_zero, 0.0, f);
}

/// The expected raw score of one tree: its leaves weighted by training rows.
fn expected_value(tree: &Tree) -> f64 {
    let total = tree.count[0];
    (0..tree.left.len())
        .filter(|&i| tree.left[i] < 0)
        .map(|i| tree.count[i] / total * tree.value[i])
        .sum()
}

/// Per-feature contributions and the bias for one feature row.
pub fn contributions(b: &Bundle, x: &[f64; 8]) -> ([f64; 8], f64) {
    let mut phi = [0.0; 8];
    let mut bias = 0.0;
    for tree in &b.trees {
        bias += expected_value(tree);
        if tree.left[0] >= 0 {
            recurse(tree, x, &mut phi, 0, &[], 1.0, 1.0, -1);
        }
    }
    (phi, bias)
}

/// Reason texts for the k largest positive contributions, largest first; ties keep feature
/// order (as fraud/reasons.py).
pub fn top_reasons(b: &Bundle, phi: &[f64; 8], k: usize) -> Vec<String> {
    let mut idx: Vec<usize> = (0..phi.len()).collect();
    idx.sort_by(|&i, &j| phi[j].total_cmp(&phi[i]).then(i.cmp(&j)));
    idx.into_iter()
        .take(k)
        .filter(|&i| phi[i] > 0.0)
        .map(|i| b.reasons[crate::features::NAMES[i]].clone())
        .collect()
}
