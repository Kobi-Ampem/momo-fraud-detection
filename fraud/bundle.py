"""The model bundle the Rust scorer loads: model/bundle.json.

Trees are flattened from LightGBM's dump into arrays per tree. Node i of a tree is internal if
left[i] >= 0: go to left[i] when x[feature[i]] <= threshold[i], else right[i]. Leaves have
left[i] = right[i] = -1 and a value. count[i] is how many training rows reached the node
(TreeSHAP weighs paths by it). The raw score is the sum of the leaves reached, over all trees.

Only what the scorer needs is exported; the export refuses anything it does not handle
(categorical splits, missing-value routing), so the Rust side never meets it.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from fraud import features, reasons


def flatten(tree: dict) -> dict:
    out = {"feature": [], "threshold": [], "left": [], "right": [], "value": [], "count": []}

    def visit(node) -> int:
        i = len(out["feature"])
        for k in out:
            out[k].append(None)
        if "leaf_index" in node:
            out["feature"][i], out["threshold"][i] = -1, 0.0
            out["left"][i] = out["right"][i] = -1
            out["value"][i], out["count"][i] = node["leaf_value"], node["leaf_count"]
            return i
        if node["decision_type"] != "<=" or node["missing_type"] != "None":
            raise ValueError(f"unsupported split: {node['decision_type']} {node['missing_type']}")
        out["feature"][i], out["threshold"][i] = node["split_feature"], node["threshold"]
        out["value"][i], out["count"][i] = node["internal_value"], node["internal_count"]
        out["left"][i] = visit(node["left_child"])
        out["right"][i] = visit(node["right_child"])
        return i

    visit(tree)
    return out


def build(model, names=features.DEPLOYABLE) -> dict:
    """The bundle for a fraud.pipeline.Model."""
    dump = model.booster.dump_model()
    if dump["feature_names"] != list(names):
        raise ValueError(f"model features {dump['feature_names']} are not {names}")
    trees = [flatten(t["tree_structure"]) for t in dump["tree_info"]]
    digest = hashlib.sha256(json.dumps(trees, sort_keys=True).encode()).hexdigest()[:10]
    review_p = float(np.interp(model.review_raw, model.calib_x, model.calib_y))
    return {
        "model_version": f"lgbm-{digest}",
        "features": list(names),
        "scored_types": ["TRANSFER", "CASH_OUT"],
        "trees": trees,
        "calibration": {"x": model.calib_x.tolist(), "y": model.calib_y.tolist()},
        "thresholds": {"review_raw": model.review_raw, "block_raw": model.block_raw,
                       "review_probability": review_p},
        "reasons": {n: reasons.TEXT[n] for n in names},
    }


def save(bundle: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, separators=(",", ":")))


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def raw_score(bundle: dict, x) -> float:
    """Reference tree walk in plain Python (what the Rust scorer must reproduce)."""
    total = 0.0
    for t in bundle["trees"]:
        i = 0
        while t["left"][i] >= 0:
            i = t["left"][i] if x[t["feature"][i]] <= t["threshold"][i] else t["right"][i]
        total += t["value"][i]
    return total


def max_leaf(bundle: dict) -> float:
    return max(abs(v) for t in bundle["trees"] for v, l in zip(t["value"], t["left"]) if l < 0)
