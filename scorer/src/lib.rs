//! Fraud scoring service for ledgr. It loads a LightGBM model exported by the Python side
//! (`model/bundle.json`) and reproduces its scores, TreeSHAP reasons and decisions exactly.

pub mod event;
pub mod features;
pub mod model;
pub mod score;
pub mod service;
pub mod shap;
