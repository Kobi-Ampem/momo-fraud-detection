//! The HTTP layer, driven in-process (no network).

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use http_body_util::BodyExt;
use momo_scorer::{model::Bundle, service};
use serde_json::{Value, json};
use tower::ServiceExt;

fn bundle() -> Arc<Bundle> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/bundle.json");
    Arc::new(Bundle::from_json(&std::fs::read_to_string(path).unwrap()).unwrap())
}

async fn call(method: &str, uri: &str, body: String) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let resp = service::router(bundle()).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

/// The example from ledgr's docs/INTERFACE.md, made to look like PaySim fraud: it empties the
/// payer's account into an empty one.
fn event(kind: &str) -> Value {
    json!({
        "event_id": "4f0c0000-0000-4000-8000-000000000001",
        "txn_id": "9b1e0000-0000-4000-8000-000000000001",
        "created_at": "2026-12-02T10:41:30.335Z",
        "type": kind,
        "amount_minor": 30000000,
        "currency": "GHS",
        "payer": {"account_id": "a", "balance_before_minor": 30000000, "balance_after_minor": 0},
        "payee": {"account_id": "b", "balance_before_minor": 0, "balance_after_minor": 30000000}
    })
}

#[tokio::test]
async fn scores_the_interface_example() {
    let (status, v) = call("POST", "/v1/score", event("TRANSFER").to_string()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["txn_id"], "9b1e0000-0000-4000-8000-000000000001");
    assert_eq!(v["decision"], "block");
    let score = v["score"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&score) && score > 0.9);
    assert!(v["model_version"].as_str().unwrap().starts_with("lgbm-"));
    assert_eq!(v["reasons"][0], "empties the payer's account");
    assert!(v["reasons"].as_array().unwrap().len() <= 3);
}

#[tokio::test]
async fn extra_fields_are_ignored() {
    // docs/INTERFACE.md: new fields may be added and must be ignored by the other side.
    let mut e = event("CASH_OUT");
    e["channel"] = json!("ussd");
    let (status, _) = call("POST", "/v1/score", e.to_string()).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn errors() {
    assert_eq!(
        call("POST", "/v1/score", "{".into()).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call("POST", "/v1/score", json!({"txn_id": "x"}).to_string())
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    let (status, v) = call("POST", "/v1/score", event("GIFT").to_string()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(v["error"].as_str().unwrap().contains("GIFT"));
    let big = format!("{{\"pad\":\"{}\"}}", "x".repeat(70 * 1024));
    assert_eq!(
        call("POST", "/v1/score", big).await.0,
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        call("GET", "/v1/score", String::new()).await.0,
        StatusCode::METHOD_NOT_ALLOWED
    );
}

#[tokio::test]
async fn healthz_names_the_model() {
    let (status, v) = call("GET", "/healthz", String::new()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["status"], "ok");
    assert!(v["model_version"].as_str().unwrap().starts_with("lgbm-"));
}
