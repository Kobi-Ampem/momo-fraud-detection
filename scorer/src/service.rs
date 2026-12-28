//! The HTTP service: `POST /v1/score` and `GET /healthz`.

use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::json;

use crate::{event::Event, model::Bundle, score};

/// Every valid event is far smaller.
const MAX_BODY: usize = 64 * 1024;

pub fn router(bundle: Arc<Bundle>) -> Router {
    Router::new()
        .route("/v1/score", post(score_handler))
        .route("/healthz", get(healthz))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(bundle)
}

fn error(status: StatusCode, message: String) -> Response {
    (status, Json(json!({ "error": message }))).into_response()
}

/// Malformed JSON is 400; a well-formed event the model cannot score is 422. ledgr treats any
/// non-200 answer as "scorer unavailable" and sends the transfer to review.
async fn score_handler(State(b): State<Arc<Bundle>>, body: Bytes) -> Response {
    let event: Event = match serde_json::from_slice(&body) {
        Ok(e) => e,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("malformed event: {e}")),
    };
    match score::score(&b, &event) {
        Ok(answer) => Json(answer).into_response(),
        Err(e) => error(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

async fn healthz(State(b): State<Arc<Bundle>>) -> Response {
    Json(json!({ "status": "ok", "model_version": b.model_version })).into_response()
}
