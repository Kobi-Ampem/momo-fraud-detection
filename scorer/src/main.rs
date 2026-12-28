//! momo-scorer: serves the fraud model to ledgr.
//!
//! SCORER_ADDR (default 127.0.0.1:8000) and SCORER_BUNDLE (default model/bundle.json).

use std::sync::Arc;

use momo_scorer::{model::Bundle, service};

#[tokio::main]
async fn main() {
    let addr = std::env::var("SCORER_ADDR").unwrap_or_else(|_| "127.0.0.1:8000".into());
    let path = std::env::var("SCORER_BUNDLE").unwrap_or_else(|_| "model/bundle.json".into());
    let json = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let bundle = Bundle::from_json(&json).unwrap_or_else(|e| fail(&e));
    eprintln!(
        "momo-scorer: model {} ({} trees) on {addr}",
        bundle.model_version,
        bundle.trees.len()
    );
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| fail(&format!("{addr}: {e}")));
    axum::serve(listener, service::router(Arc::new(bundle)))
        .with_graceful_shutdown(shutdown())
        .await
        .unwrap_or_else(|e| fail(&e.to_string()));
}

/// Finishes requests in flight on Ctrl-C or SIGTERM (what Docker and systemd send).
async fn shutdown() {
    let ctrl_c = tokio::signal::ctrl_c();
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("SIGTERM handler");
    tokio::select! {
        _ = ctrl_c => {},
        _ = term.recv() => {},
    }
    eprintln!("momo-scorer: shutting down");
}

fn fail(msg: &str) -> ! {
    eprintln!("momo-scorer: {msg}");
    std::process::exit(1)
}
