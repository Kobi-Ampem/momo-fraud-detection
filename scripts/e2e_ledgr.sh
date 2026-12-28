#!/usr/bin/env bash
# Experiment 7c: ledgr calling this scorer, end to end. Needs a ledgr checkout (Go) and
# PostgreSQL; starts its own throwaway database. Usage:
#   scripts/e2e_ledgr.sh ../ledgr [requests]
set -euo pipefail
LEDGR=$(cd "$1" && pwd); N=${2:-10000}
cd "$(dirname "$0")/.."
(cd scorer && cargo build -q --release)
(cd "$LEDGR" && go build -o bin/ ./cmd/...)
pgbin=$(ls -d /usr/lib/postgresql/*/bin | sort -V | tail -1)
dir=$(mktemp -d /tmp/e2e.XXXX)
cleanup() { kill ${SC:-} ${LG:-} 2>/dev/null || true; "$pgbin"/pg_ctl -D "$dir/data" -m fast -w stop >/dev/null 2>&1 || true; rm -rf "$dir"; }
trap cleanup EXIT
"$pgbin"/initdb -D "$dir/data" -U postgres --auth=trust --no-instructions >/dev/null
"$pgbin"/pg_ctl -D "$dir/data" -o "-k $dir -c listen_addresses= -c shared_buffers=128MB" -l "$dir/log" -w start >/dev/null
export LEDGR_DSN="host=$dir user=postgres dbname=postgres"
"$LEDGR"/bin/ledgr migrate >/dev/null
KEY=$("$LEDGR"/bin/ledgr create-client -name e2e | sed -n 's/.*shown once: //p')
SCORER_ADDR=127.0.0.1:18001 scorer/target/release/momo-scorer >/dev/null 2>&1 &
SC=$!
# The server is started outside any $(...): a background process holding the capture pipe
# would keep the substitution waiting forever.
serve() {  # $1: extra serve flags
  "$LEDGR"/bin/ledgr serve -addr 127.0.0.1:18101 -rate 1000000 -burst 1000000 $1 >/dev/null 2>&1 &
  LG=$!
  until curl -sf 127.0.0.1:18101/healthz >/dev/null; do sleep 0.1; done
}
load() { "$LEDGR"/bin/loadgen -url http://127.0.0.1:18101 -key "$KEY" -users 1000 -requests "$N" -workers 50 -json; }
psql() { "$pgbin"/psql "$LEDGR_DSN" -Atc "$1"; }
serve ''
echo "without scorer: $(load)"
kill $LG; wait $LG 2>/dev/null || true
serve '-scorer-url http://127.0.0.1:18001/v1/score'
echo "with scorer:    $(load)"
echo "statuses: $(psql "SELECT string_agg(status || ' ' || n, ', ') FROM (SELECT status, count(*) n FROM transactions GROUP BY status) s")"
echo "scorer answers: $(psql "SELECT string_agg(decision || ' ' || n, ', ') FROM (SELECT decision, count(*) n FROM transfer_scores GROUP BY decision) s")"
# One transfer shaped like PaySim fraud: empty a funded account into a new, empty one.
api() { curl -s -XPOST -H "Authorization: Bearer $KEY" -H "Idempotency-Key: $(cat /proc/sys/kernel/random/uuid)" "127.0.0.1:18101$1" -d "$2"; }
id() { sed -n 's/.*"id":"\([^"]*\)".*/\1/p'; }
float=$(api /v1/accounts '{"kind":"system"}' | id); victim=$(api /v1/accounts '{"kind":"user"}' | id); mule=$(api /v1/accounts '{"kind":"user"}' | id)
api /v1/transfers "{\"type\":\"CASH_IN\",\"payer_id\":\"$float\",\"payee_id\":\"$victim\",\"amount_minor\":25000000}" >/dev/null
echo "drain the account: $(api /v1/transfers "{\"type\":\"TRANSFER\",\"payer_id\":\"$victim\",\"payee_id\":\"$mule\",\"amount_minor\":25000000}" | sed -n 's/.*"status":"\([^"]*\)".*/\1/p')"
echo "its score: $(psql "SELECT decision || ' ' || round(score::numeric, 4) || ' ' || reasons::text FROM transfer_scores ORDER BY created_at DESC LIMIT 1")"
echo "victim balance: $(curl -s -H "Authorization: Bearer $KEY" 127.0.0.1:18101/v1/accounts/$victim | sed -n 's/.*"balance_minor":\([0-9-]*\).*/\1/p')"
kill -TERM $SC; wait $SC 2>/dev/null || true
echo "reconcile: $("$LEDGR"/bin/ledgr reconcile >/dev/null && echo ok || echo FAILED)"
