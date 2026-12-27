from fraud import data


def test_prepare_and_split(paysim_csv, tmp_path):
    pq = tmp_path / "paysim.parquet"
    assert data.prepare(paysim_csv, pq) == 3000
    con = data.connect()
    types = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM '{pq}'").fetchall()}
    assert types["amount"] == "DOUBLE" and types["isFraud"] == "TINYINT"
    parts = {}
    for which in ("train", "val", "test"):
        rows = con.execute(f"SELECT min(step), max(step), count(*), "
                           f"count(*) FILTER (WHERE type NOT IN ('TRANSFER', 'CASH_OUT')) "
                           f"FROM ({data.part(pq, which)})").fetchone()
        parts[which] = rows
        assert rows[3] == 0, "only scored types"
    # Time order: every training step comes before every validation step, and so on.
    assert parts["train"][1] < parts["val"][0] and parts["val"][1] < parts["test"][0]
    total_scored = con.execute(f"SELECT count(*) FROM '{pq}' WHERE type IN ('TRANSFER', 'CASH_OUT')").fetchone()[0]
    assert sum(p[2] for p in parts.values()) == total_scored
