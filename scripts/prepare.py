"""Convert data/paysim.csv to data/paysim.parquet and print what is in each part of the split."""
import time
from pathlib import Path

from fraud import data

ROOT = Path(__file__).resolve().parent.parent


def main():
    csv, pq = ROOT / "data/paysim.csv", ROOT / "data/paysim.parquet"
    start = time.time()
    con = data.connect()
    n = data.prepare(csv, pq, con)
    print(f"{n:,} rows to {pq.name} in {time.time() - start:.1f} s, "
          f"{pq.stat().st_size / 1e6:.0f} MB (CSV {csv.stat().st_size / 1e6:.0f} MB)")
    print("| part | steps | rows (TRANSFER, CASH_OUT) | fraud | fraud rate |")
    print("|---|---|---|---|---|")
    for which in ("train", "val", "test"):
        lo, hi = getattr(data.Split(), which)
        rows, fraud = con.execute(f"SELECT count(*), sum(isFraud) FROM ({data.part(pq, which)})").fetchone()
        print(f"| {which} | {lo} to {hi} | {rows:,} | {fraud:,} | {100 * fraud / rows:.2f}% |")


if __name__ == "__main__":
    main()
