"""Round 5.0 Step 5 driver — macro backfill → force re-ingest MUFG/TSM → ADR sync x5.

Run from repo root: python tools/run_round5_0_step5.py
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from src import ingestor  # noqa: E402

ADRS = ["ASML", "GFS", "MUFG", "NOK", "TSM"]


def section(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def main() -> int:
    section("1) backfill macro history 1y (parity cleared macro_rates)")
    macro = ingestor.backfill_macro_history(period="1y")
    print("macro:", {k: v for k, v in macro.items() if k != "rows"}, flush=True)

    section("2) force re-ingest MUFG")
    mufg = ingestor.pipeline_registry_sec("MUFG", force_refresh=True)
    print("MUFG:", {k: v for k, v in mufg.items() if k not in ("rows", "summary")}, flush=True)

    section("3) force re-ingest TSM")
    tsm = ingestor.pipeline_registry_sec("TSM", force_refresh=True)
    print("TSM:", {k: v for k, v in tsm.items() if k not in ("rows", "summary")}, flush=True)

    section("4) ADR sync x5 (H3 path + H4 GATE4)")
    for ticker in ADRS:
        r = ingestor.auto_sync_adr(ticker, force=True)
        print(
            f"{ticker}: ok={r.get('ok')} gate={r.get('gate')} updated={r.get('updated')} "
            f"rows={r.get('rows')} errors={r.get('errors')} remark={r.get('remark')}",
            flush=True,
        )
        time.sleep(0.5)

    section("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
