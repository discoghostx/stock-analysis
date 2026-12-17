#!/usr/bin/env python
"""Isolated Supplemental & Non-GAAP prototype verification (AVGO FY25 + null-safe edges)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import non_gaap_prototype as ng  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

failures: list[str] = []
checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global checks
    checks += 1
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f"  [{detail}]" if detail else ""))
        failures.append(name)


bench = ng.compute_avgo_benchmark(fiscal_year=2025)
inputs = bench.get("inputs") or {}
bm = bench.get("benchmarks") or {}
print(f"[AVGO FY{bench.get('fiscal_year')}] benchmark")
print(f"  R&D={inputs.get('rnd')} SG&A={inputs.get('sga')} "
      f"opex={inputs.get('operating_expenses')} op_income={inputs.get('operating_income')} "
      f"pretax={inputs.get('pretax_income')} net_income={inputs.get('net_income')}")
_prototype_keys = (
    "operating_expenses_subtotal", "non_operating_total", "unusual_items",
    "supplemental_ebit", "normalized_ebitda", "normalized_net_income",
    "normalized_diluted_eps",
)
print("  prototype outputs:", {key: bench.get(key) for key in _prototype_keys})
print(f"  irregular_items={bm.get('irregular_operating_items')} "
      f"other_opex_total={bm.get('other_operating_expenses_total')}")

check("AVGO benchmark loads FY2025 canonical inputs",
      bench.get("fiscal_year") == 2025
      and inputs.get("revenue") == 63_887_000_000.0
      and inputs.get("operating_expenses") == 17_810_000_000.0
      and inputs.get("operating_income") == 25_484_000_000.0
      and inputs.get("pretax_income") == 22_729_000_000.0
      and inputs.get("net_income") == 23_126_000_000.0,
      str(bench.get("fiscal_year")))

rnd = inputs.get("rnd")
sga = inputs.get("sga")
other_opex = bm.get("other_operating_expenses_total")
irregular = bm.get("irregular_operating_items")
check("operating_expenses_subtotal excludes irregular items -> AVGO FY25 17.220B",
      bench.get("operating_expenses_subtotal") == 17_220_000_000.0
      and ng.operating_expenses_subtotal(
          rnd, sga, other_opex, unusual_items=irregular
      ) == 17_220_000_000.0
      and irregular == 590_000_000.0
      and other_opex == 2_622_000_000.0,
      str(bench.get("operating_expenses_subtotal")))
check("operating_expenses_subtotal null-safe: absent irregular=0, missing base=None",
      ng.operating_expenses_subtotal(100, 50, 25) == 175.0
      and ng.operating_expenses_subtotal(
          100, 50, 25, unusual_items=None
      ) == 175.0
      and ng.operating_expenses_subtotal(
          100, 50, 25, unusual_items=10
      ) == 165.0
      and ng.operating_expenses_subtotal(rnd=100, sga=50) is None
      and ng.operating_expenses_subtotal() is None)

check("non_operating_total includes reclassified irregular items -> AVGO FY25 -3.345B",
      bench.get("non_operating_total") == -3_345_000_000.0
      and ng.non_operating_total(
          net_investment_other_non_op=455_000_000.0,
          interest_expense=3_210_000_000.0,
          unusual_items=590_000_000.0,
      ) == -3_345_000_000.0
      and bm.get("pretax_minus_operating_income") == -2_755_000_000.0,
      str(bench.get("non_operating_total")))
check("non_operating_total null-safe: absent irregular=0, missing core=None",
      ng.non_operating_total(
          net_investment_other_non_op=500_000_000.0,
          interest_expense=200_000_000.0,
      ) == 300_000_000.0
      and ng.non_operating_total(
          net_investment_other_non_op=500_000_000.0,
          interest_expense=200_000_000.0,
          unusual_items=400_000_000.0,
      ) == -100_000_000.0
      and ng.non_operating_total(unusual_items=400_000_000.0) is None
      and ng.non_operating_total() is None)

check("unusual_items totals irregular items; absent -> 0 (null-safe)",
      bench.get("unusual_items") == 590_000_000.0
      and ng.unusual_items([590_000_000.0]) == 590_000_000.0
      and ng.unusual_items([]) == 0.0
      and ng.unusual_items(None) == 0.0
      and ng.unusual_items(None, restructuring=7.0) == 7.0,
      str(bench.get("unusual_items")))

check("supplemental_ebit consistent with reclassification (AVGO FY25 ~26.080B)",
      bench.get("supplemental_ebit") is not None
      and abs(bench["supplemental_ebit"] - 26_074_000_000.0) < 1e-6
      and abs(bench["supplemental_ebit"] - 26_080_000_000.0) <= 10_000_000.0
      and ng.supplemental_ebit(
          operating_income=25_484_000_000.0, unusual_items=590_000_000.0
      ) == 26_074_000_000.0
      and ng.supplemental_ebit(operating_income=100.0) == 100.0
      and ng.supplemental_ebit(operating_income=None) is None,
      str(bench.get("supplemental_ebit")))

check("normalized_ebitda conservative: only irregular add-back, no routine amortization",
      bench.get("normalized_ebitda_before_unusual") == 34_259_000_000.0
      and bench.get("normalized_ebitda") == 34_849_000_000.0
      and ng.normalized_ebitda(25_484_000_000.0, 8_775_000_000.0)
      == 34_259_000_000.0
      and ng.normalized_ebitda(
          25_484_000_000.0, 8_775_000_000.0, unusual_items=590_000_000.0
      ) == 34_849_000_000.0
      and ng.normalized_ebitda(None, 8_775_000_000.0) is None
      and ng.normalized_ebitda(25_484_000_000.0, None) is None,
      str(bench.get("normalized_ebitda")))

check("normalized_net_income unchanged conservative formula + null-safe",
      bench.get("normalized_net_income") == 23_592_100_000.0
      and ng.normalized_net_income(23_126_000_000.0, 590_000_000.0, 0.21)
      == 23_592_100_000.0
      and ng.normalized_net_income(100.0) == 100.0
      and ng.normalized_net_income(None, 590_000_000.0) is None)

check("normalized_diluted_eps unchanged formula + null-safe",
      bench.get("normalized_diluted_eps") is not None
      and abs(bench["normalized_diluted_eps"] - 4.86134349886668) < 1e-9
      and bench["normalized_diluted_eps"] * 4_853_000_000.0
      == bench["normalized_net_income"]
      and ng.normalized_diluted_eps(23_592_100_000.0, 10.0) == 2_359_210_000.0
      and ng.normalized_diluted_eps(23_592_100_000.0, 0) is None
      and ng.normalized_diluted_eps(None, 10.0) is None,
      str(bench.get("normalized_diluted_eps")))

# Isolation guard: prototype is display-only in app UI; never wired to valuation/core.
core_sources = []
for rel in ("src/calc_engine.py", "src/ingestor.py", "src/canonical.py",
            "src/pdf_exporter.py"):
    core_sources.append((ROOT / rel).read_text(encoding="utf-8"))
app_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
check("prototype isolated from core valuation/SEC (app UI display-only)",
      all("non_gaap_prototype" not in source for source in core_sources)
      and "from src import non_gaap_prototype" in app_source
      and "render_supplemental_non_gaap" in app_source
      and "ข้อมูลเสริมและตัวเลขปรับปรุง (Supplemental & Non-GAAP)" in app_source)

print("\n=== RESULT ===")
if failures:
    print(f"FAIL — {len(failures)} failed / {checks} checks")
    sys.exit(1)
print(f"PASS — {checks}/{checks} checks | AVGO benchmark + null-safe + isolation")
