#!/usr/bin/env python
"""Isolated Non-GAAP prototype verification against AVGO benchmark figures."""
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


bench = ng.compute_avgo_benchmark()
inputs = bench.get("inputs") or {}
print(f"[AVGO FY{bench.get('fiscal_year')}] benchmark")
print(f"  R&D={inputs.get('rnd')} SG&A={inputs.get('sga')} "
      f"opex={inputs.get('operating_expenses')} op_income={inputs.get('operating_income')} "
      f"pretax={inputs.get('pretax_income')} net_income={inputs.get('net_income')}")
_prototype_keys = (
    "operating_expenses_subtotal", "non_operating_total", "unusual_items",
    "normalized_ebitda", "normalized_net_income", "normalized_diluted_eps",
)
print("  prototype outputs:", {key: bench.get(key) for key in _prototype_keys})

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
other_opex = bench["benchmarks"].get("other_operating_expenses_implied")
check("operating_expenses_subtotal = R&D + SG&A + other opex = AVGO reported opex",
      ng.operating_expenses_subtotal(rnd, sga, other_opex) == 17_810_000_000.0
      and bench.get("operating_expenses_subtotal") == 17_810_000_000.0
      and other_opex == 2_622_000_000.0,
      str(bench.get("operating_expenses_subtotal")))
check("operating_expenses_subtotal returns None when no components disclosed",
      ng.operating_expenses_subtotal() is None)

check("non_operating_total = net investment/other - interest expense "
      "= AVGO pretax - operating income",
      bench.get("non_operating_total") == -2_755_000_000.0
      and bench["benchmarks"].get("pretax_minus_operating_income") == -2_755_000_000.0
      and ng.non_operating_total(455_000_000.0, interest_expense=3_210_000_000.0)
      == -2_755_000_000.0,
      str(bench.get("non_operating_total")))
check("non_operating_total returns None when nothing provided",
      ng.non_operating_total() is None)

check("unusual_items sums provided AVGO unusual/other-opex item",
      bench.get("unusual_items") == 2_622_000_000.0
      and ng.unusual_items([2_622_000_000.0]) == 2_622_000_000.0
      and ng.unusual_items([]) is None,
      str(bench.get("unusual_items")))

check("normalized_ebitda = operating income + D&A + unusual add-backs",
      bench.get("normalized_ebitda_before_unusual") == 34_259_000_000.0
      and bench.get("normalized_ebitda") == 36_881_000_000.0
      and ng.normalized_ebitda(25_484_000_000.0, 8_775_000_000.0)
      == 34_259_000_000.0
      and ng.normalized_ebitda(None, 8_775_000_000.0) is None,
      str(bench.get("normalized_ebitda")))

check("normalized_net_income = net income + unusual * (1 - 21% tax)",
      bench.get("normalized_net_income") == 25_197_380_000.0
      and ng.normalized_net_income(23_126_000_000.0, 2_622_000_000.0, 0.21)
      == 25_197_380_000.0
      and ng.normalized_net_income(None, 2_622_000_000.0) is None,
      str(bench.get("normalized_net_income")))

check("normalized_diluted_eps = normalized net income / diluted shares",
      bench.get("normalized_diluted_eps") is not None
      and abs(bench["normalized_diluted_eps"] - 5.192124459097466) < 1e-9
      and bench["normalized_diluted_eps"] * 4_853_000_000.0
      == bench["normalized_net_income"]
      and ng.normalized_diluted_eps(25_197_380_000.0, 0) is None,
      str(bench.get("normalized_diluted_eps")))

# Isolation guard: prototype must not be wired into production modules/UI.
core_sources = []
for rel in ("src/app.py", "src/calc_engine.py", "src/pdf_exporter.py",
            "src/ingestor.py", "src/canonical.py"):
    core_sources.append((ROOT / rel).read_text(encoding="utf-8"))
check("prototype module is isolated (not imported/wired into core or UI)",
      all("non_gaap_prototype" not in source for source in core_sources))

print("\n=== RESULT ===")
if failures:
    print(f"FAIL — {len(failures)} failed / {checks} checks")
    sys.exit(1)
print(f"PASS — {checks}/{checks} checks | AVGO benchmark + isolation")
