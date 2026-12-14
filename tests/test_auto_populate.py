#!/usr/bin/env python
"""Unit tests for AUTO_SEC product/KPI population (no network calls)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import (  # noqa: E402
    get_connection,
    init_db,
    list_product_showcase,
    list_segment_kpis,
    upsert_product_showcase,
    upsert_revenue_segment,
    upsert_segment_kpi,
)
from src.ingestor import (  # noqa: E402
    auto_populate_product_showcase,
    auto_populate_segment_kpis,
    _infer_revenue_model,
)

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {label}")
    if not condition:
        failures.append(label)
        if detail:
            print(f"        {detail}")


def make_db() -> tuple[object, Path]:
    fd, raw = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    path = Path(raw)
    path.unlink(missing_ok=True)
    init_db(path)
    return get_connection(path), path


def seed_segment(conn, name: str = "Cloud Services", revenue: float = 100.0) -> None:
    upsert_revenue_segment(conn, {
        "ticker": "TEST", "fiscal_year": 2025, "period_end": "2025-12-31",
        "period_type": "FY", "dimension_type": "PRODUCT_SERVICE",
        "segment_name": name, "revenue": revenue,
    })
    conn.commit()


def main() -> int:
    print("\n=== AUTO_SEC population tests ===")
    conn, path = make_db()
    try:
        seed_segment(conn)
        text = (
            "Item 1. Business. Our Cloud Services segment provides subscription "
            "cloud software and recurring services to enterprise customers. "
            "Item 1A. Risk Factors. This is not product text."
        )
        stats = auto_populate_product_showcase("TEST", conn=conn, filing_text=text)
        cards = list_product_showcase(conn, "TEST")
        check("product auto: creates AUTO_SEC card", stats["created"] == 1 and len(cards) == 1,
              str(stats))
        check("product auto: linked segment + source",
              cards[0]["linked_segment_name"] == "Cloud Services"
              and cards[0]["source"] == "AUTO_SEC",
              str(cards[0]))
        check("product auto: revenue model + no copied filing description",
              cards[0]["revenue_model"] == "Subscription / SaaS"
              and cards[0]["description"] is None,
              str(cards[0]))

        # A user-edited card must never be overwritten by auto population.
        conn.execute("DELETE FROM product_showcase WHERE ticker='TEST'")
        upsert_product_showcase(conn, {
            "ticker": "TEST", "product_name": "My edited card",
            "linked_segment_name": "Cloud Services", "description": "manual",
            "source": "MANUAL",
        })
        conn.commit()
        stats = auto_populate_product_showcase("TEST", conn=conn, filing_text=text)
        cards = list_product_showcase(conn, "TEST")
        check("product auto: MANUAL card preserved",
              stats["skipped_manual"] == 1 and len(cards) == 1
              and cards[0]["description"] == "manual", str(stats))

        facts = pd.DataFrame([
            {"concept": "us-gaap:RevenueRemainingPerformanceObligation",
             "numeric_value": 123.0, "unit": "USD", "period_end": "2025-12-31",
             "fiscal_year": 2025, "fiscal_period": "FY"},
            {"concept": "us-gaap:NumberOfCustomers",
             "numeric_value": 42, "unit": "customer", "period_end": "2025-12-31",
             "fiscal_year": 2025, "fiscal_period": "FY"},
            {"concept": "us-gaap:OperatingLeaseWeightedAverageDiscountRatePercent",
             "numeric_value": 0.04, "unit": "number", "period_end": "2025-12-31",
             "fiscal_year": 2025, "fiscal_period": "FY"},
        ])
        stats = auto_populate_segment_kpis("TEST", conn=conn, facts_df=facts)
        kpis = list_segment_kpis(conn, "TEST")
        check("KPI auto: RPO + non-financial count only",
              stats["created"] == 2 and len(kpis) == 2
              and {row["kpi_name"] for row in kpis} ==
              {"Revenue Remaining Performance Obligation", "Number Of Customers"},
              str(kpis))
        check("KPI auto: source note/tag traceability",
              all(row["source"] == "AUTO_SEC" and "AUTO_SEC:us-gaap:" in row["source_note"]
                  for row in kpis), str(kpis))

        # Manual KPI must be skipped when auto key collides.
        conn.execute("DELETE FROM segment_kpis WHERE ticker='TEST'")
        upsert_segment_kpi(conn, {
            "ticker": "TEST", "segment_name": "Company-wide",
            "kpi_name": "Revenue Remaining Performance Obligation",
            "unit": "USD", "period_label": "FY2025", "kpi_value": 999.0,
            "source_note": "manual", "source": "MANUAL",
        })
        conn.commit()
        stats = auto_populate_segment_kpis("TEST", conn=conn, facts_df=facts)
        kpis = list_segment_kpis(conn, "TEST")
        check("KPI auto: MANUAL override preserved",
              stats["skipped_manual"] >= 1
              and any(row["source"] == "MANUAL" and row["kpi_value"] == 999.0
                      for row in kpis), str(stats))
        check("revenue_model keyword mapping",
              _infer_revenue_model("subscription SaaS") == "Subscription / SaaS"
              and _infer_revenue_model("cloud hosting") == "บริการ / Cloud"
              and _infer_revenue_model("license royalty") == "License / Royalty"
              and _infer_revenue_model("lease rent") == "ค่าเช่า (Lease)"
              and _infer_revenue_model("interest and fee income") == "ดอกเบี้ยและค่าธรรมเนียม"
              and _infer_revenue_model("semiconductor products") == "ขายสินค้า (Product)")
    finally:
        conn.close()
        path.unlink(missing_ok=True)

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)} ปัญหา")
        return 1
    print("PASS — AUTO_SEC product/KPI population")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
