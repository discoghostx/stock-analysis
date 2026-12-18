"""Regression: edgartools 6.6 period_of_report can raise TypeError on old filings."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import filing_text, ingestor  # noqa: E402


class _OldMalformedCoverFiling:
    """Mimics ISRG 10-K 0001035267-18-000013: homepage has no formGrouping."""

    accession_no = "0001035267-18-000013"
    form = "10-K"
    filing_date = date(2018, 2, 2)
    report_date = date(2017, 12, 31)

    @property
    def period_of_report(self):
        # edgar/attachments.py: `_, _, period = self.get_filing_dates()` where
        # get_filing_dates() returns None for this old cover page.
        raise TypeError("cannot unpack non-iterable NoneType object")


class _NoPeriodAtAllFiling:
    accession_no = "0000000000-00-000000"
    form = "6-K"
    filing_date = date(2020, 1, 2)

    @property
    def period_of_report(self):
        raise TypeError("cannot unpack non-iterable NoneType object")


def test_safe_period_helpers_fall_back_to_report_date():
    f = _OldMalformedCoverFiling()
    assert ingestor._safe_filing_attr(f, "period_of_report") is None
    assert ingestor._filing_period_end_date(f) == date(2017, 12, 31)
    assert ingestor._filing_filed_date(f) == date(2018, 2, 2)
    assert ingestor._filing_period_keys(f) == ["end:2017-12-31"]
    assert ingestor._filing_attr(f, "period_of_report", "report_date") == date(2017, 12, 31)


def test_extract_filing_facts_survives_period_property_typeerror():
    f = _OldMalformedCoverFiling()
    facts = ingestor._extract_filing_facts(
        f, "USD", local_index=-1, parse=False, ticker="ISRG"
    )
    assert facts.period_end == date(2017, 12, 31)
    assert facts.filed_date == date(2018, 2, 2)
    assert facts.status == "skipped"
    assert facts.error and "6-K HTML" in facts.error


def test_extract_filing_facts_handles_all_period_attrs_missing():
    f = _NoPeriodAtAllFiling()
    assert ingestor._filing_period_end_date(f) is None
    assert ingestor._filing_period_keys(f) == []
    facts = ingestor._extract_filing_facts(
        f, "USD", local_index=-1, parse=False, ticker="TEST"
    )
    # No period attrs at all: validate_filing_period_end falls back to filed_date
    # (existing PERIOD_END_CORRECTED_FROM_FILED_DATE behavior), but must not raise.
    assert facts.period_end == date(2020, 1, 2)
    assert facts.filed_date == date(2020, 1, 2)
    assert facts.status == "skipped"
    assert "PERIOD_END_CORRECTED_FROM_FILED_DATE" in facts.flags


def test_filing_text_and_sec_text_safe_period_access():
    f = _OldMalformedCoverFiling()
    assert filing_text._filing_field(f, "period_of_report", "report_date") == date(2017, 12, 31)
    # sec_text's local safe loop mirrors the same fallback order (no network).
    period_value = None
    for attr in ("period_of_report", "report_date", "period_end_date", "period_end"):
        try:
            candidate = getattr(f, attr, None)
        except Exception:
            candidate = None
        if candidate is not None and str(candidate).strip():
            period_value = candidate
            break
    assert period_value == date(2017, 12, 31)
