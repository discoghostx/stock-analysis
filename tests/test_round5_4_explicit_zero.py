"""R5.4 — Explicit Zero (ingestor) — offline tests (no network)."""
from __future__ import annotations

from datetime import date as D

import pandas as pd
import pytest

from src import ingestor
from src.canonical import CanonicalFact, Company as CanonicalCompany


def _scan_df(rows):
    base = {
        "statement_type": "BalanceSheet",
        "numeric_value": 1.0,
        "period_instant": "2026-09-30",
        "concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "is_dimensioned": False,
        "fiscal_year": 2026,
        "fiscal_period": "Q3",
    }
    records = []
    for row in rows:
        rec = dict(base)
        rec.update(row)
        records.append(rec)
    return pd.DataFrame(records)


def _scan(df, xbrl=None):
    return ingestor._debt_concept_scan(
        df, xbrl, "10-Q", D(2026, 9, 30), D(2026, 11, 3), local_index=1,
    )


def _company(ticker="TEST", model="asset_light"):
    return CanonicalCompany(
        ticker=ticker, reporting_currency="USD", security_type="US",
        adr_ratio=1.0, capital_model=model, fiscal_year_end="12-31",
        accounting_standard="US_GAAP",
    )


def _zero_facts(canonical_facts=(), scans=(), model="asset_light",
                sic_code=None, sic_description=None):
    return ingestor._explicit_zero_debt_facts(
        model, _company(model=model), [], list(canonical_facts), list(scans),
        sic_code=sic_code, sic_description=sic_description,
    )


# ---------- concept scan ----------

def test_scan_no_debt_concepts():
    df = _scan_df([{}])
    scan = _scan(df)
    assert scan is not None
    assert scan["debt_hits"] == []
    assert scan["bs_fact_count"] == 1


def test_scan_asset_side_keywords_excluded():
    # MCD case: Notes+Loans+Receivable เป็นสินทรัพย์ — ห้ามนับเป็นหนี้
    df = _scan_df([
        {"concept": "us-gaap:AccountsNotesAndLoansReceivableNetCurrent"},
        {"concept": "us-gaap:AllowanceForCreditLosses"},
        {"concept": "us-gaap:DeferredIncomeTaxCredits"},
        {"concept": "us-gaap:LoansHeldForSale"},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []
    assert scan["ambiguous_hits"] == []


def test_scan_notes_payable_is_debt_but_ambiguous():
    # 'note' เดี่ยวถูกตัด — NotesPayable นับเป็นหนี้ แต่ไม่ระบุ Current/Noncurrent
    # → ambiguous → ป้องกันการเขียน 0 (conservative)
    df = _scan_df([{"concept": "us-gaap:NotesPayable"}])
    scan = _scan(df)
    assert "NotesPayable" in scan["debt_hits"]
    assert scan["ambiguous_hits"] == ["NotesPayable"]


def test_scan_debt_securities_investment_is_asset():
    # ACLS case: AvailableForSaleSecuritiesDebtSecuritiesNoncurrent = สินทรัพย์
    df = _scan_df([
        {"concept": "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesNoncurrent"},
        {"concept": "us-gaap:HeldToMaturityDebtSecuritiesNoncurrent"},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []


class _FakeStatement:
    def to_dataframe(self):
        return pd.DataFrame([["us-gaap_ShortTermBorrowings"],
                             ["us-gaap_AccountsPayableCurrent"]], columns=["label"])


class _FakeStatements:
    def balance_sheet(self):
        return _FakeStatement()


class _FakeXbrl:
    statements = _FakeStatements()


def test_scan_lease_concepts_do_not_block():
    # ACLS case: FinanceLeaseLiability (dimensioned) → lease_hits ไม่บล็อก
    df = _scan_df([
        {"concept": "us-gaap:FinanceLeaseLiabilityNoncurrent",
         "is_dimensioned": True},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []
    assert scan["dimensioned_hits"] == []
    assert scan["lease_hits"] == ["FinanceLeaseLiabilityNoncurrent"]


def test_scan_compound_debt_capital_lease_is_debt_not_lease():
    # compound tag ที่มี 'debt' ต้องเป็นหนี้ (เคยรั่วเข้า lease → false-zero ทั้งสองฝั่ง)
    df = _scan_df([{"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligations"}])
    scan = _scan(df)
    assert scan["lease_hits"] == []
    assert scan["debt_hits"] == ["LongTermDebtAndCapitalLeaseObligations"]
    assert scan["noncurrent_hits"] == ["LongTermDebtAndCapitalLeaseObligations"]
    facts = _zero_facts(scans=[scan])
    assert [f.line_item for f in facts] == ["short_term_debt"]


def test_scan_presentation_debt_row_without_fact_blocks():
    # MCD case: presentation มีแถว ShortTermBorrowings แต่ instance ไม่มีค่า
    df = _scan_df([{"concept": "us-gaap:LongTermDebtNoncurrent"}])
    scan = _scan(df, xbrl=_FakeXbrl())
    assert scan["unknown_debt_rows"] == ["us-gaap_ShortTermBorrowings"]
    facts = _zero_facts(scans=[scan])
    assert facts == []  # ห้ามเขียน 0 ทั้งสองฝั่ง


def test_scan_presentation_rows_with_facts_do_not_block():
    df = _scan_df([{"concept": "us-gaap:ShortTermBorrowings"},
                   {"concept": "us-gaap:LongTermDebtNoncurrent"}])
    scan = _scan(df, xbrl=_FakeXbrl())
    assert scan["unknown_debt_rows"] == []


def test_scan_current_and_noncurrent_classified():
    df = _scan_df([
        {"concept": "us-gaap:LongTermDebtNoncurrent"},
        {"concept": "us-gaap:LongTermDebtCurrent"},
    ])
    scan = _scan(df)
    assert set(scan["noncurrent_hits"]) == {"LongTermDebtNoncurrent"}
    assert set(scan["current_hits"]) == {"LongTermDebtCurrent"}


@pytest.mark.parametrize("concept,expected_side", [
    # IFRS: 'Noncurrent' อยู่กลางชื่อ — ต้องไม่หลุดไปฝั่ง noncurrent
    ("ifrs-full:CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings",
     "current_hits"),
    ("us-gaap:LongTermDebtCurrent", "current_hits"),
    ("us-gaap:LongTermDebtNoncurrent", "noncurrent_hits"),
    ("us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent", "current_hits"),
    ("us-gaap:CurrentPortionOfLongTermDebt", "current_hits"),
    ("us-gaap:DebtCurrent", "current_hits"),
])
def test_side_classification_tricky_tags(concept, expected_side):
    scan = _scan(_scan_df([{"concept": concept}]))
    local = concept.partition(":")[2]
    assert local in scan[expected_side]
    other = ("noncurrent_hits" if expected_side == "current_hits"
             else "current_hits")
    assert local not in scan[other]
    assert local not in scan["ambiguous_hits"]


def test_plain_longterm_debt_and_capital_lease_is_noncurrent():
    # plain tag = noncurrent ตาม us-gaap (พิสูจน์ R5.3 pairing: plain + Current
    # ≈ total) → zero เฉพาะฝั่ง short (ถ้า issuer ไม่มี tag หนี้ระยะสั้นเลย)
    scan = _scan(_scan_df([
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligations"},
    ]))
    assert scan["ambiguous_hits"] == []
    assert scan["noncurrent_hits"] == ["LongTermDebtAndCapitalLeaseObligations"]
    facts = _zero_facts(scans=[scan])
    assert [f.line_item for f in facts] == ["short_term_debt"]


def test_scan_crsp_longterm_debt_only_zeroes_short():
    # CRSP case: BS มีแค่ LongTermDebt (noncurrent จริง) + note attributes
    # ใน Disclosures (FaceAmount/FairValue/CarryingAmount — ไม่ใช่บรรทัด BS)
    # → short=0, long คงจริง
    df = _scan_df([
        {"concept": "us-gaap:LongTermDebt"},
        {"statement_type": "Disclosures",
         "concept": "us-gaap:DebtInstrumentFaceAmount"},
        {"statement_type": "Disclosures",
         "concept": "us-gaap:DebtInstrumentFairValue", "is_dimensioned": True},
        {"statement_type": "Disclosures",
         "concept": "us-gaap:DebtInstrumentCarryingAmount"},
        {"statement_type": "Disclosures",
         "concept": "us-gaap:BorrowingsUnderGuaranteedInvestmentAgreements"},
    ])
    scan = _scan(df)
    assert scan["noncurrent_hits"] == ["LongTermDebt"]
    assert scan["ambiguous_hits"] == []
    assert scan["dimensioned_hits"] == []
    real = CanonicalFact(
        ticker="TEST", filing_id=1, statement_type="BS",
        line_item="long_term_debt", period_type="I",
        period_end_date=D(2026, 9, 30), period_start_date=None,
        duration_days=None, fiscal_year=2026, fiscal_period="Q3",
        unit_basis="currency_amount", raw_value_local=586.9, value_local=586.9,
        de_cumulation="NONE", fx_to_usd=1.0, value_usd=586.9,
        reporting_currency="USD", source_taxonomy="us-gaap",
        source_tag="LongTermDebt",
    )
    facts = _zero_facts(canonical_facts=[real], scans=[scan])
    assert [f.line_item for f in facts] == ["short_term_debt"]


def test_scan_bhp_disclosures_borrowings_not_zeroed():
    # BHP case: borrowings เป็น instants ใต้ 'Disclosures' → ต้องเป็น hits
    # (OtherCurrentBorrowings... ขึ้นต้น 'other' → ambiguous → บล็อก)
    df = _scan_df([
        {"statement_type": "Disclosures",
         "concept": "ifrs-full:CurrentLoansReceivedAndCurrentPortionOfNoncurrentLoansReceived"},
        {"statement_type": "Disclosures",
         "concept": "ifrs-full:NoncurrentPortionOfNoncurrentLoansReceived"},
        {"statement_type": "Disclosures",
         "concept": "ifrs-full:OtherCurrentBorrowingsAndCurrentPortionOfOtherNoncurrentBorrowings"},
        {"statement_type": "BalanceSheet",
         "concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert scan["current_hits"] == [
        "CurrentLoansReceivedAndCurrentPortionOfNoncurrentLoansReceived"]
    assert scan["noncurrent_hits"] == ["NoncurrentPortionOfNoncurrentLoansReceived"]
    assert scan["ambiguous_hits"] == [
        "OtherCurrentBorrowingsAndCurrentPortionOfOtherNoncurrentBorrowings"]
    assert _zero_facts(scans=[scan]) == []


def test_scan_dei_cover_date_does_not_shift_anchor():
    df = _scan_df([
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
        {"concept": "us-gaap:EntityCommonStockSharesOutstanding",
         "period_instant": "2026-12-07"},
    ])
    scan = _scan(df)
    assert scan["period_end"].isoformat() == "2026-09-30"


def test_scan_dimensioned_debt_recorded():
    df = _scan_df([
        {"concept": "us-gaap:LongTermDebtNoncurrent", "is_dimensioned": True},
    ])
    scan = _scan(df)
    # มีเฉพาะแถว dim → ยังบล็อก (หนี้จริงใต้ dimension)
    assert scan["dimensioned_hits"] == ["LongTermDebtNoncurrent"]


def test_scan_dimensioned_variant_with_plain_row_does_not_block():
    # CRSP case: LongTermDebt มีทั้งแถวหลัก (ไม่ dim) และ breakdown (dim)
    # → dim ไม่บล็อก — noncurrent-only → zero เฉพาะ short
    df = _scan_df([
        {"concept": "us-gaap:LongTermDebt"},
        {"concept": "us-gaap:LongTermDebt", "is_dimensioned": True,
         "period_instant": "2026-03-16"},
    ])
    scan = _scan(df)
    assert scan["dimensioned_hits"] == []
    assert scan["noncurrent_hits"] == ["LongTermDebt"]
    assert [f.line_item for f in _zero_facts(scans=[scan])] == ["short_term_debt"]


def test_scan_qbts_purchase_agreement_adjustment_not_debt():
    # QUBT case: purchase-price adjustment (indebtedness) — ไม่ใช่บรรทัดหนี้
    df = _scan_df([
        {"concept": "qbt:LessAdjustmentsPerPurchaseAgreementForWorkingCapitalAndIndebtedness",
         "is_dimensioned": True},
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []
    assert scan["dimensioned_hits"] == []
    assert len(_zero_facts(scans=[scan])) == 2  # zeros ทั้งสองฝั่ง


def test_scan_pltr_facility_capacity_is_attribute():
    # PLTR case: LineOfCreditFacilityMaximumBorrowingCapacity = วงเงิน (attribute)
    # + DebtInstrumentCarryingAmount ใน note (Disclosures) — ไม่ใช่บรรทัดหนี้ BS
    df = _scan_df([
        {"concept": "us-gaap:LineOfCreditFacilityMaximumBorrowingCapacity",
         "is_dimensioned": True, "statement_type": "Disclosures"},
        {"concept": "us-gaap:DebtInstrumentCarryingAmount",
         "is_dimensioned": True, "statement_type": "Disclosures"},
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []
    assert scan["dimensioned_hits"] == []
    assert len(_zero_facts(scans=[scan])) == 2


def test_scan_acls_stock_repurchase_authorization_not_debt():
    # ACLS case: StockRepurchaseProgramAuthorizedAmount = authorization หุ้น
    df = _scan_df([
        {"concept": "us-gaap:StockRepurchaseProgramAuthorizedAmount1"},
        {"concept": "us-gaap:StockRepurchaseProgramRemainingAuthorizedRepurchaseAmount1"},
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []
    assert len(_zero_facts(scans=[scan])) == 2


def test_scan_presentation_abstract_labels_ignored():
    class _Stmt:
        def to_dataframe(self):
            return pd.DataFrame([
                ["us-gaap_InvestmentsDebtAndEquitySecuritiesAbstract"],
                ["us-gaap_ShortTermBorrowings"],
            ], columns=["label"])
    class _Stmts:
        def balance_sheet(self):
            return _Stmt()
    class _X:
        statements = _Stmts()
    df = _scan_df([{"concept": "us-gaap:LongTermDebtNoncurrent"}])
    scan = _scan(df, xbrl=_X())
    # abstract หายไป เหลือแค่ ShortTermBorrowings ที่ไม่มีค่า → block
    assert scan["unknown_debt_rows"] == ["us-gaap_ShortTermBorrowings"]


def test_mapping_disclosures_ifrs_loans_received_to_debt_items():
    # BHP case: IFRS LoansReceived ใต้ Disclosures → short/long_term_debt (BS)
    import pandas as pd
    from datetime import date as _D
    df = pd.DataFrame([
        {"concept": "ifrs-full:CurrentLoansReceivedAndCurrentPortionOfNoncurrentLoansReceived",
         "numeric_value": 890_000_000.0, "is_dimensioned": False,
         "statement_type": "Disclosures", "currency": "USD",
         "period_end": None, "period_instant": "2026-06-30",
         "period_start": None, "fiscal_year": 2026, "fiscal_period": "FY",
         "unit_ref": "USD"},
        {"concept": "ifrs-full:NoncurrentPortionOfNoncurrentLoansReceived",
         "numeric_value": 3_644_000_000.0, "is_dimensioned": False,
         "statement_type": "Disclosures", "currency": "USD",
         "period_end": None, "period_instant": "2026-06-30",
         "period_start": None, "fiscal_year": 2026, "fiscal_period": "FY",
         "unit_ref": "USD"},
    ])
    facts = ingestor._facts_from_dataframe(
        df, "USD", "20-F", "0001", _D(2026, 9, 1), 1, "BHP",
    )
    by_item = {f.line_item: f for f in facts}
    assert by_item["short_term_debt"].value == 890_000_000.0
    assert by_item["long_term_debt"].value == 3_644_000_000.0
    assert by_item["short_term_debt"].statement_type == "BS"
    assert by_item["long_term_debt"].statement_type == "BS"
    # lease ไม่ปนเข้า debt items
    assert not any(f.line_item in ("short_term_debt", "long_term_debt")
                   and f.source_tag in ("LeaseLiabilities", "CurrentLeaseLiabilities")
                   for f in facts)


def test_scan_empty_bs_returns_none():
    # IS rows เป็น flow จริง (period_instant ว่าง) → ไม่มี instants → None
    df = _scan_df([{"statement_type": "IncomeStatement",
                    "period_instant": None}])
    assert _scan(df) is None


def test_scan_no_bs_facts_returns_none():
    df = pd.DataFrame([{"statement_type": "CashFlowStatement",
                        "numeric_value": 1.0, "period_instant": None}])
    assert _scan(df) is None


# ---------- explicit zero facts ----------

def test_zero_facts_no_debt_writes_both_sides():
    scan = _scan(_scan_df([{}]))
    facts = _zero_facts(scans=[scan])
    assert {(f.line_item, f.period_end_date.isoformat(), f.value_usd)
            for f in facts} == {
        ("short_term_debt", "2026-09-30", 0.0),
        ("long_term_debt", "2026-09-30", 0.0),
    }
    for f in facts:
        assert f.source_tag == "EXPLICIT_ZERO"
        assert "NO_DEBT_CONCEPT_IN_BS" in f.quality_flags
        assert "CROSS_CHECK_WARNING" not in f.quality_flags


def test_zero_facts_only_current_debt_writes_long_only():
    scan = _scan(_scan_df([{"concept": "us-gaap:LongTermDebtCurrent"}]))
    facts = _zero_facts(scans=[scan])
    assert [f.line_item for f in facts] == ["long_term_debt"]


def test_zero_facts_only_noncurrent_debt_writes_short_only():
    scan = _scan(_scan_df([{"concept": "us-gaap:LongTermDebtNoncurrent"}]))
    facts = _zero_facts(scans=[scan])
    assert [f.line_item for f in facts] == ["short_term_debt"]


def test_zero_facts_ambiguous_debt_blocks_both():
    scan = _scan(_scan_df([{"concept": "us-gaap:Borrowings"}]))
    assert _zero_facts(scans=[scan]) == []


def test_zero_facts_dimensioned_debt_blocks_both():
    scan = _scan(_scan_df([
        {"concept": "us-gaap:LongTermDebtNoncurrent", "is_dimensioned": True},
    ]))
    assert _zero_facts(scans=[scan]) == []


def test_zero_facts_bank_skipped():
    scan = _scan(_scan_df([{}]))
    assert _zero_facts(scans=[scan], model="bank") == []


def test_zero_facts_bdc_skipped():
    scan = _scan(_scan_df([{}]))
    assert _zero_facts(scans=[scan], sic_code="6726") == []
    assert _zero_facts(
        scans=[scan],
        sic_description="Closed-End Management Investment Office",
    ) == []


def test_zero_facts_skip_existing_real_row():
    real = CanonicalFact(
        ticker="TEST", filing_id=1, statement_type="BS",
        line_item="short_term_debt", period_type="I",
        period_end_date=D(2026, 9, 30), period_start_date=None,
        duration_days=None, fiscal_year=2026, fiscal_period="Q3",
        unit_basis="currency_amount", raw_value_local=5.0, value_local=5.0,
        de_cumulation="NONE", fx_to_usd=1.0, value_usd=5.0,
        reporting_currency="USD", source_taxonomy="us-gaap",
        source_tag="ShortTermBorrowings",
    )
    scan = _scan(_scan_df([{}]))
    facts = _zero_facts(canonical_facts=[real], scans=[scan])
    assert [f.line_item for f in facts] == ["long_term_debt"]


def test_zero_facts_cross_check_warning():
    # residual = 1B − (600M + 100M) = 300M → >5% และ >$50M → warning
    liab = [
        ("total_liabilities", 1_000_000_000.0),
        ("current_liabilities", 600_000_000.0),
        ("operating_lease_liability_noncurrent", 100_000_000.0),
    ]
    canonical = [
        CanonicalFact(
            ticker="TEST", filing_id=1, statement_type="BS", line_item=name,
            period_type="I", period_end_date=D(2026, 9, 30),
            period_start_date=None, duration_days=None, fiscal_year=2026,
            fiscal_period="Q3", unit_basis="currency_amount",
            raw_value_local=value, value_local=value, de_cumulation="NONE",
            fx_to_usd=1.0, value_usd=value, reporting_currency="USD",
            source_taxonomy="us-gaap", source_tag="LiabilitiesCurrent",
        )
        for name, value in liab
    ]
    scan = _scan(_scan_df([{}]))
    facts = _zero_facts(canonical_facts=canonical, scans=[scan])
    assert len(facts) == 2
    for f in facts:
        assert "CROSS_CHECK_WARNING" in f.quality_flags


def test_zero_facts_cross_check_under_threshold_no_warning():
    canonical = [
        CanonicalFact(
            ticker="TEST", filing_id=1, statement_type="BS", line_item=name,
            period_type="I", period_end_date=D(2026, 9, 30),
            period_start_date=None, duration_days=None, fiscal_year=2026,
            fiscal_period="Q3", unit_basis="currency_amount",
            raw_value_local=value, value_local=value, de_cumulation="NONE",
            fx_to_usd=1.0, value_usd=value, reporting_currency="USD",
            source_taxonomy="us-gaap", source_tag="LiabilitiesCurrent",
        )
        for name, value in (("total_liabilities", 1_000_000_000.0),
                            ("current_liabilities", 970_000_000.0))
    ]
    scan = _scan(_scan_df([{}]))
    facts = _zero_facts(canonical_facts=canonical, scans=[scan])
    for f in facts:
        assert "CROSS_CHECK_WARNING" not in f.quality_flags


# ---------------------------------------------------------------------------
# R5.4-fix (2026-12-17): keyword/attribute guard rework + single-winner flag
# ---------------------------------------------------------------------------

def test_lineofcredit_drawn_blocks_capacity_skips():
    # LineOfCredit (drawn balance บน BS) ต้อง BLOCK — คำว่า lineofcredit
    # เพิ่งเข้า core regex; capacity/maximum/authorized ยังเป็น attribute
    df = _scan_df([
        {"concept": "us-gaap:LineOfCredit"},
        {"concept": "us-gaap:LineOfCreditFacilityCurrentBorrowingCapacity",
         "statement_type": "Disclosures"},
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert scan["ambiguous_hits"] == ["LineOfCredit"]
    assert len(_zero_facts(scans=[scan])) == 0  # drawn revolver = หนี้จริง → ไม่เขียน 0


def test_carryingamount_maturity_debt_tags_block_on_bs():
    # CurrentMaturitiesOfLongTermDebt / *CarryingAmount บน BalanceSheet
    # = บรรทัดหนี้จริง — attribute filter ใช้กับ non-BS เท่านั้น → ต้อง BLOCKS
    df = _scan_df([
        {"concept": "us-gaap:CurrentMaturitiesOfLongTermDebt"},
        {"concept": "us-gaap:DebtInstrumentCarryingAmount"},
        {"concept": "us-gaap:ConvertibleDebtCarryingAmount"},
    ])
    scan = _scan(df)
    assert "CurrentMaturitiesOfLongTermDebt" in scan["current_hits"]
    assert "DebtInstrumentCarryingAmount" in scan["ambiguous_hits"]
    assert "ConvertibleDebtCarryingAmount" in scan["ambiguous_hits"]
    assert len(_zero_facts(scans=[scan])) == 0


def test_carryingamount_note_disclosure_skips_non_bs():
    # คู่เดิมใน note/Disclosures (PLTR/CRSP case) ยังต้อง ATTR-skip —
    # ไม่ให้กลับไปบล็อก borrowings zeros
    df = _scan_df([
        {"concept": "us-gaap:DebtInstrumentCarryingAmount",
         "statement_type": "Disclosures", "is_dimensioned": True},
        {"concept": "us-gaap:ConvertibleNotesPayableMaturitiesRepaymentsOfPrincipalInNextTwelveMonths",
         "statement_type": "Disclosures"},
        {"concept": "us-gaap:DebtInstrumentMaturityDate",
         "statement_type": "Disclosures"},
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert scan["debt_hits"] == []
    assert len(_zero_facts(scans=[scan])) == 2


def test_total_and_longterm_indebtedness_block():
    # indebtedness เดี่ยวถูกถอดจาก SAFE — TotalIndebtedness/LongTermIndebtedness
    # = หนี้จริง ต้อง BLOCKS; ส่วน QUBT purchase-agreement ยัง SAFE ผ่าน purchaseagreement
    df = _scan_df([
        {"concept": "us-gaap:TotalIndebtedness"},
        {"concept": "us-gaap:LongTermIndebtedness"},
        {"concept": "qbt:LessAdjustmentsPerPurchaseAgreementForWorkingCapitalAndIndebtedness",
         "statement_type": "Disclosures"},
        {"concept": "us-gaap:CashAndCashEquivalentsAtCarryingValue"},
    ])
    scan = _scan(df)
    assert "TotalIndebtedness" in scan["ambiguous_hits"]
    assert "LongTermIndebtedness" in scan["noncurrent_hits"]
    assert "LessAdjustmentsPerPurchaseAgreementForWorkingCapitalAndIndebtedness" \
        not in scan["debt_hits"]


def _mapping_df(short_rows):
    base = {
        "statement_type": "BalanceSheet",
        "numeric_value": 1.0,
        "period_instant": "2026-10-02",
        "is_dimensioned": False,
        "fiscal_year": 2026,
        "fiscal_period": "Q3",
        "currency": "USD",
        "unit_ref": "USD",
        "period_end": None,
        "period_start": None,
    }
    records = []
    for row in short_rows:
        rec = dict(base)
        rec.update(row)
        records.append(rec)
    return pd.DataFrame(records)


def _short_facts(df):
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "KO",
    )
    return [f for f in facts if f.line_item == "short_term_debt"]


def test_debt_tag_competition_flag_above_50m():
    # KO case: LongTermDebtAndCapitalLeaseObligationsCurrent ชนะ,
    # NotesAndLoansPayableCurrent $73M แพ้ > $50M → ติด DEBT_TAG_COMPETITION
    df = _mapping_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 4_923_000_000.0},
        {"concept": "us-gaap:NotesAndLoansPayableCurrent", "numeric_value": 73_000_000.0},
    ])
    facts = _short_facts(df)
    assert len(facts) == 1
    flags = list(facts[0].quality_flags)
    assert any(f.startswith("DEBT_TAG_COMPETITION:NotesAndLoansPayableCurrent")
               for f in flags)
    assert "73,000,000" in " ".join(flags)
    assert facts[0].notes and "single-winner debt" in facts[0].notes


def test_debt_tag_competition_flag_over_1pct():
    # loser $25M (< $50M) แต่ > 1% ของ winner $2,000M → ติด flag
    df = _mapping_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 2_000_000_000.0},
        {"concept": "us-gaap:NotesAndLoansPayableCurrent", "numeric_value": 25_000_000.0},
    ])
    facts = _short_facts(df)
    assert any(f.startswith("DEBT_TAG_COMPETITION:")
               for f in facts[0].quality_flags)


def test_debt_tag_competition_no_flag_under_threshold():
    # loser $30M และ < 1% ของ winner $4,923M → ไม่ติด flag
    df = _mapping_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 4_923_000_000.0},
        {"concept": "us-gaap:NotesAndLoansPayableCurrent", "numeric_value": 30_000_000.0},
    ])
    facts = _short_facts(df)
    assert not any(f.startswith("DEBT_TAG_COMPETITION:")
                   for f in facts[0].quality_flags)


def test_debt_tag_competition_ko_notes_and_loans_payable_long():
    # KO 10-Q จริง (2026-10-02): LongTermDebtAndCapitalLeaseObligations $36.6B
    # ชนะฝั่ง long; NotesAndLoansPayable $73M (us-gaap tag ระยะยาว) แพ้ → flag
    df = _mapping_df([
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligations",
         "numeric_value": 36_623_000_000.0},
        {"concept": "us-gaap:NotesAndLoansPayable", "numeric_value": 73_000_000.0},
    ])
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "KO",
    )
    longs = [f for f in facts if f.line_item == "long_term_debt"]
    assert len(longs) == 1
    assert longs[0].source_tag == "LongTermDebtAndCapitalLeaseObligations"
    assert any(f.startswith("DEBT_TAG_COMPETITION:NotesAndLoansPayable:73,000,000")
               for f in longs[0].quality_flags)
    assert longs[0].value == 36_623_000_000.0  # ไม่บวกซ้ำ


def test_debt_tag_competition_suppressed_identical_value_duplicate():
    # duplicate tag ค่าเท่ากัน (ASML/NVDA case) → ไม่ติด flag (ไม่มีของหาย)
    df = _mapping_df([
        {"concept": "us-gaap:LongTermDebtCurrent", "numeric_value": 1_010_300_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 1_010_300_000.0},
    ])
    facts = _short_facts(df)
    assert len(facts) == 1
    assert not any(f.startswith("DEBT_TAG_COMPETITION:")
                   for f in facts[0].quality_flags)


def test_debt_tag_competition_suppressed_complement_view():
    # LongTermDebt (incl. current) vs LongTermDebtNoncurrent โดยส่วนเกิน =
    # current portion ที่อยู่ฝั่ง short แล้ว (AAPL case) → ไม่ติด flag
    df = _mapping_df([
        {"concept": "us-gaap:LongTermDebtNoncurrent", "numeric_value": 71_340_000_000.0},
        {"concept": "us-gaap:LongTermDebt", "numeric_value": 82_300_000_000.0},
        {"concept": "us-gaap:DebtCurrent", "numeric_value": 10_960_000_000.0},
    ])
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "AAPL",
    )
    longs = [f for f in facts if f.line_item == "long_term_debt"]
    assert len(longs) == 1
    assert not any(f.startswith("DEBT_TAG_COMPETITION:")
                   for f in longs[0].quality_flags)


def test_debt_tag_competition_fires_loser_bigger_no_complement():
    # PM case: ShortTermBorrowings ชนะ priority แต่ current portion of LT debt
    # ใหญ่กว่า และไม่มี complement → ติด flag (หนี้ short ถูก understate)
    df = _mapping_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 2_525_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 3_328_000_000.0},
    ])
    facts = _short_facts(df)
    assert any(f.startswith("DEBT_TAG_COMPETITION:"
                            "LongTermDebtAndCapitalLeaseObligationsCurrent")
               for f in facts[0].quality_flags)


# ---------------------------------------------------------------------------
# R5.4-DBA (2026-12-17): Disjoint-Bucket Additive + calc-parent side + guards
# ---------------------------------------------------------------------------

class _CalcNode:
    def __init__(self, children=None):
        self.children = list(children or [])


class _CalcTree:
    def __init__(self, all_nodes):
        self.all_nodes = all_nodes


def _calc_fixture(children_map: dict):
    nodes = {}
    for pid, kids in children_map.items():
        nodes[pid] = _CalcNode(kids)
        for k in kids:
            nodes.setdefault(k, _CalcNode())
    return {"http://x/role/CondensedBalanceSheets": _CalcTree(nodes)}


def _dba_df(rows):
    base = {
        "statement_type": "BalanceSheet",
        "numeric_value": 1.0,
        "period_instant": "2026-09-30",
        "is_dimensioned": False,
        "fiscal_year": 2026,
        "fiscal_period": "Q3",
        "currency": "USD",
        "unit_ref": "USD",
        "period_end": None,
        "period_start": None,
        "weight": 1.0,
    }
    records = []
    for row in rows:
        rec = dict(base)
        rec.update(row)
        records.append(rec)
    return pd.DataFrame(records)


def test_dba_adds_sibling_weight_plus1():
    # PM case: ShortTermBorrowings + LT&CapLeaseCurrent เป็น sibling (+1)
    # ใต้ LiabilitiesCurrent → บวกเป็น 5,853M + flag DEBT_ADDITIVE
    df = _dba_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 2_525_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 3_328_000_000.0},
        {"concept": "us-gaap:LiabilitiesCurrent", "numeric_value": 25_195_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_LiabilitiesCurrent": [
            "us-gaap_ShortTermBorrowings",
            "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
        ],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "PM", calc_trees=tree,
    )
    shorts = [f for f in facts if f.line_item == "short_term_debt"]
    assert len(shorts) == 1
    assert shorts[0].value == 5_853_000_000.0
    assert shorts[0].source_tag == ("ShortTermBorrowings+"
                                    "LongTermDebtAndCapitalLeaseObligationsCurrent")
    assert "DEBT_ADDITIVE" in shorts[0].quality_flags
    assert "DBA: +LongTermDebtAndCapitalLeaseObligationsCurrent" in shorts[0].notes


def test_dba_weight_minus1_no_add():
    # weight=-1 (contra/discount) → ห้ามบวก
    df = _dba_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 2_525_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 3_328_000_000.0, "weight": -1.0},
        {"concept": "us-gaap:LiabilitiesCurrent", "numeric_value": 25_195_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_LiabilitiesCurrent": [
            "us-gaap_ShortTermBorrowings",
            "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
        ],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "PM", calc_trees=tree,
    )
    shorts = [f for f in facts if f.line_item == "short_term_debt"]
    assert shorts[0].value == 2_525_000_000.0
    assert "DEBT_ADDITIVE" not in shorts[0].quality_flags


def test_dba_disclosures_loser_filtered():
    # loser มาจาก Disclosures (note view) → ไม่บวก (ECL/PFE/SPCX case)
    df = _dba_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 2_525_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 3_328_000_000.0, "statement_type": "Disclosures"},
        {"concept": "us-gaap:LiabilitiesCurrent", "numeric_value": 25_195_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_LiabilitiesCurrent": ["us-gaap_ShortTermBorrowings"],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "PM", calc_trees=tree,
    )
    shorts = [f for f in facts if f.line_item == "short_term_debt"]
    assert shorts[0].value == 2_525_000_000.0
    assert "DEBT_ADDITIVE" not in shorts[0].quality_flags
    # mixed-statement → ไม่ flag ด้วย
    assert not any(f.startswith("DEBT_TAG_COMPETITION:")
                   for f in shorts[0].quality_flags)


def test_dba_exclusion_set_no_add():
    # LongTermDebt plain (view รวม current) → exclusion → ไม่บวก
    df = _dba_df([
        {"concept": "us-gaap:LongTermDebtNoncurrent", "numeric_value": 71_340_000_000.0},
        {"concept": "us-gaap:LongTermDebt", "numeric_value": 82_300_000_000.0},
        {"concept": "us-gaap:DebtCurrent", "numeric_value": 10_960_000_000.0},
        {"concept": "us-gaap:Liabilities", "numeric_value": 300_000_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_Liabilities": ["us-gaap_LongTermDebtNoncurrent", "us-gaap_LongTermDebt"],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "AAPL", calc_trees=tree,
    )
    longs = [f for f in facts if f.line_item == "long_term_debt"]
    assert longs[0].value == 71_340_000_000.0
    assert "DEBT_ADDITIVE" not in longs[0].quality_flags


def test_dba_over_sum_guard_no_add():
    # winner+loser > LiabilitiesCurrent → ห้ามบวก (คง single-winner + flag)
    df = _dba_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 20_000_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 3_328_000_000.0},
        {"concept": "us-gaap:LiabilitiesCurrent", "numeric_value": 21_000_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_LiabilitiesCurrent": [
            "us-gaap_ShortTermBorrowings",
            "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
        ],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "X", calc_trees=tree,
    )
    shorts = [f for f in facts if f.line_item == "short_term_debt"]
    assert shorts[0].value == 20_000_000_000.0
    assert "DEBT_ADDITIVE" not in shorts[0].quality_flags
    assert any(f.startswith("DEBT_TAG_COMPETITION:")
               for f in shorts[0].quality_flags)


def test_dba_disabled_for_bank():
    df = _dba_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 2_525_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 3_328_000_000.0},
        {"concept": "us-gaap:LiabilitiesCurrent", "numeric_value": 25_195_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_LiabilitiesCurrent": [
            "us-gaap_ShortTermBorrowings",
            "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
        ],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "JPM",
        calc_trees=tree, debt_additive_allowed=False,
    )
    shorts = [f for f in facts if f.line_item == "short_term_debt"]
    assert shorts[0].value == 2_525_000_000.0
    assert "DEBT_ADDITIVE" not in shorts[0].quality_flags


def test_notes_and_loans_payable_side_by_calc_parent():
    # KO case: tag ไม่มี marker ฝั่ง → ยึด calc parent
    df = _dba_df([
        {"concept": "us-gaap:NotesAndLoansPayable", "numeric_value": 73_000_000.0},
        {"concept": "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
         "numeric_value": 4_923_000_000.0},
        {"concept": "us-gaap:LiabilitiesCurrent", "numeric_value": 24_209_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_LiabilitiesCurrent": [
            "us-gaap_NotesAndLoansPayable",
            "us-gaap_LongTermDebtAndCapitalLeaseObligationsCurrent",
        ],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "KO", calc_trees=tree,
    )
    shorts = [f for f in facts if f.line_item == "short_term_debt"]
    assert len(shorts) == 1
    assert shorts[0].source_tag == ("LongTermDebtAndCapitalLeaseObligationsCurrent+"
                                    "NotesAndLoansPayable")
    assert shorts[0].value == 4_996_000_000.0
    assert "DEBT_ADDITIVE" in shorts[0].quality_flags
    # ไม่มี long_term_debt จาก tag นี้
    assert not any(f.line_item == "long_term_debt"
                   and f.source_tag == "NotesAndLoansPayable" for f in facts)


def test_notes_and_loans_payable_noncurrent_parent_stays_long():
    df = _dba_df([
        {"concept": "us-gaap:NotesAndLoansPayable", "numeric_value": 5_000_000_000.0},
        {"concept": "us-gaap:Liabilities", "numeric_value": 60_000_000_000.0},
    ])
    tree = _calc_fixture({
        "us-gaap_Liabilities": ["us-gaap_NotesAndLoansPayable"],
    })
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "Y", calc_trees=tree,
    )
    longs = [f for f in facts if f.line_item == "long_term_debt"]
    assert longs and longs[0].source_tag == "NotesAndLoansPayable"
    assert not any(f.line_item == "short_term_debt" for f in facts)


def test_notes_and_loans_payable_no_calc_stays_tuple_default():
    # ไม่มี calc linkbase → คง default tuple (long)
    df = _dba_df([
        {"concept": "us-gaap:NotesAndLoansPayable", "numeric_value": 5_000_000_000.0},
    ])
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-Q", "0001", D(2026, 10, 20), 1, "Z", calc_trees=None,
    )
    longs = [f for f in facts if f.line_item == "long_term_debt"]
    assert longs and longs[0].source_tag == "NotesAndLoansPayable"


def test_debt_tag_competition_not_fired_single_tag():
    # tag เดียว → ไม่มี competition
    df = _mapping_df([
        {"concept": "us-gaap:ShortTermBorrowings", "numeric_value": 4_923_000_000.0},
    ])
    facts = _short_facts(df)
    assert not any(f.startswith("DEBT_TAG_COMPETITION:")
                   for f in facts[0].quality_flags)
