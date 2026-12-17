"""Data Health / สถานะเอกสาร — read-only audit helper (Round 5.3).

อ่านอย่างเดียวจาก ``data/stock_analysis.db`` + ``calc_engine`` (ค่า live)
ห้ามเขียน DB, ห้ามแก้สูตรคำนวณ, ไม่มี schema ใหม่ — เป็น helper กลางให้ UI เรียก.

Categories:
    OK          — ข้อมูลสด ครบ ไม่มี flag
    ตาม design   — ข้อจำกัดงบต้นทาง/โครงสร้างตามที่ออกแบบไว้ (HALVES, BDC NA,
                   FY_PROXY_FALLBACK, DEGRADED จากงวดไม่ครบ, IPO งวดไม่ครบ,
                   6-K event ที่ skip, bank cash fallback ทำงานแล้ว)
    เช็ก tag     — องค์ประกอบ BS (cash/short/long debt) หายหรือค้าง >365 วัน
                   สงสัย tag mapping ไม่ครอบคลุม
    อาจหลุด sync — มีงบใหม่บน EDGAR/งวดล่าสุดเก่ากว่าเกณฑ์ที่ยังไม่ถูก ingest
    เช็ก EDGAR    — สถานะไม่ชัด ควรสอบย้อนที่ SEC EDGAR ก่อน
"""
from __future__ import annotations

import datetime
import json
import sqlite3

CATEGORY_OK = "OK"
CATEGORY_DESIGN = "ตาม design"
CATEGORY_TAG = "เช็ก tag"
CATEGORY_SYNC = "อาจหลุด sync"
CATEGORY_EDGAR = "เช็ก EDGAR"

CHECK_CATEGORIES = (CATEGORY_TAG, CATEGORY_SYNC, CATEGORY_EDGAR)

# แถว cover-page (DEI) เช่น EntityCommonStockSharesOutstanding — period_end
# เป็นวัน cover/ยื่นเอกสาร ไม่ใช่งบดุลจริง ต้องไม่นำมาเป็น anchor ของ BS
DEI_TAG_PREFIX = "Entity"

CASH_FALLBACK_FLAG = "CASH_FROM_CF_ENDING_CASH_INCL_RESTRICTED"

DEBT_ITEMS = ("cash_and_equivalents", "short_term_debt", "long_term_debt")
DEBT_LABELS = {"cash_and_equivalents": "cash",
               "short_term_debt": "short_debt",
               "long_term_debt": "long_debt"}


def _d(x) -> datetime.date | None:
    if x is None:
        return None
    try:
        return datetime.date.fromisoformat(str(x)[:10])
    except ValueError:
        return None


def _open_ro(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _max_period(conn, ticker, stmt, ptype=None, item=None,
                exclude_dei=True) -> tuple[datetime.date | None, str | None]:
    sql = ("SELECT period_end_date, source_tag FROM canonical_financials"
           " WHERE ticker=? AND statement_type=? AND value_usd IS NOT NULL")
    args: list = [ticker.upper(), stmt]
    if ptype:
        sql += " AND period_type=?"
        args.append(ptype)
    if item:
        sql += " AND line_item=?"
        args.append(item)
    if exclude_dei:
        sql += (" AND (source_tag IS NULL"
                " OR (source_tag NOT LIKE ? AND source_tag NOT LIKE ?))")
        args.append(DEI_TAG_PREFIX + "%")
        args.append("%:" + DEI_TAG_PREFIX + "%")
    sql += " ORDER BY period_end_date DESC LIMIT 1"
    row = conn.execute(sql, args).fetchone()
    if row is None:
        return None, None
    return _d(row["period_end_date"]), row["source_tag"]


def _latest_filed(conn, ticker) -> datetime.date | None:
    row = conn.execute(
        "SELECT MAX(filed_date) AS d FROM sec_filings"
        " WHERE ticker=? AND filed_date IS NOT NULL",
        (ticker.upper(),),
    ).fetchone()
    return _d(row["d"]) if row else None


def _source_label(conn, ticker, anchor: datetime.date | None) -> str:
    if anchor is None:
        return "-"
    start = (anchor - datetime.timedelta(days=400)).isoformat()
    srcs = {r["source"] or "SEC" for r in conn.execute(
        "SELECT DISTINCT source FROM canonical_financials"
        " WHERE ticker=? AND period_end_date >= ?",
        (ticker.upper(), start))}
    if "YAHOO_Q" in srcs and any(s.startswith("SEC") for s in srcs):
        return "ผสม SEC+YAHOO_Q"
    if "YAHOO_Q" in srcs:
        return "YAHOO_Q"
    if any("HTML_6K" in s for s in srcs):
        return "SEC 6-K HTML"
    sec = sorted(s for s in srcs if s.startswith("SEC"))
    return sec[0].replace("SEC_", "SEC ") if sec else "-"


def _active_metrics(conn, ticker) -> dict:
    out = {"ttm_method": None, "ttm_status": None, "fallback": {},
           "deg": [], "na_reasons": {}}
    for r in conn.execute(
        "SELECT metric_name, status, na_reason, inputs_json"
        " FROM fundamental_metrics WHERE ticker=?"
        " AND (status IS NULL OR status != 'SUPERSEDED')",
        (ticker.upper(),)):
        ij = {}
        try:
            ij = json.loads(r["inputs_json"] or "{}") or {}
        except Exception:
            pass
        if r["metric_name"] == "ttm_revenue":
            out["ttm_method"] = ij.get("ttm_method")
            out["ttm_status"] = r["status"]
        if r["status"] in ("DEGRADED", "NA"):
            out["deg"].append(f"{r['metric_name']}={r['status']}")
            if r["na_reason"]:
                out["na_reasons"][r["metric_name"]] = r["na_reason"]
        ff = ij.get("fallback_flags")
        if ff:
            out["fallback"][r["metric_name"]] = list(ff)
    out["deg"] = sorted(set(out["deg"]))
    return out


def _quarter_count(conn, ticker) -> int:
    row = conn.execute(
        "SELECT COUNT(DISTINCT period_end_date) AS n FROM canonical_financials"
        " WHERE ticker=? AND period_type='Q' AND value_usd IS NOT NULL",
        (ticker.upper(),)).fetchone()
    return int(row["n"] or 0)


def _has_statement(conn, ticker, stmt) -> bool:
    row = conn.execute(
        "SELECT 1 FROM canonical_financials WHERE ticker=? AND statement_type=?"
        " AND value_usd IS NOT NULL LIMIT 1",
        (ticker.upper(), stmt)).fetchone()
    return bool(row)


def _latest_row_flags(conn, ticker, line_item) -> tuple[list[str], str | None]:
    """quality_flags (parsed) + period ของแถวล่าสุด — สำหรับ R5.4 explicit zero."""
    row = conn.execute(
        "SELECT quality_flags, period_end_date FROM canonical_financials"
        " WHERE ticker=? AND statement_type='BS' AND line_item=?"
        " AND period_type='I' AND value_usd IS NOT NULL"
        " ORDER BY period_end_date DESC LIMIT 1",
        (ticker.upper(), line_item)).fetchone()
    if row is None:
        return [], None
    try:
        flags = json.loads(str(row["quality_flags"] or "[]") or "[]")
    except Exception:
        flags = []
    return list(flags), row["period_end_date"]


def data_health_rows(db_path: str = "data/stock_analysis.db") -> list[dict]:
    """Snapshot ต่อ ticker — read-only; เรียกได้จาก UI และ tests."""
    conn = _open_ro(db_path)
    try:
        tickers = [r["ticker"] for r in conn.execute(
            "SELECT ticker FROM companies WHERE is_active=1 ORDER BY ticker")]
        rows: list[dict] = []
        today = datetime.date.today()
        for tk in tickers:
            comp = conn.execute(
                "SELECT * FROM companies WHERE ticker=?", (tk,)).fetchone()
            company_name = comp["company_name"] if comp is not None else ""
            capital_model = str(comp["capital_model"] or "") if comp else ""
            bs_anchor, _ = _max_period(conn, tk, "BS", "I")
            is_latest, _ = _max_period(conn, tk, "IS")
            cf_latest, _ = _max_period(conn, tk, "CF")

            # องค์ประกอบ BS ที่ค้าง/หาย (>365 วันเทียบ bs_anchor)
            stale_parts: list[str] = []
            debt_max = None
            side_zero_flags: dict[str, list[str]] = {}
            debt_zero_flags: list[str] = []
            debt_zero_period = None
            debt_competition: list[str] = []
            debt_additive: list[str] = []
            for item in DEBT_ITEMS:
                d, _ = _max_period(conn, tk, "BS", "I", item)
                if item in ("short_term_debt", "long_term_debt"):
                    if d is not None:
                        debt_max = d if debt_max is None else max(debt_max, d)
                    _flags, _period = _latest_row_flags(conn, tk, item)
                    side_zero_flags[item] = list(_flags)
                    for _f in _flags:
                        if _f not in debt_zero_flags:
                            debt_zero_flags.append(_f)
                        if _f.startswith("DEBT_TAG_COMPETITION:"):
                            try:
                                _tag, _val = _f.split(":", 2)[1], _f.rsplit(":", 1)[1]
                                _m = float(str(_val).replace(",", "")) / 1e6
                                debt_competition.append(
                                    f"{_tag} ${_m:,.1f}M ({DEBT_LABELS[item]})")
                            except Exception:
                                debt_competition.append(_f)
                        if _f == "DEBT_ADDITIVE":
                            # R5.4-DBA: หนี้รวมจากหลาย tag (sibling additive) —
                            # ข้อมูล ไม่ใช่ error; แสดง source_tag ที่รวม
                            _ar = conn.execute(
                                "SELECT source_tag FROM canonical_financials"
                                " WHERE ticker=? AND line_item=? AND statement_type='BS'"
                                " AND period_type='I'"
                                " AND quality_flags LIKE '%DEBT_ADDITIVE%'"
                                " AND source_tag IS NOT NULL"
                                " ORDER BY period_end_date DESC LIMIT 1",
                                (tk, item),
                            ).fetchone()
                            _st = _ar[0] if _ar else item
                            debt_additive.append(f"{DEBT_LABELS[item]} = {_st}")
                    if _period is not None and "NO_DEBT_CONCEPT_IN_BS" in _flags:
                        debt_zero_period = (
                            _period if debt_zero_period is None
                            else max(debt_zero_period, _period)
                        )
                label = DEBT_LABELS[item]
                if d is None:
                    stale_parts.append(f"{label}=NONE")
                elif bs_anchor and (bs_anchor - d).days > 365:
                    stale_parts.append(f"{label}={d.isoformat()}")

            filed_latest = _latest_filed(conn, tk)

            # งบใหม่บน EDGAR ที่ยังไม่เข้า canonical (parsed เท่านั้น;
            # แถว pseudo 'YAHOO_Q:*' คือ metadata ของ ADR sync ไม่ใช่งบ SEC)
            newer_parsed = None
            if is_latest:
                newer = conn.execute(
                    "SELECT MAX(period_end_date) AS d FROM sec_filings"
                    " WHERE ticker=? AND period_end_date > ?"
                    " AND parse_status='parsed'"
                    " AND (accession_number IS NULL OR accession_number NOT LIKE 'YAHOO_Q:%')",
                    (tk, is_latest.isoformat())).fetchone()
                newer_parsed = _d(newer["d"]) if newer else None
            has_skipped_newer = False
            if is_latest:
                skipped = conn.execute(
                    "SELECT 1 FROM sec_filings WHERE ticker=?"
                    " AND period_end_date > ? AND parse_status='skipped' LIMIT 1",
                    (tk, is_latest.isoformat())).fetchone()
                has_skipped_newer = bool(skipped)

            metrics = _active_metrics(conn, tk)
            qcount = _quarter_count(conn, tk)

            # live debt flags จาก calc_engine (best-effort — ไม่ให้หน้าพัง)
            live_flags: list[str] = []
            live_err = None
            try:
                from src import calc_engine
                v = calc_engine.value_stock(tk, db_path=db_path)
                live_flags = list(getattr(v, "debt_component_flags", None) or [])
            except Exception as exc:  # pragma: no cover
                live_err = f"{type(exc).__name__}"

            row = {
                "ticker": tk,
                "company_name": company_name,
                "bs": bs_anchor.isoformat() if bs_anchor else None,
                "is": is_latest.isoformat() if is_latest else None,
                "cf": cf_latest.isoformat() if cf_latest else None,
                "filed": filed_latest.isoformat() if filed_latest else None,
                "source": _source_label(conn, tk, bs_anchor),
                "stale_parts": stale_parts,
                "debt_max": debt_max.isoformat() if debt_max else None,
                "debt_zero_flags": debt_zero_flags,
                "side_zero_flags": side_zero_flags,
                "debt_zero_period": debt_zero_period,
                "debt_competition": debt_competition,
                "debt_additive": debt_additive,
                "ttm_method": metrics["ttm_method"],
                "ttm_status": metrics["ttm_status"],
                "fallback": metrics["fallback"],
                "deg": metrics["deg"],
                "na_reasons": metrics["na_reasons"],
                "live_flags": live_flags,
                "live_err": live_err,
                "quarter_count": qcount,
                "quarterly": _has_statement(conn, tk, "IS") and qcount > 0,
                "newer_parsed": newer_parsed.isoformat() if newer_parsed else None,
                "has_skipped_newer": has_skipped_newer,
                "capital_model": capital_model,
            }
            row["category"], row["note"], row["recommend"] = _categorize(row, today)
            if row.get("debt_competition"):
                row["note"] = (
                    (row["note"] + "; " if row["note"] else "")
                    + "single-winner debt: " + ", ".join(row["debt_competition"])
                )
            if row.get("debt_additive"):
                row["note"] = (
                    (row["note"] + "; " if row["note"] else "")
                    + "หนี้รวมหลายบรรทัด (DEBT_ADDITIVE): "
                    + ", ".join(row["debt_additive"])
                )
            rows.append(row)
        return rows
    finally:
        conn.close()


def _mitigated_cash(row: dict) -> bool:
    """cash ที่หาย/ค้างของ bank ที่ fallback ทำงานแล้ว = ไม่ต้องเช็ก tag อีก"""
    return (
        row["capital_model"] == "bank"
        and CASH_FALLBACK_FLAG in row["live_flags"]
    )


def _categorize(row: dict, today: datetime.date) -> tuple[str, str, str]:
    tk = row["ticker"]
    stale = list(row["stale_parts"])
    if _mitigated_cash(row):
        stale = [p for p in stale if not p.startswith("cash")]
    ttm_method = row["ttm_method"]
    ttm_status = row["ttm_status"]
    deg = row["deg"]
    fb = row["fallback"]

    # 1) งบใหม่ยังไม่เข้า canonical
    if row["newer_parsed"]:
        return (CATEGORY_SYNC,
                f"มี filing parsed (งวด {row['newer_parsed']}) ที่ยังไม่เข้า canonical",
                f"python -c \"from src import ingestor; ingestor.pipeline_registry_sec('{tk}', force_refresh=True)\"")
    is_d = _d(row["is"])
    if (row["quarterly"] and is_d is not None
            and (today - is_d).days > 120 and not row["has_skipped_newer"]):
        return (CATEGORY_SYNC,
                f"งวดล่าสุด {row['is']} เก่ากว่า 120 วัน และยังไม่มี filing ใหม่ถูกดึง",
                f"python -c \"from src import ingestor; ingestor.pipeline_registry_sec('{tk}', force_refresh=True)\"")

    # 2) งวดไม่ครบจน TTM คำนวณไม่ได้ (IPO ใหม่ / input ไม่ครบ) → design
    reasons = set(row["na_reasons"].values())
    if ttm_status == "NA" and reasons and reasons == {"MISSING_INPUT"}:
        return (CATEGORY_DESIGN,
                f"TTM เป็น NA เพราะ input ไม่ครบ ({row['quarter_count']} งวด Q) — ตาม design",
                "รอ 10-K/งวดถัดไปบน EDGAR — ไม่ต้องแก้ tag")

    # 3) BDC / bank ที่ TTM metrics ถูก block ตาม design
    if ttm_status == "NA" and row["capital_model"] in ("bank", "insurance"):
        return (CATEGORY_DESIGN,
                "TTM metrics ถูก block ตาม design (bank/BDC ใช้ metrics ชุดอื่น)",
                "—")

    # 4) HALVES (semiannual filer)
    if ttm_method == "HALVES":
        return (CATEGORY_DESIGN,
                "TTM = HALVES (รายครึ่งปี — SEC ล้วน ตาม design)",
                "—")

    # 4b) R5.4 — explicit zero: แถว 0 สด + flag NO_DEBT_CONCEPT_IN_BS
    # (แทน DEBT_FREE_VERIFIED dict เดิม — อ่าน flag จาก canonical โดยตรง;
    # ต้องเป็น zero ทั้งสองฝั่งจึงนับว่า debt-free — ฝั่งเดียวไม่พอ)
    side_flags = dict(row.get("side_zero_flags") or {})
    short_zero = "NO_DEBT_CONCEPT_IN_BS" in list(side_flags.get("short_term_debt") or [])
    long_zero = "NO_DEBT_CONCEPT_IN_BS" in list(side_flags.get("long_term_debt") or [])
    if short_zero and long_zero:
        _zp = row.get("debt_zero_period") or "—"
        if "CROSS_CHECK_WARNING" in list(row.get("debt_zero_flags") or []):
            return (CATEGORY_TAG,
                    f"หนี้ $0 แต่ residual หนี้สินไม่รู้จักเกินเกณฑ์ (งวด {_zp}) — ควรตรวจสอบ",
                    "—")
        return (CATEGORY_DESIGN,
                f"หนี้ $0 (ไม่มีหนี้จริง — ยืนยันจาก XBRL งวด {_zp})",
                "—")

    # 5) องค์ประกอบ BS ค้าง/หาย ที่ยังไม่ถูก mitigate → tag mapping
    if stale:
        detail = ", ".join(stale)
        return (CATEGORY_TAG,
                f"องค์ประกอบ BS ค้าง/หาย: {detail}",
                f"ตรวจ concept บน EDGAR (companyfacts ของ {tk}) เทียบ TAG_PRIORITY "
                f"— ถ้า tag หายให้เพิ่มต่อท้าย priority แล้ว re-ingest")

    # 6) fallback flags / TTM metric ที่เสื่อมจากข้อจำกัดงบต้นทาง → design
    ttm_deg = [m for m in deg if m.startswith("ttm_")]
    if fb:
        fb_note = ", ".join(f"{k}:{','.join(v)}" for k, v in sorted(fb.items()))
        return (CATEGORY_DESIGN,
                f"fallback ตาม design: {fb_note}",
                "—")
    if ttm_deg:
        if row["capital_model"] in ("bank", "insurance"):
            note = f"bank block ตาม design: {', '.join(ttm_deg[:4])}"
        else:
            note = f"งวดต้นทางไม่ครบ: {', '.join(ttm_deg[:4])}"
        return (CATEGORY_DESIGN, note, "—")

    return (CATEGORY_OK, "ข้อมูลสด ครบ ไม่มี flag", "—")


def data_health_kpi(rows: list[dict]) -> dict:
    total = len(rows)
    ok = sum(1 for r in rows if r["category"] == CATEGORY_OK)
    design = sum(1 for r in rows if r["category"] == CATEGORY_DESIGN)
    check = sum(1 for r in rows if r["category"] in CHECK_CATEGORIES)
    return {"total": total, "ok": ok, "design": design, "check": check}


def data_health_frame(rows: list[dict]) -> list[dict]:
    """Rows → คอลัมน์สำหรับแสดงผล (ปัญหาเรียงก่อน)"""

    def _score(r: dict) -> int:
        s = 0
        if r["category"] in CHECK_CATEGORIES:
            s += 10
        if r["stale_parts"]:
            s += 3
        if r["deg"] or r["fallback"]:
            s += 1
        return s

    ordered = sorted(rows, key=lambda r: (-_score(r), r["ticker"]))
    display = []
    for r in ordered:
        display.append({
            "Ticker": r["ticker"],
            "บริษัท": r["company_name"],
            "BS ล่าสุด": r["bs"] or "-",
            "IS ล่าสุด": r["is"] or "-",
            "CF ล่าสุด": r["cf"] or "-",
            "วันยื่นล่าสุด": r["filed"] or "-",
            "แหล่ง": r["source"],
            "ttm": (f"{r['ttm_method'] or '-'}/{r['ttm_status'] or '-'}"),
            "fallback_flags": ", ".join(
                f"{k}:{','.join(v)}" for k, v in sorted(r["fallback"].items())) or "-",
            "debt flags (live)": ", ".join(r["live_flags"]) or "-",
            "DEGRADED": ", ".join(r["deg"]) or "-",
            "องค์ประกอบค้าง": ", ".join(r["stale_parts"]) or "-",
            "หมวด": r["category"],
            "หมายเหตุ": r["note"],
        })
    return display
