"""
Build an Excel workbook from the cleaned data: a dropdown-driven dashboard whose
numbers are LIVE FORMULAS (COUNTIFS / SUMIFS / AVERAGEIFS), a school summary,
the data-quality log and the model results.

Why formulas and not pasted numbers?  Change a dropdown and every KPI and chart
recalculates, exactly as an analyst's workbook should.

Run:  python src/build_excel_report.py        (needs only pandas + openpyxl)
"""
import json

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.drawing.image import Image
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo

from config import DATA_CLEAN, FIGURES, REPORTS, ensure_dirs

FONT = "Arial"
NAVY, LIGHT, PALE = "1F2A44", "DCE3F0", "F3F5FA"
f_base = Font(name=FONT, size=10)
f_bold = Font(name=FONT, size=10, bold=True)
f_head = Font(name=FONT, size=10, bold=True, color="FFFFFF")
f_title = Font(name=FONT, size=16, bold=True, color=NAVY)
f_sub = Font(name=FONT, size=10, italic=True, color="666666")
f_input = Font(name=FONT, size=11, bold=True, color="0000FF")      # blue = user input
fill_head = PatternFill("solid", fgColor=NAVY)
fill_pale = PatternFill("solid", fgColor=PALE)
fill_input = PatternFill("solid", fgColor="FFF2CC")
thin = Side(style="thin", color="C9CED8")
box = Border(left=thin, right=thin, top=thin, bottom=thin)


def header(ws, row, labels, col=1):
    for i, text in enumerate(labels):
        c = ws.cell(row=row, column=col + i, value=text)
        c.font, c.fill, c.border = f_head, fill_head, box
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def style_range(ws, rng, fmt=None, bold=False):
    for row in ws[rng]:
        for c in row:
            c.font = f_bold if bold else f_base
            c.border = box
            if fmt:
                c.number_format = fmt


def widths(ws, spec):
    for col, w in spec.items():
        ws.column_dimensions[col].width = w


def finish_chart(ch, title, x_title=None, y_title=None, w=15, h=7.5):
    ch.title = title
    ch.title.overlay = False
    ch.roundedCorners = False
    ch.width, ch.height = w, h
    if ch.legend is not None:
        ch.legend.overlay = False
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    if x_title:
        ch.x_axis.title = x_title
        ch.x_axis.title.overlay = False
    if y_title:
        ch.y_axis.title = y_title
        ch.y_axis.title.overlay = False


def main():
    ensure_dirs()
    inv = pd.read_csv(DATA_CLEAN / "clean_invoices.csv", parse_dates=["due_date"])
    sch = pd.read_csv(DATA_CLEAN / "clean_schools.csv")
    inv = inv.merge(sch.rename(columns={"tier": "school_tier"})[["school_id", "school_name", "school_tier"]],
                    on="school_id")
    inv = inv.sort_values(["term_index", "invoice_id"]).reset_index(drop=True)
    n = len(inv)
    last = n + 1                                      # last data row on the Data sheet

    wb = Workbook()
    # ------------------------------------------------------------------ README
    ws = wb.active
    ws.title = "README"
    ws["A1"], ws["A1"].font = "School Fee Payment Analytics: Excel Report", f_title
    ws["A2"], ws["A2"].font = ("SYNTHETIC DATA: generated for a portfolio project; no real school, student or "
                               "payment is represented.", Font(name=FONT, size=10, bold=True, color="C00000"))
    rows = [
        ("Sheet", "What it contains"),
        ("Dashboard", "Pick a school and a level (yellow cells). Every KPI, table and chart below recalculates "
                      "because they are COUNTIFS / SUMIFS / AVERAGEIFS formulas over the Data sheet."),
        ("School Summary", "All 12 schools side by side with formula-driven collection and late-payment rates."),
        ("Data", "Cleaned invoice-level table (output of src/clean_data.py). One row per invoice."),
        ("Data Quality", "Every defect found in the raw exports and the action taken."),
        ("Model Results", "Late-payment model comparison and headline test metrics (values copied from "
                          "reports/model_comparison.csv, produced by src/train_model.py)."),
        ("Lists", "Dropdown values used by the Dashboard."),
        ("", ""),
        ("Definitions", ""),
        ("Late", "Invoice fully paid more than 14 days after its due date, or not fully paid by the extract date "
                 "(2025-08-01)."),
        ("Collected", "Amount paid, capped at the amount due (overpayments are not counted twice)."),
        ("Reliable labels", "All figures use the 18,311 invoices whose late/on-time label could be determined "
                            "with confidence (61 invoices with an impossible payment date are excluded)."),
        ("Currency", "Nigerian naira (NGN); '(m)' means millions."),
    ]
    for i, (a, b) in enumerate(rows, start=4):
        ws.cell(row=i, column=1, value=a).font = f_bold if a else f_base
        c = ws.cell(row=i, column=2, value=b)
        c.font, c.alignment = f_base, Alignment(wrap_text=True, vertical="top")
    header(ws, 4, ["Sheet", "What it contains"])
    ws["A12"].font = Font(name=FONT, size=11, bold=True, color=NAVY)
    widths(ws, {"A": 20, "B": 110})

    # -------------------------------------------------------------------- Data
    wd = wb.create_sheet("Data")
    cols = ["invoice_id", "student_id", "school_id", "school_name", "school_tier", "session", "term_index",
            "class_level", "level_group", "due_date", "amount_due", "amount_paid_total", "collected_capped",
            "days_past_due", "is_fully_paid", "paid_late", "label_reliable"]
    header(wd, 1, cols)
    src = inv[["invoice_id", "student_id", "school_id", "school_name", "school_tier", "session", "term_index",
               "class_level", "level_group", "due_date", "amount_due", "amount_paid_total"]]
    for r, rec in enumerate(src.itertuples(index=False), start=2):
        for c, v in enumerate(rec, start=1):
            cell = wd.cell(row=r, column=c, value=v.to_pydatetime() if hasattr(v, "to_pydatetime") else v)
            cell.font = f_base
        wd.cell(row=r, column=13, value=f"=MIN(L{r},K{r})").font = f_base        # collected, capped
        dpd = inv.at[r - 2, "days_past_due"]
        if pd.notna(dpd):
            wd.cell(row=r, column=14, value=int(dpd)).font = f_base
        wd.cell(row=r, column=15, value=int(inv.at[r - 2, "is_fully_paid"])).font = f_base
        wd.cell(row=r, column=16, value=int(inv.at[r - 2, "paid_late"])).font = f_base
        wd.cell(row=r, column=17, value=int(inv.at[r - 2, "label_reliable"])).font = f_base
        wd.cell(row=r, column=10).number_format = "yyyy-mm-dd"
        for c in (11, 12, 13):
            wd.cell(row=r, column=c).number_format = "#,##0"
    wd.freeze_panes = "A2"
    tbl = Table(displayName="InvoiceData", ref=f"A1:Q{last}")
    tbl.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=True)
    wd.add_table(tbl)
    widths(wd, {"A": 12, "B": 11, "C": 10, "D": 26, "E": 11, "F": 9, "G": 10, "H": 12, "I": 17, "J": 12,
                "K": 12, "L": 15, "M": 15, "N": 13, "O": 12, "P": 10, "Q": 13})

    def rng(col):                                    # absolute range on the Data sheet
        return f"Data!${col}$2:${col}${last}"

    # ------------------------------------------------------------------- Lists
    wl = wb.create_sheet("Lists")
    wl["A1"], wl["B1"], wl["A1"].font, wl["B1"].font = "School", "Level group", f_bold, f_bold
    school_names = ["All"] + sorted(sch.school_name)
    for i, s in enumerate(school_names, start=2):
        wl.cell(row=i, column=1, value=s).font = f_base
    for i, s in enumerate(["All", "Primary", "Junior Secondary", "Senior Secondary"], start=2):
        wl.cell(row=i, column=2, value=s).font = f_base
    widths(wl, {"A": 28, "B": 20})

    # --------------------------------------------------------------- Dashboard
    db = wb.create_sheet("Dashboard", 1)
    db.sheet_view.showGridLines = False
    db["A1"], db["A1"].font = "School Fee Payment Dashboard", f_title
    db["A2"], db["A2"].font = "Synthetic data. Choose a school and level in the yellow cells.", f_sub
    db["A4"], db["A4"].font = "School", f_bold
    db["A5"], db["A5"].font = "Level group", f_bold
    for ref, val in (("B4", "All"), ("B5", "All")):
        db[ref] = val
        db[ref].font, db[ref].fill, db[ref].border = f_input, fill_input, box
    dv1 = DataValidation(type="list", formula1=f"=Lists!$A$2:$A${len(school_names) + 1}", allow_blank=False)
    dv2 = DataValidation(type="list", formula1="=Lists!$B$2:$B$5", allow_blank=False)
    db.add_data_validation(dv1); db.add_data_validation(dv2)
    dv1.add("B4"); dv2.add("B5")
    db["D4"], db["D5"] = '=IF($B$4="All","*",$B$4)', '=IF($B$5="All","*",$B$5)'
    db["C4"], db["C5"] = "criterion used by formulas:", "criterion used by formulas:"
    for ref in ("C4", "C5", "D4", "D5"):
        db[ref].font = Font(name=FONT, size=8, color="888888")

    crit = f"{rng('D')},$D$4,{rng('I')},$D$5,{rng('Q')},1"      # school, level, reliable label
    kpis = [
        ("Invoices", f"=COUNTIFS({crit})", "#,##0"),
        ("Billed (NGN m)", f"=SUMIFS({rng('K')},{crit})/1000000", "#,##0.0"),
        ("Collected (NGN m)", f"=SUMIFS({rng('M')},{crit})/1000000", "#,##0.0"),
        ("Collection rate", "=IFERROR(C9/B9,0)", "0.0%"),
        ("Late-payment rate", f"=IFERROR(COUNTIFS({crit},{rng('P')},1)/A9,0)", "0.0%"),
        ("Avg days from due date to full payment", f"=IFERROR(AVERAGEIFS({rng('N')},{crit}),0)", "0.0"),
    ]
    # KPI cards laid out across row 8 (labels) and row 9 (values)
    for i, (label, formula, fmt) in enumerate(kpis):
        lc = db.cell(row=8, column=1 + i, value=label)
        lc.font, lc.fill, lc.border = f_head, fill_head, box
        lc.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        vc = db.cell(row=9, column=1 + i, value=formula)
        vc.font, vc.number_format, vc.border = Font(name=FONT, size=14, bold=True, color=NAVY), fmt, box
        vc.alignment = Alignment(horizontal="center")
        vc.fill = fill_pale
    db.row_dimensions[8].height = 32
    db.row_dimensions[9].height = 28

    # late rate by term
    db["A12"], db["A12"].font = "Late-payment rate by term", Font(name=FONT, size=11, bold=True, color=NAVY)
    header(db, 13, ["Term (1-3: 2023/24, 4-6: 2024/25)", "Invoices", "Late invoices", "Late rate"])
    for t in range(1, 7):
        r = 13 + t
        db.cell(row=r, column=1, value=t)
        db.cell(row=r, column=2, value=f"=COUNTIFS({crit},{rng('G')},$A{r})")
        db.cell(row=r, column=3, value=f"=COUNTIFS({crit},{rng('G')},$A{r},{rng('P')},1)")
        db.cell(row=r, column=4, value=f"=IFERROR(C{r}/B{r},0)")
    style_range(db, "A14:D19")
    for r in range(14, 20):
        db.cell(row=r, column=2).number_format = db.cell(row=r, column=3).number_format = "#,##0"
        db.cell(row=r, column=4).number_format = "0.0%"
        db.cell(row=r, column=1).alignment = Alignment(horizontal="center")

    # payment timing buckets
    db["F12"], db["F12"].font = "When invoices are fully paid (relative to due date)", Font(
        name=FONT, size=11, bold=True, color=NAVY)
    header(db, 13, ["Timing", "Invoices", "% of invoices"], col=6)
    N = rng("N")
    buckets = [
        ("On or before due date", f'=COUNTIFS({crit},{N},"<=0")'),
        ("1-14 days after (within grace)", f'=COUNTIFS({crit},{N},">=1",{N},"<=14")'),
        ("15-30 days late", f'=COUNTIFS({crit},{N},">=15",{N},"<=30")'),
        ("31-60 days late", f'=COUNTIFS({crit},{N},">=31",{N},"<=60")'),
        ("61+ days late", f'=COUNTIFS({crit},{N},">=61")'),
        ("Not fully paid", f"=COUNTIFS({crit},{rng('O')},0)"),
    ]
    for i, (lab, f) in enumerate(buckets):
        r = 14 + i
        db.cell(row=r, column=6, value=lab)
        db.cell(row=r, column=7, value=f)
        db.cell(row=r, column=8, value=f"=IFERROR(G{r}/SUM($G$14:$G$19),0)")
    style_range(db, "F14:H19")
    for r in range(14, 20):
        db.cell(row=r, column=7).number_format = "#,##0"
        db.cell(row=r, column=8).number_format = "0.0%"
    db["F20"] = "Check: buckets sum to invoice count"
    db["G20"] = '=IF(SUM(G14:G19)=A9,"OK","CHECK")'
    db["F20"].font = db["G20"].font = Font(name=FONT, size=8, color="888888")

    lc = LineChart()
    lc.add_data(Reference(db, min_col=4, min_row=13, max_row=19), titles_from_data=True)
    lc.set_categories(Reference(db, min_col=1, min_row=14, max_row=19))
    lc.series[0].marker.symbol = "circle"
    lc.series[0].smooth = False
    lc.series[0].graphicalProperties.line.solidFill = NAVY
    lc.y_axis.number_format = "0%"
    lc.legend = None
    finish_chart(lc, "Late-payment rate by term", "Term", "Late rate", w=15, h=7.5)
    db.add_chart(lc, "A22")
    bc = BarChart()
    bc.type = "bar"
    bc.add_data(Reference(db, min_col=7, min_row=13, max_row=19), titles_from_data=True)
    bc.set_categories(Reference(db, min_col=6, min_row=14, max_row=19))
    bc.series[0].graphicalProperties.solidFill = "4C78B5"
    bc.legend = None
    finish_chart(bc, "Payment timing (invoices)", None, None, w=15, h=7.5)
    db.add_chart(bc, "F22")
    widths(db, {"A": 34, "B": 18, "C": 18, "D": 18, "E": 20, "F": 32, "G": 20, "H": 16})

    # ---------------------------------------------------------- School Summary
    ss = wb.create_sheet("School Summary", 2)
    ss.sheet_view.showGridLines = False
    ss["A1"], ss["A1"].font = "School summary (reliable-label invoices)", f_title
    header(ss, 3, ["School ID", "School", "Tier", "State", "Invoices", "Billed (NGN m)", "Collected (NGN m)",
                   "Collection rate", "Late invoices", "Late rate"])
    ss.row_dimensions[3].height = 30
    sch_sorted = sch.sort_values("school_id").reset_index(drop=True)
    for i, s in enumerate(sch_sorted.itertuples(index=False)):
        r = 4 + i
        ss.cell(row=r, column=1, value=s.school_id)
        ss.cell(row=r, column=2, value=s.school_name)
        ss.cell(row=r, column=3, value=s.tier)
        ss.cell(row=r, column=4, value=s.state)
        k = f"{rng('C')},$A{r},{rng('Q')},1"
        ss.cell(row=r, column=5, value=f"=COUNTIFS({k})")
        ss.cell(row=r, column=6, value=f"=SUMIFS({rng('K')},{k})/1000000")
        ss.cell(row=r, column=7, value=f"=SUMIFS({rng('M')},{k})/1000000")
        ss.cell(row=r, column=8, value=f"=IFERROR(G{r}/F{r},0)")
        ss.cell(row=r, column=9, value=f"=COUNTIFS({k},{rng('P')},1)")
        ss.cell(row=r, column=10, value=f"=IFERROR(I{r}/E{r},0)")
    last_s = 3 + len(sch_sorted)
    tr = last_s + 1
    ss.cell(row=tr, column=2, value="All schools")
    for col, L in ((5, "E"), (6, "F"), (7, "G"), (9, "I")):
        ss.cell(row=tr, column=col, value=f"=SUM({L}4:{L}{last_s})")
    ss.cell(row=tr, column=8, value=f"=IFERROR(G{tr}/F{tr},0)")
    ss.cell(row=tr, column=10, value=f"=IFERROR(I{tr}/E{tr},0)")
    style_range(ss, f"A4:J{last_s}")
    style_range(ss, f"A{tr}:J{tr}", bold=True)
    for r in range(4, tr + 1):
        ss.cell(row=r, column=5).number_format = ss.cell(row=r, column=9).number_format = "#,##0"
        ss.cell(row=r, column=6).number_format = ss.cell(row=r, column=7).number_format = "#,##0.0"
        ss.cell(row=r, column=8).number_format = ss.cell(row=r, column=10).number_format = "0.0%"
    ss.conditional_formatting.add(f"J4:J{last_s}", ColorScaleRule(
        start_type="min", start_color="E8F0FA", end_type="max", end_color="F4A582"))
    bc2 = BarChart()
    bc2.add_data(Reference(ss, min_col=10, min_row=3, max_row=last_s), titles_from_data=True)
    bc2.set_categories(Reference(ss, min_col=2, min_row=4, max_row=last_s))
    bc2.series[0].graphicalProperties.solidFill = NAVY
    bc2.y_axis.number_format = "0%"
    bc2.legend = None
    finish_chart(bc2, "Late-payment rate by school", None, "Late rate", w=24, h=9)
    ss.add_chart(bc2, f"A{tr + 3}")
    widths(ss, {"A": 10, "B": 28, "C": 10, "D": 9, "E": 11, "F": 14, "G": 16, "H": 14, "I": 13, "J": 11})

    # ------------------------------------------------------------ Data Quality
    dq = wb.create_sheet("Data Quality")
    dq["A1"], dq["A1"].font = "Data-quality log: what was wrong in the raw files and what was done", f_title
    rep = pd.read_csv(REPORTS / "data_quality_report.csv")
    header(dq, 3, ["Table", "Check", "Rows affected", "Action taken"])
    for i, rec in enumerate(rep.itertuples(index=False), start=4):
        for c, v in enumerate(rec, start=1):
            cell = dq.cell(row=i, column=c, value=v)
            cell.font, cell.border = f_base, box
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        dq.cell(row=i, column=3).number_format = "#,##0"
    widths(dq, {"A": 12, "B": 52, "C": 14, "D": 80})

    # ----------------------------------------------------------- Model Results
    mr = wb.create_sheet("Model Results")
    mr.sheet_view.showGridLines = False
    mr["A1"], mr["A1"].font = "Late-payment model: results on the held-out test term", f_title
    mr["A2"], mr["A2"].font = ("Values copied from reports/model_comparison.csv. Models trained on terms 1-5, "
                               "tested once on term 6. Synthetic data.", f_sub)
    comp = pd.read_csv(REPORTS / "model_comparison.csv")
    cols_m = ["model", "cv_pr_auc", "test_roc_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1"]
    header(mr, 4, ["Model", "CV PR-AUC", "Test ROC-AUC", "Test PR-AUC", "Precision", "Recall", "F1"])
    for i, rec in enumerate(comp[cols_m].itertuples(index=False), start=5):
        for c, v in enumerate(rec, start=1):
            cell = mr.cell(row=i, column=c, value=None if (isinstance(v, float) and pd.isna(v)) else v)
            cell.font, cell.border = f_base, box
            if c > 1:
                cell.number_format = "0.000"
    fm = json.loads((REPORTS / "final_model_metrics.json").read_text())
    r0 = 5 + len(comp) + 2
    mr.cell(row=r0, column=1, value="Selected model (best cross-validated PR-AUC)").font = f_bold
    facts = [
        ("Model", fm["model"]),
        ("Late rate in test term (prevalence)", fm["prevalence"]),
        ("Test ROC-AUC (95% CI)", f"{fm['roc_auc']:.3f}  ({fm['roc_auc_ci95'][0]:.3f} to {fm['roc_auc_ci95'][1]:.3f})"),
        ("Test PR-AUC (95% CI)", f"{fm['pr_auc']:.3f}  ({fm['pr_auc_ci95'][0]:.3f} to {fm['pr_auc_ci95'][1]:.3f})"),
        ("Best-possible ROC-AUC (uses hidden simulation truth)", fm["oracle_roc_auc"]),
        ("Decision threshold (chosen on validation data)", fm["threshold"]),
        ("Recall / precision at that threshold", f"{fm['recall']:.2f} / {fm['precision']:.2f}"),
        ("Top 20% highest-risk invoices contain this share of late invoices", fm["top20_recall_in_top"]),
        ("Lift in the top 20% versus random contact", fm["top20_lift"]),
    ]
    for i, (a, b) in enumerate(facts, start=r0 + 1):
        mr.cell(row=i, column=1, value=a).font = f_base
        c = mr.cell(row=i, column=2, value=b)
        c.font = f_bold
        c.alignment = Alignment(horizontal="left")
        if isinstance(b, float):
            c.number_format = "0.0%" if "share" in a or "rate" in a else "0.00"
    for name, anchor in (("gains_chart.png", f"A{r0 + 13}"), ("permutation_importance.png", f"F{r0 + 13}")):
        img = Image(str(FIGURES / name))
        img.width, img.height = img.width * 0.55, img.height * 0.55
        mr.add_image(img, anchor)
    widths(mr, {"A": 58, "B": 36, "C": 14, "D": 14, "E": 12, "F": 12, "G": 10})

    from openpyxl.worksheet.properties import PageSetupProperties
    for sheet in (ws, db, ss, dq, mr):                  # print each sheet one page wide, landscape
        sheet.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
    import os
    out = REPORTS / "school_fee_dashboard.xlsx"
    if os.environ.get("PREVIEW"):                      # developer preview: hide the 18k-row sheet
        wd.sheet_state = "hidden"
        out = type(out)("/tmp/preview.xlsx")
    wb.save(out)
    print("saved", out, f"({n:,} data rows)")


if __name__ == "__main__":
    main()
