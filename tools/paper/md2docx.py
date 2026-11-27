"""Typeset the manuscript into a submission-ready Word file.

Run with the isolated venv (python-docx) interpreter:
    <venv>/Scripts/python.exe tools/paper/md2docx.py

Layout follows the SPIE / J. Electronic Imaging review-manuscript convention:
A4, 2.5 cm margins, Times New Roman 11 pt, double-spaced body, numbered pages,
equations as centred images with right-aligned numbers, three-line tables,
figures placed after first citation with captions below.
"""
import argparse
import json
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# 输入/输出可通过命令行覆盖，便于对同一项目下的多版稿件（原版 / 降重版）分别排版：
#   python tools/paper/md2docx.py --md ../论文正文_DP-SAM_降重版.md --out ../论文正文_DP-SAM_降重版.docx
_ap = argparse.ArgumentParser()
_ap.add_argument("--md", default=os.path.join(ROOT, "..", "论文正文_DP-SAM.md"))
_ap.add_argument("--out", default=os.path.join(ROOT, "..", "论文正文_DP-SAM.docx"))
_A = _ap.parse_args()
MD = _A.md
OUTDOC = _A.out
FIGDIR = os.path.join(ROOT, "outputs", "paper", "figures_v2")
MATHDIR = os.path.join(ROOT, "outputs", "paper", "formulas")

FIGS = {
    1: ("fig1_architecture.png",
        "Overview of DP-SAM. The SAM image encoder and the positional encoding of the prompt "
        "encoder are frozen (plain fill); the input adapter, the LoRA branches, the dynamic prompt "
        "generator, the multi-scale gated decoder, and the composite loss are trainable (hatched). "
        "5.78 M of the 92.46 M parameters are updated."),
    2: ("fig2_ablation_components.png",
        "Cumulative component ablation on the NEU-Seg test set (8 training epochs). Each bar adds "
        "one component (A\u2013F); the dashed line is configuration G, the leave-one-out control in "
        "which the dynamic prompt generator is removed from the complete pipeline."),
    3: ("fig3_main_comparison.png",
        "Main comparison on the NEU-Seg test set. (a) Test mIoU for seven models trained under an "
        "identical split, augmentation policy, loss, and 12-epoch budget; the arrow marks the "
        "6.76-point gap between DP-SAM and DeepLabV3-ResNet50. (b) Accuracy against trainable "
        "parameter count (see Fig. 3 caption set in figures_v2.py for the two-panel layout)."),
    4: ("fig4_perclass_iou.png",
        "Per-class IoU on the NEU-Seg test set. The inclusion class concentrates the deficit: the "
        "gap to the best method is 16.1 points, against 7.96 for patch and 3.05 for scratch."),
    5: ("fig5_qualitative.png",
        "Qualitative comparison, selected automatically from the 840 test images by the "
        "inclusion-class IoU difference between DeepLabV3-ResNet50 and DP-SAM rather than by hand: "
        "(top) the largest discrepancy, where DP-SAM assigns an inclusion region to the patch "
        "class; (middle) a median case; (bottom) a case in which DP-SAM is more accurate."),
    6: ("fig6_label_efficiency.png",
        "Label efficiency. Test mIoU against the fraction of labeled training data (5%\u2013100%) "
        "for four models, each retrained from scratch on a nested subsample of the training split."),
}
FIGS[3] = (FIGS[3][0],
           "Main comparison on the NEU-Seg test set. Panel (a) gives test mIoU for seven models "
           "trained under an identical split, augmentation policy, loss, and 12-epoch budget, with "
           "the arrow marking the 6.76-point gap between DP-SAM and DeepLabV3-ResNet50; panel (b) "
           "plots accuracy against trainable parameter count.")


# --------------------------------------------------------------------------- #
# low-level helpers
# --------------------------------------------------------------------------- #
def set_run(run, size=11, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(attr), "Times New Roman")


def clean_escapes(t):
    return t.replace("\\%", "%").replace("\\_", "_").replace("\\&", "&")


TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|\$[^$]+?\$)")


def add_rich(par, text, size=11, base_bold=False, base_italic=False, math=None):
    """Add text to a paragraph, honouring **bold**, *italic* and inline $math$."""
    for piece in TOKEN.split(clean_escapes(text)):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            set_run(par.add_run(piece[2:-2]), size, True, base_italic)
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            set_run(par.add_run(piece[1:-1]), size, base_bold, True)
        elif piece.startswith("$") and piece.endswith("$") and len(piece) > 2:
            key = piece[1:-1]
            info = (math or {}).get("inline", {}).get(key)
            if info and os.path.exists(info["file"]):
                h = Pt(9.5)
                w = Pt(9.5 * info["w"] / info["h"])
                par.add_run().add_picture(info["file"], height=h, width=w)
            else:
                set_run(par.add_run(key), size, base_bold, True)
        else:
            set_run(par.add_run(piece), size, base_bold, base_italic)


def para(doc, space_after=6, space_before=0, line=2.0, align=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    if align is not None:
        p.alignment = align
    return p


def table_width_pct(table, pct=100):
    """Force the table to occupy a percentage of the text column."""
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    w = OxmlElement("w:tblW")
    w.set(qn("w:type"), "pct")
    w.set(qn("w:w"), str(int(pct * 50)))
    tblPr.append(w)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "autofit")
    tblPr.append(lay)


def three_line(table, header_rows=1):
    """Apply the three-line (booktabs) border scheme."""
    tbl = table._tbl
    for row in table.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for tag in ("w:tcBorders",):
                old = tcPr.find(qn(tag))
                if old is not None:
                    tcPr.remove(old)

    def edge(cell, name, sz, val="single"):
        tcPr = cell._tc.get_or_add_tcPr()
        borders = tcPr.find(qn("w:tcBorders"))
        if borders is None:
            borders = OxmlElement("w:tcBorders")
            tcPr.append(borders)
        el = OxmlElement("w:" + name)
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)

    last = len(table.rows) - 1
    for c in table.rows[0].cells:
        edge(c, "top", 12)
    for c in table.rows[header_rows - 1].cells:
        edge(c, "bottom", 6)
    for c in table.rows[last].cells:
        edge(c, "bottom", 12)


def shade(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    el = OxmlElement("w:shd")
    el.set(qn("w:val"), "clear")
    el.set(qn("w:fill"), "F2F2F2")
    tcPr.append(el)


def add_page_numbers(section):
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run(run, 10)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._element.addnext(fld)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    md = open(MD, encoding="utf-8").read()
    math = json.load(open(os.path.join(MATHDIR, "manifest.json"), encoding="utf-8"))

    start = md.index("\n# ")
    body = md[start:].strip()
    lines = body.split("\n")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for a in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, a, Cm(2.5))
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    add_page_numbers(sec)

    fig_shown = set()
    eq_i = 0
    i = 0

    def insert_figs(text):
        """Place a figure right after the paragraph that first cites it."""
        for n in re.findall(r"Figure (\d)", text):
            n = int(n)
            if n in fig_shown or n not in FIGS:
                continue
            fname, caption = FIGS[n]
            fpath = os.path.join(FIGDIR, fname)
            if not os.path.exists(fpath):
                continue
            fig_shown.add(n)
            p = para(doc, space_after=4, space_before=10, align=WD_ALIGN_PARAGRAPH.CENTER)
            p.add_run().add_picture(fpath, width=Cm(14.5))
            cap = para(doc, space_after=12, space_before=2,
                       align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            set_run(cap.add_run(f"Fig. {n}. "), 10, True)
            add_rich(cap, caption, 10)

    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()

        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        # ---------- document title ----------
        if line.startswith("# "):
            p = para(doc, space_after=14, space_before=0, line=1.5,
                     align=WD_ALIGN_PARAGRAPH.CENTER)
            add_rich(p, line[2:], 14)
            for r in p.runs:
                r.bold = True
            i += 1
            continue

        # ---------- author block ----------
        if re.match(r"^\*\*(Author|Affiliation|Corresponding author)\.\*\*", line):
            p = para(doc, space_after=4, line=1.5, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_rich(p, line, 11)
            i += 1
            continue

        # ---------- block equation ----------
        if line.startswith("$$"):
            latex = line.strip("$").strip()
            info = math["block"][eq_i] if eq_i < len(math["block"]) else None
            eq_i += 1
            if info and os.path.exists(info["file"]):
                p = para(doc, space_after=10, space_before=8, line=1.0)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0),
                                                          WD_TAB_ALIGNMENT.RIGHT)
                p.add_run().add_picture(info["file"], height=Pt(15))
                if info.get("tag"):
                    set_run(p.add_run("\t"), 11)
                    set_run(p.add_run(f"({info['tag']})"), 11)
            i += 1
            continue

        # ---------- headings ----------
        if line.startswith("### "):
            p = para(doc, space_after=6, space_before=12, line=1.5)
            add_rich(p, line[4:], 11)
            for r in p.runs:
                r.bold = True
            i += 1
            continue
        if line.startswith("## "):
            p = para(doc, space_after=6, space_before=14, line=1.5)
            add_rich(p, line[3:], 12)
            for r in p.runs:
                r.bold = True
            i += 1
            continue

        # ---------- table caption ----------
        if re.match(r"^\*\*Table [\d(]", line):
            p = para(doc, space_after=3, space_before=12, line=1.5,
                     align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            add_rich(p, line, 10)
            for r in p.runs:
                r.bold = True
            i += 1
            continue

        # ---------- markdown table ----------
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            ncol = max(len(r) for r in rows)
            fsize = 9 if ncol <= 4 else (8.5 if ncol <= 6 else 8)
            table = doc.add_table(rows=len(rows), cols=ncol)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(rows):
                for ci in range(ncol):
                    cell = table.cell(ri, ci)
                    cell.text = ""
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    cp.paragraph_format.space_after = Pt(2)
                    cp.paragraph_format.space_before = Pt(2)
                    txt = row[ci] if ci < len(row) else ""
                    add_rich(cp, txt, fsize, base_bold=(ri == 0), math=math)
                    if ri == 0:
                        shade(cell)
            three_line(table)
            table_width_pct(table, 100)
            para(doc, space_after=2, line=1.0)
            continue

        # ---------- bullet list ----------
        if line.startswith("- "):
            p = para(doc, space_after=4, line=2.0)
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            set_run(p.add_run("\u2022  "), 11)
            add_rich(p, line[2:], 11, math=math)
            i += 1
            continue

        # ---------- ordinary paragraph ----------
        p = para(doc, space_after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        add_rich(p, line, 11, math=math)
        insert_figs(line)
        i += 1

    doc.save(OUTDOC)
    print("saved:", OUTDOC)
    print("figures placed:", sorted(fig_shown))
    print("equations placed:", eq_i, "of", len(math["block"]))


if __name__ == "__main__":
    main()
