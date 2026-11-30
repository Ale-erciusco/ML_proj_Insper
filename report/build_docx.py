"""Build report/report.docx from report/report.md with python-docx (academic layout).

    python report/build_docx.py            (writes report/report.docx)

Markdown subset used by report.md:
  '# title' followed by author/affiliation lines, '**Abstract.** ...', '**Keywords:** ...'
  '## n. Section', '### n.m Subsection', paragraphs, '- ' bullets
  '$$ equation $$ (n)'                       numbered display equation
  '![Figure n. caption](path){h=3.0}'        figure (optional max height, inches), caption below
  '*Table n. caption*' then a pipe table      table caption above, three-rule table
  inline **bold**, *italic* and $math$ (x_n, x_{ab}, x^k, x^{ab}). Bullets under 'References' become hanging-indent entries.
"""
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "report.md")
OUT = os.path.join(HERE, "report.docx")
SERIF, MATH = "Times New Roman", "Cambria Math"
TEXT_W = 6.27  # inches: A4 width minus 1-inch margins
MAX_W, MAX_H = 5.9, 4.0
RUNNING_TITLE = "Learning to cooperate in an iterated trade war"
GREY = RGBColor(0x55, 0x55, 0x55)


def set_font(run, name=SERIF, size=None, bold=None, italic=None, color=None):
    run.font.name = name
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


SUBSUP = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\}|_[^\s{(]|\^[^\s{(])")


def add_math(par, text, name=SERIF, size=None):
    """Math text: x_n / x_{ab} become subscripts, x^k / x^{ab} superscripts."""
    runs = []
    for tok in SUBSUP.split(text):
        if not tok:
            continue
        if SUBSUP.fullmatch(tok):
            run = par.add_run(tok[2:-1] if tok[1] == "{" else tok[1:])
            run.font.subscript = tok[0] == "_"
            run.font.superscript = tok[0] == "^"
        else:
            run = par.add_run(tok)
        set_font(run, name=name, size=size)
        runs.append(run)
    return runs


def add_inline(par, text, size=None, italic=False):
    """Add text with **bold**, *italic* and $math$ spans; returns the new runs."""
    runs = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\$[^$]+\$)", text):
        if not part:
            continue
        if part.startswith("$"):
            runs += add_math(par, part[1:-1], size=size)
            continue
        if part.startswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*"):
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        if italic:
            run.italic = True
        if size:
            run.font.size = Pt(size)
        runs.append(run)
    return runs


def fmt(p, before=0, after=4, align=None, keep_next=False, indent=None, first=None):
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if align is not None:
        p.alignment = align
    pf.keep_with_next = keep_next
    if indent is not None:
        pf.left_indent = pf.right_indent = Inches(indent)
    if first is not None:
        pf.first_line_indent = Inches(first)


def caption(doc, text, above=False):
    """'Figure n. text' / 'Table n. text' with a bold label (tables: above, figures: below)."""
    text = text.strip().strip("*")
    m = re.match(r"((?:Figure|Table) \d+\.)\s*(.*)", text)
    label, rest = (m.group(1), m.group(2)) if m else ("", text)
    p = doc.add_paragraph()
    fmt(p, before=6 if above else 2, after=3 if above else 8,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_next=above)
    if label:
        set_font(p.add_run(label + " "), size=9.5, bold=True)
    add_inline(p, rest, size=9.5)


def border(cell, edge, size):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))  # eighths of a point
    el.set(qn("w:color"), "000000")
    borders.append(el)


def add_table(doc, rows):
    """Three-rule table: thick top and bottom rules, thin rule under the header, no verticals."""
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], cells[2:]
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    last = len(body)
    for i, row in enumerate([header] + body):
        table.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, txt in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            fmt(p, before=1, after=1, keep_next=i < last,
                align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            add_inline(p, txt, size=9.5)
            if i == 0:
                for r in p.runs:
                    r.bold = True
                border(cell, "top", 12)
                border(cell, "bottom", 6)
            if i == last:
                border(cell, "bottom", 12)
    fmt(doc.add_paragraph(), after=2)


def add_image(doc, path, max_h):
    full = os.path.normpath(os.path.join(HERE, path))
    with Image.open(full) as im:
        w, h = im.size
    p = doc.add_paragraph()
    fmt(p, before=6, after=0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True)
    p.add_run().add_picture(full, width=Inches(min(MAX_W, max_h * w / h)))


def add_equation(doc, expr, number):
    """Centred display equation with a right-aligned equation number."""
    p = doc.add_paragraph()
    fmt(p, before=3, after=5)
    stops = p.paragraph_format.tab_stops
    stops.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    set_font(p.add_run("\t"), size=11)
    add_math(p, expr.strip(), name=MATH, size=10.5)
    set_font(p.add_run("\t" + number), size=11)


def add_field(par, instr):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), instr)
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    par._p.append(fld)


def bottom_rule(par, size=6):
    p_pr = par._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", str(size)), ("w:space", "4"), ("w:color", "000000")):
        b.set(qn(k), v)
    bdr.append(b)
    p_pr.append(bdr)


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)  # A4
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    sec.header_distance = sec.footer_distance = Inches(0.5)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = SERIF, Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.08
    for name, size, italic, before, after in (("Heading 1", 12, False, 12, 4),
                                               ("Heading 2", 11, True, 8, 3)):
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold, st.font.italic = SERIF, Pt(size), True, italic
        st.font.color.rgb = RGBColor(0, 0, 0)
        rfonts = st.element.rPr.rFonts
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            rfonts.attrib.pop(qn(attr), None)  # drop theme fonts so the serif applies
        rfonts.set(qn("w:ascii"), SERIF)
        rfonts.set(qn("w:hAnsi"), SERIF)
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
        st.paragraph_format.keep_with_next = True
    # running header from page 2, centred page numbers on every page
    sec.different_first_page_header_footer = True
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_font(hp.add_run(RUNNING_TITLE), size=9, italic=True, color=GREY)
    bottom_rule(hp, size=4)
    for footer in (sec.footer, sec.first_page_footer):
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(fp, "PAGE")


def title_block(doc, title, meta):
    p = doc.add_paragraph()
    fmt(p, after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run(title), size=17, bold=True)
    for k, line in enumerate(meta):
        p = doc.add_paragraph()
        fmt(p, after=2 if k < len(meta) - 1 else 12, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_font(p.add_run(line), size=12 if k == 0 else 10, italic=k > 0)


def modern_word(doc):
    """Mark the file as Word 2013+ so Word does not open it in Compatibility Mode."""
    settings = doc.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    for cs in compat.findall(qn("w:compatSetting")):
        if cs.get(qn("w:name")) == "compatibilityMode":
            compat.remove(cs)
    cs = OxmlElement("w:compatSetting")
    for k, v in (("w:name", "compatibilityMode"), ("w:uri", "http://schemas.microsoft.com/office/word"),
                 ("w:val", "15")):
        cs.set(qn(k), v)
    compat.append(cs)


def build(out=OUT):
    with open(SRC, encoding="utf8") as f:
        lines = f.read().splitlines()
    doc = Document()
    modern_word(doc)
    setup(doc)
    i, section = 0, ""
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            title, meta = line[2:], []
            i += 1
            while i < len(lines) and not lines[i].startswith("**"):
                if lines[i].strip():
                    meta.append(lines[i].strip())
                i += 1
            title_block(doc, title, meta)
            continue
        if line.startswith("**Abstract.**") or line.startswith("**Keywords:**"):
            is_kw = line.startswith("**Keywords")
            p = doc.add_paragraph()
            fmt(p, after=14 if is_kw else 4, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=0.45)
            add_inline(p, line, size=10)
            if is_kw:
                bottom_rule(p)
        elif line.startswith("## "):
            section = line[3:]
            doc.add_heading(section, level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=2)
        elif line.startswith("$$"):
            m = re.match(r"\$\$(.*)\$\$\s*\((\d+)\)", line)
            add_equation(doc, m.group(1), f"({m.group(2)})")
        elif line.startswith("!["):
            m = re.match(r"!\[(.*)\]\(([^)]*)\)(\{h=([\d.]+)\})?", line)
            add_image(doc, m.group(2), float(m.group(4)) if m.group(4) else MAX_H)
            caption(doc, m.group(1))
        elif line.startswith("*Table"):
            caption(doc, line, above=True)
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            add_table(doc, rows)
            continue
        elif line.startswith("- ") and "References" in section:
            p = doc.add_paragraph()
            fmt(p, after=3, align=WD_ALIGN_PARAGRAPH.LEFT, first=-0.3)
            p.paragraph_format.left_indent = Inches(0.3)
            add_inline(p, line[2:], size=10)
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            fmt(p, after=2, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            add_inline(p, line[2:])
        else:
            p = doc.add_paragraph()
            fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            add_inline(p, line)
        i += 1
    doc.core_properties.title = "Learning to Cooperate in an Iterated Trade War"
    doc.core_properties.author = "Author 1, Author 2"
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else OUT)
