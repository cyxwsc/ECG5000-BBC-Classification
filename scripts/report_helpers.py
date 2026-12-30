"""Small python-docx helpers for a clean Chinese academic report layout."""

from __future__ import annotations

from pathlib import Path

from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


NAVY = RGBColor(0x1F, 0x3A, 0x5F)
DARK = RGBColor(0x1F, 0x29, 0x37)
GRAY = RGBColor(0x59, 0x63, 0x70)
ACCENT = RGBColor(0xC2, 0x41, 0x0C)


def set_run_font(run, east="宋体", ascii_font="Times New Roman", size=12, bold=None,
                 color=None, italic=None):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def style_document(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    specs = {
        "Heading 1": (16, True, 15, 8),
        "Heading 2": (13.5, True, 11, 5),
        "Heading 3": (12, True, 8, 3),
    }
    for name, (size, bold, before, after) in specs.items():
        st = styles[name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = bold
        st.font.color.rgb = NAVY
        st._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.line_spacing = 1.25


def add_rich(paragraph, text, east="宋体", ascii_font="Times New Roman", size=12,
             color=DARK, bold=False):
    """Add text supporting **bold** segments."""
    parts = text.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        run = paragraph.add_run(part)
        set_run_font(run, east=east, ascii_font=ascii_font, size=size,
                     bold=(bold or idx % 2 == 1), color=color)


def body(doc, text, indent=True, space_after=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    add_rich(p, text, size=size)
    return p


def heading(doc, text, level=1):
    p = doc.add_heading(level=level)
    run = p.add_run(text)
    sizes = {1: 16, 2: 13.5, 3: 12}
    set_run_font(run, east="黑体", size=sizes[level], bold=True, color=NAVY)
    return p


def caption(doc, text, before=3, after=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = False
    add_rich(p, text, east="宋体", size=10.5, color=GRAY)
    return p


def table_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    add_rich(p, text, east="黑体", size=10.5, color=NAVY, bold=True)
    return p


def add_figure(doc, image_path, width_cm=15.5, caption_text=""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(image_path), width=Cm(width_cm))
    if caption_text:
        caption(doc, caption_text)


def _shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")


def _cell_margins(table, top=45, bottom=45, left=80, right=80):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for edge, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tbl_pr.append(mar)


def _table_borders(table, color="A9B4C2", sz="4"):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), sz)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)
        borders.append(node)
    tbl_pr.append(borders)


def _set_cell(cell, text, bold=False, color=DARK, size=9.5, fill=None, align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align or WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    add_rich(p, str(text), east="宋体", size=size, color=color, bold=bold)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    if fill:
        _shade(cell, fill)


def add_table(doc, headers, rows, widths_cm, caption_text=None, size=9.5,
              left_align_cols=(), first_col_bold=False, keep_together=True):
    if caption_text:
        table_caption(doc, caption_text)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    table._tbl.tblPr.append(OxmlElement("w:tblLayout"))
    table._tbl.tblPr[-1].set(qn("w:type"), "fixed")
    _table_borders(table)
    _cell_margins(table)
    hdr = table.rows[0]
    tr_pr = hdr._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for i, text in enumerate(headers):
        cell = hdr.cells[i]
        cell.width = Cm(widths_cm[i])
        _set_cell(cell, text, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), size=size,
                  fill="1F3A5F")
    for r_idx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].width = Cm(widths_cm[i])
            align = WD_ALIGN_PARAGRAPH.LEFT if i in left_align_cols else WD_ALIGN_PARAGRAPH.CENTER
            _set_cell(cells[i], text, bold=(first_col_bold and i == 0), size=size,
                      fill="F3F6FA" if r_idx % 2 == 0 else None, align=align)
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    if keep_together:
        # Prevent small result tables from breaking across pages.  Word honours
        # "keep with next" on all but the final row; LibreOffice does as well.
        for row in table.rows[:-1]:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    # Small spacer after the table.
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(1)
    spacer.paragraph_format.line_spacing = 1.0
    return table


def add_code(doc, lines, caption_text=None):
    if caption_text:
        table_caption(doc, caption_text)
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _table_borders(table, color="D4D9E0", sz="4")
    _cell_margins(table, top=80, bottom=80, left=120, right=120)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))
    cell = table.rows[0].cells[0]
    cell.width = Cm(16.0)
    _shade(cell, "F7F9FB")
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.08
    p.paragraph_format.space_after = Pt(0)
    for idx, line in enumerate(lines):
        if idx:
            p.add_run().add_break()
        run = p.add_run(line)
        set_run_font(run, east="宋体", ascii_font="Consolas", size=8.5, color=DARK)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0
    return table


def add_bullets(doc, items, size=12):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.35)
        p.paragraph_format.line_spacing = 1.4
        p.paragraph_format.space_after = Pt(2)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_rich(p, item, size=size)


def add_callout(doc, title, text):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _table_borders(table, color="F1B27A", sz="6")
    _cell_margins(table, top=110, bottom=110, left=160, right=160)
    cell = table.rows[0].cells[0]
    cell.width = Cm(16.0)
    _shade(cell, "FFF8F1")
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.4
    add_rich(p, title + "  ", east="黑体", size=11, color=ACCENT, bold=True)
    add_rich(p, text, size=11, color=DARK)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(3)
    spacer.paragraph_format.line_spacing = 1.0


def _field(paragraph, instr, placeholder="1", size=9):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = f" {instr} "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text_el = OxmlElement("w:t")
    text_el.text = placeholder
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_sep)
    run._r.append(text_el)
    run._r.append(fld_end)
    set_run_font(run, east="宋体", size=size, color=GRAY)


def _bottom_border(paragraph, color="B7C4D4", sz=6):
    p_pr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    p_pr.append(pbdr)


def add_header_footer(section, header_text):
    section.different_first_page_header_footer = True
    header = section.header
    hp = header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = hp.add_run(header_text)
    set_run_font(run, east="宋体", size=9, color=GRAY)
    _bottom_border(hp)
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("第 ")
    set_run_font(run, east="宋体", size=9, color=GRAY)
    _field(fp, "PAGE", "1")
    run = fp.add_run(" 页 / 共 ")
    set_run_font(run, east="宋体", size=9, color=GRAY)
    _field(fp, "NUMPAGES", "1")
    run = fp.add_run(" 页")
    set_run_font(run, east="宋体", size=9, color=GRAY)


def add_page_break(doc):
    return doc.add_page_break()


def add_hyperlink(paragraph, text, url, size=11, east="宋体", ascii_font="Times New Roman"):
    """Append a clickable external hyperlink to an existing paragraph."""
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    r_fonts.set(qn("w:ascii"), ascii_font)
    r_fonts.set(qn("w:hAnsi"), ascii_font)
    r_fonts.set(qn("w:eastAsia"), east)
    r_pr.append(r_fonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    r_pr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    r_pr.append(underline)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(round(size * 2))))
    r_pr.append(sz)
    new_run.append(r_pr)
    text_el = OxmlElement("w:t")
    text_el.set(qn("xml:space"), "preserve")
    text_el.text = text
    new_run.append(text_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def add_toc_field(doc, levels="1-3"):
    """Insert a Word TOC field; fields are refreshed by Word during export."""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f' TOC \\o "{levels}" \\h \\z \\u '
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "目录将在 Word 中自动更新"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(placeholder)
    run._r.append(end)
    return p
