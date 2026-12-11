import sys
from hwpgen import Doc, CELL_INNER
import journals

TEMPLATE = sys.argv[1]
OUT = sys.argv[2]
PAGE_BODY = 65764          # A4 minus margins, header, footer (HWPUNIT)
ROWS_FIXED = 2048


def style(doc, who):
    """Same look for every journal: 함초롬바탕 10pt, 160%, bold numbered headings, '- ' items on a 10pt left margin."""
    bold = doc.add_char_shape(0, bold=True)
    return dict(body=(0, 0), h=(bold, 0), sub=(bold, 0), item=(0, 10), bold=bold, val=(0, 0), date=(0, 0), sub2=(0, 10))


def body_paras(text, st):
    out = []
    for line in text.splitlines():
        if line.startswith("# "):
            cs, ps = st["h"]; out.append(([(line[2:], cs)], ps))
        elif line.startswith("## "):
            cs, ps = st["sub"]; out.append(([(line[3:], cs)], ps))
        elif line.startswith("* "):
            lab, rest = line[2:].split("|", 1)
            cs, ps = st["item"]; out.append(([("- " + lab, st["bold"]), (rest, cs)], ps))
        elif line.startswith("> "):
            cs, ps = st["sub2"]; out.append(([(line[2:], cs)], ps))
        elif line.startswith("- "):
            cs, ps = st["item"]
            t = line
            out.append(([(t, cs)], ps))
        else:
            cs, ps = st["body"]; out.append(([(line, cs)], ps))
    return out


for who in sys.argv[3:]:
    J = getattr(journals, who)
    doc = Doc(TEMPLATE)
    st = style(doc, who)
    h_date = doc.fill_cell(1, [([(J["date"], st["date"][0])], st["date"][1])], CELL_INNER["date"])
    h_t = doc.fill_cell(5, [([(J["title"], st["val"][0])], st["val"][1])], CELL_INNER["title"])
    h_o = doc.fill_cell(7, [([(J["overview"], st["val"][0])], st["val"][1])], CELL_INNER["title"])
    h_k = doc.fill_cell(9, [([(J["keyword"], st["val"][0])], st["val"][1])], CELL_INNER["title"])
    paras = body_paras(J["body"], st)
    h_b = doc.fill_cell(10, paras, CELL_INNER["body"], top_align=True)
    rows = sum(max(ROWS_FIXED, h + 282) for h in (h_date, h_t, h_o, h_k))
    cap1 = PAGE_BODY - 283 - rows - 282
    cap2 = PAGE_BODY - 282
    pages = 1 + max(0, h_b - cap1) / cap2
    prv = (f"<실험날짜><{J['date']}><작성자><>\r\n<실험제목><{J['title']}>\r\n<실험개요><{J['overview']}>\r\n"
           f"<Keyword><{J['keyword']}>\r\n<" + J["body"].replace("\n", " ").replace("# ", "")[:600] + ">\r\n")
    doc.save(f"{OUT}/{J['file']}", prv)
    nchar = sum(len(t) for p in paras for t, _ in p[0])
    print(f"{who}: {len(paras)} paragraphs, {nchar} chars | rows {rows} | body height {h_b} "
          f"(page1 cap {cap1}, page2 cap {cap2}) -> est. {pages:.2f} pages -> {J['file']}")
