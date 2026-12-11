"""2026.12.3 project-meeting deck, in the format of the lab's August deck: template title, template bullets (body
placeholder), plain grid tables, figures; colour limited to the template navy and greys.

    python3 build_v3.py template.pptx out.pptx img/
Numbers come from results/final_comparison.md, results/variants.md and results/ijepa_vits_in100_ep*/.
"""
import copy
import io
import sys

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SRC, OUT, IMG = sys.argv[1], sys.argv[2], sys.argv[3]
NAVY = RGBColor(0x00, 0x1D, 0x5E)      # template title colour, the only accent
GRAY = RGBColor(0x59, 0x59, 0x59)
LGRAY = RGBColor(0xA6, 0xA6, 0xA6)
FILL = RGBColor(0xF2, 0xF2, 0xF2)
BLACK = RGBColor(0, 0, 0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRID_STYLE = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid", as in the template's tables

prs = Presentation(SRC)
L_OBJ = next(l for l in prs.slide_layouts if l.name == "OBJECT")
SLDNUM = next(sh for sh in prs.slides[3].shapes if sh.is_placeholder and sh.placeholder_format.idx == 12)._element
IJEPA_FIG = next(sh for sh in prs.slides[2].shapes if sh.shape_type == 13).image.blob


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


def new_slide(title, body=None, body_box=None):
    """OBJECT layout like the template's content slides. body: [(level, text), ...] into the body placeholder
    (template bullets and sizes); body_box (x, y, w, h) moves it. Without body the placeholder is removed."""
    s = prs.slides.add_slide(L_OBJ)
    s.shapes.title.text = title
    ph = s.placeholders[1]
    if body:
        if body_box:
            ph.left, ph.top, ph.width, ph.height = (Inches(v) for v in body_box)
        tf = ph.text_frame
        for i, (lvl, t) in enumerate(body):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = t
            p.level = lvl
    else:
        ph._element.getparent().remove(ph._element)
    num = copy.deepcopy(SLDNUM)
    num.find(".//" + qn("a:fld")).find(qn("a:t")).text = str(len(prs.slides))
    s.shapes._spTree.append(num)
    return s


def text(s, x, y, w, h, lines, size=14, color=BLACK, align=PP_ALIGN.CENTER, bold=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = t
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def box(s, x, y, w, h, label, fill=WHITE, fg=BLACK, line=GRAY, size=14, dash=False):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
        if dash:
            sh.line.dash_style = 4
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, t in enumerate(label.split("\n") if label else []):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t
        r.font.size = Pt(size if i == 0 else size - 2)
        r.font.bold = i == 0
        r.font.color.rgb = fg
    return sh


def arrow(s, x1, y1, x2, y2, color=GRAY, width=1.25, dash=False, both=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = 4
    ln = c.line._get_or_add_ln()
    if both:
        etree.SubElement(ln, qn("a:headEnd")).set("type", "triangle")
    etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")


def picture(s, path, x, y, w, h):
    p = s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    p.line.color.rgb = LGRAY
    p.line.width = Pt(0.75)
    return p


def rect(s, x, y, w, h, fill=None, alpha=None, line=None, lw=1.75):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.shadow.inherit = False
    if fill is None:
        r.fill.background()
    else:
        r.fill.solid()
        r.fill.fore_color.rgb = fill
        if alpha is not None:
            srgb = r.fill._xPr.find(".//" + qn("a:srgbClr"))
            etree.SubElement(srgb, qn("a:alpha")).set("val", str(int(alpha * 1000)))
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(lw)
    return r


def table(s, x, y, col_w, rows, row_h=0.55, size=14, bold_rows=()):
    """Plain grid table like the template's (black lines, no fill, centred text)."""
    shape = s.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * len(rows)))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = GRID_STYLE
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            tf = cell.text_frame
            tf.word_wrap = True
            for k, t in enumerate(str(val).split("\n")):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.CENTER
                r = p.add_run()
                r.text = t
                r.font.size = Pt(size)
                r.font.color.rgb = BLACK
                r.font.bold = i in bold_rows
    return shape


# ---------------------------------------------------------------- cover (template slide 1); the August slides are dropped
cover = prs.slides[0]
date_shape = next(sh for sh in cover.shapes if sh.has_text_frame and sh.text_frame.text.startswith("202"))
runs = date_shape.text_frame.paragraphs[0].runs
runs[0].text = "2026.12.3"
for r in runs[1:]:
    r._r.getparent().remove(r._r)
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst)[1:]:
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)

# ---------------------------------------------------------------- I-JEPA + evaluation
s = new_slide("자기지도 사전학습: I-JEPA", [
    (0, "context로 가려진 영역의 표현을 예측"),
    (1, "레이블 없이 사전학습 (특징 공간에서 예측)"),
    (0, "평가: ImageNet-100 fine-tune 정확도"),
    (0, "개선: diffusion 기반 재생성 증강"),
], body_box=(0.92, 1.85, 7.3, 4.9))
s.shapes.add_picture(io.BytesIO(IJEPA_FIG), Inches(8.45), Inches(2.3), Inches(3.95), Inches(3.87))
text(s, 8.45, 6.2, 3.95, 0.35, ["Assran et al., I-JEPA (CVPR 2023)"], size=11, color=GRAY)

# ---------------------------------------------------------------- 3. diffusion regeneration
K = 113955
s = new_slide("Diffusion 기반 재생성 증강", [
    (0, "학습 이미지 128만 장 전체를 diffusion 모델로 재생성 (레이블 미사용)"),
    (1, "의미·배치는 유지, 질감·색·세부만 변화 / 노이즈 강도 3단계"),
], body_box=(0.92, 1.85, 11.5, 1.3))
ih, y0 = 1.2, 3.3
cy = y0 + ih / 2
picture(s, f"{IMG}/{K}_real.png", 0.95, y0, ih, ih)
text(s, 0.75, y0 + ih + 0.03, ih + 0.4, 0.3, ["원본"], size=12, color=GRAY)
steps = [("VA-VAE", "인코더", 1.55), ("노이즈 추가", "t*·z + (1−t*)·ε", 1.95), ("LightningDiT", "디노이징", 1.75), ("VA-VAE", "디코더", 1.55)]
gap, x, prev = 0.42, 0.95 + ih + 0.42, 0.95 + ih
xs = []
for a, b, w in steps:
    arrow(s, prev + 0.03, cy, x - 0.03, cy)
    hi = a == "LightningDiT"
    box(s, x, cy - 0.42, w, 0.84, f"{a}\n{b}", fill=NAVY if hi else WHITE, fg=WHITE if hi else BLACK, line=None if hi else GRAY)
    xs.append((x, w))
    prev = x + w
    x += w + gap
arrow(s, prev + 0.03, cy, x - 0.03, cy)
picture(s, f"{IMG}/{K}_t035.png", x, y0, ih, ih)
text(s, x - 0.2, y0 + ih + 0.03, ih + 0.4, 0.3, ["재생성"], size=12, color=GRAY)
lx0, lx1 = xs[1][0] - 0.12, xs[2][0] + xs[2][1] + 0.12
box(s, lx0, cy - 0.6, lx1 - lx0, 1.2, None, fill=None, line=LGRAY, dash=True)
text(s, lx0, cy + 0.62, lx1 - lx0, 0.3, ["잠재 공간에서 일부만 노이즈화한 뒤 복원 (SDEdit)"], size=12, color=GRAY)
ey, ew, eg = 5.05, 1.45, 0.25
for i, (lab, name) in enumerate([("원본", "real"), ("약 (t* = 0.5)", "t050"), ("중 (t* = 0.35)", "t035"), ("강 (t* = 0.25)", "t025")]):
    ex = 0.95 + i * (ew + eg)
    picture(s, f"{IMG}/{K}_{name}.png", ex, ey, ew, ew)
    text(s, ex - 0.1, ey + ew + 0.03, ew + 0.2, 0.3, [lab], size=12, bold=name == "t035")
text(s, 7.95, 5.2, 4.5, 1.6, ["노이즈 강도가 클수록 세부 변화가 커짐", "강도별 128만 장씩 총 384만 장 생성",
                              "최종 방법은 중간 강도(t* = 0.35) 사용"], size=14, color=BLACK, align=PP_ALIGN.LEFT)

# ---------------------------------------------------------------- 3. JEPA with regenerated pairs
s = new_slide("재생성 이미지를 활용한 JEPA 학습", [
    (0, "원본–재생성 쌍: 한쪽을 보고 다른 쪽의 가려진 영역 표현 예측"),
    (1, "방향은 무작위 (그림은 재생성 → 원본), 배치의 50%를 쌍으로 구성"),
    (0, "분포 정규화(SIGReg)로 표현 붕괴 방지"),
], body_box=(0.92, 1.85, 11.5, 1.75))
ih, ix, yc, yt = 1.3, 1.0, 3.75, 5.6
picture(s, f"{IMG}/{K}_t035.png", ix, yc, ih, ih)
picture(s, f"{IMG}/{K}_real.png", ix, yt, ih, ih)
for bx_, by_, bw_, bh_ in [(0.12, 0.08, 0.42, 0.36), (0.55, 0.5, 0.38, 0.4)]:
    rect(s, ix + bx_ * ih, yc + by_ * ih, bw_ * ih, bh_ * ih, fill=RGBColor(0x40, 0x40, 0x40), alpha=80)
    rect(s, ix + bx_ * ih, yt + by_ * ih, bw_ * ih, bh_ * ih, line=NAVY, lw=2)
text(s, ix - 0.3, yc + ih + 0.02, ih + 0.6, 0.3, ["재생성 (context)"], size=12, color=GRAY)
text(s, ix - 0.3, yt + ih + 0.02, ih + 0.6, 0.3, ["원본 (target)"], size=12, color=GRAY)
r1, r2 = yc + ih / 2, yt + ih / 2
ex_, ew_ = 3.0, 1.8
box(s, ex_, r1 - 0.4, ew_, 0.8, "Context 인코더", fill=NAVY, fg=WHITE, line=None)
box(s, ex_, r2 - 0.4, ew_, 0.8, "Target 인코더\n(EMA)", fill=WHITE, fg=BLACK, line=GRAY)
arrow(s, ix + ih + 0.05, r1, ex_ - 0.05, r1)
arrow(s, ix + ih + 0.05, r2, ex_ - 0.05, r2)
arrow(s, ex_ + ew_ / 2, r1 + 0.45, ex_ + ew_ / 2, r2 - 0.45, color=LGRAY, dash=True)
text(s, ex_ + ew_ / 2 + 0.05, (r1 + r2) / 2 - 0.17, 0.8, 0.3, ["EMA"], size=12, color=GRAY, align=PP_ALIGN.LEFT)
px, pw = 5.55, 1.6
box(s, px, r1 - 0.4, pw, 0.8, "Predictor", fill=NAVY, fg=WHITE, line=None)
arrow(s, ex_ + ew_ + 0.05, r1, px - 0.05, r1)
box(s, px, (r1 + r2) / 2 - 0.25, pw, 0.5, "분포 정규화", fill=FILL, fg=BLACK, line=None, size=13)
arrow(s, ex_ + ew_ + 0.05, r1 + 0.25, px - 0.05, (r1 + r2) / 2, color=LGRAY)
tx = 8.0
for yy in (r1, r2):
    for i in range(4):
        sq = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(tx + i * 0.38), Inches(yy - 0.16), Inches(0.32), Inches(0.32))
        sq.fill.solid()
        sq.fill.fore_color.rgb = NAVY
        sq.line.color.rgb = WHITE
        sq.shadow.inherit = False
arrow(s, px + pw + 0.05, r1, tx - 0.07, r1)
arrow(s, ex_ + ew_ + 0.05, r2, tx - 0.07, r2)
text(s, tx - 0.2, r1 - 0.52, 1.9, 0.3, ["예측한 표현"], size=12, color=GRAY)
text(s, tx - 0.2, r2 + 0.2, 1.9, 0.3, ["target의 가려진 영역 표현"], size=12, color=GRAY)
mx = tx + 0.73
arrow(s, mx, r1 + 0.22, mx, r2 - 0.22, color=BLACK, width=1.5, both=True)
text(s, mx + 0.1, (r1 + r2) / 2 - 0.18, 1.0, 0.35, ["L1 손실"], size=13, bold=True, align=PP_ALIGN.LEFT)

# ---------------------------------------------------------------- results
s = new_slide("실험 결과", [
    (0, "베이스라인 대비 영상 분류 정확도 +6.6%p (83.8 → 90.4)"),
], body_box=(0.92, 1.85, 11.5, 0.9))
table(s, 2.9, 3.0, [4.0, 3.5], [
    ["방법", "영상 분류 정확도"],
    ["I-JEPA (베이스라인)", "83.8"],
    ["Ours", "90.4"]], row_h=0.65, bold_rows=(2,))
text(s, 2.9, 5.05, 7.5, 0.35, ["ViT-S/16, ImageNet-100 fine-tune top-1 (%), 베이스라인은 20 epoch 사전학습"], size=12, color=GRAY,
     align=PP_ALIGN.LEFT)

# ---------------------------------------------------------------- yearly targets
s = new_slide("연차별 목표 (재설정안)", [
    (0, "데이터셋: ImageNet-100"),
    (0, "기준 성능: I-JEPA (ViT-S/16, 20 epoch 사전학습)"),
    (0, "향후 계획: ViT-B 확장, Pascal VOC 검출·분할 전이 평가"),
], body_box=(0.92, 4.0, 11.5, 2.4))
table(s, 1.99, 2.2, [1.56] * 6, [["", "기준 성능", "5차년도", "6차년도", "7차년도", "8차년도"],
                                 ["영상 분류\n정확도", "83.8%", "84", "86.5", "89", "91.5"]], row_h=0.72)

prs.save(OUT)
print("saved", OUT, "slides", len(prs.slides))
