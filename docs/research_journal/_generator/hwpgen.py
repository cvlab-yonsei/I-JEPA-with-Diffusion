"""Fill the 연구일지 HWP template: date / author (left blank) / title / overview / keyword cells + multi-paragraph body."""
import struct
import cfb
from hwprec import parse, build, decompress, compress

CELL_INNER = {"date": 17280 - 1020, "title": 34561 - 1020, "body": 41954 - 1020}
FULLWIDTH = set("□○■●◦※→←↑↓∼「」『』《》【】ㆍ…")


def char_w(ch, mono):
    o = ord(ch)
    if 0xAC00 <= o <= 0xD7A3 or 0x3130 <= o <= 0x318F or 0x4E00 <= o <= 0x9FFF or ch in FULLWIDTH or o >= 0x2190 and o <= 0x22FF:
        return 1.0
    if mono:
        return 0.5
    if ch == " ":
        return 0.42
    if ch.isdigit():
        return 0.55
    if "A" <= ch <= "Z":
        return 0.64
    if "a" <= ch <= "z":
        return 0.5
    if ch in "%":
        return 0.8
    if ch in "×±≤≥":
        return 0.75
    return 0.36


def wrap(text, width_em, first_indent_em, mono):
    """Line start offsets, breaking at spaces (HWP's default Korean word-unit wrapping)."""
    starts, x, i, last_space = [0], first_indent_em, 0, None
    avail = width_em
    while i < len(text):
        w = char_w(text[i], mono)
        if x + w > avail and i > starts[-1]:
            if last_space is not None and last_space > starts[-1]:
                i = last_space + 1
            starts.append(i); x = 0.0; last_space = None
            continue
        if text[i] == " ":
            last_space = i
        x += w; i += 1
    return starts


class Doc:
    def __init__(self, template):
        self.root = cfb.read_tree(template)
        self.docinfo = parse(decompress(self.root.find("DocInfo").data))
        self.section = parse(decompress(self.root.find("BodyText/Section0").data))
        self.idmap_k = next(k for k, r in enumerate(self.docinfo) if r[0] == 0x11)
        self.cs = [k for k, r in enumerate(self.docinfo) if r[0] == 0x15]
        self.ps = [k for k, r in enumerate(self.docinfo) if r[0] == 0x19]

    # ---------------- DocInfo ----------------
    def _idmap(self, index, delta):
        tag, lv, p = self.docinfo[self.idmap_k]
        vals = list(struct.unpack("<%di" % (len(p) // 4), p))
        vals[index] += delta
        self.docinfo[self.idmap_k][2] = struct.pack("<%di" % len(vals), *vals)
        return vals[index] - 1

    def add_char_shape(self, base, size=None, bold=None):
        p = bytearray(self.docinfo[self.cs[base]][2])
        if size is not None:
            struct.pack_into("<i", p, 42, size)
        if bold is not None:
            a = struct.unpack_from("<I", p, 46)[0]
            struct.pack_into("<I", p, 46, (a | 2) if bold else (a & ~2))
        k = self.cs[-1] + 1
        self.docinfo.insert(k, [0x15, self.docinfo[self.cs[-1]][1], bytes(p)])
        self._reindex()
        return self._idmap(9, 1)

    def add_para_shape(self, base, lmargin=None, indent=None, align=None):
        p = bytearray(self.docinfo[self.ps[base]][2])
        if lmargin is not None:
            struct.pack_into("<i", p, 4, lmargin)
        if indent is not None:
            struct.pack_into("<i", p, 12, indent)
        if align is not None:
            a = struct.unpack_from("<I", p, 0)[0]
            struct.pack_into("<I", p, 0, (a & ~(7 << 2)) | (align << 2))
        k = self.ps[-1] + 1
        self.docinfo.insert(k, [0x19, self.docinfo[self.ps[-1]][1], bytes(p)])
        self._reindex()
        return self._idmap(13, 1)

    def _reindex(self):
        self.cs = [k for k, r in enumerate(self.docinfo) if r[0] == 0x15]
        self.ps = [k for k, r in enumerate(self.docinfo) if r[0] == 0x19]

    def cs_info(self, i):
        p = self.docinfo[self.cs[i]][2]
        return struct.unpack_from("<i", p, 42)[0], struct.unpack_from("<H", p, 0)[0] == 0   # size, mono (굴림체 = face 0)

    def ps_info(self, i):
        p = self.docinfo[self.ps[i]][2]
        a, lm, rm, ind = struct.unpack_from("<Iiii", p, 0)
        ls = struct.unpack_from("<I", p, 50)[0]
        return lm // 2, ind // 2, ls

    # ---------------- paragraphs ----------------
    def para_records(self, level, runs, ps, width, last, vpos):
        """runs: [(text, char_shape_id)]. Returns (records, height)."""
        text = "".join(t for t, _ in runs)
        size, mono = self.cs_info(runs[0][1])
        size = max(self.cs_info(c)[0] for _, c in runs) if runs else size
        lm, ind, ls = self.ps_info(ps)
        width_em = (width - lm) / size
        first = max(ind, 0) / size
        hang = -min(ind, 0)
        starts = wrap(text, width_em - hang / size, first, mono) if text else [0]
        if hang:   # hanging indent: first line is wider by the hang
            starts = wrap(text, width_em - hang / size, -hang / size, mono)
        spacing = size * (ls - 100) // 100
        segs = b""
        for j, s in enumerate(starts):
            col = lm + (0 if j == 0 else hang) + (max(ind, 0) if j == 0 else 0)
            segs += struct.pack("<iiiiiiiiI", s, vpos + j * (size + spacing), size, size, size * 85 // 100, spacing,
                                col, width - col, 0x60000)
        height = len(starts) * (size + spacing)
        cs_rec, pos = b"", 0
        for t, c in runs:
            if t or not cs_rec:
                cs_rec += struct.pack("<II", pos, c)
            pos += len(t)
        nchars = len(text) + 1
        hdr = struct.pack("<IIHBBHHHIH", nchars | (0x80000000 if last else 0), 0, ps, 0, 0, len(cs_rec) // 8, 0,
                          len(starts), 0, 0)
        recs = [[0x42, level, hdr]]
        if text:
            recs.append([0x43, level + 1, (text + "\r").encode("utf-16le")])
        recs.append([0x44, level + 1, cs_rec])
        recs.append([0x45, level + 1, segs])
        return recs, height

    def cells(self):
        """[(list_header_index, first_para_index, end_index)] for every table cell, in order."""
        out = []
        idx = [k for k, r in enumerate(self.section) if r[0] == 0x48]
        for j, k in enumerate(idx):
            end = idx[j + 1] if j + 1 < len(idx) else len(self.section)
            out.append((k, k + 1, end))
        return out

    def fill_cell(self, cell_no, paras, width, top_align=False):
        """paras: [(runs, ps)] -> replaces the cell's paragraphs. Returns content height."""
        k, p0, end = self.cells()[cell_no]
        level = self.section[p0][1]
        new, v = [], 0
        for j, (runs, ps) in enumerate(paras):
            recs, h = self.para_records(level, runs, ps, width, j == len(paras) - 1, v)
            new += recs; v += h
        lh = bytearray(self.section[k][2])
        struct.pack_into("<H", lh, 0, len(paras))
        if top_align:
            a = struct.unpack_from("<I", lh, 4)[0]
            struct.pack_into("<I", lh, 4, a & ~(3 << 5))
        self.section[k][2] = bytes(lh)
        self.section[p0:end] = new
        return v

    def save(self, path, prvtext):
        self.root.find("DocInfo").data = compress(build(self.docinfo))
        self.root.find("BodyText/Section0").data = compress(build(self.section))
        self.root.find("PrvText").data = prvtext.encode("utf-16le")
        cfb.write(path, self.root)
