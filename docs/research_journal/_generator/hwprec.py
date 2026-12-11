"""Minimal HWP 5.0 record reader/writer (BodyText / DocInfo streams)."""
import struct, zlib
TAGS = {0x42: "PARA_HEADER", 0x43: "PARA_TEXT", 0x44: "PARA_CHAR_SHAPE", 0x45: "PARA_LINE_SEG", 0x46: "PARA_RANGE_TAG",
        0x47: "CTRL_HEADER", 0x48: "LIST_HEADER", 0x49: "PAGE_DEF", 0x4A: "FOOTNOTE_SHAPE", 0x4B: "PAGE_BORDER_FILL",
        0x4C: "SHAPE_COMPONENT", 0x4D: "TABLE", 0x10: "DOC_PROPS", 0x11: "ID_MAPPINGS", 0x12: "BIN_DATA", 0x13: "FACE_NAME",
        0x14: "BORDER_FILL", 0x15: "CHAR_SHAPE", 0x16: "TAB_DEF", 0x17: "NUMBERING", 0x18: "BULLET", 0x19: "PARA_SHAPE",
        0x1A: "STYLE", 0x1B: "DOC_DATA", 0x1C: "DISTRIBUTE_DOC_DATA", 0x1E: "COMPATIBLE_DOCUMENT", 0x1F: "LAYOUT_COMPATIBILITY",
        0x20: "TRACKCHANGE", 0x5E: "MEMO_LIST", 0x5C: "FORBIDDEN_CHAR"}

def decompress(b):
    return zlib.decompress(b, -15)

def compress(b):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(b) + c.flush()

def parse(data):
    recs, i = [], 0
    while i < len(data):
        h, = struct.unpack_from("<I", data, i); i += 4
        tag, level, size = h & 0x3FF, (h >> 10) & 0x3FF, (h >> 20) & 0xFFF
        if size == 0xFFF:
            size, = struct.unpack_from("<I", data, i); i += 4
        recs.append([tag, level, data[i:i + size]]); i += size
    return recs

def build(recs):
    out = bytearray()
    for tag, level, payload in recs:
        n = len(payload)
        if n >= 0xFFF:
            out += struct.pack("<II", tag | (level << 10) | (0xFFF << 20), n)
        else:
            out += struct.pack("<I", tag | (level << 10) | (n << 20))
        out += payload
    return bytes(out)

CTRL_CHARS_EXT = {1, 2, 3, 11, 12, 14, 15, 16, 17, 18, 21, 22, 23}   # 8-wchar (16-byte) inline/extended controls
CTRL_CHARS_INL = {4, 5, 6, 7, 8, 9, 19, 20}

def text_of(payload):
    """Visible text of a PARA_TEXT payload, with controls shown as <c#>."""
    w = struct.unpack("<%dH" % (len(payload) // 2), payload)
    out, i = [], 0
    while i < len(w):
        c = w[i]
        if c < 32:
            if c in CTRL_CHARS_EXT or c in CTRL_CHARS_INL:
                ident = bytes(struct.pack("<4H", *w[i+1:i+5]))[:4][::-1].decode("latin1", "replace") if c in CTRL_CHARS_EXT else ""
                out.append(f"<c{c}{':' + ident if ident else ''}>"); i += 8; continue
            out.append({13: "\\r", 10: "\\n", 9: "\\t", 24: "-", 30: "~", 31: " "}.get(c, f"<{c}>")); i += 1; continue
        out.append(chr(c)); i += 1
    return "".join(out)
