"""Minimal Compound File Binary (OLE2, v3, 512-byte sectors) writer + reader of an olefile tree into nodes."""
import math, struct
import olefile

FREESECT, ENDOFCHAIN, FATSECT, NOSTREAM = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD, 0xFFFFFFFF
SEC, MINI, CUTOFF = 512, 64, 4096


class Node:
    def __init__(self, name, typ, data=b"", clsid=b"\0" * 16, state=b"\0" * 4, ctime=b"\0" * 8, mtime=b"\0" * 8):
        self.name, self.type, self.data = name, typ, data
        self.clsid, self.state, self.ctime, self.mtime = clsid, state, ctime, mtime
        self.children = []
        self.left = self.right = self.child = NOSTREAM
        self.color, self.start, self.size, self.sid = 1, 0, 0, None

    def find(self, path):
        n = self
        for part in path.split("/"):
            n = next(c for c in n.children if c.name == part)
        return n


def read_tree(path):
    ole = olefile.OleFileIO(path)
    ole.directory_fp.seek(0)
    raw = ole.directory_fp.read()

    def mk(entry):
        r = raw[entry.sid * 128:(entry.sid + 1) * 128]
        typ = entry.entry_type
        data = ole.openstream(ole._find_path(entry)).read() if typ == 2 else b""
        n = Node(entry.name, typ, data, r[80:96], r[96:100], r[100:108], r[108:116])
        n.children = [mk(k) for k in entry.kids]
        return n

    def _find_path(entry, acc=None):
        return None
    # olefile has no public sid->path; build it while walking
    def walk(entry, prefix):
        r = raw[entry.sid * 128:(entry.sid + 1) * 128]
        p = prefix + [entry.name] if entry.entry_type != 5 else []
        data = ole.openstream(p).read() if entry.entry_type == 2 else b""
        n = Node(entry.name, entry.entry_type, data, r[80:96], r[96:100], r[100:108], r[108:116])
        n.children = [walk(k, p) for k in entry.kids]
        return n
    root = walk(ole.root, [])
    ole.close()
    return root


def _key(n):
    return (len(n.name), n.name.upper())


def write(path, root):
    root.name, root.type = "Root Entry", 5
    nodes, order = [root], [root]
    root.sid = 0
    # breadth-first sid assignment, each storage's children sorted
    i = 0
    while i < len(order):
        n = order[i]; i += 1
        kids = sorted(n.children, key=_key)
        for k in kids:
            k.sid = len(nodes); nodes.append(k); order.append(k)
        n.child = _tree(kids) if kids else NOSTREAM

    # mini stream + mini FAT for small streams, regular sectors for big ones
    ministream, minifat = bytearray(), []
    bigs = []
    for n in nodes:
        if n.type != 2:
            continue
        n.size = len(n.data)
        if n.size == 0:
            n.start = ENDOFCHAIN
        elif n.size < CUTOFF:
            k = math.ceil(n.size / MINI); s = len(minifat)
            minifat += [s + j + 1 for j in range(k - 1)] + [ENDOFCHAIN]
            n.start = s
            ministream += n.data + b"\0" * (k * MINI - n.size)
        else:
            bigs.append(n)
    n_dir = math.ceil(len(nodes) / 4)
    n_mf = math.ceil(len(minifat) / 128)
    n_ms = math.ceil(len(ministream) / SEC)
    n_big = [math.ceil(len(n.data) / SEC) for n in bigs]
    n_data = n_dir + n_mf + n_ms + sum(n_big)
    nfat = 1
    while nfat * 128 < n_data + nfat:
        nfat += 1
    assert nfat <= 109
    fat = [FREESECT] * (nfat * 128)
    for s in range(nfat):
        fat[s] = FATSECT
    cur = nfat

    def chain(k):
        nonlocal cur
        if k == 0:
            return ENDOFCHAIN
        s = cur
        for j in range(k):
            fat[s + j] = s + j + 1 if j < k - 1 else ENDOFCHAIN
        cur += k
        return s

    dir_start = chain(n_dir)
    mf_start = chain(n_mf)
    ms_start = chain(n_ms)
    root.start, root.size = (ms_start if n_ms else ENDOFCHAIN), len(ministream)
    for n, k in zip(bigs, n_big):
        n.start = chain(k)

    def entry(n):
        name = n.name.encode("utf-16le") + b"\0\0"
        assert len(name) <= 64, n.name
        start, size = (n.start, n.size) if n.type in (2, 5) else (0, 0)
        return (name.ljust(64, b"\0") + struct.pack("<HBB", len(name), n.type, n.color)
                + struct.pack("<III", n.left, n.right, n.child) + n.clsid + n.state + n.ctime + n.mtime
                + struct.pack("<IQ", start, size))
    empty = b"\0" * 64 + struct.pack("<HBB", 0, 0, 0) + struct.pack("<III", NOSTREAM, NOSTREAM, NOSTREAM) + b"\0" * 48
    dirb = b"".join(entry(n) for n in nodes) + empty * (n_dir * 4 - len(nodes))
    mfb = struct.pack("<%dI" % (n_mf * 128), *(minifat + [FREESECT] * (n_mf * 128 - len(minifat)))) if n_mf else b""

    hdr = bytearray(512)
    hdr[0:8] = bytes.fromhex("D0CF11E0A1B11AE1")
    struct.pack_into("<HHHHH", hdr, 24, 0x3E, 3, 0xFFFE, 9, 6)
    struct.pack_into("<IIIIIIIII", hdr, 40, 0, nfat, dir_start, 0, CUTOFF, mf_start if n_mf else ENDOFCHAIN, n_mf,
                     ENDOFCHAIN, 0)
    difat = list(range(nfat)) + [FREESECT] * (109 - nfat)
    struct.pack_into("<109I", hdr, 76, *difat)

    body = struct.pack("<%dI" % len(fat), *fat) + dirb + mfb
    body += bytes(ministream) + b"\0" * (n_ms * SEC - len(ministream))
    for n, k in zip(bigs, n_big):
        body += n.data + b"\0" * (k * SEC - len(n.data))
    assert len(body) == (nfat + n_data) * SEC
    open(path, "wb").write(bytes(hdr) + body)


def _tree(kids):
    """Balanced BST over name-sorted siblings; deepest incomplete level red -> valid red-black tree."""
    depth = {}

    def rec(lo, hi, d):
        if lo > hi:
            return NOSTREAM
        m = (lo + hi) // 2
        n = kids[m]
        n.left, n.right = rec(lo, m - 1, d + 1), rec(m + 1, hi, d + 1)
        depth[id(n)] = d
        return n.sid
    top = rec(0, len(kids) - 1, 0)
    dmax = max(depth.values())
    perfect = len(kids) == 2 ** (dmax + 1) - 1
    for n in kids:
        n.color = 0 if (not perfect and depth[id(n)] == dmax) else 1
    return top
