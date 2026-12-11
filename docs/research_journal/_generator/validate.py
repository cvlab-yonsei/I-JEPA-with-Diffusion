import sys, struct, olefile
from hwprec import parse, decompress, text_of
for path in sys.argv[1:]:
    ole = olefile.OleFileIO(path)
    assert ole.openstream("FileHeader").read()[:17] == b"HWP Document File"
    di = parse(decompress(ole.openstream("DocInfo").read()))
    idm = struct.unpack("<18i", di[1][2])
    counts = {t: sum(1 for r in di if r[0] == t) for t in (0x15, 0x19, 0x13, 0x14, 0x1A)}
    assert idm[9] == counts[0x15] and idm[13] == counts[0x19] and idm[14] == counts[0x1A], (idm, counts)
    sec = parse(decompress(ole.openstream("BodyText/Section0").read()))
    errs, k, ncs, nps = [], 0, idm[9], idm[13]
    # paragraph checks
    for i, (tag, lv, p) in enumerate(sec):
        if tag != 0x42:
            continue
        nch, mask, ps, st, div, n_cs, n_rt, n_ls = struct.unpack_from("<IIHBBHHH", p, 0)
        nch &= 0x7FFFFFFF
        kids = []
        j = i + 1
        while j < len(sec) and sec[j][1] > lv:
            if sec[j][1] == lv + 1:
                kids.append(sec[j])
            j += 1
        txt = [r for r in kids if r[0] == 0x43]
        tl = len(txt[0][2]) // 2 if txt else 1
        if tl != nch: errs.append(f"rec {i}: nchars {nch} != text {tl}")
        csr = [r for r in kids if r[0] == 0x44]
        if len(csr[0][2]) // 8 != n_cs: errs.append(f"rec {i}: charshape count")
        for q in range(n_cs):
            pos, cid = struct.unpack_from("<II", csr[0][2], 8 * q)
            if cid >= ncs or pos >= nch: errs.append(f"rec {i}: bad char shape run {pos},{cid}")
        lsr = [r for r in kids if r[0] == 0x45]
        if lsr and len(lsr[0][2]) // 36 != n_ls: errs.append(f"rec {i}: lineseg count")
        if ps >= nps: errs.append(f"rec {i}: para shape {ps} >= {nps}")
        if txt and not txt[0][2].endswith("\r".encode("utf-16le")): errs.append(f"rec {i}: no CR")
    # list headers: paragraph count and last flags
    lhs = [i for i, r in enumerate(sec) if r[0] == 0x48]
    for a, i in enumerate(lhs):
        end = lhs[a + 1] if a + 1 < len(lhs) else len(sec)
        lv = sec[i + 1][1]
        paras = [m for m in range(i + 1, end) if sec[m][0] == 0x42 and sec[m][1] == lv]
        n = struct.unpack_from("<H", sec[i][2], 0)[0]
        if n != len(paras): errs.append(f"cell {a}: count {n} != {len(paras)}")
        flags = [bool(struct.unpack_from("<I", sec[m][2], 0)[0] >> 31) for m in paras]
        if flags != [False] * (len(paras) - 1) + [True]: errs.append(f"cell {a}: last flags {flags}")
    print(path.split("/")[-1], "OK" if not errs else errs[:5], "| char shapes", ncs, "para shapes", nps,
          "| prvtext", ole.openstream("PrvText").read().decode("utf-16le")[:40].replace("\r\n", " / "))
