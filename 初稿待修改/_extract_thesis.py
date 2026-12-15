# -*- coding: utf-8 -*-
# Pure-python thesis PDF text extractor (ToUnicode CMap based).
# Usage: python _extract_thesis.py <pdf> <out.txt>
import re, sys, zlib

pdf_path, out_path = sys.argv[1], sys.argv[2]
data = open(pdf_path, 'rb').read()

objs = {}
for sm in re.finditer(rb'stream(?:\r\n|\n|\r)', data):
    start = sm.end()
    endm = data.find(b'endstream', start)
    if endm < 0:
        continue
    raw = data[start:endm]
    head = data.rfind(b' 0 obj', 0, sm.start())
    if head < 0:
        continue
    objstart = data.rfind(b'\n', 0, head)
    numm = re.search(rb'(\d+)\s+0\s+obj$', data[objstart+1:head+6])
    if not numm:
        continue
    num = int(numm.group(1))
    dic = data[objstart+1:sm.start()]
    if num in objs:
        continue
    if b'FlateDecode' in dic:
        try:
            raw = zlib.decompressobj().decompress(raw)
        except Exception:
            try:
                raw = zlib.decompress(raw)
            except Exception:
                pass
    objs[num] = (dic, raw)
# also collect non-stream objects (dicts only)
for m in re.finditer(rb'(\d+)\s+0\s+obj(.*?)endobj', data, re.S):
    num = int(m.group(1))
    body = m.group(2)
    if b'stream' not in body and num not in objs:
        objs[num] = (body, None)

def getref(dic, key):
    m = re.search(rb'/' + key + rb'\s+(\d+)\s+0\s+R', dic)
    return int(m.group(1)) if m else None

def getname(dic, key):
    m = re.search(rb'/' + key + rb'\s+/([^\s/\[\]<>{]+)', dic)
    return m.group(1) if m else None

# ---- page order via catalog/pages tree ----
catalog = None
for num, (dic, _) in objs.items():
    if b'/Catalog' in dic:
        catalog = num
        break
pages_root = getref(objs[catalog][0], b'Pages')
page_order = []
def walk(node):
    dic, _ = objs[node]
    if b'/Kids' in dic:
        km = re.search(rb'/Kids\s*\[(.*?)\]', dic, re.S)
        for rm in re.finditer(rb'(\d+)\s+0\s+R', km.group(1)):
            walk(int(rm.group(1)))
    else:
        page_order.append(node)
walk(pages_root)

# ---- ToUnicode CMaps ----
def parse_cmap(stream):
    mp = {}
    txt = stream
    for bm in re.finditer(rb'beginbfchar(.*?)endbfchar', txt, re.S):
        for em in re.finditer(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', bm.group(1)):
            src = int(em.group(1), 16)
            dsthex = em.group(2).decode()
            s = bytes.fromhex(dsthex).decode('utf-16-be', 'ignore')
            mp[src] = s
    for bm in re.finditer(rb'beginbfrange(.*?)endbfrange', txt, re.S):
        body = bm.group(1)
        for em in re.finditer(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>', body):
            lo, hi, dst = int(em.group(1), 16), int(em.group(2), 16), em.group(3).decode()
            base = int(dst, 16)
            if hi - lo > 0xFFFF or base > 0x10FFFF or base + (hi - lo) > 0x10FFFF:
                continue
            for c in range(lo, hi + 1):
                mp[c] = chr(base + (c - lo))
        for em in re.finditer(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]', body, re.S):
            lo, hi = int(em.group(1), 16), int(em.group(2), 16)
            dsts = re.findall(rb'<([0-9A-Fa-f]+)>', em.group(3))
            for i, c in enumerate(range(lo, hi + 1)):
                if i < len(dsts):
                    mp[c] = bytes.fromhex(dsts[i].decode()).decode('utf-16-be', 'ignore')
    return mp

fontmaps = {}   # (fontobjnum) -> cmap
fontres = {}    # page resname (like b'F1') -> fontobjnum per page (built per page)

def fonts_of_page(pnum):
    dic, _ = objs[pnum]
    res_ref = getref(dic, b'Resources')
    res_dic = objs[res_ref][0] if res_ref else dic
    fm = {}
    fmref = getref(res_dic, b'Font')
    if fmref:
        fdic = objs[fmref][0]
    else:
        m = re.search(rb'/Font\s*<<(.*?)>>', res_dic, re.S)
        fdic = m.group(1) if m else b''
    for em in re.finditer(rb'/(\S+)\s+(\d+)\s+0\s+R', fdic):
        fm[em.group(1)] = int(em.group(2))
    return fm

def cmap_for(fobj):
    if fobj in fontmaps:
        return fontmaps[fobj]
    dic, _ = objs[fobj]
    mp = {}
    tu = getref(dic, b'ToUnicode')
    if tu:
        mp = parse_cmap(objs[tu][1] or b'')
    # descendant font codespace width
    fontmaps[fobj] = mp
    return mp

# ---- text operators ----
def decode_bytes(bs, mp):
    out = []
    i = 0
    n = len(bs)
    while i < n:
        if not mp:
            c = bs[i]
            if c < 0x80:
                out.append(chr(c)); i += 1
            elif i + 1 < n:
                try:
                    out.append(bs[i:i+2].decode('cp936'))
                except Exception:
                    out.append('')
                i += 2
            else:
                break
            continue
        if i + 2 <= n:
            code = (bs[i] << 8) | bs[i+1]
            if code in mp:
                out.append(mp[code]); i += 2; continue
            if bs[i] in mp:
                out.append(mp[bs[i]]); i += 1; continue
            out.append(''); i += 2; continue
        break
    return ''.join(out)

def unescape_literal(bs):
    res = bytearray()
    i = 0
    while i < len(bs):
        c = bs[i:i+1]
        if c == b'\\' and i + 1 < len(bs):
            n = bs[i+1:i+2]
            if n in b'n': res += b'\n'
            elif n in b'r': res += b'\r'
            elif n in b't': res += b'\t'
            elif n in b'b': pass
            elif n in b'f': pass
            elif n.isdigit():
                oct_digits = b''
                j = i + 1
                while j < len(bs) and len(oct_digits) < 3 and bs[j:j+1].isdigit():
                    oct_digits += bs[j:j+1]; j += 1
                res.append(int(oct_digits, 8) & 0xFF)
                i = j - 1
            else:
                res += n
            i += 2
        else:
            res += c
            i += 1
    return bytes(res)

def extract_page(pnum, trace=False):
    dic, _ = objs[pnum]
    content_refs = []
    cref = getref(dic, b'Contents')
    if cref:
        cdic, cval = objs[cref]
        if cval is not None:
            content_refs.append(cref)
        else:
            km = re.search(rb'\[(.*?)\]', cdic, re.S)
            if km:
                content_refs = [int(x.group(1)) for x in re.finditer(rb'(\d+)\s+0\s+R', km.group(1))]
    stream = b''.join((objs[r][1] or b'') for r in content_refs)
    fm = fonts_of_page(pnum)
    cur = None
    out = []
    i = 0
    n = len(stream)
    if trace:
        sys.stdout.write('TRACE fonts=%r streamlen=%d\n' % (fm, len(stream)))
    # tokenize crude: walk through, catch Tf, Tj, TJ, ', "
    tok = re.compile(rb'/(\S+)\s+[\d.]+\s+Tf|(\((?:[^()\\]|\\.|\((?:[^()\\]|\\.)*\))*\))\s*Tj|(<[0-9A-Fa-f\s]+>)\s*Tj|\[(.*?)\]\s*TJ|T\*|Td|TD|ET')
    for m in tok.finditer(stream):
        if m.group(1):
            fname = m.group(1)
            cur = fm.get(fname, None)
            if trace:
                sys.stdout.write('TRACE Tf %s -> obj %r cmap %d\n' % (fname, cur, len(cmap_for(cur)) if cur else -1))
        elif m.group(2):
            bs = unescape_literal(m.group(2)[1:-1])
            if trace:
                sys.stdout.write('TRACE Tj-lit font=%r bytes=%s\n' % (cur, ascii(bs[:60])))
            out.append(decode_bytes(bs, cmap_for(cur)) if cur else bs.decode('latin-1', 'ignore'))
        elif m.group(3):
            hexs = re.sub(rb'\s', b'', m.group(3)[1:-1]).decode()
            if len(hexs) % 2: hexs += '0'
            bs = bytes.fromhex(hexs)
            if trace:
                sys.stdout.write('TRACE Tj-hex font=%r bytes=%s\n' % (cur, ascii(bs[:60])))
            out.append(decode_bytes(bs, cmap_for(cur)) if cur else bs.decode('latin-1', 'ignore'))
        elif m.group(4) is not None:
            seg = m.group(4)
            for sm in re.finditer(rb'\((?:[^()\\]|\\.)*\)|<[0-9A-Fa-f\s]*>', seg, re.S):
                u = sm.group(0)
                if u[:1] == b'(':
                    bs = unescape_literal(u[1:-1])
                else:
                    hexs = re.sub(rb'\s', b'', u[1:-1]).decode()
                    if len(hexs) % 2: hexs += '0'
                    bs = bytes.fromhex(hexs)
                if trace:
                    sys.stdout.write('TRACE TJ font=%r bytes=%s\n' % (cur, ascii(bs[:60])))
                out.append(decode_bytes(bs, cmap_for(cur)) if cur else bs.decode('latin-1', 'ignore'))
        else:
            out.append('\n')
    return ''.join(out)

with open(out_path, 'w', encoding='utf-8', newline='') as f:
    for idx, p in enumerate(page_order, 1):
        f.write('===== PAGE %d =====\n' % idx)
        try:
            f.write(extract_page(p))
        except Exception as e:
            import traceback
            traceback.print_exc()
            f.write('[ERROR %s]\n' % e)
        f.write('\n')
print('pages:', len(page_order), '->', out_path)
