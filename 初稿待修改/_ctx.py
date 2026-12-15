# -*- coding: utf-8 -*-
# Dump context around every 【...】 placeholder in _thesis_full.txt
import re, sys
txt = open(sys.argv[1], encoding='utf-8').read()
pages = txt.split('===== PAGE ')
out = open(sys.argv[2], 'w', encoding='utf-8')
for idx, p in enumerate(pages[1:], 1):
    head, _, body = p.partition('=====')
    runs = [l.strip() for l in body.split('\n') if l.strip()]
    flat = ''.join(runs)
    hits = [m for m in re.finditer(r'【[^】]*】', flat)]
    if not hits:
        continue
    # paragraph-joined version: keep ASCII-only runs separate as tokens
    out.write('\n########## PAGE %d ##########\n' % idx)
    for m in hits:
        s = max(0, m.start() - 350)
        e = min(len(flat), m.end() + 900)
        out.write('\n--- %s ---\n' % m.group(0))
        out.write(flat[s:e] + '\n')
out.close()
print('ok')
