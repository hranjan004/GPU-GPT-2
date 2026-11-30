#!/usr/bin/env python3
"""Render captured text screens to 640x480 PNGs with the same font ROM (board/font8x8.v via
scripts/gen_font.py tables) and colour rules as board/display.v (16x16 cells, rows at y=40..439).
These are exact reconstructions of the board's text RAM contents, not camera photos."""
import json,sys,re
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[1]
rom={}
for m in re.finditer(r"10'h([0-9a-f]{3}): bits=8'h([0-9a-f]{2});",(root/'board/font8x8.v').read_text()):
    v=int(m[1],16);rom[(v>>3,v&7)]=int(m[2],16)
def c4(r,g,b): return (r*17,g*17,b*17)
def colors(ch):
    if ch&0x80: return c4(1,1,2),c4(15,11,2)          # inverse amber: fg dark on amber
    c=ch&0x7f
    if c<32: return c4(2,12,15),c4(0,1,3)              # frame
    if 0x30<=c<=0x39: return c4(15,14,6),c4(0,1,3)     # digits
    return c4(12,15,13),c4(0,1,3)                      # text
def render(hexs,path):
    img=Image.new('RGB',(640,480),c4(0,0,2));px=img.load()
    data=bytes.fromhex(hexs)
    for i,ch in enumerate(data):
        r,c=divmod(i,40);fg,bg=colors(ch)
        for gy in range(8):
            bits=rom.get((ch&0x7f,gy),0)
            for gx in range(8):
                col=fg if (bits>>gx)&1 else bg
                for dy in (0,1):
                    for dx in (0,1): px[c*16+gx*2+dx,40+r*16+gy*2+dy]=col
    img.save(path)
src,outdir=Path(sys.argv[1]),Path(sys.argv[2]);outdir.mkdir(parents=True,exist_ok=True)
for l in src.read_text().splitlines():
    d=json.loads(l);render(d['screen'],outdir/(d['name']+'.png'));print(d['name'])
