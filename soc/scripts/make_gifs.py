#!/usr/bin/env python3
"""Turn a record_session.py capture into one animated GIF per segment.
Each frame is the board's 40x25 text RAM rendered with the same font ROM and colours as board/display.v
(a pixel reconstruction, not a camera photo), with a caption bar naming the physical input that caused it
and the real time the board took. Frames are shown for their real duration, clamped to [MIN, MAX] seconds
so long computations stay watchable; a clamped wait is labelled with its real length.
Usage: make_gifs.py SESSION.jsonl OUTDIR [--prefix name-]"""
import json,sys,re
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
rom={}
for m in re.finditer(r"10'h([0-9a-f]{3}): bits=8'h([0-9a-f]{2});",(root/'board/font8x8.v').read_text()):
    v=int(m[1],16);rom[(v>>3,v&7)]=int(m[2],16)
def c4(r,g,b): return (r*17,g*17,b*17)
def colors(ch):
    if ch&0x80: return c4(1,1,2),c4(15,11,2)
    c=ch&0x7f
    if c<32: return c4(2,12,15),c4(0,1,3)
    if 0x30<=c<=0x39: return c4(15,14,6),c4(0,1,3)
    return c4(12,15,13),c4(0,1,3)
CAP_H=56;MIN=0.45;MAX=2.2;HOLD_END=2.8
def glyph(px,ch,x,y,fg,bg,s):
    for gy in range(8):
        bits=rom.get((ch&0x7f,gy),0)
        for gx in range(8):
            col=fg if (bits>>gx)&1 else bg
            for dy in range(s):
                for dx in range(s): px[x+gx*s+dx,y+gy*s+dy]=col
def render(hexs,cap,sub):
    img=Image.new('RGB',(640,480+CAP_H),c4(0,0,2));px=img.load()
    for i,ch in enumerate(bytes.fromhex(hexs)):
        r,c=divmod(i,40);fg,bg=colors(ch);glyph(px,ch,c*16,40+r*16,fg,bg,2)
    for y in range(480,480+CAP_H):
        for x in range(640): px[x,y]=c4(2,2,3)
    for k,ch in enumerate(cap[:39]): glyph(px,ord(ch),8+k*16,486,c4(15,15,15),c4(2,2,3),2)
    for k,ch in enumerate(sub[:78]): glyph(px,ord(ch),8+k*8,486+16+12,c4(9,12,15),c4(2,2,3),1)
    return img
def main():
    src,outdir=Path(sys.argv[1]),Path(sys.argv[2]);outdir.mkdir(parents=True,exist_ok=True)
    prefix=sys.argv[sys.argv.index('--prefix')+1] if '--prefix' in sys.argv else ''
    R=[json.loads(l) for l in src.read_text().splitlines()]
    segs={};prev=None
    for r in R: segs.setdefault(r['seg'],[]).append(r)
    for name,items in segs.items():
        frames=[];durs=[]
        for i,r in enumerate(items):
            if 'hold' in r:
                if durs: durs[-1]+=r['hold']
                continue
            nxt=next((x for x in items[i+1:] if 'screen' in x),None)
            bs=r['board_s'];sub=(f'board: {bs:.2f} s input to new screen' if r['key'] else 'iCEBreaker V1.1a, HDMI 640x480 text screen')
            if bs>MAX and prev:   # long computation: hold the previous screen, labelled with the real wait
                frames.append(render(prev,r['cap'],f'board computing ... real time {bs:.1f} s (shortened here)'));durs.append(1.4)
                sub=f'board: {bs:.1f} s input to new screen (wait shortened)'
            if r.get('note'): sub=sub+'  '+r['note']
            frames.append(render(r['screen'],r['cap'],sub));prev=r['screen']
            d=(nxt['sent']-r['shown']) if nxt else HOLD_END
            durs.append(min(max(d,MIN),MAX) if nxt else HOLD_END)
        frames=[f.convert('P',palette=Image.ADAPTIVE,colors=16) for f in frames]
        path=outdir/f'{prefix}{name}.gif'
        frames[0].save(path,save_all=True,append_images=frames[1:],duration=[int(d*1000) for d in durs],loop=0,optimize=True,disposal=1)
        print(path.name,len(frames),'frames',f'{sum(durs):.1f}s',f'{path.stat().st_size/1e3:.0f} KB')
if __name__=='__main__':main()
