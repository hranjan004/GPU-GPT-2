#!/usr/bin/env python3
"""Record a scripted session on the board (smart calculator or GPU GPT-2 editor) for GIFs.
Every key goes over the USB UART remote-key channel (the firmware treats it exactly like the
keypad / joystick / button), and every screen the CPU mirrors back ("SCR <hex>", the 40x25 text RAM)
is saved with the key, a caption and real board timing.
Usage: record_session.py PORT PLAN.json OUT.jsonl
PLAN = list of steps: {"seg":name,"key":k,"cap":text}  one key
                      {"seg":name,"word":w}            editor only: type letters until w is in the
                                                       suggestion bar, then UBTN (slot 1) or pick slot n
                      {"seg":name,"hold":seconds}      keep the last frame on screen longer"""
import os,sys,termios,fcntl,struct,select,time,json,subprocess
port,plan,out=sys.argv[1],json.load(open(sys.argv[2])),sys.argv[3]
fd=os.open(port,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
a=termios.tcgetattr(fd);a[0]=0;a[1]=0;a[2]=termios.CS8|termios.CREAD|termios.CLOCAL;a[3]=0;a[4]=a[5]=termios.B9600
a[6][termios.VMIN]=0;a[6][termios.VTIME]=0;termios.tcsetattr(fd,termios.TCSANOW,a)
fcntl.ioctl(fd,0x80045402,struct.pack('I',1000000));termios.tcflush(fd,termios.TCIOFLUSH)
buf=b'';log=open(out+'.uart.log','w');f=open(out,'w');sugg=[]
def lines(t):
    global buf
    end=time.time()+t
    while time.time()<end:
        if select.select([fd],[],[],0.05)[0]: buf+=os.read(fd,65536)
        while b'\n' in buf:
            l,buf=buf.split(b'\n',1);s=l.decode(errors='replace');log.write(f'{time.time():.3f} {s[:200]}\n');log.flush();yield s
def frame(seg,key,cap,screen,t0,t1,**kw):
    f.write(json.dumps({'seg':seg,'key':key,'cap':cap,'screen':screen,'sent':round(t0,3),'shown':round(t1,3),'board_s':round(t1-t0,3),**kw})+'\n');f.flush()
def press(k,timeout=600):
    global sugg
    for attempt in range(5):
        t0=time.time();os.write(fd,k.encode());ok=False
        for s in lines(1.5):
            if s=='K:'+k: ok=True;break
        if ok: break
    else: raise SystemExit(f'key {k!r} not acknowledged')
    for s in lines(timeout):
        if s.startswith('S '): sugg=s[2:].split('|') if s[2:] else []
        if s.startswith('SCR '): return s[4:],t0,time.time()
    raise SystemExit(f'no screen after {k!r}')
subprocess.run(['iceprog','-d','s:0x0403:0x6010:ib0K3xH8','-t'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
t0=time.time();boot=None
for s in lines(40):
    if s.startswith('S '): sugg=s[2:].split('|') if s[2:] else []
    if s.startswith('SCR '): boot=s[4:];break
assert boot,'no boot screen'
frame(plan[0]['seg'],'','power on: boot ROM loads the app from flash',boot,t0,time.time())
for st in plan:
    seg=st['seg']
    if 'hold' in st: f.write(json.dumps({'seg':seg,'hold':st['hold']})+'\n');continue
    if 'key' in st:
        scr,a0,a1=press(st['key']);frame(seg,st['key'],st['cap'],scr,a0,a1);print(seg,repr(st['key']),f'{a1-a0:.2f}s',flush=True);continue
    w=st['word'];typed=''
    while True:
        pred=sugg[:3]
        if typed==w:
            scr,a0,a1=press(' ');frame(seg,' ',f'SPACE key: keep "{w}" as typed',scr,a0,a1);break
        if w in pred:
            n=pred.index(w)+1
            if n==1: scr,a0,a1=press('#');frame(seg,'#',f'UBTN: accept best word "{w}"',scr,a0,a1)
            else: scr,a0,a1=press(str(n));frame(seg,str(n),f'click suggestion {n}: "{w}"',scr,a0,a1)
            break
        c=w[len(typed)];typed+=c
        scr,a0,a1=press(c)
        frame(seg,c,('type "'+c+'"' if c not in '.,!?' else 'type "'+c+'" (commits it)'),scr,a0,a1)
        if c in '.,!?': break
    print(seg,w,f'{a1-a0:.2f}s',flush=True)
print('done')
