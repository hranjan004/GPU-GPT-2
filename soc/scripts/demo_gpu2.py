#!/usr/bin/env python3
"""Conversation typing benchmark for the GPU GPT-2 editor (v1 or v2 firmware), driven over the USB UART with
the same remote keys as demo_gpu.py. For every target word it first looks at the 3 suggestions shown with
no letters typed, then types one letter at a time and picks the word as soon as it appears (keys 1-3),
exactly as a person would on a phone keyboard. Punctuation is typed directly.
Records keystrokes used vs characters needed, every screen after a committed word, the suggestion bar,
and the firmware timing lines ("T cycles=..." on v2; v1 has the ms/word figure on screen).
Usage: demo_gpu2.py PORT OUT.jsonl"""
import os,sys,termios,fcntl,struct,select,time,json,subprocess
port,out=sys.argv[1],sys.argv[2]
fd=os.open(port,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
a=termios.tcgetattr(fd);a[0]=0;a[1]=0;a[2]=termios.CS8|termios.CREAD|termios.CLOCAL;a[3]=0;a[4]=a[5]=termios.B9600
a[6][termios.VMIN]=0;a[6][termios.VTIME]=0;termios.tcsetattr(fd,termios.TCSANOW,a)
fcntl.ioctl(fd,0x80045402,struct.pack('I',1000000));termios.tcflush(fd,termios.TCIOFLUSH)
buf=b'';log=open(out+'.uart.log','w');f=open(out,'w');last_s=[];timing=[];boot_lines=[]
def lines(t):
    global buf
    end=time.time()+t
    while time.time()<end:
        if select.select([fd],[],[],0.05)[0]: buf+=os.read(fd,65536)
        while b'\n' in buf:
            l,buf=buf.split(b'\n',1);s=l.decode(errors='replace');log.write(f'{time.time():.3f} {s}\n');log.flush();yield s
def key(k,timeout=30):
    global last_s
    t0=time.time()
    for attempt in range(5):
        os.write(fd,k.encode());acked=False
        for s in lines(1.5):
            if s=='K:'+k: acked=True;break
        if acked: break
    else: raise SystemExit(f'key {k!r} not acknowledged')
    for s in lines(timeout):
        if s.startswith('S '): last_s=s[2:].split('|') if s[2:] else []
        if s.startswith('T '): timing.append(dict(kv.split('=') for kv in s[2:].split()))
        if s.startswith('SCR '): return s[4:],time.time()-t0
    raise SystemExit(f'no screen after {k!r}')
TEXT=("hi , how are you ? i am good , thanks . what are you doing today ? "
      "i want to go to the park with my friend . do you want to come with us ? "
      "yes , i would love to . that sounds like fun !").split()
subprocess.run(['iceprog','-d','s:0x0403:0x6010:ib0K3xH8','-t'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
boot=None
for s in lines(30):
    boot_lines.append(s)
    if s.startswith('S '): last_s=s[2:].split('|') if s[2:] else []
    if s.startswith('SCR '): boot=s[4:];break
assert boot,'no boot screen'
f.write(json.dumps({'name':'00-start','screen':boot,'suggestions':last_s,'boot':[l for l in boot_lines if not l.startswith('SCR')]})+'\n')
keys_used=0;chars=0;picked_zero=0;picked=0;literal=0;n=0
for w in TEXT:
    n+=1;chars+=len(w)+(0 if w in '.,!?' else 1)       # a phone keyboard needs the letters plus a space
    if w in '.,!?':
        scr,dt=key(w);keys_used+=1
    else:
        typed='';scr=None;dt=0
        while True:
            pred=last_s[:3]
            if typed==w:                                   # fully typed: SPACE commits the letters as typed
                scr,dt=key(' ');keys_used+=1;literal+=1;break
            if w in pred:
                scr,dt=key(str(pred.index(w)+1));keys_used+=1;picked+=1;picked_zero+=(typed=='');break
            typed+=w[len(typed)];key(typed[-1]);keys_used+=1
    f.write(json.dumps({'name':f'{n:02d}-{w}','word':w,'suggestions_after':last_s,'screen':scr,'seconds_to_screen':round(dt,3),
                        'timing':timing[-1] if timing else None})+'\n');f.flush()
    print(f'{n:02d} {w:8s} next: {"|".join(last_s):32s} {dt:5.2f}s',flush=True)
summary={'words':sum(1 for w in TEXT if w not in '.,!?'),'tokens':len(TEXT),'chars_needed':chars,'keys_used':keys_used,
         'keystroke_saving':round(1-keys_used/chars,4),'picked_from_suggestions':picked,'picked_before_any_letter':picked_zero,
         'typed_in_full':literal,'timing_lines':timing}
f.write(json.dumps({'name':'summary',**summary})+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='timing_lines'}))
