#!/usr/bin/env python3
"""Drive the GPU GPT-2 editor over the USB UART (same actions as the joystick/buttons) and save every
mirrored screen plus the suggestion lines ("S w1|w2|w3"). Usage: demo_gpu.py PORT OUT.jsonl"""
import os,sys,termios,fcntl,struct,select,time,json,subprocess
port,out=sys.argv[1],sys.argv[2]
fd=os.open(port,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
a=termios.tcgetattr(fd);a[0]=0;a[1]=0;a[2]=termios.CS8|termios.CREAD|termios.CLOCAL;a[3]=0;a[4]=a[5]=termios.B9600
a[6][termios.VMIN]=0;a[6][termios.VTIME]=0;termios.tcsetattr(fd,termios.TCSANOW,a)
fcntl.ioctl(fd,0x80045402,struct.pack('I',1000000));termios.tcflush(fd,termios.TCIOFLUSH)
buf=b'';log=open(out+'.uart.log','w');f=open(out,'w');last_s=''
def lines(t):
    global buf
    end=time.time()+t
    while time.time()<end:
        if select.select([fd],[],[],0.05)[0]: buf+=os.read(fd,65536)
        while b'\n' in buf:
            l,buf=buf.split(b'\n',1);s=l.decode(errors='replace');log.write(s+'\n');log.flush();yield s
def key(k,timeout=30):
    global last_s
    for attempt in range(5):
        os.write(fd,k.encode());acked=False
        for s in lines(1.5 if not acked else timeout):
            if s=='K:'+k: acked=True;break
        if acked: break
    else: raise SystemExit(f'key {k!r} not acknowledged')
    for s in lines(timeout):
        if s.startswith('S '): last_s=s[2:]
        if s.startswith('SCR '): return s[4:]
    raise SystemExit(f'no screen after {k!r}')
def shot(name,keys,timeout=30):
    scr=None
    for k in keys: scr=key(k,timeout)
    f.write(json.dumps({'name':name,'keys':keys,'suggestions':last_s,'screen':scr})+'\n');f.flush()
    print(f'{name:34s} suggestions: {last_s}',flush=True)
subprocess.run(['iceprog','-d','s:0x0403:0x6010:ib0K3xH8','-t'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
boot=None
for s in lines(30):
    if s.startswith('SCR '): boot=s[4:];break
assert boot,'no boot screen'
f.write(json.dumps({'name':'01-start','keys':'','suggestions':'','screen':boot})+'\n')
shot('02-typing-o','o')
shot('03-pick-once','1')
shot('04-ubtn-upon','#')
shot('05-ubtn-a','#')
shot('06-ubtn-time','#')
shot('07-comma-then-there',',#')
shot('08-ubtn-was-a','##')
shot('09-typing-lit','lit')
shot('10-pick-little','1')
shot('11-ubtn-girl','#')
shot('12-typing-unknown-word','zork')
shot('13-space-commits-literal',' ')
shot('14-backspace-deletes-word','~')
shot('15-ubtn-named','#')
shot('16-typing-li','li')
shot('17-joystick-up-to-suggestions-click','KKKKX')
shot('18-sentence-end','.')
shot('19-keyboard-nav-click-letter','JHX')
shot('20-keep-writing','###')
print('done')
