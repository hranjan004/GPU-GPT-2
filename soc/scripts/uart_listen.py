#!/usr/bin/env python3
"""Record the display build's UART mirror (1 Mbaud) for N seconds; prints timestamped lines."""
import os,sys,termios,fcntl,struct,select,time
port=sys.argv[1];secs=float(sys.argv[2]);out=open(sys.argv[3],'a')
fd=os.open(port,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
a=termios.tcgetattr(fd);a[0]=0;a[1]=0;a[2]=termios.CS8|termios.CREAD|termios.CLOCAL;a[3]=0;a[4]=a[5]=termios.B9600
a[6][termios.VMIN]=0;a[6][termios.VTIME]=0;termios.tcsetattr(fd,termios.TCSANOW,a)
if sys.platform=='darwin':fcntl.ioctl(fd,0x80045402,struct.pack('I',1000000))
t0=time.time();buf=b''
while time.time()-t0<secs:
 if select.select([fd],[],[],0.2)[0]:
  buf+=os.read(fd,4096)
  while b'\n' in buf:
   line,buf=buf.split(b'\n',1);s=f'{time.time()-t0:8.3f} {line.decode(errors="replace")}';print(s,flush=True);out.write(s+'\n');out.flush()
os.close(fd)
