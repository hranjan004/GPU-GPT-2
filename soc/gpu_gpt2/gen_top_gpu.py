#!/usr/bin/env python3
"""Derive board/top_gpu.v + board/icebreaker_gpu.pcf (GPU GPT-2 editor) from the calculator top:
keypad scanner -> bit-banged SPI GPIO for the PmodJSTK2 on P2 top row; UBTN (pin 10) becomes an input
instead of reset (power-on reset only). Run from soc/."""
from pathlib import Path
s=Path('board/top_gpt.v').read_text()
def rep(a,b):
    global s
    assert a in s,a[:60]; s=s.replace(a,b)
rep(s[:s.index('module gpt_top')], """// GPU GPT-2 predictive text editor, iCEBreaker V1.1a: PicoRV32 RV32IM + INT8 accelerator (8 lanes),
// 128 KiB SPRAM loaded from SPI flash, DVI text display, PmodJSTK2 joystick on P2 (bit-banged SPI by the
// CPU through a GPIO register), UBTN (pin 10) as a user button. Derived from board/top_gpt.v by
// gpu_gpt2/gen_top_gpu.py: the keypad scanner is replaced by the GPIO; reset is power-on only.
// IO window changes vs top_gpt.v:
//  0x30000000 R  bit0 UBTN pressed, bit1 JSTK2 MISO
//  0x30000004 R  0 (no keypad)
//  0x3000001C W  JSTK2 GPIO: bit0 CS_n, bit1 MOSI, bit2 SCK
""")
rep('module gpt_top #(parameter LANES=8, parameter FIRMWARE="build/gpt/boot.hex",','module gpu_top #(parameter LANES=8, parameter FIRMWARE="build/gpu/boot.hex",')
rep(' input clk,input rst_n,',' input clk,input ubtn_n,')
rep(' inout [3:0] kypd_col,input [3:0] kypd_row,\n',' output jstk_cs_n,output jstk_mosi,input jstk_miso,output jstk_sck,\n')
rep(" always @(posedge cpu_clk) begin if(!(&por)) por<=por+1'b1; rst_sync<={rst_sync[1:0],rst_n}; end\n wire reset=!(&por)||!rst_sync[2];",
    " always @(posedge cpu_clk) begin if(!(&por)) por<=por+1'b1; rst_sync<={rst_sync[1:0],ubtn_n}; end\n wire reset=!(&por);                    // power-on reset only; UBTN is a user input\n wire ubtn=!rst_sync[2];")
a=s.index(' // Keypad\n');b=s.index(' // Video\n')
s=s[:a]+" // PmodJSTK2 GPIO (bit-banged SPI mode 0 by the CPU)\n reg [1:0] miso_sync=0; always @(posedge cpu_clk) miso_sync<={miso_sync[0],jstk_miso};\n reg [2:0] gpio=3'b001;                 // {SCK,MOSI,CS_n}\n always @(posedge cpu_clk) if(reset) gpio<=3'b001; else if(io_we && !io_addr[12] && io_addr[4:2]==3'd7) gpio<=io_wdata[2:0];\n assign jstk_cs_n=gpio[0];assign jstk_mosi=gpio[1];assign jstk_sck=gpio[2];\n wire key_valid=1'b0;wire [3:0] key_code=4'd0;wire [7:0] presses=8'd0;wire [15:0] key_state={14'd0,miso_sync[1],ubtn};\n\n"+s[b:]
rep("assign led_r_n=!(trap||key_state!=0);  // red on any key held, or CPU trap","assign led_r_n=!(trap||ubtn);           // red while UBTN held, or CPU trap")
Path('board/top_gpu.v').write_text(s)
p=Path('board/icebreaker_gpt.pcf').read_text().splitlines()
out=[]
for l in p:
    if 'kypd' in l or 'PmodKYPD' in l or 'iCEBreaker P2: 1=27' in l: continue
    out.append(l.replace('set_io rst_n 10','set_io ubtn_n 10'))
out[0]='# GPU GPT-2 editor build: DVI on P1A/P1B, PmodJSTK2 on P2 top row, SPI flash, UBTN.'
out+=['# PmodJSTK2 J1: 1 CS, 2 MOSI, 3 MISO, 4 SCK (Digilent reference manual) -> iCEBreaker P2 pins 1-4 = 27,25,21,19',
      'set_io jstk_cs_n 27','set_io jstk_mosi 25','set_io jstk_miso 21','set_io jstk_sck 19']
Path('board/icebreaker_gpu.pcf').write_text('\n'.join(out)+'\n')
print('ok')
