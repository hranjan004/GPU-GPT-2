`timescale 1ns/1ps
// Behavioural SPI NOR flash (mode 0): 0xAB release power-down, 0x03 READ with 24-bit address.
// Contents: IMAGE (one hex byte per line) placed at byte address BASE.
module spiflash_model #(parameter IMAGE="build/gpt/app-flash.hexb", parameter BASE=32'h100000, parameter SIZE=131072)(
 input sck,input ssb,input mosi,output reg miso);
 reg [7:0] mem[0:SIZE-1];
 integer i; initial begin for(i=0;i<SIZE;i=i+1) mem[i]=8'hff; $readmemh(IMAGE,mem); miso=1'bz; end
 reg [7:0] cmd,sh;reg [31:0] addr;integer bits;reg [7:0] out;
 always @(negedge ssb) begin bits=0;cmd=0;addr=0; end
 always @(posedge ssb) miso<=1'bz;
 always @(posedge sck) if(!ssb) begin
  sh={sh[6:0],mosi};bits=bits+1;
  if(bits==8) cmd=sh;
  if(cmd==8'h03 && bits>8 && bits<=32) addr={addr[22:0],mosi};
 end
 always @(negedge sck) if(!ssb && cmd==8'h03 && bits>=32) begin
  if(((bits-32)%8)==0) out=(addr>=BASE && addr<BASE+SIZE)?mem[addr-BASE]:8'hff;
  miso<=out[7-((bits-32)%8)];
  if(((bits-32)%8)==7) addr=addr+1;
 end
endmodule
