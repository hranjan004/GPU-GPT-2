`timescale 1ns/1ps
module mmio_tb;
 parameter LANES=8;
 reg clk=0,reset=1,valid=0;
 reg [15:0] addr=0;
 reg [31:0] wdata=0;
 reg [3:0] wstrb=0;
 wire ready,irq;
 wire [31:0] rdata;
 accelerator #(.LANES(LANES)) dut(.*);
 always #5 clk=~clk;
 reg [31:0] value;
 integer k,guard;
 task access(input [15:0] a,input [31:0] d,input [3:0] s);
 begin
  @(negedge clk);addr=a;wdata=d;wstrb=s;valid=1;
  guard=0;
  while(!ready) begin @(negedge clk);guard=guard+1;if(guard>10)$fatal(1,"bus timeout");end
  value=rdata;valid=0;
  @(negedge clk);
 end endtask
 task wr(input [15:0] a,input [31:0] d);begin access(a,d,15);end endtask
 task rd(input [15:0] a);begin access(a,0,0);end endtask
 task check_status(input [31:0] mask,input [31:0] want);
 begin rd(4);if((value&mask)!==want)$fatal(1,"status got=%h mask=%h want=%h",value,mask,want);end endtask
 task wait_done;
 begin
  rd(4);k=0;
  while(!(value&2)) begin rd(4);k=k+1;if(k>300)$fatal(1,"accelerator timeout");end
  if(!irq)$fatal(1,"missing completion signal");
 end endtask
 initial begin
  repeat(4) @(negedge clk);reset=0;
  rd(20);if(value!=LANES)$fatal(1,"capability register");
  wr(8,0);wr(0,1);check_status(7,4);
  wr(8,257);wr(0,1);check_status(7,4);
  wr(0,2);check_status(7,0);
  access(8,1,1);check_status(4,4);
  wr(0,2);wr(16'h0009,123);check_status(4,4);
  wr(0,2);rd(16'h0018);check_status(4,4);
  wr(0,2);rd(16'h1000);check_status(4,4);
  wr(0,2);wr(16'h1400,1);check_status(4,4);
  // Busy writes/start must not corrupt the in-flight operation.
  for(k=0;k<256;k=k+1)wr(16'h1000+4*k,16'h0201);
  wr(8,256);wr(0,1);wr(16'h1000,16'h7f7f);wr(8,1);wr(0,1);
  wait_done;check_status(7,6);rd(12);if(value!=512)$fatal(1,"busy protection");
  // Reset cancels operation and clears state, scratch contents persist.
  wr(0,2);wr(0,1);@(negedge clk);reset=1;
  repeat(3)@(negedge clk);reset=0;check_status(7,0);
  wr(8,256);wr(0,1);wait_done;rd(12);if(value!=512)$fatal(1,"reset recovery");
  // Generated oracle cases follow.
