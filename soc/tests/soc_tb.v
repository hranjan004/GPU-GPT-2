`timescale 1ns/1ps
module soc_tb;
 parameter LANES=8;
 reg clk=0,resetn=0;
 always #5 clk=~clk;
 wire trap,report_valid,finished;
 wire [31:0] report_data,exit_code;
 wire [31:0] io_raddr,io_addr,io_wdata;wire [31:0] io_rdata=32'd0;wire io_we,io_re; // IO window disabled (ENABLE_IO=0)
 soc #(.LANES(LANES)) dut(.*);
 integer ticks=0;
 initial begin repeat(8) @(negedge clk);resetn=1;end
 always @(posedge clk) if(resetn) begin
  ticks<=ticks+1;
  if(report_valid) $display("REPORT %0d",report_data);
  if(trap) $fatal(1,"CPU trap");
  if(finished) begin
   if(exit_code!=0) $fatal(1,"firmware failure %h",exit_code);
   $display("SOC_PASS lanes=%0d cycles=%0d",LANES,ticks);$finish;
  end
  if(ticks>2000000) $fatal(1,"CPU timeout");
 end
endmodule
