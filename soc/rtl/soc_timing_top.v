// Low-pin-count full-SoC characterization harness, no board pin assignment.
// CPU mailbox words load an output shift register for external observation.
module soc_timing_top(input clk,resetn,shift,output serial_out,finished,trap);
 wire report_valid;
 wire [31:0] report_data,exit_code;
 reg [31:0] data;
 soc dut(.clk(clk),.resetn(resetn),.trap(trap),.report_valid(report_valid),
  .report_data(report_data),.finished(finished),.exit_code(exit_code));
 always @(posedge clk) begin
  if(!resetn)data<=0;
  else if(report_valid)data<=report_data;
  else if(finished)data<=exit_code;
  else if(shift)data<={1'b0,data[31:1]};
 end
 assign serial_out=data[0];
endmodule
