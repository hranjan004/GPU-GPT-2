// Low-pin-count characterization harness only, not a board interface.
// Shift an input frame, then latch to exercise all accelerator interface bits.
module timing_top(input clk,reset,serial_in,latch,output serial_out);
 parameter LANES=8;
 reg [52:0] shift, request;
 wire [31:0] rdata;
 wire ready,irq;
 reg [33:0] response;
 always @(posedge clk) begin
  if(reset) begin shift<=0;request<=0;response<=0;end
  else begin
   shift<={shift[51:0],serial_in};
   if(latch) begin request<=shift;response<={irq,ready,rdata};end
   else response<={1'b0,response[33:1]};
  end
 end
 assign serial_out=response[0];
 accelerator #(.LANES(LANES)) dut(.clk(clk),.reset(reset),.valid(request[52]),
  .addr(request[51:36]),.wdata(request[35:4]),.wstrb(request[3:0]),
  .ready(ready),.rdata(rdata),.irq(irq));
endmodule
