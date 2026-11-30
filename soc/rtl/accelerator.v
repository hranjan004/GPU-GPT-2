// Native valid/ready, one response per held request. Word-only MMIO.
module accelerator #(parameter LANES=8)(
 input clk, reset, valid, input [15:0] addr,
 input [31:0] wdata, input [3:0] wstrb,
 output reg ready, output reg [31:0] rdata, output irq);
 reg start, done, error;
 reg [31:0] length;
 wire engine_busy, engine_done;
 wire [31:0] result, cycles;
 wire busy=engine_busy|start;
 wire accept=valid&&!ready;
 wire scratch=addr>=16'h1000 && addr<16'h1400;
 wire write_pair=accept && scratch && addr[1:0]==0 && wstrb==15 && !busy;
 assign irq=done;
 int8_dot #(.LANES(LANES)) engine(.clk(clk),.reset(reset),.start(start),.length(length),
  .write_en(write_pair),.write_addr(addr[9:2]),.write_data(wdata[15:0]),
  .busy(engine_busy),.done(engine_done),.result(result),.cycles(cycles));
 always @(posedge clk) begin
  ready<=0;start<=0;
  if(reset) begin ready<=0;rdata<=0;done<=0;error<=0;length<=256;end
  else begin
   if(engine_done) done<=1;
   if(accept) begin
    ready<=1;rdata<=0;
    if(addr[1:0]!=0) error<=1;
    else if(wstrb!=0) begin
     if(wstrb!=15) error<=1;
     else if(scratch) begin if(busy) error<=1;end
     else case(addr)
      16'h0000: begin
       if(wdata==2) begin done<=0;error<=0;end
       else if(wdata==1 && !busy && length>0 && length<=256) begin start<=1;done<=0;error<=0;end
       else error<=1;
      end
      16'h0008: if(!busy) length<=wdata;else error<=1;
      default: error<=1;
     endcase
    end else case(addr)
     16'h0004:rdata<={29'd0,error,done,busy};
     16'h0008:rdata<=length;
     16'h000c:rdata<=result;
     16'h0010:rdata<=cycles;
     16'h0014:rdata<=LANES;
     default: begin rdata<=32'hbad00000;error<=1;end
    endcase
   end
  end
 end
endmodule
