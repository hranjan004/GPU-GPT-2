// Derived from runtime/v2/rtl/vector.v: synchronous banked operand reads,
// registered products and per-lane accumulation. Signed INT8, variable length.
module int8_dot #(parameter LANES=8, CAPACITY=256)(
 input clk, reset, start, input [31:0] length,
 input write_en, input [7:0] write_addr, input [15:0] write_data,
 output reg busy, done, output reg [31:0] result, cycles);
 localparam ROWS=CAPACITY/LANES;
 reg [8:0] tick, count, rows;
 wire [31:0] sums [0:LANES-1];
 genvar l;
 generate for(l=0;l<LANES;l=l+1) begin: bank
  (* ram_style="block" *) reg [15:0] mem [0:ROWS-1];
  reg [15:0] rd;
  reg signed [15:0] product;
  reg [31:0] acc;
  always @(posedge clk) begin
   if(write_en && !busy && write_addr%LANES==l) mem[write_addr/LANES]<=write_data;
   rd<=mem[tick%ROWS];
   product<=$signed(rd[7:0])*$signed(rd[15:8]);
   if(reset || (start&&!busy)) acc<=0;
   else if(busy && tick>=2 && tick<rows+2 && (tick-2)*LANES+l<count)
    acc<=acc+{{16{product[15]}},product};
  end
  assign sums[l]=acc;
 end endgenerate
 integer i;
 reg [31:0] reduced;
 always @* begin reduced=0;for(i=0;i<LANES;i=i+1) reduced=reduced+sums[i];end
 always @(posedge clk) begin
  done<=0;
  if(reset) begin busy<=0;tick<=0;count<=0;rows<=0;cycles<=0;result<=0;end
  else if(start&&!busy) begin
   busy<=1;tick<=0;cycles<=0;count<=length;rows<=(length+LANES-1)/LANES;
  end else if(busy) begin
   cycles<=cycles+1'b1;tick<=tick+1'b1;
   if(tick==rows+2) begin result<=reduced;done<=1;busy<=0;end
  end
 end
endmodule
