// INT8 dot-product accelerator (legacy command 1, unchanged behaviour) extended with a tiled,
// weight-streaming INT4 matrix-vector engine (command 4, MATVEC). Used by the GPU GPT-2 build only;
// rtl/accelerator.v + rtl/int8_dot.v remain the baseline.
//
// MATVEC  acc[r] = sum_k x[k] * W[r][k]   for r < ROWS, k < K (K = length register, multiple of 8)
//  * x is tile-stationary: x[k] sits in the low byte of scratch pair k (bank k%8, row k/8), loaded
//    once per linear layer through the normal pair writes (0x1000 + 4k).
//  * W streams from SPRAM: row-major, 8 signed INT4 per 32-bit word, nibble l = W[r][8t+l] of word t.
//    One SPRAM word feeds all 8 lanes per cycle (8 MACs / cycle, SIMD over K).
//  * Per row: K/8 issue cycles, 2 drain cycles, 1 write cycle of the reduced int32 to SPRAM.
//  * While MATVEC runs the engine owns the SPRAM port (mem_own); soc.v stalls CPU SPRAM accesses.
// Registers (word MMIO): 0x00 cmd (1 dot, 2 clear, 4 matvec) | 0x04 status {error,done,busy} |
//  0x08 length/K | 0x0C dot result | 0x10 cycles | 0x14 lanes | 0x18 W word address (SPRAM word index)
//  | 0x1C rows | 0x20 output word address.
module accelerator_mv #(parameter LANES=8, CAPACITY=256, DOT=1)(   // DOT=0 drops the legacy dot command (saves LUTs)
 input clk, reset, valid, input [15:0] addr,
 input [31:0] wdata, input [3:0] wstrb,
 output reg ready, output reg [31:0] rdata, output irq,
 output mem_own, output mem_en, output mem_we, output [14:0] mem_addr, output [31:0] mem_wdata,
 input [31:0] mem_rdata);
 localparam ROWS=CAPACITY/LANES;
 initial if(LANES!=8) begin $display("accelerator_mv requires LANES=8"); $finish; end
 reg start, mv_start, done, error;
 reg [31:0] length;
 reg [14:0] waddr, oaddr;
 reg [15:0] nrows;
 // ---- engine state ----
 reg busy, mv_busy;
 reg [8:0] tick, count, drows;
 reg [31:0] result, cycles;
 reg [4:0] t, tlast;                 // tile issue counter / last tile index
 reg [1:0] ph;                       // 0 issue, 1 drain, 2 drain, 3 write
 reg v1, v2;                         // matvec pipeline valid: SPRAM/bank data, product
 wire busy_any=busy|mv_busy|start|mv_start;
 wire accept=valid&&!ready;
 wire scratch=addr>=16'h1000 && addr<16'h1400;
 wire write_pair=accept && scratch && addr[1:0]==0 && wstrb==15 && !busy_any;
 assign irq=done;
 wire mv_issue=mv_busy && ph==0;
 wire mv_write=mv_busy && ph==3;
 wire [4:0] raddr=(mv_busy||!DOT) ? t : tick[4:0];
 wire [31:0] sums [0:LANES-1];
 reg [31:0] reduced;
 integer i;
 always @* begin reduced=0;for(i=0;i<LANES;i=i+1) reduced=reduced+sums[i];end
 assign mem_own=mv_busy|mv_start;
 assign mem_en=mv_issue|mv_write;
 assign mem_we=mv_write;
 assign mem_addr=mv_write?oaddr:waddr;
 assign mem_wdata=reduced;
 genvar l;
 generate for(l=0;l<LANES;l=l+1) begin: bank
  (* ram_style="block" *) reg [15:0] mem [0:ROWS-1];
  reg [15:0] rd;
  reg signed [15:0] product;
  reg [31:0] acc;
  wire [3:0] nib=mem_rdata[4*l+:4];
  wire signed [7:0] bop=(mv_busy||!DOT) ? {{4{nib[3]}},nib} : rd[15:8];
  always @(posedge clk) begin
   if(write_pair && addr[4:2]==l) mem[addr[9:5]]<=wdata[15:0];
   rd<=mem[raddr];
   product<=$signed(rd[7:0])*bop;
   if(reset || (start&&!busy) || mv_start || mv_write) acc<=0;
   else if(DOT && busy && tick>=2 && tick<drows+2 && (tick-2)*LANES+l<count) acc<=acc+{{16{product[15]}},product};
   else if(mv_busy && v2) acc<=acc+{{16{product[15]}},product};
  end
  assign sums[l]=acc;
 end endgenerate
 always @(posedge clk) begin
  ready<=0;start<=0;mv_start<=0;
  if(reset) begin
   ready<=0;rdata<=0;done<=0;error<=0;length<=256;waddr<=0;oaddr<=0;nrows<=0;
   busy<=0;mv_busy<=0;tick<=0;count<=0;drows<=0;cycles<=0;result<=0;t<=0;tlast<=0;ph<=0;v1<=0;v2<=0;
  end else begin
   // ---- legacy dot engine (identical sequencing to int8_dot.v) ----
   if(start&&!busy) begin busy<=1;tick<=0;cycles<=0;count<=length[8:0];drows<=(length[8:0]+LANES-1)/LANES; end
   else if(busy) begin
    cycles<=cycles+1'b1;tick<=tick+1'b1;
    if(tick==drows+2) begin result<=reduced;done<=1;busy<=0;end
   end
   // ---- matvec engine ----
   v2<=v1; v1<=mv_issue;
   if(mv_start) begin mv_busy<=1;t<=0;ph<=0;cycles<=0;tlast<=length[7:3]-1'b1;v1<=0;v2<=0; end
   else if(mv_busy) begin
    cycles<=cycles+1'b1;
    case(ph)
     2'd0: begin waddr<=waddr+1'b1; t<=t+1'b1; if(t==tlast) ph<=1; end
     2'd1: ph<=2;
     2'd2: ph<=3;
     2'd3: begin
      oaddr<=oaddr+1'b1; t<=0; ph<=0; nrows<=nrows-1'b1;
      if(nrows==1) begin mv_busy<=0; done<=1; end
     end
    endcase
   end
   // ---- MMIO ----
   if(accept) begin
    ready<=1;rdata<=0;
    if(addr[1:0]!=0) error<=1;
    else if(wstrb!=0) begin
     if(wstrb!=15) error<=1;
     else if(scratch) begin if(busy_any) error<=1;end
     else case(addr)
      16'h0000: begin
       if(wdata==2) begin done<=0;error<=0;end
       else if(wdata==1 && DOT && !busy_any && length>0 && length<=256) begin start<=1;done<=0;error<=0;end
       else if(wdata==4 && !busy_any && length>0 && length<=256 && length[2:0]==0 && nrows!=0) begin mv_start<=1;done<=0;error<=0;end
       else error<=1;
      end
      16'h0008: if(!busy_any) length<=wdata;else error<=1;
      16'h0018: if(!busy_any) waddr<=wdata[14:0];else error<=1;
      16'h001c: if(!busy_any) nrows<=wdata[15:0];else error<=1;
      16'h0020: if(!busy_any) oaddr<=wdata[14:0];else error<=1;
      default: error<=1;
     endcase
    end else case(addr)
     16'h0004:rdata<={29'd0,error,done,busy|mv_busy};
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
