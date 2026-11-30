module soc #(parameter LANES=8, FIRMWARE="build/firmware.hex", ENABLE_IO=0,
  RAM_WORDS=2048, STACK_ADDR=8192, ENABLE_SPRAM=0, ENABLE_MUL=0, MATVEC=0, MV_DOT=1)(
 input clk, resetn, output trap,
 output reg report_valid, output reg [31:0] report_data,
 output reg finished, output reg [31:0] exit_code,
 // Optional peripheral window 0x30000000-0x3fffffff (ENABLE_IO=1 only; legacy builds leave it unused).
 // io_raddr/io_rdata: combinational read address/data; io_we/io_re: registered one-cycle strobes.
 output [31:0] io_raddr, input [31:0] io_rdata,
 output reg io_we, output reg io_re, output reg [31:0] io_addr, output reg [31:0] io_wdata);
 wire valid, instr, ready;
 wire [31:0] addr, wdata, rdata;
 wire [3:0] wstrb;
 wire acc_select=addr[31:16]==16'h1000;
 wire acc_ready, irq;
 wire [31:0] acc_data;
 reg ram_ready;
 reg [31:0] ram_data, ticks;
 localparam RAM_AW=$clog2(RAM_WORDS);
 reg [31:0] ram[0:RAM_WORDS-1];
 // Optional 128 KiB SPRAM at 0x40000000 (ENABLE_SPRAM=1): synchronous read, data valid the cycle ready rises.
 wire spram_select=ENABLE_SPRAM && addr[31:17]==15'h2000;
 // MATVEC=1 (needs ENABLE_SPRAM=1): accelerator_mv streams INT4 weights from SPRAM and writes results back.
 // While it owns the port (eng_own) CPU SPRAM accesses are held (no ready) until the engine finishes.
 wire eng_own,eng_en,eng_we;
 wire [14:0] eng_addr;
 wire [31:0] eng_wdata;
 wire spram_access=valid && spram_select && !ram_ready && !eng_own;
 wire [31:0] spram_rdata;
 reg spram_q;
 generate if(ENABLE_SPRAM) begin:sp
  spram128k spram(.clk(clk),.en(eng_own?eng_en:spram_access),.addr(eng_own?{eng_addr,2'b00}:addr[16:0]),
   .wdata(eng_own?eng_wdata:wdata),.wstrb(eng_own?{4{eng_we}}:wstrb),.rdata(spram_rdata));
 end else begin:nosp
  assign spram_rdata=32'd0;
 end endgenerate
 initial $readmemh(FIRMWARE,ram);
 assign ready=acc_select?acc_ready:ram_ready;
 assign rdata=acc_select?acc_data:(spram_q?spram_rdata:ram_data);
 picorv32 #(.PROGADDR_RESET(0),.STACKADDR(STACK_ADDR),.ENABLE_MUL(ENABLE_MUL),.ENABLE_DIV(0),
  .ENABLE_IRQ(0),.ENABLE_COUNTERS(0),.BARREL_SHIFTER(1)) cpu(
  .clk(clk),.resetn(resetn),.trap(trap),.mem_valid(valid),.mem_instr(instr),
  .mem_ready(ready),.mem_addr(addr),.mem_wdata(wdata),.mem_wstrb(wstrb),.mem_rdata(rdata),
  .irq(32'd0),.pcpi_wr(1'b0),.pcpi_rd(32'd0),.pcpi_wait(1'b0),.pcpi_ready(1'b0));
 generate if(MATVEC) begin:mv
  accelerator_mv #(.LANES(LANES),.DOT(MV_DOT)) acc(.clk(clk),.reset(!resetn),.valid(valid&&acc_select),
   .addr(addr[15:0]),.wdata(wdata),.wstrb(wstrb),.ready(acc_ready),.rdata(acc_data),.irq(irq),
   .mem_own(eng_own),.mem_en(eng_en),.mem_we(eng_we),.mem_addr(eng_addr),.mem_wdata(eng_wdata),.mem_rdata(spram_rdata));
 end else begin:dot
  accelerator #(.LANES(LANES)) acc(.clk(clk),.reset(!resetn),.valid(valid&&acc_select),
   .addr(addr[15:0]),.wdata(wdata),.wstrb(wstrb),.ready(acc_ready),.rdata(acc_data),.irq(irq));
  assign eng_own=1'b0;assign eng_en=1'b0;assign eng_we=1'b0;assign eng_addr=15'd0;assign eng_wdata=32'd0;
 end endgenerate
 integer b;
 assign io_raddr=addr;
 always @(posedge clk) begin
  ram_ready<=0;report_valid<=0;io_we<=0;io_re<=0;spram_q<=0;
  if(!resetn) begin ticks<=0;ram_ready<=0;ram_data<=0;finished<=0;exit_code<=0;report_data<=0;end
  else begin
   ticks<=ticks+1;
   if(valid&&!acc_select&&!ram_ready&&!(spram_select&&eng_own)) begin
    ram_ready<=1;ram_data<=32'hbad00000;
    if(addr<4*RAM_WORDS) begin
     ram_data<=ram[addr[RAM_AW+1:2]];
     for(b=0;b<4;b=b+1) if(wstrb[b]) ram[addr[RAM_AW+1:2]][8*b+:8]<=wdata[8*b+:8];
    end else if(spram_select) spram_q<=1; else if(addr==32'h20000010 && wstrb==0) ram_data<=ticks;
    else if(addr==32'h20000000 && wstrb==15) begin report_valid<=1;report_data<=wdata;end
    else if(addr==32'h20000004 && wstrb==15) begin finished<=1;exit_code<=wdata;end
    else if(ENABLE_IO && addr[31:28]==4'h3) begin
     ram_data<=io_rdata;io_addr<=addr;io_wdata<=wdata;io_we<=wstrb==15;io_re<=wstrb==0;
    end
    else begin finished<=1;exit_code<=32'hbadadd00;end
   end
  end
 end
endmodule
