`timescale 1ns/1ps
// Unit test of rtl/accel_mv.v: random INT4 x INT8 matrix-vector products against a reference model,
// legacy dot mode regression, error paths, cycle count (K/8 + 3 cycles per row).
module mv_tb #(parameter DOT=1);   // run with -Pmv_tb.DOT=0 for the GPU v2 configuration
 reg clk=0,reset=1; always #5 clk=~clk;
 reg valid=0; reg [15:0] addr=0; reg [31:0] wdata=0; reg [3:0] wstrb=0;
 wire ready,irq; wire [31:0] rdata;
 wire own,en,we; wire [14:0] maddr; wire [31:0] mwdata; reg [31:0] mrdata;
 reg [31:0] mem [0:32767];
 always @(posedge clk) if(en) begin if(we) mem[maddr]<=mwdata; else mrdata<=mem[maddr]; end
 accelerator_mv #(.LANES(8),.DOT(DOT)) dut(.clk(clk),.reset(reset),.valid(valid),.addr(addr),.wdata(wdata),.wstrb(wstrb),
  .ready(ready),.rdata(rdata),.irq(irq),.mem_own(own),.mem_en(en),.mem_we(we),.mem_addr(maddr),.mem_wdata(mwdata),.mem_rdata(mrdata));
 task wr(input [15:0] a,input [31:0] d); begin
  @(posedge clk); valid<=1;addr<=a;wdata<=d;wstrb<=15; @(posedge clk); while(!ready) @(posedge clk); valid<=0;wstrb<=0; end endtask
 task rd(input [15:0] a,output [31:0] d); begin
  @(posedge clk); valid<=1;addr<=a;wstrb<=0; @(posedge clk); while(!ready) @(posedge clk); d=rdata; valid<=0; end endtask
 integer seed=12345, errors=0, tests=0, r, k, K, R, j, tl, nb;
 reg [31:0] st, cyc; reg signed [7:0] x [0:255]; reg signed [31:0] refv; reg [3:0] nib; integer wbase, obase;
 initial begin
  repeat(4) @(posedge clk); reset<=0;
  // legacy dot: a=i-128, b=3 for 256 pairs -> 3*sum(i-128)= -384
  if(DOT) begin
  for(k=0;k<256;k=k+1) wr(16'h1000+4*k,{16'd0,8'd3,8'(k-128)});
  wr(8,256); wr(0,1); st=0; while(!(st&2)) rd(4,st); rd(12,cyc);
  tests=tests+1; if($signed(cyc)!==-384 || (st&4)) begin errors=errors+1; $display("FAIL dot %0d st %0h",$signed(cyc),st); end
  end else begin wr(8,16); wr(0,1); rd(4,st); tests=tests+1; if(!(st&4)) begin errors=errors+1; $display("FAIL DOT=0 accepted dot"); end end
  // error path: K not a multiple of 8
  wr(2,2); wr(8,12); wr(16'h1c,4); wr(0,4); rd(4,st); tests=tests+1; if(!(st&4) || own) begin errors=errors+1; $display("FAIL K%%8 error not raised"); end
  wr(0,2);
  for(j=0;j<12;j=j+1) begin
   case(j%4) 0:K=8; 1:K=64; 2:K=128; default:K=256; endcase
   R=1+($unsigned($random(seed))%(j<4?3:97)); wbase=100+j*977; obase=20000+j*300; tl=K/8;
   for(k=0;k<K;k=k+1) begin x[k]=$random(seed); if(j==11) x[k]=(k%2)?127:-127; wr(16'h1000+4*k,{16'hdead,8'(x[k])}); end
   for(r=0;r<R;r=r+1) for(nb=0;nb<tl;nb=nb+1) begin mem[wbase+r*tl+nb]=$random(seed); if(j==11) mem[wbase+r*tl+nb]=r%2?32'h88888888:32'h77777777; end
   for(r=0;r<R;r=r+1) mem[obase+r]=32'hcafef00d; mem[obase+R]=32'h5a5a5a5a;
   wr(8,K); wr(16'h18,wbase); wr(16'h1c,R); wr(16'h20,obase); wr(0,4);
   st=1; while(st&1) rd(4,st); rd(16,cyc);
   tests=tests+1; if(!(st&2) || (st&4)) begin errors=errors+1; $display("FAIL status %0h",st); end
   if(cyc!==R*(tl+3)) begin errors=errors+1; $display("FAIL cycles %0d expected %0d",cyc,R*(tl+3)); end
   if(mem[obase+R]!==32'h5a5a5a5a) begin errors=errors+1; $display("FAIL wrote past rows"); end
   for(r=0;r<R;r=r+1) begin
    refv=0; for(k=0;k<K;k=k+1) begin nib=mem[wbase+r*tl+k/8][4*(k%8)+:4]; refv=refv+x[k]*$signed({{4{nib[3]}},nib}); end
    tests=tests+1; if($signed(mem[obase+r])!==refv) begin errors=errors+1; if(errors<10) $display("FAIL j%0d r%0d got %0d refv %0d",j,r,$signed(mem[obase+r]),refv); end
   end
   $display("matvec K=%0d rows=%0d cycles=%0d (%0d/row, %0d MAC/cycle)",K,R,cyc,cyc/R,(K*R)/cyc);
  end
  // dot mode still works after matvec
  if(DOT) begin
  for(k=0;k<16;k=k+1) wr(16'h1000+4*k,{16'd0,8'd2,8'd5}); wr(8,16); wr(0,1); st=0; while(!(st&2)) rd(4,st); rd(12,cyc);
  tests=tests+1; if(cyc!==160) begin errors=errors+1; $display("FAIL dot after matvec %0d",cyc); end
  end
  $display("mv_tb DOT=%0d: %0d checks, %0d errors -> %s",DOT,tests,errors,errors?"FAIL":"PASS"); $finish;
 end
 initial begin #50000000; $display("TIMEOUT"); $finish; end
endmodule
