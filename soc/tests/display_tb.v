`timescale 1ns/1ps
// Full-system simulation of board/top_display.v (compile with -DDISPLAY_SIM):
// real PicoRV32 + compiled display firmware + accelerator + keypad scanner + text video.
// A behavioural 4x4 matrix model presses keys; the test checks character RAM contents,
// video timing, keypad highlighting and the UART mirror (decoded and printed as UART lines).
module display_tb;
 reg clk=0,pix=0,rst_n=0;
 always #41.667 clk=~clk;   // 12 MHz
 always #19.900 pix=~pix;   // ~25.125 MHz
 reg [15:0] pressed=0;
 wire [3:0] col,row;
 wire [3:0] col_low={col[3]===1'b0,col[2]===1'b0,col[1]===1'b0,col[0]===1'b0};
 genvar r;
 generate for(r=0;r<4;r=r+1) begin:m assign row[r]=!(|(pressed[r*4+:4]&col_low)); end endgenerate
 wire usb_tx,hs,vs,de;wire [3:0] dr,dg,db;
 display_top #(.LANES(8),.FIRMWARE("build/display.hex"),.KEY_COL_CYCLES(40)) dut(
  .clk(clk),.rst_n(rst_n),.usb_rx(1'b1),.usb_tx(usb_tx),.led_r_n(),.led_g_n(),
  .dvi_clk(),.dvi_hs(hs),.dvi_vs(vs),.dvi_de(de),.dvi_r(dr),.dvi_g(dg),.dvi_b(db),
  .kypd_col(col),.kypd_row(row),.sim_pix_clk(pix));

 function [7:0] scr(input integer rr,input integer cc); scr=dut.video.text[rr*40+cc]; endfunction
 task expect_text(input integer rr,input integer cc,input [8*16-1:0] s,input integer n);
  integer k;reg [7:0] want;
  begin for(k=0;k<n;k=k+1) begin want=s[8*(n-1-k)+:8];
   if((scr(rr,cc+k)&8'h7f)!==want) $fatal(1,"screen r%0d c%0d: got '%c' want '%c'",rr,cc+k,scr(rr,cc+k)&8'h7f,want); end end
 endtask
 task press(input integer key,input integer hold);
  begin pressed[key]=1;repeat(hold)@(posedge clk);pressed[key]=0;repeat(30000)@(posedge clk); end
 endtask
 task same_value(input integer r1,input integer r2);   // ACCEL RESULT == CPU RESULT on screen
  integer k; begin for(k=14;k<23;k=k+1) if(scr(r1,k)!==scr(r2,k)) $fatal(1,"accel/sw result differ at col %0d",k); end
 endtask

 // UART mirror decoder (1 Mbaud = 12 CPU clocks per bit)
 reg [7:0] ub;integer bi;
 initial forever begin
  @(negedge usb_tx);repeat(18)@(posedge clk);
  for(bi=0;bi<8;bi=bi+1) begin ub[bi]=usb_tx;repeat(12)@(posedge clk); end
  if(ub==8'h0a) $write("\n"); else $write("%c",ub);
 end

 // Video timing: one full frame after the first vsync
 integer px=0,line_de=0,de_lines=0,lines=0,green=0,hs_period=0,hs_last=0,first_line_de=-1;
 reg vs_q=1,hs_q=1,de_q=0,measuring=0,video_ok=0;
 always @(posedge pix) begin
  px<=px+1;vs_q<=vs;hs_q<=hs;de_q<=de;
  if(vs_q && !vs) begin
   if(measuring) begin
    if(lines!==525 || de_lines!==480 || hs_period!==800 || green==0) $fatal(1,"video: lines=%0d de_lines=%0d hs=%0d green=%0d",lines,de_lines,hs_period,green);
    video_ok<=1;measuring<=0;
   end else if(!video_ok) begin measuring<=1;lines<=0;de_lines<=0;green<=0; end
  end
  if(measuring) begin
   if(hs_q && !hs) begin lines<=lines+1;hs_period<=px-hs_last;hs_last<=px;
    if(line_de!=0) begin if(line_de!==640) $fatal(1,"de width %0d",line_de); de_lines<=de_lines+1; end
    line_de<=0; end
   else if(de) line_de<=line_de+1;
   if(de && dg==4'hf) green<=green+1;
  end
 end

 integer t;
 initial begin
  repeat(400)@(posedge clk);rst_n=1;
  repeat(250000)@(posedge clk);
  if(dut.trap) $fatal(1,"CPU trap");
  expect_text(0,1,"PICORV32",8); expect_text(1,30,"LANES 8",7); expect_text(15,37," OK",3); same_value(13,14);
  // key '1' held: its keypad cell must be highlighted while held
  pressed[0]=1;repeat(30000)@(posedge clk);
  if(!(scr(19,3)&8'h80)) $fatal(1,"held key not highlighted state=%h fill=%0d presses=%0d last=%h same=%0d cell=%h trap=%b pc=%h addr=%h valid=%b f0=%h head=%0d tail=%0d first=%h newly=%h",dut.keys.state,dut.keys.fill,dut.keys.presses,dut.keys.last,dut.keys.same,scr(19,3),dut.trap,dut.dut.cpu.reg_pc,dut.dut.addr,dut.dut.valid,dut.keys.fifo[0],dut.keys.head,dut.keys.tail,dut.keys.first,dut.keys.newly);
  if(dut.keys.state!==16'h0001) $fatal(1,"keypad state %h",dut.keys.state);
  pressed[0]=0;repeat(30000)@(posedge clk);
  if(scr(19,3)&8'h80) $fatal(1,"released key still highlighted");
  expect_text(24,10,"1",1);
  // entry now 1; type 0,0 -> 100, run with A
  press(12,3000);press(12,3000);expect_text(12,20,"100",3);
  press(3,3000);repeat(120000)@(posedge clk);
  expect_text(12,8,"100",3); expect_text(15,37," OK",3); same_value(13,14); expect_text(13,34,"   16",5);
  // D: worst case 256 x (-128*-128) = 4194304, kernel = 256/8+3 = 35 cycles
  press(15,3000);repeat(400000)@(posedge clk);
  expect_text(13,14,"  4194304",9); expect_text(14,14,"  4194304",9); expect_text(13,34,"   35",5); expect_text(15,37," OK",3);
  // B: 32 random-length self-test jobs
  press(7,3000);
  for(t=0;t<200 && (scr(24,30)&8'h7f)!="R";t=t+1) repeat(1000)@(posedge clk);
  if((scr(24,30)&8'h7f)!="R") $fatal(1,"self test did not start");
  for(t=0;t<400 && (scr(24,30)&8'h7f)=="R";t=t+1) repeat(20000)@(posedge clk);
  repeat(200000)@(posedge clk);
  expect_text(16,16,"  34",4); expect_text(16,29,"   0",4);
  if(dut.trap) $fatal(1,"CPU trap");
  wait(video_ok);
  $display("\nDISPLAY_PASS presses=%0d frames=%0d",dut.keys.presses,dut.frames);
  $finish;
 end
 initial begin #900000000;$fatal(1,"display timeout");end
endmodule
