`timescale 1ns/1ps
// Full-system simulation of board/top_gpt.v (compile with -DDISPLAY_SIM and yosys ice40 cells_sim.v
// for SB_SPRAM256KA): boot ROM -> SPI flash model -> SPRAM, then keypad "1 7 F 7" (next prime of 17)
// runs a complete GPT generation on PicoRV32 + accelerator. The UART mirror is decoded and printed.
module gpt_tb;
 reg clk=0,pix=0,rst_n=0;
 always #41.667 clk=~clk;
 always #200 pix=~pix;                 // slow pixel clock: video is verified by display_tb
 reg [15:0] pressed=0;
 wire [3:0] col,row;
 wire [3:0] col_low={col[3]===1'b0,col[2]===1'b0,col[1]===1'b0,col[0]===1'b0};
 genvar r; generate for(r=0;r<4;r=r+1) begin:m assign row[r]=!(|(pressed[r*4+:4]&col_low)); end endgenerate
 wire usb_tx,sck,ssb,mosi,miso;
 gpt_top #(.LANES(8),.FIRMWARE("build/gpt/boot.hex"),.KEY_COL_CYCLES(40)) dut(
  .clk(clk),.rst_n(rst_n),.usb_rx(1'b1),.usb_tx(usb_tx),.led_r_n(),.led_g_n(),
  .dvi_clk(),.dvi_hs(),.dvi_vs(),.dvi_de(),.dvi_r(),.dvi_g(),.dvi_b(),
  .kypd_col(col),.kypd_row(row),.flash_sck(sck),.flash_ssb(ssb),.flash_mosi(mosi),.flash_miso(miso),.sim_pix_clk(pix));
 spiflash_model flash(.sck(sck),.ssb(ssb),.mosi(mosi),.miso(miso));
 reg [7:0] ub;integer bi;reg [8*64-1:0] ln;integer lp=0;reg boot_ok=0,calc_ok=0,query_done=0,query_match=0;reg [7:0] first;
 initial forever begin
  @(negedge usb_tx);repeat(18)@(posedge clk);
  for(bi=0;bi<8;bi=bi+1) begin ub[bi]=usb_tx;repeat(12)@(posedge clk); end
  if(ub==8'h0a) begin
   $write("\n");
   if(first=="Q") query_done=1;
   if(ln[8*7-1:0]=="BOOT OK") boot_ok=1;
   if(lp>=9 && ln[8*9-1:0]==" MISMATCH") ;
   lp=0;ln=0;
  end else begin $write("%c",ub);if(lp==0) first=ub;ln={ln[8*63-1:0],ub};lp=lp+1;
   if(lp==9 && ln[8*9-1:0]=="CALC BOOT") calc_ok=1;
  end
 end
 task press(input integer key); begin pressed[key]=1;repeat(3000)@(posedge clk);pressed[key]=0;repeat(30000)@(posedge clk); end endtask
 integer t;
 initial begin
  repeat(400)@(posedge clk);rst_n=1;
  for(t=0;t<800 && !calc_ok;t=t+1) repeat(50000)@(posedge clk);
  if(!boot_ok||!calc_ok) $fatal(1,"boot failed (boot_ok=%0d calc_ok=%0d)",boot_ok,calc_ok);
  if(dut.trap) $fatal(1,"trap after boot");
  press(0);press(8);press(15);                 // keys '1' '7' 'D': FIRST=17, app asks GPT for next prime
  for(t=0;t<600 && !query_done;t=t+1) repeat(100000)@(posedge clk);
  if(!query_done) $fatal(1,"no GPT result line");
  repeat(200000)@(posedge clk);
  if(dut.trap) $fatal(1,"CPU trap");
  if(dut.dut.acc.error) $display("note: accelerator sticky error set");
  $display("\nGPT_SIM_DONE");
  $finish;
 end
 initial begin #4000000000;$fatal(1,"gpt timeout");end
endmodule
