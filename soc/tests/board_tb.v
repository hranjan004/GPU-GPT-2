`timescale 1ns/1ps
module board_tb;
 parameter LANES=8;
 reg clk=0,rst_n=0,usb_rx=1;
 wire usb_tx,led_r_n,led_g_n;
 board_top #(.LANES(LANES)) dut(.*);
 always #5 clk=~clk;
 task send_byte(input [7:0] b);
 integer i;
 begin
  @(negedge clk);usb_rx=0;repeat(12)@(negedge clk);
  for(i=0;i<8;i=i+1)begin usb_rx=b[i];repeat(12)@(negedge clk);end
  usb_rx=1;repeat(12)@(negedge clk);
 end endtask
 integer j,n;reg [7:0] data;
 initial begin
  repeat(300)@(negedge clk);rst_n=1;repeat(20)@(negedge clk);
  for(n=0;n<2;n=n+1)begin
   send_byte("R");
   for(j=0;j<330;j=j+1)begin
    @(negedge usb_tx);repeat(18)@(posedge clk);
    data[0]=usb_tx;
    for(integer b=1;b<8;b=b+1)begin repeat(12)@(posedge clk);data[b]=usb_tx;end
    repeat(12)@(posedge clk);if(usb_tx!==1)$fatal(1,"UART stop bit");
    $display("BYTE %02x",data);
   end
   repeat(100)@(negedge clk);
  end
  if(!led_r_n)$fatal(1,"error LED");
  $display("BOARD_PASS");$finish;
 end
 initial begin #10000000;$fatal(1,"board timeout");end
endmodule
