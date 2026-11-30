module uart #(parameter DIV=217)(input clk,input reset,input rx,output reg tx,
 output reg [7:0] rx_data,output reg rx_valid,input [7:0] tx_data,input tx_start,output reg tx_busy);
 reg [1:0] sync_rx; reg [15:0] rc,tc;reg [3:0] rb,tb;reg receiving;
 reg [7:0] rshift;reg [9:0] tshift;
 always @(posedge clk) begin
  sync_rx<={sync_rx[0],rx};rx_valid<=0;
  if(reset) begin tx<=1;tx_busy<=0;receiving<=0;rc<=0;rb<=0;sync_rx<=3; end
  else begin
   if(!receiving) begin if(!sync_rx[1]) begin receiving<=1;rc<=DIV/2;rb<=0;end end
   else if(rc!=0) rc<=rc-1;
   else begin
    rc<=DIV-1;
    if(rb==0) begin if(sync_rx[1]) receiving<=0;else rb<=1;end
    else if(rb<=8) begin rshift[rb-1]<=sync_rx[1];rb<=rb+1;end
    else begin receiving<=0;if(sync_rx[1]) begin rx_data<=rshift;rx_valid<=1;end end
   end
   if(!tx_busy) begin
    if(tx_start) begin tshift<={1'b1,tx_data,1'b0};tx<=0;tx_busy<=1;tc<=DIV-1;tb<=0;end
   end else if(tc!=0) tc<=tc-1;
   else if(tb==9) begin tx<=1;tx_busy<=0;end
   else begin tshift<={1'b1,tshift[9:1]};tx<=tshift[1];tb<=tb+1;tc<=DIV-1;end
  end
 end
endmodule
