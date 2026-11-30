// Physical iCEBreaker V1.1a: native 12 MHz oscillator, UART 1 Mbaud.
// R starts a fresh firmware run; reports are buffered, then sent after completion.
module board_top #(parameter LANES=8)(input clk,rst_n,usb_rx,output usb_tx,led_r_n,led_g_n);
 reg [7:0] por=0;
 reg [2:0] rst_sync=0;
 always @(posedge clk) begin
  if(!(&por)) por<=por+1'b1;
  rst_sync<={rst_sync[1:0],rst_n};
 end
 wire reset=!(&por)||!rst_sync[2];
 wire [7:0] rx_data;
 wire rx_valid,tx_busy;
 reg [7:0] tx_data;
 reg tx_start;
 uart #(.DIV(12)) serial(.clk(clk),.reset(reset),.rx(usb_rx),.tx(usb_tx),
  .rx_data(rx_data),.rx_valid(rx_valid),.tx_data(tx_data),.tx_start(tx_start),.tx_busy(tx_busy));
 reg running=0;
 reg [3:0] hold_reset=0;
 wire cpu_resetn=running && hold_reset==0 && !reset;
 wire trap,report_valid,finished;
 wire [31:0] report_data,exit_code;
 soc #(.LANES(LANES)) dut(.clk(clk),.resetn(cpu_resetn),.trap(trap),
  .report_valid(report_valid),.report_data(report_data),.finished(finished),.exit_code(exit_code));
 reg [31:0] reports[0:127];
 reg [7:0] count;
 reg [31:0] ticks,total_ticks,saved_exit,saved_trap;
 reg [31:0] rd;
 reg [9:0] byte_index;
 reg [15:0] crc;
 reg [2:0] state;
 reg overflow;
 wire [7:0] word_index=byte_index[9:2];
 always @(posedge clk) begin
  if(report_valid&&running&&hold_reset==0&&count<128)reports[count[6:0]]<=report_data;
  rd<=reports[(word_index-7)&127];
 end
 reg [31:0] word_data;
 always @* begin
  case(word_index)
   0:word_data=32'h31524353; // SCR1, little endian
   1:word_data=LANES;
   2:word_data=12000000;
   3:word_data=count;
   4:word_data=total_ticks;
   5:word_data=saved_exit;
   6:word_data=saved_trap;
   default:word_data=rd;
  endcase
 end
 wire [7:0] payload_byte=word_data>>(8*byte_index[1:0]);
 wire [10:0] payload_length=({3'b0,count}+11'd7)*4;
 function [15:0] crc_byte(input [15:0] old,input [7:0] b);
  reg [15:0] c;integer i;
  begin c=old^{b,8'd0};for(i=0;i<8;i=i+1)c=c[15]?(c<<1)^16'h1021:c<<1;crc_byte=c;end
 endfunction
 assign led_r_n=!(saved_exit!=0||saved_trap!=0||overflow);
 assign led_g_n=!(running||state!=0);
 always @(posedge clk) begin
  tx_start<=0;
  if(reset) begin
   running<=0;hold_reset<=0;count<=0;ticks<=0;total_ticks<=0;
   saved_exit<=0;saved_trap<=0;overflow<=0;state<=0;byte_index<=0;crc<=16'hffff;tx_data<=0;
  end else begin
   if(rx_valid&&rx_data=="R"&&!running&&state==0) begin
    running<=1;hold_reset<=8;count<=0;ticks<=0;overflow<=0;
   end
   if(hold_reset!=0) hold_reset<=hold_reset-1'b1;
   else if(running) begin
    ticks<=ticks+1'b1;
    if(report_valid)begin if(count<128)count<=count+1'b1;else overflow<=1;end
    if(finished||trap||ticks==12000000) begin
     running<=0;total_ticks<=ticks;saved_exit<=finished?exit_code:32'hffffffff;
     saved_trap<={30'd0,overflow,trap};state<=1;byte_index<=0;crc<=16'hffff;
    end
   end
   // Launch then wait for UART busy assertion and deassertion, avoiding duplication.
   case(state)
    1: if(!tx_busy)begin
      if(byte_index<payload_length)begin tx_data<=payload_byte;crc<=crc_byte(crc,payload_byte);end
      else if(byte_index==payload_length)tx_data<=crc[7:0];else tx_data<=crc[15:8];
      tx_start<=1;state<=2;
     end
    2: if(tx_busy)state<=3;
    3: if(!tx_busy)begin
      if(byte_index==payload_length+1)state<=0;
      else begin byte_index<=byte_index+1'b1;state<=4;end
     end
    4:state<=1; // synchronous report RAM read settles at new address
    default:;
   endcase
  end
 end
endmodule
