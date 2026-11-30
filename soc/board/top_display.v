// Interactive iCEBreaker V1.1a build: PicoRV32 + INT8 accelerator, 12-bit DVI Pmod (P1A+P1B)
// text display and Digilent PmodKYPD (P2). CPU/accelerator/keypad/UART run on the native 12 MHz
// oscillator; video runs on a 25.125 MHz PLL clock. This is a separate top; board/top.v (the
// measured UART benchmark wrapper) is unchanged.
//
// IO window (soc ENABLE_IO=1):
//  0x30000000 R  keypad state, bit row*4+col (1=pressed)
//  0x30000004 R  key event: bit31 valid, 23:16 total presses, 3:0 key index; read pops the event
//  0x30000008 R  video frame counter (vsync edges seen in CPU domain)
//  0x3000000C R  bit0 UART TX busy  | W: transmit byte data[7:0] (1 Mbaud, 8N1)
//  0x30001000+4*i W  text cell i (0..999, row*40+col), data[7:0]; bit 7 = highlight
module display_top #(parameter LANES=8, parameter FIRMWARE="build/display.hex",
 parameter KEY_COL_CYCLES=3000)(
 input clk,input rst_n,input usb_rx,output usb_tx,output led_r_n,output led_g_n,
 output dvi_clk,output dvi_hs,output dvi_vs,output dvi_de,
 output [3:0] dvi_r,output [3:0] dvi_g,output [3:0] dvi_b,
 inout [3:0] kypd_col,input [3:0] kypd_row
`ifdef DISPLAY_SIM
 ,input sim_pix_clk
`endif
 );
 wire cpu_clk,pix_clk,locked;
`ifdef DISPLAY_SIM
  assign cpu_clk=clk;assign pix_clk=sim_pix_clk;assign locked=1'b1;
`else
  // Port A: reference clock (12 MHz) to global net. Port B: 12*(66+1)/2^5 = 25.125 MHz.
  SB_PLL40_2_PAD #(.FEEDBACK_PATH("SIMPLE"),.DIVR(4'd0),.DIVF(7'd66),.DIVQ(3'd5),.FILTER_RANGE(3'd1))
   pll(.PACKAGEPIN(clk),.PLLOUTGLOBALA(cpu_clk),.PLLOUTGLOBALB(pix_clk),.LOCK(locked),.RESETB(1'b1),.BYPASS(1'b0));
`endif
 // CPU-domain reset: power-on counter + synchronized button.
 reg [7:0] por=0;reg [2:0] rst_sync=0;
 always @(posedge cpu_clk) begin if(!(&por)) por<=por+1'b1; rst_sync<={rst_sync[1:0],rst_n}; end
 wire reset=!(&por)||!rst_sync[2];
 // Pixel-domain reset: held until PLL lock, synchronized.
 reg [2:0] pix_ready=0;
 always @(posedge pix_clk or negedge locked) if(!locked) pix_ready<=0; else pix_ready<={pix_ready[1:0],1'b1};
 wire pix_reset=!pix_ready[2];

 wire trap,report_valid,finished,io_we,io_re;
 wire [31:0] report_data,exit_code,io_raddr,io_addr,io_wdata;
 reg [31:0] io_rdata;
 soc #(.LANES(LANES),.FIRMWARE(FIRMWARE),.ENABLE_IO(1)) dut(.clk(cpu_clk),.resetn(!reset),.trap(trap),
  .report_valid(report_valid),.report_data(report_data),.finished(finished),.exit_code(exit_code),
  .io_raddr(io_raddr),.io_rdata(io_rdata),.io_we(io_we),.io_re(io_re),.io_addr(io_addr),.io_wdata(io_wdata));

 // Keypad
 wire [3:0] col_oe,row_in;wire [15:0] key_state;wire key_valid;wire [3:0] key_code;wire [7:0] presses;
 wire key_pop=io_re && !io_addr[12] && io_addr[3:2]==2'd1;
 keypad #(.COL_CYCLES(KEY_COL_CYCLES)) keys(.clk(cpu_clk),.reset(reset),.row_in(row_in),.col_oe(col_oe),
  .state(key_state),.event_valid(key_valid),.event_key(key_code),.presses(presses),.pop(key_pop));
`ifdef DISPLAY_SIM
 genvar i;
 generate
  for(i=0;i<4;i=i+1) begin:c assign kypd_col[i]=col_oe[i]?1'b0:1'bz; end
  assign row_in=kypd_row;
 endgenerate
`else
 genvar i;
 generate
  for(i=0;i<4;i=i+1) begin:c
   SB_IO #(.PIN_TYPE(6'b101001)) col_io(.PACKAGE_PIN(kypd_col[i]),.OUTPUT_ENABLE(col_oe[i]),.D_OUT_0(1'b0));
   SB_IO #(.PIN_TYPE(6'b000001),.PULLUP(1'b1)) row_io(.PACKAGE_PIN(kypd_row[i]),.D_IN_0(row_in[i]));
  end
 endgenerate
`endif

 // Video
 wire frame_toggle;wire hs,vs,de;wire [3:0] r,g,b;
 display video(.pix_clk(pix_clk),.pix_reset(pix_reset),.cpu_clk(cpu_clk),
  .we(io_we && io_addr[12]),.waddr(io_addr[11:2]),.wdata(io_wdata[7:0]),
  .hs(hs),.vs(vs),.de(de),.red(r),.green(g),.blue(b),.frame_toggle(frame_toggle));
 assign dvi_hs=hs;assign dvi_vs=vs;assign dvi_de=de;assign dvi_r=r;assign dvi_g=g;assign dvi_b=b;
`ifdef DISPLAY_SIM
 assign dvi_clk=pix_clk;
`else
  // Inverted forwarded pixel clock: registered data is stable at the TFP410's rising edge.
  SB_IO #(.PIN_TYPE(6'b010000)) clock_out(.PACKAGE_PIN(dvi_clk),.OUTPUT_CLK(pix_clk),.D_OUT_0(1'b0),.D_OUT_1(1'b1));
`endif
 reg [2:0] frame_sync=0;reg [31:0] frames=0;
 always @(posedge cpu_clk) begin
  frame_sync<={frame_sync[1:0],frame_toggle};
  if(reset) frames<=0; else if(frame_sync[2]^frame_sync[1]) frames<=frames+1;
 end

 // UART (debug/verification channel)
 wire tx_busy,rx_valid;wire [7:0] rx_data;reg tx_start;reg [7:0] tx_data;reg tx_req;
 uart #(.DIV(12)) serial(.clk(cpu_clk),.reset(reset),.rx(usb_rx),.tx(usb_tx),.rx_data(rx_data),.rx_valid(rx_valid),
  .tx_data(tx_data),.tx_start(tx_start),.tx_busy(tx_busy));
 always @(posedge cpu_clk) begin
  tx_start<=0;
  if(reset) begin tx_req<=0;tx_data<=0; end
  else if(io_we && !io_addr[12] && io_addr[3:2]==2'd3 && !tx_req && !tx_busy) begin tx_data<=io_wdata[7:0];tx_start<=1;tx_req<=1; end
  else if(tx_busy) tx_req<=0;
 end
 always @* case(io_raddr[3:2])
  2'd0: io_rdata={16'd0,key_state};
  2'd1: io_rdata={key_valid,7'd0,presses,12'd0,key_code};
  2'd2: io_rdata=frames;
  default: io_rdata={31'd0,tx_busy|tx_req};
 endcase
 reg [23:0] beat=0;always @(posedge cpu_clk) beat<=beat+1'b1;
 assign led_g_n=!(beat[23]&&!trap);   // ~0.7 Hz heartbeat while CPU runs
 assign led_r_n=!(trap||key_state!=0);  // red on any key held, or CPU trap
endmodule
