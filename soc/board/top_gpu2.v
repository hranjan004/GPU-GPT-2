// GPU GPT-2 v2 (MATVEC=1: tiled INT4 weight-streaming engine, rtl/accel_mv.v) predictive text editor, iCEBreaker V1.1a: PicoRV32 RV32IM + INT8 accelerator (8 lanes),
// 128 KiB SPRAM loaded from SPI flash, DVI text display, PmodJSTK2 joystick on P2 (bit-banged SPI by the
// CPU through a GPIO register), UBTN (pin 10) as a user button. Derived from board/top_gpt.v by
// gpu_gpt2/gen_top_gpu.py: the keypad scanner is replaced by the GPIO; reset is power-on only.
// IO window changes vs top_gpt.v:
//  0x30000000 R  bit0 UBTN pressed, bit1 JSTK2 MISO
//  0x30000004 R  0 (no keypad)
//  0x3000001C W  JSTK2 GPIO: bit0 CS_n, bit1 MOSI, bit2 SCK
module gpu_top #(parameter LANES=8, parameter FIRMWARE="build/gpu2/boot.hex",
 parameter KEY_COL_CYCLES=3000)(
 input clk,input ubtn_n,input usb_rx,output usb_tx,output led_r_n,output led_g_n,
 output dvi_clk,output dvi_hs,output dvi_vs,output dvi_de,
 output [3:0] dvi_r,output [3:0] dvi_g,output [3:0] dvi_b,
 output jstk_cs_n,output jstk_mosi,input jstk_miso,output jstk_sck,
 output flash_sck,output flash_ssb,output flash_mosi,input flash_miso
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
 always @(posedge cpu_clk) begin if(!(&por)) por<=por+1'b1; rst_sync<={rst_sync[1:0],ubtn_n}; end
 wire reset=!(&por);                    // power-on reset only; UBTN is a user input
 wire ubtn=!rst_sync[2];
 // Pixel-domain reset: held until PLL lock, synchronized.
 reg [2:0] pix_ready=0;
 always @(posedge pix_clk or negedge locked) if(!locked) pix_ready<=0; else pix_ready<={pix_ready[1:0],1'b1};
 wire pix_reset=!pix_ready[2];

 wire trap,report_valid,finished,io_we,io_re;
 wire [31:0] report_data,exit_code,io_raddr,io_addr,io_wdata;
 reg [31:0] io_rdata;
 soc #(.LANES(LANES),.FIRMWARE(FIRMWARE),.ENABLE_IO(1),.RAM_WORDS(2048),.STACK_ADDR(32'h40020000),.ENABLE_SPRAM(1),.ENABLE_MUL(1),.MATVEC(1),.MV_DOT(0)) dut(.clk(cpu_clk),.resetn(!reset),.trap(trap),
  .report_valid(report_valid),.report_data(report_data),.finished(finished),.exit_code(exit_code),
  .io_raddr(io_raddr),.io_rdata(io_rdata),.io_we(io_we),.io_re(io_re),.io_addr(io_addr),.io_wdata(io_wdata));

 // PmodJSTK2 GPIO (bit-banged SPI mode 0 by the CPU)
 reg [1:0] miso_sync=0; always @(posedge cpu_clk) miso_sync<={miso_sync[0],jstk_miso};
 reg [2:0] gpio=3'b001;                 // {SCK,MOSI,CS_n}
 always @(posedge cpu_clk) if(reset) gpio<=3'b001; else if(io_we && !io_addr[12] && io_addr[4:2]==3'd7) gpio<=io_wdata[2:0];
 assign jstk_cs_n=gpio[0];assign jstk_mosi=gpio[1];assign jstk_sck=gpio[2];
 wire key_valid=1'b0;wire [3:0] key_code=4'd0;wire [7:0] presses=8'd0;wire [15:0] key_state={14'd0,miso_sync[1],ubtn};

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
  else if(io_we && !io_addr[12] && io_addr[4:2]==3'd3 && !tx_req && !tx_busy) begin tx_data<=io_wdata[7:0];tx_start<=1;tx_req<=1; end
  else if(tx_busy) tx_req<=0;
 end
 reg rx_have;reg [7:0] rx_hold;
 always @(posedge cpu_clk) begin
  if(reset) begin rx_have<=0;rx_hold<=0; end
  else if(rx_valid) begin rx_hold<=rx_data;rx_have<=1; end
  else if(io_re && !io_addr[12] && io_addr[4:2]==3'd6) rx_have<=0;
 end
 // SPI flash master (mode 0, SCK = clk/2)
 reg spi_busy,spi_sck,spi_mosi,spi_cs_n;reg [7:0] spi_sh;reg [3:0] spi_cnt;
 always @(posedge cpu_clk) begin
  if(reset) begin spi_busy<=0;spi_sck<=0;spi_mosi<=0;spi_cs_n<=1;spi_sh<=0;spi_cnt<=0; end
  else begin
   if(io_we && !io_addr[12] && io_addr[4:2]==3'd5) spi_cs_n<=io_wdata[0];
   if(!spi_busy) begin
    if(io_we && !io_addr[12] && io_addr[4:2]==3'd4) begin spi_sh<=io_wdata[7:0];spi_mosi<=io_wdata[7];spi_busy<=1;spi_cnt<=0; end
   end else begin
    spi_cnt<=spi_cnt+1'b1;
    if(!spi_cnt[0]) begin spi_sck<=1;spi_sh<={spi_sh[6:0],flash_miso}; end   // rising edge: sample
    else begin spi_sck<=0;spi_mosi<=spi_sh[7];if(spi_cnt==4'd15) spi_busy<=0; end
   end
  end
 end
 assign flash_sck=spi_sck;assign flash_ssb=spi_cs_n;assign flash_mosi=spi_mosi;
 always @* case(io_raddr[4:2])
  3'd0: io_rdata={16'd0,key_state};
  3'd1: io_rdata={key_valid,7'd0,presses,12'd0,key_code};
  3'd2: io_rdata=frames;
  3'd3: io_rdata={31'd0,tx_busy|tx_req};
  3'd4: io_rdata={spi_busy,23'd0,spi_sh};
  3'd6: io_rdata={rx_have,23'd0,rx_hold};
  default: io_rdata=32'd0;
 endcase
 reg [23:0] beat=0;always @(posedge cpu_clk) beat<=beat+1'b1;
 assign led_g_n=!(beat[23]&&!trap);   // ~0.7 Hz heartbeat while CPU runs
 assign led_r_n=!(trap||ubtn);           // red while UBTN held, or CPU trap
endmodule
