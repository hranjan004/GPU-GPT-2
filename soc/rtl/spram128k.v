// 128 KiB data/code memory from the four iCE40UP5K SB_SPRAM256KA blocks (16K x 16 each).
// Two blocks form one 32-bit bank (low/high halfword); addr[16] selects the bank.
// Byte strobes map to nibble MASKWREN. Read data is registered by the SPRAM (1-cycle latency).
module spram128k(input clk,input en,input [16:0] addr,input [31:0] wdata,input [3:0] wstrb,output [31:0] rdata);
 wire we=|wstrb;
 reg bank_q;
 always @(posedge clk) if(en) bank_q<=addr[16];
 wire [15:0] d00,d01,d10,d11;
 SB_SPRAM256KA b0lo(.ADDRESS(addr[15:2]),.DATAIN(wdata[15:0]),.MASKWREN({wstrb[1],wstrb[1],wstrb[0],wstrb[0]}),
  .WREN(we),.CHIPSELECT(en&&!addr[16]),.CLOCK(clk),.STANDBY(1'b0),.SLEEP(1'b0),.POWEROFF(1'b1),.DATAOUT(d00));
 SB_SPRAM256KA b0hi(.ADDRESS(addr[15:2]),.DATAIN(wdata[31:16]),.MASKWREN({wstrb[3],wstrb[3],wstrb[2],wstrb[2]}),
  .WREN(we),.CHIPSELECT(en&&!addr[16]),.CLOCK(clk),.STANDBY(1'b0),.SLEEP(1'b0),.POWEROFF(1'b1),.DATAOUT(d01));
 SB_SPRAM256KA b1lo(.ADDRESS(addr[15:2]),.DATAIN(wdata[15:0]),.MASKWREN({wstrb[1],wstrb[1],wstrb[0],wstrb[0]}),
  .WREN(we),.CHIPSELECT(en&&addr[16]),.CLOCK(clk),.STANDBY(1'b0),.SLEEP(1'b0),.POWEROFF(1'b1),.DATAOUT(d10));
 SB_SPRAM256KA b1hi(.ADDRESS(addr[15:2]),.DATAIN(wdata[31:16]),.MASKWREN({wstrb[3],wstrb[3],wstrb[2],wstrb[2]}),
  .WREN(we),.CHIPSELECT(en&&addr[16]),.CLOCK(clk),.STANDBY(1'b0),.SLEEP(1'b0),.POWEROFF(1'b1),.DATAOUT(d11));
 assign rdata=bank_q?{d11,d10}:{d01,d00};
endmodule
