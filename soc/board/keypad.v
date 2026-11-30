// Digilent PmodKYPD scanner (4x4 matrix). One column is pulled low at a time (open drain via
// col_oe); rows have 10k pull-ups on the Pmod, so a pressed key reads low on its row.
// Key index = row*4+col, row 0 = ROW1 (top: 1 2 3 A), col 0 = COL1 (left: 1 4 7 0).
// A matrix scan takes 4*COL_CYCLES cycles; a new state is accepted after DEBOUNCE identical scans.
module keypad #(parameter COL_CYCLES=3000, parameter DEBOUNCE=4)(
 input clk,input reset,input [3:0] row_in,output reg [3:0] col_oe,
 output reg [15:0] state,
 output event_valid,output [3:0] event_key,output reg [7:0] presses,input pop);
 // 4-entry key event FIFO: event_valid/event_key show the oldest event; pop removes it.
 reg [15:0] fifo;reg [1:0] head,tail;reg [2:0] fill;   // packed: entry i = fifo[4*i+:4]
 assign event_valid=fill!=0;assign event_key=fifo[{head,2'b00}+:4];
 reg [3:0] r1,r2;
 reg [15:0] cnt;
 reg [1:0] col;
 reg [15:0] raw,last;
 reg [3:0] same;
 integer k;
 reg [15:0] fresh;
 always @* begin
  fresh=raw;
  for(k=0;k<4;k=k+1) fresh[k*4+col]=!r2[k];
 end
 reg [15:0] newly;
 reg [3:0] first;
 always @* begin
  newly=last&~state;first=0;
  for(k=15;k>=0;k=k-1) if(newly[k]) first=k[3:0];
 end
 always @(posedge clk) begin
  r1<=row_in;r2<=r1;
  if(reset) begin
   cnt<=0;col<=0;col_oe<=4'b0001;raw<=0;last<=0;same<=0;state<=0;
   presses<=0;head<=0;tail<=0;fill<=0;fifo<=0;
  end else begin
   if(cnt!=COL_CYCLES-1) cnt<=cnt+1'b1;
   else begin
    cnt<=0;raw<=fresh;               // sample at end of the column's settle window
    col<=col+1'b1;col_oe<={col_oe[2:0],col_oe[3]};
    if(col==3) begin                  // full matrix scanned
     if(fresh==last) begin if(same!=DEBOUNCE) same<=same+1'b1; end
     else begin same<=0;last<=fresh; end
    end
   end
   if(same==DEBOUNCE && state!=last) begin
    state<=last;
    if(newly!=0) presses<=presses+1'b1;
   end
   begin : q
    reg push,popq;
    push=same==DEBOUNCE && state!=last && newly!=0 && fill!=4;
    popq=pop && fill!=0;
    if(push) begin fifo[{tail,2'b00}+:4]<=first;tail<=tail+1'b1;end
    if(popq) head<=head+1'b1;
    fill<=fill+push-popq;
   end
  end
 end
endmodule
