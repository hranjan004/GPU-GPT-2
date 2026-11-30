// 640x480@~60 Hz text display: 40x25 cells of 16x16 px (8x8 font doubled), rows centred (y 40..439).
// Pixel clock 25.125 MHz (800x525 total, 59.82 Hz). Character RAM is written from the CPU clock
// domain and read in the pixel domain (true dual-clock EBR). Cell code bit 7 = highlight (inverse);
// codes 1-31 = box-drawing glyphs in frame colour; digits and text have their own colours.
module display(input pix_clk,input pix_reset,
 input cpu_clk,input we,input [9:0] waddr,input [7:0] wdata,
 output reg hs,output reg vs,output reg de,
 output reg [3:0] red,output reg [3:0] green,output reg [3:0] blue,
 output reg frame_toggle);
 reg [7:0] text[0:1023];
 always @(posedge cpu_clk) if(we) text[waddr]<=wdata;
 reg [9:0] x,y;
 wire [9:0] ty=y-10'd40;
 wire in_text=x<640 && y>=40 && y<440;
 wire [4:0] trow=ty[8:4];
 wire [5:0] tcol=x[9:4];
 wire [9:0] raddr={trow,5'd0}+{2'd0,trow,3'd0}+{4'd0,tcol};
 reg [7:0] ch;
 reg [2:0] grow1,gcol1;reg text1,de1,hs1,vs1;
 wire [7:0] bits;
 font8x8 font(.ch(ch[6:0]),.row(grow1),.bits(bits));
 // stage 2 registers the selected font pixel (timing: splits RAM -> font -> colour path). Registering the
 // pixel rather than the ROM word keeps the font in logic (a registered ROM word would be mapped to EBR).
 reg pix2,text2,de2,hs2,vs2,inv2,frm2,dig2;
 wire pixel=pix2;
 always @(posedge pix_clk) begin
  ch<=text[raddr];
  if(pix_reset) begin
   x<=0;y<=0;hs<=1;vs<=1;de<=0;red<=0;green<=0;blue<=0;frame_toggle<=0;
   de1<=0;hs1<=1;vs1<=1;text1<=0;grow1<=0;gcol1<=0;de2<=0;hs2<=1;vs2<=1;text2<=0;
  end else begin
   if(x==799) begin x<=0; if(y==524) begin y<=0;frame_toggle<=~frame_toggle;end else y<=y+1'b1; end
   else x<=x+1'b1;
   // stage 1: aligned with the registered character read
   grow1<=ty[3:1];gcol1<=x[3:1];text1<=in_text;
   de1<=x<640 && y<480;hs1<=!(x>=656 && x<752);vs1<=!(y>=490 && y<492);
   // stage 2: font row bits + character class
   pix2<=bits[gcol1];text2<=text1;de2<=de1;hs2<=hs1;vs2<=vs1;
   inv2<=ch[7];frm2<=ch[6:5]==2'b00;dig2<=ch[6:4]==3'b011 && ch[3:0]<=4'd9;
   // stage 3: pixel out
   hs<=hs2;vs<=vs2;de<=de2;
   if(!de2) begin red<=0;green<=0;blue<=0; end
   else if(!text2) begin red<=4'h0;green<=4'h0;blue<=4'h2; end                                   // outer border
   else if(inv2) begin red<=pixel?4'h1:4'hf;green<=pixel?4'h1:4'hb;blue<=pixel?4'h2:4'h2; end     // inverse amber
   else if(frm2) begin red<=pixel?4'h2:4'h0;green<=pixel?4'hc:4'h1;blue<=pixel?4'hf:4'h3; end // frame cyan
   else if(dig2) begin red<=pixel?4'hf:4'h0;green<=pixel?4'he:4'h1;blue<=pixel?4'h6:4'h3; end // digits
   else begin red<=pixel?4'hc:4'h0;green<=pixel?4'hf:4'h1;blue<=pixel?4'hd:4'h3; end              // text on navy
  end
 end
endmodule
