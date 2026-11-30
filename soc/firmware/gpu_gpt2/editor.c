/* GPU GPT-2: predictive text editor on the PicoRV32 + INT8 accelerator SoC.
   v2 (GPT_INT4, gpu_model.h from quantize_word4.py): INT4 model on the tiled weight-streaming MATVEC engine.
   Joystick (PmodJSTK2) moves over an on-screen keyboard; CLICK types the letter or picks a suggestion.
   UBTN accepts the highlighted suggestion (default: the best one). JSTK2 TRIGGER = backspace (a letter, or
   the last word when nothing is typed). The on-screen SPACE key / quoted literal commits typed letters as-is. After every committed word the tiny word-level GPT-2 runs ONE forward pass
   (all matrix rows on the INT8 accelerator) and scores the whole vocabulary; while letters are typed
   the CPU filters those scores by prefix and shows the 3 best words, like a phone keyboard.
   USB UART mirrors every screen ("SCR <hex>") and accepts remote keys for scripted demos:
     a-z ' . , ! ?  type    1 2 3 pick suggestion   #  UBTN    space  TRIGGER    ~  backspace
     H J K L move   X click   Z clear */
#include <stdint.h>
#include "gpt_word.h"
#define ACC(o)  (*(volatile uint32_t *)(0x10000000u+(o)))
#define TIMER   (*(volatile uint32_t *)0x20000010u)
#define IO(o)   (*(volatile uint32_t *)(0x30000000u+(o)))
#define CELL(i) (*(volatile uint32_t *)(0x30001000u+4u*(i)))
#define COLS 40
#define HI 0x80u
#define G_H 1
#define G_V 2
#define G_TL 3
#define G_TR 4
#define G_BL 5
#define G_BR 6
#define G_LT 7
#define G_RT 8
#define G_DOT 9
#define G_ARR 10
#define BOS 0
#define UNK 1
static uint32_t dots,acc_err;
#ifdef GPT_INT4
#define GPT_THINK  "GPT thinking ... (INT4 SIMD matvec engine)"
#define GPT_ENGINE "INT4 MV8"
#else
#define GPT_THINK  "GPT thinking ... (one forward pass, INT8 accelerator)"
#define GPT_ENGINE "INT8 x8"
#endif
static uint8_t shadow[1000] __attribute__((section(".ebr")));

/* ---------- accelerator ---------- */
#ifdef GPT_INT4
/* v2: tiled weight-streaming MATVEC. x is loaded once per linear layer into the 8 scratch banks
   (tile-stationary); the engine then streams the packed INT4 rows straight from SPRAM, 8 MACs per cycle,
   and writes each row's int32 sum back to SPRAM. The CPU's next SPRAM fetch simply waits until it is done. */
#define SPRAM_WORD(p) (((uint32_t)(p)-0x40000000u)>>2)
static uint32_t mv_cycles;
void gpt_matvec(const int8_t *x,const uint32_t *W,unsigned rows,unsigned K,int32_t *acc) {
 volatile uint32_t *dst=&ACC(0x1000);
 for(unsigned k=0;k<K;k++) dst[k]=(uint8_t)x[k];
 ACC(8)=K; ACC(0x18)=SPRAM_WORD(W); ACC(0x1C)=rows; ACC(0x20)=SPRAM_WORD(acc); ACC(0)=4;
 uint32_t st; while(!((st=ACC(4))&2u)) {}
 if(st&4u) acc_err++;
 mv_cycles+=ACC(16); dots+=rows;
}
#else
void gpt_matvec(const int8_t *x,const int8_t *W,unsigned rows,unsigned K,int32_t *acc) {
 static uint32_t xw[GPT_FF>GPT_D?GPT_FF:GPT_D];
 for(unsigned k=0;k<K;k++) xw[k]=(uint8_t)x[k];
 const uint32_t *w4=(const uint32_t *)W;
 for(unsigned r=0;r<rows;r++) {
  volatile uint32_t *dst=&ACC(0x1000);
  for(unsigned k=0;k<K;k+=4) {
   uint32_t w=*w4++;
   dst[0]=xw[k]|(w<<8); dst[1]=xw[k+1]|(w&0xff00u); dst[2]=xw[k+2]|((w>>8)&0xff00u); dst[3]=xw[k+3]|((w>>16)&0xff00u);
   dst+=4;
  }
  ACC(8)=K; ACC(0)=1; uint32_t st; while(!((st=ACC(4))&2u)) {}
  if(st&4u) acc_err++;
  acc[r]=(int32_t)ACC(12); dots++;
 }
}
#endif

/* ---------- screen ---------- */
static unsigned at(unsigned r,unsigned c) { return (r<<5)+(r<<3)+c; }
static void cell(unsigned r,unsigned c,uint8_t v) { unsigned i=at(r,c); shadow[i]=v; CELL(i)=v; }
static unsigned put(unsigned r,unsigned c,const char *s,unsigned attr) { unsigned n=0; while(*s && c<COLS-1) { cell(r,c++,(uint8_t)*s++|attr); n++; } return n; }
static void blank(unsigned r,unsigned attr) { for(unsigned c=1;c<COLS-1;c++) cell(r,c,' '|attr); }
static void rule(unsigned r,const char *title) {
 cell(r,0,r?G_LT:G_TL); for(unsigned c=1;c<COLS-1;c++) cell(r,c,G_H); cell(r,COLS-1,r?G_RT:G_TR);
 if(title) { unsigned c=2; cell(r,c++,' '); c+=put(r,c,title,HI); cell(r,c,' '); }
}
static void tx(char ch) { while(IO(12)&1u) {} IO(12)=(uint8_t)ch; }
static void txs(const char *s) { while(*s) tx(*s++); }
static unsigned fmtu(char *b,uint32_t v) { char t[12]; unsigned n=0; do { t[n++]=(char)('0'+v%10u); v/=10u; } while(v); unsigned o=0; while(n) b[o++]=t[--n]; b[o]=0; return o; }
static void txu(uint32_t v) { char b[12]; fmtu(b,v); txs(b); }
static void dump_screen(void) { static const char hx[]="0123456789abcdef"; txs("SCR "); for(unsigned i=0;i<1000;i++) { tx(hx[shadow[i]>>4]); tx(hx[shadow[i]&15]); } tx('\n'); }

/* ---------- PmodJSTK2 (bit-banged SPI mode 0, < 1 MHz, 15 us after CS, 10 us between bytes) ---------- */
#define GPIO IO(0x1C)                   /* bit0 CS_n, bit1 MOSI, bit2 SCK */
static void delay_us(uint32_t us) { uint32_t t=TIMER; while(TIMER-t<us*12u) {} }
static uint8_t spi_byte(uint8_t o) {
 uint8_t in=0;
 for(int i=7;i>=0;i--) {
  uint32_t m=((uint32_t)(o>>i)&1u)<<1;
  GPIO=m; delay_us(1); GPIO=m|4u; delay_us(1);
  in=(uint8_t)((in<<1)|((IO(0)>>1)&1u));
 }
 GPIO=0; return in;
}
static uint16_t jx=512,jy=512; static uint8_t jbtn;
static void jstk_xfer(const uint8_t *cmd) {
 uint8_t r[5]; GPIO=0; delay_us(20);
 for(int i=0;i<5;i++) { r[i]=spi_byte(cmd[i]); delay_us(15); }
 GPIO=1; jx=(uint16_t)(r[0]|((r[1]&3u)<<8)); jy=(uint16_t)(r[2]|((r[3]&3u)<<8)); jbtn=r[4]&3u;
}
static void jstk_read(void) { static const uint8_t z[5]={0,0,0,0,0}; jstk_xfer(z); }
static void jstk_led(uint8_t r,uint8_t g,uint8_t b) { uint8_t c[5]={0x84,r,g,b,0}; jstk_xfer(c); }

/* ---------- vocabulary ---------- */
#ifdef GPT_INT4
/* v2: no offset table (saves 2 B per word); words are NUL-separated and walked in token order */
static const char *next_w(const char *w) { while(*w) w++; return w+1; }
static const char *word(int t) { const char *w=gpt_vocab_text; while(t-->0) w=next_w(w); return w; }
#define FOR_WORDS(t,w) for(const char *w=word(2),*w##_=0; !w##_; w##_=w) for(int t=2;t<GPT_VOCAB;t++,w=next_w(w))
#else
static const char *word(int t) { return gpt_vocab_text+gpt_vocab_off[t]; }
#define FOR_WORDS(t,w) for(int t=2;t<GPT_VOCAB;t++) for(const char *w=word(t),*w##_=0; !w##_; w##_=w)
#endif
static int is_punct(int t) { return t>=2 && t<=5; }     /* specials: <bos> <unk> . , ! ? */
static int find_word(const char *s) { FOR_WORDS(t,w) { int i=0; while(s[i] && w[i]==s[i]) i++; if(!s[i] && !w[i]) return t; } return UNK; }

/* ---------- document ---------- */
#define MAXW 96
static char words[MAXW][16] __attribute__((section(".ebr"))); /* v2: EBR keeps SPRAM free for the 1536-word model */ static int16_t wtok[MAXW]; static int nw;
static char cur[16]; static int ncur;
static int sug_tok[3]; static char sug_lit; static int nsug;    /* sug_lit: slot 0 is the literal typed word */
static uint32_t last_cycles,last_dots;

/* ---------- GPT context ---------- */
static void feed(int tok) {
 if(gpt_pos()>=GPT_CTX) {                       /* re-window: keep the last 10 tokens */
  gpt_reset(); int s=nw-10<0?0:nw-10;
  if(s==0) gpt_step(BOS);
  for(int i=s;i<nw-1;i++) gpt_step(wtok[i]);
 }
 gpt_step(tok);
}
static void rebuild(void) {                     /* fresh context after deletions */
 gpt_reset(); int s=nw-(GPT_CTX-1)<0?0:nw-(GPT_CTX-1);
 if(s==0) gpt_step(BOS);
 for(int i=s;i<nw;i++) gpt_step(wtok[i]);
}
static void status(const char *s,unsigned attr) { blank(23,attr); put(23,2,s,attr); }

static void suggest(void) {
 int best[3]={-1,-1,-1}; int exact=0;
 FOR_WORDS(t,w) {
  int i=0; while(i<ncur && w[i]==cur[i]) i++;
  if(i<ncur) continue;
  if(ncur && !w[ncur]) exact=1;
  if(ncur && is_punct(t)) continue;
  for(int k=0;k<3;k++) if(best[k]<0 || gpt_logits[t]>gpt_logits[best[k]]) { for(int m=2;m>k;m--) best[m]=best[m-1]; best[k]=t; break; }
 }
 /* phone-style bar: best predictions first (UBTN takes slot 1), the literal typed text last */
 sug_lit=(ncur>0 && !exact); nsug=0;
 for(int k=0;k<(sug_lit?2:3);k++) if(best[k]>=0) sug_tok[nsug++]=best[k];
 if(sug_lit) sug_tok[nsug++]=-1;
}
static void think(int tok) {
 status(GPT_THINK,HI); jstk_led(0,0,40);
 uint32_t t0=TIMER,d0=dots; feed(tok); last_cycles=TIMER-t0; last_dots=dots-d0;
#ifdef GPT_INT4
 txs("T cycles="); txu(last_cycles); txs(" rows="); txu(last_dots); txs(" engine_cycles="); txu(mv_cycles); tx('\n'); mv_cycles=0;
#endif
 jstk_led(0,30,0); status("ready",0);
}
static void commit(const char *s,int tok) {
 if(nw==MAXW) { for(int i=1;i<MAXW;i++) { for(int k=0;k<16;k++) words[i-1][k]=words[i][k]; wtok[i-1]=wtok[i]; } nw--; }
 int k=0; while(s[k] && k<15) { words[nw][k]=s[k]; k++; } words[nw][k]=0; wtok[nw]=(int16_t)tok; nw++;
 txs("W "); txs(words[nw-1]); txs(tok==UNK?" (unk)":""); tx('\n');
 ncur=0; cur[0]=0;
 think(tok);
}
static void commit_cur(void) { if(ncur) commit(cur,find_word(cur)); }
static void accept(int slot) {
 if(slot>=nsug) return;
 if(sug_tok[slot]<0) commit_cur(); else commit(word(sug_tok[slot]),sug_tok[slot]);
}

/* ---------- drawing ---------- */
static const char *KROW[4]={"qwertyuiop","asdfghjkl'","zxcvbnm,.?","!"};
static const char *SPECIAL[3]={"DEL","CLEAR","SPACE"};
static int crow=1,ccol=0;   /* row 0 = suggestion bar, rows 1-4 = keyboard */
static int keys_in_row(int r) { return r==0?3:r==4?4:10; }
static void draw_text(void) {
 /* layout words into rows 3..11 (36 columns), capitalise sentence starts, punctuation hugs words */
 static char lines[16][37] __attribute__((section(".ebr"))); int nl=0,col=0,cap=1; for(int i=0;i<37;i++) lines[0][i]=0;
 for(int i=0;i<=nw;i++) {
  char wd[18]; int L=0;
  if(i<nw) { const char *s=words[i]; while(s[L]) { wd[L]=s[L]; L++; } }
  else { for(L=0;L<ncur;L++) wd[L]=cur[L]; wd[L++]='_'; }
  wd[L]=0;
  int p=(i<nw && (wd[0]=='.'||wd[0]==','||wd[0]=='!'||wd[0]=='?') && L==1);
  if(cap && !p && wd[0]>='a'&&wd[0]<='z') wd[0]=(char)(wd[0]-32);
  if(i<nw && wd[0]=='i' && (wd[1]==0 || wd[1]=='\'')) wd[0]='I';      /* I, I'm, I'll ... */
  if(!p && col && col+1+L>36) { nl++; col=0; for(int k=0;k<37;k++) lines[nl&15][k]=0; }
  if(!p && col) lines[nl&15][col++]=' ';
  for(int k=0;k<L && col<36;k++) lines[nl&15][col++]=wd[k];
  if(p) cap=(wd[0]!=',');
  else if(i<nw) cap=0;
 }
 int first=nl-8<0?0:nl-8;
 for(int r=0;r<9;r++) {
  blank(3+r,0); int li=first+r; if(li>nl) continue;
  const char *s=lines[li&15]; unsigned c=2;
  for(int k=0;s[k];k++) { char ch=s[k]; cell(3+r,c++,(uint8_t)ch|((li==nl && ch=='_')?HI:0)); }
 }
}
static void draw_sugg(void) {
 blank(13,0);
 for(int k=0;k<3;k++) {
  unsigned c=2+k*12; int sel=(crow==0&&ccol==k)||(crow!=0&&k==0);
  char b[16]; int n=0;
  if(k<nsug) {
   const char *w=sug_tok[k]<0?cur:word(sug_tok[k]);
   if(sug_tok[k]<0) b[n++]='"';
   for(int i=0;w[i]&&n<10;i++) b[n++]=w[i];
   if(sug_tok[k]<0) b[n++]='"';
  }
  b[n]=0;
  unsigned pad=(unsigned)(11-n)/2; for(unsigned i=0;i<11;i++) cell(13,c+i,' '|(sel&&k<nsug?HI:0));
  put(13,c+pad,b,sel&&k<nsug?HI:0);
 }
}
static void draw_keyboard(void) {
 for(int r=1;r<=4;r++) {
  blank(14+r,0);
  if(r<4) { for(int k=0;k<10;k++) { int sel=(crow==r&&ccol==k); unsigned c=4+k*3; cell(14+r,c,' '|(sel?HI:0)); cell(14+r,c+1,(uint8_t)KROW[r-1][k]|(sel?HI:0)); cell(14+r,c+2,' '|(sel?HI:0)); } }
  else {
   unsigned c=4; int sel=(crow==4&&ccol==0); cell(18,c,' '|(sel?HI:0)); cell(18,c+1,'!'|(sel?HI:0)); cell(18,c+2,' '|(sel?HI:0)); c+=4;
   for(int k=0;k<3;k++) { sel=(crow==4&&ccol==k+1); cell(18,c,' '|(sel?HI:0)); c++; c+=put(18,c,SPECIAL[k],sel?HI:0); cell(18,c,' '|(sel?HI:0)); c+=2; }
  }
 }
}
static void draw_status(void) {
 blank(21,0); char b[40]; unsigned o=0; const char *t="GPT ";
 while(*t) b[o++]=*t++; uint32_t ms=last_cycles/12000u; o+=fmtu(b+o,ms); t=" ms/word  "; while(*t) b[o++]=*t++;
 o+=fmtu(b+o,last_dots); t=" dots  ctx "; while(*t) b[o++]=*t++; o+=fmtu(b+o,(uint32_t)gpt_pos()); b[o++]='/'; o+=fmtu(b+o,GPT_CTX); b[o]=0;
 put(21,2,b,0);
 blank(22,0); o=0; t="joy x"; while(*t) b[o++]=*t++; o+=fmtu(b+o,jx); t=" y"; while(*t) b[o++]=*t++; o+=fmtu(b+o,jy);
 t="  click "; while(*t) b[o++]=*t++; b[o++]=(jbtn&1)?'1':'0'; t=" trig "; while(*t) b[o++]=*t++; b[o++]=(jbtn&2)?'1':'0';
 t=" ubtn "; while(*t) b[o++]=*t++; b[o++]=(IO(0)&1u)?'1':'0'; b[o]=0; put(22,2,b,0);
 cell(24,0,G_BL); for(unsigned c=1;c<COLS-1;c++) cell(24,c,G_H); cell(24,COLS-1,G_BR);
 o=0; b[o++]=' '; o+=fmtu(b+o,(uint32_t)nw); t=" words  "; while(*t) b[o++]=*t++; o+=fmtu(b+o,gpt_steps_total); t=" GPT steps "; while(*t) b[o++]=*t++; b[o]=0; put(24,2,b,0);
}
static void draw_all(void) { draw_text(); suggest(); draw_sugg(); draw_keyboard(); draw_status(); }
static void draw_static(void) {
 for(unsigned r=0;r<25;r++) { cell(r,0,G_V); blank(r,0); cell(r,COLS-1,G_V); }
 rule(0,"GPU GPT-2  predictive editor");
 put(1,2,"tiny GPT-2",0); cell(1,13,G_DOT); put(1,15,"RV32IM 12MHz",0); cell(1,28,G_DOT); put(1,30,GPT_ENGINE,0);
 rule(2,0); rule(12,"SUGGESTIONS"); rule(14,"KEYBOARD"); rule(19,0);
 put(20,2,"click type  UBTN accept  trigger DEL",0);
}

/* ---------- actions ---------- */
static void type_char(char ch) {
 if(ch=='.'||ch==','||ch=='!'||ch=='?') { commit_cur(); char s[2]={ch,0}; commit(s,find_word(s)); return; }
 if(ncur<15) { cur[ncur++]=ch; cur[ncur]=0; }
}
static void backspace(void) {
 if(ncur) { cur[--ncur]=0; return; }
 if(!nw) return;
 nw--;
 status("GPT re-reading context ...",HI);
 if(gpt_pos()>=2) { gpt_set_pos(gpt_pos()-2); feed(nw?wtok[nw-1]:BOS); } else rebuild();
 status("ready",0);
}
static void clear_doc(void) { nw=0; ncur=0; cur[0]=0; gpt_reset(); think(BOS); }
static void click(void) {
 if(crow==0) { accept(ccol); crow=1; return; }
 if(crow<4) { type_char(KROW[crow-1][ccol]); return; }
 if(ccol==0) type_char('!'); else if(ccol==1) backspace(); else if(ccol==2) clear_doc(); else commit_cur();
}
static void move(int dr,int dc) {
 int r=crow+dr; if(r<0) r=0; if(r>4) r=4;
 if(r!=crow) { int n0=keys_in_row(crow),n1=keys_in_row(r); ccol=ccol*n1/n0; if(ccol>=n1) ccol=n1-1; crow=r; }
 ccol+=dc; int n=keys_in_row(crow); if(ccol<0) ccol=0; if(ccol>=n) ccol=n-1;
 if(crow==0 && ccol>=nsug && nsug) ccol=nsug-1;
}

#ifdef GPT_INT4
/* Hardware self-test at boot: engine vs CPU on the real model rows (layer-0 qkv with a pseudo-random x
   and the head with x = all +127/-127), exercising SPRAM streaming, write-back and CPU stall/resume. */
static void mv_selftest(void) {
 static int8_t x[GPT_D] __attribute__((aligned(4))); uint32_t r=0x12345678u,bad=0,n=0;
 for(int pass=0;pass<2;pass++) {
  const uint32_t *W=pass?gpt_E:gpt_layer[0].qkv.W; unsigned rows=pass?GPT_VOCAB:3*GPT_D,K=GPT_D;
  for(unsigned k=0;k<K;k++) { r=r*1103515245u+12345u; x[k]=pass?((k&1)?127:-127):(int8_t)(r>>24); }
  if(x[0]==-128) x[0]=-127;
  gpt_matvec(x,W,rows,K,gpt_logits);
  for(unsigned i=0;i<rows;i++) { int32_t s=0;
   for(unsigned k=0;k<K;k++) s+=x[k]*((int32_t)(W[i*(K/8)+k/8]<<(28-4*(k&7)))>>28);
   n++; if(s!=gpt_logits[i]) bad++; }
 }
 txs("MVTEST rows="); txu(n); txs(" mismatches="); txu(bad); txs(" accerr="); txu(acc_err); txs(" engine_cycles="); txu(mv_cycles); tx('\n'); mv_cycles=0;
}
#endif
int main(void) {
 draw_static(); status("starting GPT ...",0);
 txs("GPU GPT-2 BOOT model="); txs(GPT_MODEL_SHA); txs(" params="); txu(GPT_PARAMS); txs(" vocab="); txu(GPT_VOCAB); tx('\n');
#ifdef GPT_INT4
 mv_selftest();
#endif
 clear_doc(); draw_all(); dump_screen();
 uint8_t prev_btn=0,prev_ubtn=0; uint32_t last_poll=0,next_move=0,last_alive=TIMER; int held=0;
 for(;;) {
  int changed=0; char rk=0;
  uint32_t rx=IO(0x18); if(rx>>31) rk=(char)(rx&0xffu);
  if(rk) {
   tx('K'); tx(':'); tx(rk); tx('\n'); changed=1;
   if((rk>='a'&&rk<='z')||rk=='\''||rk=='.'||rk==','||rk=='!'||rk=='?') type_char(rk);
   else if(rk>='1'&&rk<='3') accept(rk-'1');
   else if(rk=='#') accept(crow==0?ccol:0);
   else if(rk==' ') commit_cur();
   else if(rk=='~') backspace();
   else if(rk=='Z') clear_doc();
   else if(rk=='H') move(0,-1); else if(rk=='L') move(0,1); else if(rk=='K') move(-1,0); else if(rk=='J') move(1,0);
   else if(rk=='X') click();
  }
  uint32_t now=TIMER;
  if(now-last_poll>=240000u) {                  /* 50 Hz joystick poll */
   last_poll=now; jstk_read();
   uint8_t ub=(uint8_t)(IO(0)&1u);
   int dx=jx>760?1:jx<264?-1:0, dy=jy>760?-1:jy<264?1:0;   /* stick up = larger Y */
   if(dx||dy) { if(!held || (int32_t)(now-next_move)>=0) { move(dy,dx); changed=1; next_move=now+(held?2400000u:4800000u); held=1; } }
   else held=0;
   if((jbtn&1u) && !(prev_btn&1u)) { click(); changed=1; tx('C'); tx('\n'); }
   if((jbtn&2u) && !(prev_btn&2u)) { backspace(); changed=1; txs("TRIGGER BACKSPACE\n"); }
   if(ub && !prev_ubtn) { accept(crow==0?ccol:0); changed=1; txs("UBTN\n"); }
   if(jbtn!=prev_btn || ub!=prev_ubtn) { txs("J "); txu(jx); tx(' '); txu(jy); tx(' '); txu(jbtn); tx(' '); txu(ub); tx('\n'); }
   prev_btn=jbtn; prev_ubtn=ub;
   if(!changed && (now&0x3fffffu)<240000u) { draw_status(); }
  }
  if(changed) {
   draw_all();
   txs("S "); for(int k=0;k<nsug;k++) { txs(sug_tok[k]<0?cur:word(sug_tok[k])); tx(k+1<nsug?'|':'\n'); } if(!nsug) tx('\n');
   dump_screen();
  }
  if(now-last_alive>=120000000u) { txs("ALIVE dots="); txu(dots); txs(" accerr="); txu(acc_err); txs(" joy "); txu(jx); tx(' '); txu(jy); tx('\n'); last_alive=now; }
 }
}
