/* Smart calculator v3 for the PicoRV32 + INT8 accelerator SoC (single keystrokes, 32-bit).
   Arithmetic runs directly on the RV32IM CPU (exact, instant, operands 0..4294967295, 64-bit results).
   The tiny INT8 GPT-2 (gpt_infer.c, matrix rows on the accelerator) is used on demand: key A re-runs
   the last command on the GPT when its operands are inside the GPT's trained range (0-255) and
   compares token-by-token output with the CPU result; key D runs a random GPT self-test.
   Keys come from the PmodKYPD or, identically, as ASCII over the USB UART (scripted demos).
   After every screen update the 40x25 text screen is mirrored on the UART as "SCR <hex>" so the
   host can render exact screenshots of what the HDMI output shows. */
#include <stdint.h>
#include "gpt_infer.h"
#include "gpt_model.h"
#define ACC(o)  (*(volatile uint32_t *)(0x10000000u+(o)))
#define TIMER   (*(volatile uint32_t *)0x20000010u)
#define IO(o)   (*(volatile uint32_t *)(0x30000000u+(o)))
#define CELL(i) (*(volatile uint32_t *)(0x30001000u+4u*(i)))
#define COLS 40
#define HI 0x80u
/* frame glyphs (board/font8x8.v codes 1..11) */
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
typedef uint64_t u64; typedef int64_t i64;
static const char VOC[]="0123456789+-*<>EOPUL=#~.";
static const char KEYS[17]="123A456B789C0FED";
static uint32_t acc_errors,dots,queries,qmatch;
static uint8_t shadow[1000] __attribute__((section(".ebr")));

/* ---------- accelerator matvec (GPT) ---------- */
void gpt_matvec(const int8_t *x,const int8_t *W,unsigned rows,unsigned K,int32_t *acc) {
 static uint32_t xw[GPT_FF>GPT_D?GPT_FF:GPT_D];
 for(unsigned k=0;k<K;k++) xw[k]=(uint8_t)x[k];
 const uint32_t *w4=(const uint32_t *)W;
 for(unsigned r=0;r<rows;r++) {
  volatile uint32_t *dst=&ACC(0x1000);
  for(unsigned k=0;k<K;k+=4) {
   uint32_t w=*w4++;
   dst[0]=xw[k]|(w<<8); dst[1]=xw[k+1]|(w&0xff00u);
   dst[2]=xw[k+2]|((w>>8)&0xff00u); dst[3]=xw[k+3]|((w>>16)&0xff00u);
   dst+=4;
  }
  ACC(8)=K; ACC(0)=1;
  uint32_t st; while(!((st=ACC(4))&2u)) {}
  if(st&4u) acc_errors++;
  acc[r]=(int32_t)ACC(12); dots++;
 }
}

/* ---------- screen ---------- */
static unsigned at(unsigned r,unsigned c) { return (r<<5)+(r<<3)+c; }
static void cell(unsigned r,unsigned c,uint8_t v) { unsigned i=at(r,c); shadow[i]=v; CELL(i)=v; }
static void put(unsigned r,unsigned c,const char *s,unsigned attr) { while(*s && c<COLS-1) cell(r,c++,(uint8_t)*s++|attr); }
static void blank(unsigned r,unsigned attr) { for(unsigned c=1;c<COLS-1;c++) cell(r,c,' '|attr); }
static void rule(unsigned r,const char *title) {          /* ├──── TITLE ────┤ */
 cell(r,0,G_LT); for(unsigned c=1;c<COLS-1;c++) cell(r,c,G_H); cell(r,COLS-1,G_RT);
 if(title) { unsigned n=0; while(title[n]) n++; unsigned c=2; cell(r,c++,' '); put(r,c,title,HI); cell(r,c+n,' '); }
}
static void frame(void) {
 cell(0,0,G_TL); for(unsigned c=1;c<COLS-1;c++) cell(0,c,G_H); cell(0,COLS-1,G_TR);
 for(unsigned r=1;r<24;r++) { cell(r,0,G_V); blank(r,0); cell(r,COLS-1,G_V); }
 cell(24,0,G_BL); for(unsigned c=1;c<COLS-1;c++) cell(24,c,G_H); cell(24,COLS-1,G_BR);
}
static void tx(char ch) { while(IO(12)&1u) {} IO(12)=(uint8_t)ch; }
static void txs(const char *s) { while(*s) tx(*s++); }
static void dump_screen(void) {
 static const char hx[]="0123456789abcdef";
 txs("SCR "); for(unsigned i=0;i<1000;i++) { tx(hx[shadow[i]>>4]); tx(hx[shadow[i]&15]); } tx('\n');
}

/* ---------- 64-bit formatting without division ---------- */
static const u64 P10[20]={10000000000000000000ull,1000000000000000000ull,100000000000000000ull,10000000000000000ull,
 1000000000000000ull,100000000000000ull,10000000000000ull,1000000000000ull,100000000000ull,10000000000ull,
 1000000000ull,100000000ull,10000000ull,1000000ull,100000ull,10000ull,1000ull,100ull,10ull,1ull};
static unsigned fmtu(char *b,u64 v) {
 unsigned n=0,started=0;
 for(int i=0;i<20;i++) { unsigned d=0; while(v>=P10[i]) { v-=P10[i]; d++; } if(d||started||i==19) { b[n++]=(char)('0'+d); started=1; } }
 b[n]=0; return n;
}
static unsigned fmts(char *b,i64 v) { if(v<0) { b[0]='-'; return 1+fmtu(b+1,(u64)(-(v+1))+1u); } return fmtu(b,(u64)v); }
static unsigned fmtgroup(char *b,u64 v) {                  /* 4,294,967,295 */
 char t[24]; unsigned n=fmtu(t,v),o=0;
 for(unsigned i=0;i<n;i++) { b[o++]=t[i]; unsigned left=n-1-i; if(left && left%3==0) b[o++]=','; }
 b[o]=0; return o;
}
static unsigned fmthex(char *b,u64 v,int digits) {
 static const char hx[]="0123456789ABCDEF"; unsigned o=0; b[o++]='0'; b[o++]='x';
 uint32_t hi=(uint32_t)(v>>32),lo=(uint32_t)v;
 for(int i=digits-1;i>=0;i--) { uint32_t nib=i>=8?(hi>>(4*(i-8)))&15u:(lo>>(4*i))&15u; b[o++]=hx[nib]; if(i && i%4==0) b[o++]='_'; }
 b[o]=0; return o;
}
static void putu(unsigned r,unsigned c,u64 v,unsigned attr) { char b[32]; fmtgroup(b,v); put(r,c,b,attr); }
static void puts64(unsigned r,unsigned c,i64 v,unsigned attr) {
 char b[32]; if(v<0) { b[0]='-'; fmtgroup(b+1,(u64)(-(v+1))+1u); } else fmtgroup(b,(u64)v); put(r,c,b,attr);
}
static void putrj(unsigned r,unsigned right,u64 v,unsigned attr) { char b[32]; unsigned n=fmtgroup(b,v); put(r,right+1-n,b,attr); }
static void txu(u64 v) { char b[24]; fmtu(b,v); txs(b); }
static void txi(i64 v) { char b[24]; fmts(b,v); txs(b); }

/* ---------- number theory (32-bit exact) ---------- */
static uint32_t mod64(u64 n,uint32_t m) {                  /* n % m by shift-subtract (no divider) */
 uint32_t w[2]={(uint32_t)(n>>32),(uint32_t)n}; u64 r=0;
 for(int k=0;k<2;k++) for(int i=31;i>=0;i--) { r=(r<<1)|((w[k]>>i)&1u); if(r>=m) r-=m; }
 return (uint32_t)r;
}
static uint32_t mulmod(uint32_t a,uint32_t b,uint32_t m) { return mod64((u64)a*b,m); }
static uint32_t powmod(uint32_t a,uint32_t e,uint32_t m) { uint32_t r=1%m; a%=m; while(e) { if(e&1u) r=mulmod(r,a,m); a=mulmod(a,a,m); e>>=1; } return r; }
static int is_prime32(uint32_t n) {                         /* deterministic Miller-Rabin, bases 2,7,61 */
 static const uint8_t sp[]={2,3,5,7,11,13,17,19,23,29,31,37,41,43,47};
 if(n<2) return 0;
 for(unsigned i=0;i<sizeof sp;i++) { if(n==sp[i]) return 1; if(n%sp[i]==0) return 0; }
 if(n<2209u) return 1;
 uint32_t d=n-1; int s=0; while(!(d&1u)) { d>>=1; s++; }
 static const uint8_t bases[3]={2,7,61};
 for(int k=0;k<3;k++) {
  uint32_t x=powmod(bases[k],d,n);
  if(x==1||x==n-1) continue;
  int comp=1; for(int i=1;i<s;i++) { x=mulmod(x,x,n); if(x==n-1) { comp=0; break; } }
  if(comp) return 0;
 }
 return 1;
}
static uint32_t next_prime(uint32_t a) { if(a>=4294967291u) return 0; uint32_t n=a+1; while(!is_prime32(n)) n++; return n; }

/* ---------- GPT query (tokens on the CPU+accelerator) ---------- */
static int abort_req;
static char last_toks[24];
static uint32_t gpt_cycles;
static int poll_key(void);
static void status(const char *s,unsigned attr);
static void progress(int i,int n) {
 char b[40]="GPT on RV32: step "; unsigned o=18; o+=fmtu(b+o,(u64)i); b[o++]='/'; o+=fmtu(b+o,(u64)n); b[o]=0;
 status(b,HI);
 int k=poll_key(); if(k=='C') abort_req=1;
}
static void dpad(char *p,uint32_t v,int w) { for(int i=w-1;i>=0;i--) { p[i]=(char)('0'+v%10u); v/=10u; } }
static i64 alu_small(char op,int32_t a,int32_t b) {
 switch(op) { case '+': return a+b; case '-': return a-b; case '*': return (i64)a*b; case '<': return (i64)a<<b; case '>': return a>>b;
  case 'E': return (a&1)?a+1:a+2; case 'O': return (a&1)?a+2:a+1; case 'P': return next_prime((uint32_t)a); }
 return 0;
}
static int gpt(char op,int32_t a,int32_t b,int32_t *out) {
 char p[16]; unsigned pl;
 if(op=='+') { dpad(p,(uint32_t)a,5); p[5]='+'; dpad(p+6,(uint32_t)b,5); p[11]='='; pl=12; }
 else if(op=='-') { dpad(p,(uint32_t)a,3); p[3]='-'; dpad(p+4,(uint32_t)b,3); p[7]='='; pl=8; }
 else if(op=='*'||op=='<'||op=='>') { dpad(p,(uint32_t)a,3); p[3]=op; p[4]=(char)('0'+b); p[5]='='; pl=6; }
 else { p[0]=op; dpad(p+1,(uint32_t)a,3); p[4]='='; pl=5; }
 uint8_t pt[16],o[8];
 for(unsigned i=0;i<pl;i++) { const char *q=VOC; while(*q!=p[i]) q++; pt[i]=(uint8_t)(q-VOC); }
 uint32_t t0=TIMER;
 gpt_generate(pt,(int)pl,6,o,progress);
 uint32_t cyc=TIMER-t0; gpt_cycles+=cyc;
 unsigned n=0; for(unsigned i=0;i<pl;i++) last_toks[n++]=p[i]; last_toks[n++]=' '; last_toks[n++]=G_ARR; last_toks[n++]=' ';
 for(int i=0;i<6;i++) last_toks[n++]=VOC[o[i]]; last_toks[n]=0;
 int ok=(o[0]==21||o[0]==22); int32_t m=0,pw=1;
 for(int i=1;i<6;i++) { if(o[i]>9) ok=0; else m+=o[i]*pw; pw*=10; }
 int32_t v=o[0]==22?-m:m; i64 ref=alu_small(op,a,b);
 queries++; if(ok && v==ref) qmatch++;
 txs("Q "); for(unsigned i=0;i<pl;i++) tx(p[i]); txs(" GPT="); for(int i=0;i<6;i++) tx(VOC[o[i]]);
 txs(" ALU="); txi(ref); txs(ok&&v==ref?" MATCH":" MISMATCH"); txs(" cycles="); txu(cyc); txs("\n");
 *out=v; return ok;
}
static int gpt_mul(int32_t a,int32_t b,int32_t *out) {      /* GPT long multiplication */
 int32_t acc,p; int ok=gpt('*',a,b%10,&acc);
 int d[2]={(b/10)%10,b/100},sc[2]={10,100};
 for(int i=0;i<2 && ok && !abort_req;i++) if(d[i]) { ok&=gpt('*',a,d[i],&p); if(ok) ok&=gpt('+',acc,p*sc[i],&acc); }
 *out=acc; return ok && !abort_req;
}

/* ---------- input (keypad or UART) ---------- */
static int poll_key(void) {
 uint32_t ev=IO(4); if(ev>>31) return KEYS[ev&15u];
 uint32_t rx=IO(0x18);
 if(rx>>31) { char c=(char)(rx&0xffu); if(c>='a'&&c<='f') c=(char)(c-32);
  if((c>='0'&&c<='9')||(c>='A'&&c<='F')) return c; }
 return 0;
}

/* ---------- UI ---------- */
enum { ST_FIRST, ST_SECOND, ST_MENU };
static int stage=ST_FIRST,has_entry=0,keys=0,tpass=0,tfail=0;
static uint32_t X,Y,entry,sugg;
static char last_cmd=0;
static uint32_t rng=0x2468ACEu;
static uint32_t rnd(void) { rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }
static void status(const char *s,unsigned attr) { blank(23,attr); put(23,2,s,attr); }
static void clear_result(void) { for(unsigned r=8;r<=16;r++) blank(r,0); }

static void draw_header(void) {
 rule(0,"GPT-2 SMART CALCULATOR"); cell(0,0,G_TL); cell(0,COLS-1,G_TR);
 put(1,2,"RV32IM 12MHz",0); cell(1,15,G_DOT); put(1,17,"INT8 x8 accel",0); cell(1,31,G_DOT); put(1,33,"32-bit",0);
 rule(2,0);
}
static void draw_numbers(void) {
 for(int k=0;k<2;k++) {
  unsigned r=3+k; blank(r,0);
  int active=(stage==ST_FIRST&&k==0)||(stage==ST_SECOND&&k==1);
  cell(r,2,active?G_ARR:' '); put(r,4,k?"B":"A",active?HI:0); put(r,7,"[",0); put(r,23,"]",0);
  int show=k==0?(stage==ST_FIRST?has_entry:1):(stage==ST_SECOND?has_entry:stage==ST_MENU);
  uint32_t v=k==0?(stage==ST_FIRST?entry:X):(stage==ST_SECOND?entry:Y);
  if(show) putrj(r,22,v,0); else if(active) put(r,21,"_",HI);
  if(show) { char h[16]; fmthex(h,v,8); put(r,26,h,0); }
 }
}
static void draw_prompt(void) {
 blank(5,HI); blank(6,0);
 if(stage==ST_FIRST) put(5,2,"ENTER FIRST NUMBER, THEN D",HI);
 else if(stage==ST_SECOND) {
  put(5,2,"ENTER SECOND NUMBER, THEN D",HI);
  if(sugg) { put(6,2,"suggest",0); putu(6,10,sugg,0); put(6,24,"next prime > A",0); }
 } else put(6,2,"choose a command below (one key)",0);
 if(stage==ST_MENU) put(5,2,"READY: PICK A COMMAND",HI);
 draw_numbers();
}
static void draw_keys(void) {
 rule(17,"KEYS");
 for(unsigned r=18;r<=21;r++) blank(r,0);
 if(stage==ST_MENU) {
  put(18,2,"1 ADD    2 SUB    3 MUL   4 DIV/MOD",0);
  put(19,2,"5 SHL    6 SHR    7 PRIMES 8 OVF/UNF",0);
  put(20,2,"9 BITWISE   0 SWAP A,B   A ASK GPT",0);
  put(21,2,"E SUGGEST  D GPT TEST  B EDIT  C NEW",0);
 } else {
  put(18,2,"0-9 type        B backspace",0);
  put(19,2,"D enter         C clear",0);
  put(20,2,stage==ST_SECOND?"A use suggestion":"A..F unused while typing",0);
  put(21,2,"range 0 .. 4,294,967,295 (32-bit)",0);
 }
 rule(22,0);
}
static void draw_footer(void) {
 char b[40]; unsigned o=0; const char *t="keys "; while(*t) b[o++]=*t++; o+=fmtu(b+o,(u64)keys);
 t="  GPT ok "; while(*t) b[o++]=*t++; o+=fmtu(b+o,(u64)qmatch); b[o++]='/'; o+=fmtu(b+o,(u64)queries); b[o]=0;
 cell(24,0,G_BL); for(unsigned c=1;c<COLS-1;c++) cell(24,c,G_H); cell(24,COLS-1,G_BR);
 cell(24,2,' '); put(24,3,b,0); cell(24,3+o,' ');
}
static void flags_line(unsigned r,i64 v) {                 /* 8/16/32-bit overflow/underflow */
 static const int W[3]={8,16,32}; put(r,2,"range",0);
 for(int i=0;i<3;i++) {
  unsigned c=8+i*10; char b[12]; unsigned n=fmtu(b,(u64)W[i]); b[n]=0; put(r,c,b,0);
  const char *f=v<0?"UNF":(v>(i64)((1ull<<W[i])-1u))?"OVF":"ok";
  put(r,c+n+1,f,0);
 }
}
static void wrap_line(unsigned r,i64 v) {
 put(r,2,"u32 wrap",0); putu(r,11,(u64)v&0xffffffffu,0);
 char h[16]; fmthex(h,(u64)v&0xffffffffu,8); put(r,26,h,0);
}
static void expr(unsigned r,const char *op) {
 char b[48]; unsigned o=fmtgroup(b,X); b[o++]=' '; while(*op) b[o++]=*op++; b[o++]=' '; o+=fmtgroup(b+o,Y); b[o]=0; put(r,2,b,0);
}
static void result_title(const char *t) { rule(7,t); clear_result(); }
static void eq(unsigned r,i64 v) { cell(r,2,'='); puts64(r,4,v,0); char h[24]; fmthex(h,(u64)v,v>0xffffffffll||v<0?16:8); put(r+1,4,h,0); }

static void op_add(void) { i64 v=(i64)X+Y; result_title("ADD"); expr(8,"+"); eq(9,v); flags_line(11,v); wrap_line(12,v);
 put(13,2,v>0xffffffffll?"carry out of bit 31":"no carry",0); }
static void op_sub(void) { i64 v=(i64)X-(i64)Y; result_title("SUBTRACT"); expr(8,"-"); eq(9,v); flags_line(11,v); wrap_line(12,v);
 put(13,2,v<0?"borrow: result below zero":"no borrow",0); }
static void op_mul(void) { u64 v=(u64)X*Y; result_title("MULTIPLY (64-bit product)"); expr(8,"x"); eq(9,(i64)v); flags_line(11,(i64)v); wrap_line(12,(i64)v);
 put(13,2,"high word",0); { char h[16]; fmthex(h,v>>32,8); put(13,12,h,0); } }
static void op_div(void) {
 result_title("DIVIDE / MODULO"); expr(8,"/");
 if(!Y) { put(9,2,"division by zero: undefined",HI); return; }
 uint32_t q=X/Y,r=X%Y; cell(9,2,'='); putu(9,4,q,0); put(10,2,"remainder",0); putu(10,12,r,0);
 put(11,2,"check q*B+r =",0); putu(11,16,(u64)q*Y+r,0);
}
static void op_shift(int left) {
 result_title(left?"SHIFT LEFT":"SHIFT RIGHT"); expr(8,left?"<<":">>");
 if(Y>31) { put(9,2,"shift amount B must be 0-31",HI); return; }
 if(left) { u64 v=(u64)X<<Y; eq(9,(i64)v); flags_line(11,(i64)v); wrap_line(12,(i64)v); put(13,2,(v>>32)?"bits lost above bit 31":"no bits lost",0); }
 else { u64 v=X>>Y; eq(9,(i64)v); uint32_t lost=Y?X&((1u<<Y)-1u):0; put(11,2,"bits shifted out",0); { char h[16]; fmthex(h,lost,8); put(11,19,h,0); }
  put(12,2,lost?"precision lost (underflow of low bits)":"exact (no bits lost)",lost?HI:0); }
}
static void op_bitwise(void) {
 result_title("BITWISE"); char h[16];
 put(8,2,"A",0); fmthex(h,X,8); put(8,8,h,0); put(9,2,"B",0); fmthex(h,Y,8); put(9,8,h,0);
 put(10,2,"AND",0); fmthex(h,X&Y,8); put(10,8,h,0); putu(10,22,X&Y,0);
 put(11,2,"OR",0);  fmthex(h,X|Y,8); put(11,8,h,0); putu(11,22,X|Y,0);
 put(12,2,"XOR",0); fmthex(h,X^Y,8); put(12,8,h,0); putu(12,22,X^Y,0);
 put(13,2,"NOT A",0); fmthex(h,~X,8); put(13,8,h,0); putu(13,22,~X,0);
 unsigned c=0; uint32_t t=X; while(t) { c+=t&1u; t>>=1; } put(14,2,"popcount A",0); putu(14,13,c,0);
}
static void op_overflow(void) {
 result_title("OVERFLOW / UNDERFLOW");
 put(8,2,"op",0); put(8,10,"8-bit",0); put(8,19,"16-bit",0); put(8,28,"32-bit",0);
 static const char *nm[4]={"ADD","SUB","MUL","SHL"};
 for(int i=0;i<4;i++) {
  i64 v= i==0?(i64)X+Y : i==1?(i64)X-(i64)Y : i==2?(i64)((u64)X*Y) : (Y<32?(i64)((u64)X<<Y):-1);
  int bad_shift=i==3&&Y>31; put(9+i,2,nm[i],0);
  if(bad_shift) { put(9+i,9,"B>31",0); continue; }
  if(i==2 && (u64)X*Y>0x7fffffffffffffffull) v=0x7fffffffffffffffll;
  static const int W[3]={8,16,32};
  for(int k=0;k<3;k++) { const char *f=v<0?"UNF":(v>(i64)((1ull<<W[k])-1u))?"OVF":"ok"; put(9+i,10+k*9,f,0); }
 }
 put(14,2,"OVF = above range, UNF = below 0",0); put(15,2,"inputs:",0);
 put(15,10,X>255?"A>8b":"A 8b",0); put(15,16,X>65535?"A>16b":"A 16b",0);
 put(15,23,Y>255?"B>8b":"B 8b",0); put(15,29,Y>65535?"B>16b":"B 16b",0);
}
static void op_primes(void) {
 uint32_t lo=X<Y?X:Y,hi=X<Y?Y:X; result_title("PRIMES BETWEEN"); expr(8,"..");
 unsigned r=9,c=2,listed=0,full=0; u64 count=0; int counted=1;
 for(u64 n=lo;n<=hi;n++) {
  if((n&1023u)==0) { status("searching... C aborts",HI); if(poll_key()=='C') { abort_req=1; break; } }
  if(!full && listed>=40) full=1;
  if(full && hi-lo>100000u) { counted=0; break; }
  if(is_prime32((uint32_t)n)) {
   count++;
   if(!full) { char b[16]; unsigned k=fmtu(b,n); if(c+k>37) { c=2; r++; if(r>14) { full=1; continue; } } put(r,c,b,0); c+=k+1; listed++; }
  }
 }
 blank(15,0); blank(16,0);
 if(abort_req) put(16,2,"aborted",HI);
 else if(counted) { put(16,2,"count",0); putu(16,8,count,HI); put(16,22,full?"(first 40 listed)":"",0); }
 else put(16,2,"range > 100,000: first 40 shown",0);
}
static void op_suggest(void) {
 result_title("SUGGESTIONS"); uint32_t v[2]={X,Y};
 for(int k=0;k<2;k++) {
  unsigned r=8+k*4; put(r,2,k?"B":"A",HI); putu(r,4,v[k],0);
  put(r+1,4,"next even",0); putu(r+1,15,(v[k]&1u)?(u64)v[k]+1:(u64)v[k]+2,0);
  put(r+2,4,"next odd",0);  putu(r+2,15,(v[k]&1u)?(u64)v[k]+2:(u64)v[k]+1,0);
  put(r+3,4,"next prime",0); uint32_t p=next_prime(v[k]); if(p) putu(r+3,15,p,0); else put(r+3,15,"> 32-bit",0);
 }
 put(16,2,"A: ask the GPT for next prime (<=255)",0);
}
/* A: re-run the last command on the tiny GPT when the operands are inside its trained range */
static void ask_gpt(void) {
 char cmd=last_cmd; int32_t g=0; int ok=0; i64 ref=0; const char *what=0;
 gpt_cycles=0;
 if(!cmd) { status("run a command first (1-3,5,6,E)",HI); return; }
 if(X>255||Y>255) { status("GPT trained for 0-255 operands only",HI); return; }
 rule(7,"ASK GPT (tiny GPT-2 on RV32)"); clear_result();
 if(cmd=='1') { what="A + B"; ok=gpt('+',(int32_t)X,(int32_t)Y,&g); ref=(i64)X+Y; }
 else if(cmd=='2') { what="A - B"; ok=gpt('-',(int32_t)X,(int32_t)Y,&g); ref=(i64)X-(i64)Y; }
 else if(cmd=='3') { what="A x B (long mult.)"; ok=gpt_mul((int32_t)X,(int32_t)Y,&g); ref=(i64)X*Y; }
 else if(cmd=='5'||cmd=='6') { if(Y>7) { status("GPT shifts: B must be 0-7",HI); return; }
  what=cmd=='5'?"A << B":"A >> B"; ok=gpt(cmd=='5'?'<':'>',(int32_t)X,(int32_t)Y,&g); ref=cmd=='5'?(i64)X<<Y:(i64)(X>>Y); }
 else if(cmd=='E') { what="next prime after A"; ok=gpt('P',(int32_t)X,0,&g); ref=next_prime(X); }
 else { status("GPT covers + - x << >> and suggestions",HI); return; }
 put(8,2,what,0);
 put(9,2,"GPT",HI); if(ok) puts64(9,7,g,0); else put(9,7,"(malformed)",0);
 put(10,2,"CPU",0); puts64(10,7,ref,0);
 put(11,2,ok&&g==ref?"MATCH: GPT equals CPU result":"MISMATCH",ok&&g==ref?0:HI);
 put(12,2,"last GPT tokens:",0); put(13,4,last_toks,0);
 put(14,2,"GPT cycles",0); putu(14,13,gpt_cycles,0);
 { uint32_t cs=gpt_cycles/120000u; put(15,2,"time",0); char b[16]; unsigned n=fmtu(b,cs/100u); b[n++]='.'; b[n++]=(char)('0'+(cs/10u)%10u); b[n++]=(char)('0'+cs%10u); b[n++]=' '; b[n++]='s'; b[n]=0; put(15,7,b,0); }
 put(16,2,"(CPU did the math; GPT reproduced it)",0);
}
static void gpt_selftest(void) {
 static const char ops[8]={'+','-','*','<','>','P','E','O'};
 rule(7,"GPT SELF-TEST: 8 random prompts"); clear_result();
 for(int t=0;t<8 && !abort_req;t++) {
  char o=ops[t]; int32_t a=(int32_t)(rnd()&255u),b=(int32_t)(rnd()&255u);
  if(o=='*') b%=10; if(o=='<'||o=='>') b&=7; if(o=='P'||o=='E'||o=='O') b=0;
  int32_t g; int ok=gpt(o,a,b,&g); int good=ok&&g==alu_small(o,a,b);
  if(good) tpass++; else tfail++;
  put(8+t,2,last_toks,0); if(ok) puts64(8+t,24,g,0); put(8+t,31,good?"MATCH":"MISMATCH",good?0:HI);
 }
 txs("SELFTEST pass="); txu((u64)tpass); txs(" fail="); txu((u64)tfail); txs("\n");
}
static void redraw_all(void) { frame(); draw_header(); draw_prompt(); rule(7,"RESULT"); draw_keys(); status("READY",0); draw_footer(); }

int main(void) {
 redraw_all();
 txs("CALC BOOT v3 model="); txs(GPT_MODEL_SHA); txs(" params="); txu(GPT_PARAMS); txs("\n");
 dump_screen();
 uint32_t last=TIMER;
 for(;;) {
  if(TIMER-last>=120000000u) { txs("ALIVE frames="); txu(IO(8)); txs(" dots="); txu(dots); txs(" accerr="); txu(acc_errors); txs("\n"); last=TIMER; }
  int k=poll_key(); if(!k) continue;
  keys++; abort_req=0; tx('K'); tx(':'); tx((char)k); tx('\n');
  status("READY",0);
  if(stage!=ST_MENU) {
   if(k>='0'&&k<='9') {
    uint32_t d=(uint32_t)(k-'0'),v=has_entry?entry:0;
    if(v>429496729u || (v==429496729u && d>5)) status("max 4,294,967,295 (32-bit)",HI);
    else { entry=v*10u+d; has_entry=1; }
   } else if(k=='B') { if(has_entry) { entry/=10u; if(!entry) has_entry=0; } else if(stage==ST_SECOND) { stage=ST_FIRST; entry=X; has_entry=1; } }
   else if(k=='C') { has_entry=0; entry=0; }
   else if(k=='A' && stage==ST_SECOND && sugg) { entry=sugg; has_entry=1; }
   else if(k=='D') {
    if(!has_entry) status("type a number first",HI);
    else if(stage==ST_FIRST) { X=entry; stage=ST_SECOND; has_entry=0; entry=0; sugg=next_prime(X); }
    else { Y=entry; stage=ST_MENU; }
    draw_keys();
   }
   draw_prompt();
  } else {
   int ran=1;
   switch(k) {
    case '1': op_add(); break; case '2': op_sub(); break; case '3': op_mul(); break; case '4': op_div(); break;
    case '5': op_shift(1); break; case '6': op_shift(0); break; case '7': op_primes(); break; case '8': op_overflow(); break;
    case '9': op_bitwise(); break;
    case '0': { uint32_t t=X; X=Y; Y=t; draw_numbers(); ran=0; break; }
    case 'E': op_suggest(); break;
    case 'A': ask_gpt(); ran=0; break;
    case 'D': gpt_selftest(); ran=0; break;
    case 'B': stage=ST_SECOND; entry=Y; has_entry=1; sugg=next_prime(X); draw_prompt(); draw_keys(); ran=0; break;
    case 'C': stage=ST_FIRST; has_entry=0; entry=0; rule(7,"RESULT"); clear_result(); draw_prompt(); draw_keys(); ran=0; break;
    default: ran=0; break;
   }
   if(ran) last_cmd=(char)k;
   if(!abort_req && (k=='A'||k=='D')) status("READY",0); else if(abort_req) status("ABORTED",HI);
  }
  draw_footer();
  dump_screen();
 }
}
