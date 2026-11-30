/* GPT-2 smart calculator for the PicoRV32 + INT8 accelerator SoC.
   Every answer is generated token-by-token by the tiny INT8 GPT (gpt_infer.c); every matrix row
   runs on the accelerator. The CPU also computes the exact result (ALU) and shows MATCH/MISMATCH.
   Keypad: digits enter numbers; A=+ B=- D== C=clear E=GPT suggestions F=FN layer (see guide). */
#include <stdint.h>
#include "gpt_infer.h"
#include "gpt_model.h"
#define ACC(o)  (*(volatile uint32_t *)(0x10000000u+(o)))
#define TIMER   (*(volatile uint32_t *)0x20000010u)
#define IO(o)   (*(volatile uint32_t *)(0x30000000u+(o)))
#define CELL(i) (*(volatile uint32_t *)(0x30001000u+4u*(i)))
#define COLS 40
#define HI 0x80u
static const char VOC[]="0123456789+-*<>EOPUL=#~.";
static const char KEYS[17]="123A456B789C0FED";
static uint32_t acc_errors,dots;

/* ---------- accelerator matvec: pairs (x[k], W[r][k]); 4 weights per 32-bit load ---------- */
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
  uint32_t st;
  while(!((st=ACC(4))&2u)) {}
  if(st&4u) acc_errors++;
  acc[r]=(int32_t)ACC(12); dots++;
 }
}

/* ---------- text ---------- */
static unsigned at(unsigned r,unsigned c) { return (r<<5)+(r<<3)+c; }
static void put(unsigned r,unsigned c,const char *s,unsigned attr) { unsigned i=at(r,c); while(*s && c<COLS) { CELL(i++)=(uint8_t)*s++|attr; c++; } }
static void fill(unsigned r,unsigned c,unsigned n,unsigned attr) { for(unsigned i=0;i<n && c+i<COLS;i++) CELL(at(r,c+i))=' '|attr; }
static void line(unsigned r,const char *s,unsigned attr) { fill(r,0,COLS,attr); put(r,0,s,attr); }
static unsigned fmt(char *b,int32_t v) {                  /* signed decimal, returns length */
 char t[12]; unsigned n=0,neg=v<0; uint32_t u=neg?0u-(uint32_t)v:(uint32_t)v;
 do { t[n++]=(char)('0'+u%10u); u/=10u; } while(u);
 unsigned o=0; if(neg) b[o++]='-'; while(n) b[o++]=t[--n]; b[o]=0; return o;
}
static void putn(unsigned r,unsigned c,int32_t v,unsigned width,unsigned attr) { char b[16]; fill(r,c,width,attr); fmt(b,v); put(r,c,b,attr); }
static void tx(char ch) { while(IO(12)&1u) {} IO(12)=(uint8_t)ch; }
static void txs(const char *s) { while(*s) tx(*s++); }
static void txn(int32_t v) { char b[16]; fmt(b,v); txs(b); }

/* ---------- ALU (exact reference on the CPU) ---------- */
static int is_prime(int n) { if(n<2) return 0; for(int i=2;i*i<=n;i++) if(n%i==0) return 0; return 1; }
static int32_t alu(char op,int a,int b) {
 switch(op) {
  case '+': return a+b; case '-': return a-b; case '*': return a*b;
  case '<': return a<<b; case '>': return a>>b;
  case 'E': return (a&1)?a+1:a+2; case 'O': return (a&1)?a+2:a+1;
  case 'P': { int n=a+1; while(!is_prime(n)) n++; return n; }
  case 'L': { int32_t s=0; for(int i=1;i<=a;i++) s+=i; return s; }
  case 'U': return a;
 }
 return 0;
}
static int bmax(char op) { return op=='*'?15:(op=='<'||op=='>')?7:255; }
static const char *opname(char op) {
 switch(op) { case '+': return "+ ADD"; case '-': return "- SUB"; case '*': return "x MUL"; case '<': return "<< SHL";
  case '>': return ">> SHR"; case 'E': return "NEXT EVEN"; case 'O': return "NEXT ODD"; case 'P': return "NEXT PRIME";
  case 'L': return "LOOP SUM 1..N"; case 'U': return "UNSIGNED BIN"; }
 return "";
}

/* ---------- GPT query ---------- */
struct result { int ok_format; int32_t gpt,alu; char toks[24]; uint32_t cycles,steps; int match; };
static unsigned prow;
static void progress(int i,int n) {
 fill(23,0,COLS,HI); put(23,1,"GPT thinking: step",HI); putn(23,20,i,2,HI); put(23,22,"/",HI); putn(23,23,n,2,HI);
 put(23,27,"on PicoRV32",HI); (void)prow;
}
static void d3(char *p,int v) { p[0]=(char)('0'+v/100); p[1]=(char)('0'+(v/10)%10); p[2]=(char)('0'+v%10); }
static void gpt_query(char op,int a,int b,struct result *r) {
 char p[12]; unsigned pl;
 if(op=='+'||op=='-'||op=='*'||op=='<'||op=='>') { d3(p,a); p[3]=op; d3(p+4,b); p[7]='='; pl=8; }
 else { p[0]=op; d3(p+1,a); p[4]='='; pl=5; }
 int al=op=='U'?8:6;
 uint8_t pt[12],out[12];
 for(unsigned i=0;i<pl;i++) { const char *q=VOC; while(*q!=p[i]) q++; pt[i]=(uint8_t)(q-VOC); }
 uint32_t s0=gpt_steps_total,t0=TIMER;
 gpt_generate(pt,(int)pl,al,out,progress);
 r->cycles=TIMER-t0; r->steps=gpt_steps_total-s0;
 unsigned n=0; for(unsigned i=0;i<pl;i++) r->toks[n++]=p[i]; r->toks[n++]='|';
 for(int i=0;i<al;i++) r->toks[n++]=VOC[out[i]]; r->toks[n]=0;
 /* decode: U = 8 bits LSB first; numeric = sign then 5 digits LSB first */
 r->ok_format=1; int32_t v=0;
 if(op=='U') { for(int i=0;i<8;i++) { if(out[i]>1) r->ok_format=0; else v|=(int32_t)out[i]<<i; } }
 else {
  if(out[0]!=21 && out[0]!=22) r->ok_format=0;
  int32_t m=0,pw=1; for(int i=1;i<6;i++) { if(out[i]>9) r->ok_format=0; else m+=out[i]*pw; pw*=10; }
  v=out[0]==22?-m:m;
 }
 r->gpt=v; r->alu=alu(op,a,b); r->match=r->ok_format && r->gpt==r->alu;
 txs("Q "); for(unsigned i=0;i<pl;i++) tx(p[i]); txs(" GPT="); for(int i=0;i<al;i++) tx(VOC[out[i]]);
 txs(" ALU="); txn(r->alu); txs(r->match?" MATCH":" MISMATCH"); txs(" steps="); txn((int32_t)r->steps);
 txs(" cycles="); txn((int32_t)r->cycles); txs("\n");
 fill(23,0,COLS,0); put(23,1,"READY",0);
}

/* ---------- UI state ---------- */
static int A=-1,B=-1,Bdig=0,Adig=0,ans=0,ans_valid=0,mem=0,mem_valid=0,fn=0,stage=0,pass=0,fail=0,keys=0;
static char op=0;
static uint32_t rng=0x1234567u;
static uint32_t rnd(void) { rng^=rng<<13; rng^=rng>>17; rng^=rng<<5; return rng; }

static void bin8(char *s,int v) { for(int i=0;i<8;i++) s[i]=(char)('0'+((v>>(7-i))&1)); s[8]=0; }
static void draw_entry(void) {
 fill(3,0,COLS,0);
 put(3,1,"A",0); if(A>=0) putn(3,3,A,3,0); else put(3,3,"___",0);
 put(3,8,"OP",0); put(3,11,op?opname(op):"---",0);
 put(3,26,"B",0); if(B>=0) putn(3,28,B,3,0); else put(3,28,op&&stage?"___":"   ",0);
 put(3,34,fn?" FN ":"    ",fn?HI:0);
 fill(15,32,8,HI); put(15,33,fn?"FN  ON":"FN off",fn?0:HI);
 fill(13,0,COLS,0);
 if(op && stage==1 && B<0) {                         /* operand suggestion for the command */
  int s=mem_valid&&mem>=0&&mem<=bmax(op)?mem:(ans_valid&&ans>=0&&ans<=bmax(op)?ans:(op=='*'?2:(op=='<'||op=='>')?1:A));
  put(13,1,"SUGGEST B =",HI); putn(13,13,s,3,HI);
  put(13,17,mem_valid&&mem==s?"(memory)":ans_valid&&ans==s?"(last answer)":"(default)",0);
  put(13,32,"press D",0);
 }
 put(24,1,"keys",0); putn(24,6,keys,4,0); put(24,12,"self-test",0); putn(24,22,pass,3,0); put(24,25,"/",0); putn(24,26,pass+fail,3,0);
}
static void draw_mem(void) {
 fill(8,0,COLS,0); put(8,1,"ANS",0); if(ans_valid) putn(8,5,ans,6,0); else put(8,5,"-",0);
 put(8,13,"M",0); if(mem_valid) putn(8,15,mem,6,0); else put(8,15,"-",0);
 if(ans_valid) { put(8,23,"u8",0); putn(8,26,ans&255,3,0); put(8,30,"hex",0);
  char h[3]; h[0]="0123456789ABCDEF"[(ans>>4)&15]; h[1]="0123456789ABCDEF"[ans&15]; h[2]=0; put(8,34,h,0); }
}
static void show_result(char o,int a,int b,struct result *r) {
 fill(4,0,COLS,0); char e[40]; unsigned n=0;
 n+=fmt(e+n,a); e[n++]=' ';
 const char *nm=opname(o); if(o=='+'||o=='-'||o=='*'||o=='<'||o=='>') { while(*nm!=' ') e[n++]=*nm++; e[n++]=' '; n+=fmt(e+n,b); }
 else { const char *q=nm; e[0]=0; n=0; while(*q) e[n++]=*q++; e[n++]='('; n+=fmt(e+n,a); e[n++]=')'; }
 e[n++]=' '; e[n++]='='; e[n]=0; put(4,1,e,0);
 fill(5,0,COLS,0); put(5,1,"GPT",HI);
 if(!r->ok_format) put(5,5,"format?",0);
 else if(o=='U') { char s[9]; bin8(s,r->gpt); put(5,5,s,0); } else putn(5,5,r->gpt,7,0);
 put(5,14,"ALU",0);
 if(o=='U') { char s[9]; bin8(s,r->alu); put(5,18,s,0); } else putn(5,18,r->alu,7,0);
 put(5,30,r->match?" MATCH ":"MISMATCH",HI);
 fill(6,0,COLS,0); put(6,1,"tokens",0); put(6,8,r->toks,0);
 fill(7,0,COLS,0); put(7,1,"steps",0); putn(7,7,(int32_t)r->steps,2,0); put(7,10,"cycles",0); putn(7,17,(int32_t)r->cycles,9,0);
 uint32_t cs=r->cycles/120000u; putn(7,27,(int32_t)(cs/100u),2,0); put(7,29,".",0);
 char c2[3]; c2[0]=(char)('0'+(cs/10u)%10u); c2[1]=(char)('0'+cs%10u); c2[2]=0; put(7,30,c2,0); put(7,33,"s",0);
}
static void run(char o,int a,int b) {
 struct result r; gpt_query(o,a,b,&r); show_result(o,a,b,&r);
 ans=r.alu; ans_valid=1;                            /* ANS keeps the exact value */
 draw_mem();
}
static void suggestions(int a) {
 static const char ops[4]={'E','O','P','U'};
 fill(10,0,COLS,HI); put(10,1,"GPT SUGGESTIONS for A =",HI); putn(10,25,a,3,HI); put(10,30,"(key E)",HI);
 fill(11,0,COLS,0); fill(12,0,COLS,0);
 int ok=1;
 for(int i=0;i<4;i++) {
  struct result r; gpt_query(ops[i],a,0,&r); ok&=r.match;
  if(ops[i]=='E') { put(11,1,"EVEN",0); putn(11,6,r.gpt,4,0); }
  if(ops[i]=='O') { put(11,12,"ODD",0); putn(11,16,r.gpt,4,0); }
  if(ops[i]=='P') { put(11,22,"PRIME",0); putn(11,28,r.gpt,4,0); }
  if(ops[i]=='U') { char s[9]; bin8(s,r.gpt); put(12,1,"UNSIGNED",0); put(12,10,s,0); put(12,20,"hex",0);
   char h[3]; h[0]="0123456789ABCDEF"[(r.gpt>>4)&15]; h[1]="0123456789ABCDEF"[r.gpt&15]; h[2]=0; put(12,24,h,0); }
 }
 put(11,34,ok?"ALL OK":"CHECK!",HI);
 put(12,28,"ALU-checked",0);
}
static void self_test(void) {
 static const char ops[10]={'+','-','*','<','>','E','O','P','L','U'};
 for(int t=0;t<10;t++) {
  char o=ops[t]; int a=(int)(rnd()&255u),b=(int)(rnd()%(unsigned)(bmax(o)+1));
  if(!(o=='+'||o=='-'||o=='*'||o=='<'||o=='>')) b=0;
  struct result r; gpt_query(o,a,b,&r); show_result(o,a,b,&r);
  if(r.match) pass++; else fail++;
  draw_entry();
 }
 txs("SELFTEST pass="); txn(pass); txs(" fail="); txn(fail); txs("\n");
}
static void draw_static(void) {
 for(unsigned i=0;i<1000;i++) CELL(i)=' ';
 line(0," GPT-2 SMART CALCULATOR  PicoRV32 + INT8",HI);
 put(1,1,"tiny GPT-2: ",0); put(1,13,"L",0); putn(1,14,GPT_LAYERS,1,0); put(1,16,"d",0); putn(1,17,GPT_D,2,0);
 put(1,20,"h",0); putn(1,21,GPT_HEADS,1,0); putn(1,23,GPT_PARAMS,6,0); put(1,30,"params",0); putn(1,37,(int32_t)ACC(0x14),1,0); put(1,38,"L",0);
 line(10," GPT SUGGESTIONS (key E)",HI);
 line(15," KEYPAD GUIDE",HI);
 put(16,1,"0-9 number  A +  B -  D =  C clear",0);
 put(17,1,"E GPT suggest   F then a key:",0);
 put(18,1,"F1 x   F2 <<  F3 >>   F4 LOOP 1..N",0);
 put(19,1,"F5 EVEN F6 ODD F7 PRIME F8 UNSIGNED",0);
 put(20,1,"F9 MS  F0 MR  FA M+  FC MC  FB DEL",0);
 put(21,1,"FD self-test  FE ANS->A  FF cancel",0);
 put(22,1,"A,B 0-255   x: B<=15   << >>: B<=7",0);
 put(23,1,"READY",0);
}
static void clear_all(void) { A=-1;B=-1;Adig=Bdig=0;op=0;stage=0; fill(4,0,COLS,0); fill(5,0,COLS,0); fill(6,0,COLS,0); fill(7,0,COLS,0); }
static int curA(void) { return A>=0?A:(ans_valid&&ans>=0&&ans<=255?ans:-1); }
static void set_op(char o) {
 int a=curA(); if(a<0) { fill(23,0,COLS,0); put(23,1,"enter A first",HI); return; }
 A=a; op=o; stage=1; B=-1; Bdig=0;
}
static void unary(char o) {
 int a=curA(); if(a<0) { fill(23,0,COLS,0); put(23,1,"enter a number first",HI); return; }
 A=a; op=o; stage=0; draw_entry(); run(o,a,0); A=-1; Adig=0; op=0;
}
static void digit(int d) {
 if(stage==0) { int v=(Adig?A:0)*10+d; if(v>255) v=d; A=v; Adig=1; }
 else { int v=(Bdig?B:0)*10+d; if(v>bmax(op)) v=d; B=v; Bdig=1; }
}
static void equals(void) {
 if(!op||stage!=1) { fill(23,0,COLS,0); put(23,1,"choose A (+) B (-) or F1-F3 first",HI); return; }
 int b=B;
 if(b<0) b=mem_valid&&mem>=0&&mem<=bmax(op)?mem:(ans_valid&&ans>=0&&ans<=bmax(op)?ans:(op=='*'?2:(op=='<'||op=='>')?1:A));
 B=b; draw_entry(); run(op,A,b); A=-1;B=-1;Adig=Bdig=0;op=0;stage=0;
}

int main(void) {
 draw_static(); draw_entry(); draw_mem();
 txs("CALC BOOT model="); txs(GPT_MODEL_SHA); txs(" params="); txn(GPT_PARAMS); txs("\n");
 uint32_t last=TIMER;
 for(;;) {
  if(TIMER-last>=120000000u) { txs("ALIVE frames="); txn((int32_t)IO(8)); txs(" dots="); txn((int32_t)dots); txs(" accerr="); txn((int32_t)acc_errors); txs("\n"); last=TIMER; }
  uint32_t ev=IO(4);
  if(!(ev>>31)) continue;
  char k=KEYS[ev&15u]; keys++;
  tx('K'); tx(':'); if(fn) tx('F'); tx(k); tx('\n');
  fill(23,0,COLS,0); put(23,1,"READY",0);
  if(fn) {
   fn=0;
   switch(k) {
    case '1': set_op('*'); break; case '2': set_op('<'); break; case '3': set_op('>'); break;
    case '4': unary('L'); break; case '5': unary('E'); break; case '6': unary('O'); break;
    case '7': unary('P'); break; case '8': unary('U'); break;
    case '9': if(ans_valid||A>=0) { mem=A>=0?A:ans; mem_valid=1; } break;
    case '0': if(mem_valid && mem>=0 && mem<=255) { if(stage==0) { A=mem; Adig=1; } else if(mem<=bmax(op)) { B=mem; Bdig=1; } }
              else { put(23,1,"memory empty or out of range",HI); } break;
    case 'A': if(ans_valid) { mem=(mem_valid?mem:0)+ans; mem_valid=1; } break;
    case 'B': if(stage==1 && Bdig) { B/=10; if(B==0) { B=-1; Bdig=0; } } else if(stage==0 && Adig) { A/=10; if(A==0) { A=-1; Adig=0; } } break;
    case 'C': mem_valid=0; mem=0; break;
    case 'D': self_test(); break;
    case 'E': if(ans_valid && ans>=0 && ans<=255) { A=ans; Adig=1; stage=0; op=0; } else put(23,1,"ANS not in 0-255",HI); break;
    default: break;   /* FF cancels */
   }
   draw_mem();
  } else {
   if(k>='0'&&k<='9') digit(k-'0');
   else if(k=='A') set_op('+');
   else if(k=='B') set_op('-');
   else if(k=='C') clear_all();
   else if(k=='D') equals();
   else if(k=='E') { int a=curA(); if(a>=0) suggestions(a); else put(23,1,"enter a number first",HI); }
   else if(k=='F') fn=1;
  }
  draw_entry();
 }
}
