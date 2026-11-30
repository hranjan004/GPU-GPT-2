/* GPU GPT-2 v2 integer inference (INT4 word model). Bit-exact with gpu_gpt2/quantize_word4.py (WordInt4).
   Same integer rules as gpt_word.c (v1); every matrix is packed INT4 and goes through gpt_matvec,
   which the firmware maps onto the accelerator's weight-streaming MATVEC engine (rtl/accel_mv.v). */
#include "gpt_word.h"
#define D  GPT_D
#define HD (GPT_D/GPT_HEADS)
#ifdef __riscv
#define FASTMEM __attribute__((section(".ebr")))
#else
#define FASTMEM
#endif
static int16_t kc[GPT_LAYERS][GPT_CTX][D] FASTMEM;   /* EBR (app_gpu.ld: whole EBR after boot) */
static int16_t vc[GPT_LAYERS][GPT_CTX][D];
static int pos;
uint32_t gpt_steps_total;

static uint64_t umul32(uint32_t a,uint32_t b) {
 uint32_t al=a&0xffffu,ah=a>>16,bl=b&0xffffu,bh=b>>16;
 if(!ah) return (uint64_t)(al*bl)+((uint64_t)(al*bh)<<16);   /* |acc| < 2^16: 2 multiplies */
 return (uint64_t)(al*bl)+((uint64_t)(ah*bl)<<16)+((uint64_t)(al*bh)<<16)+((uint64_t)(ah*bh)<<32);
}
static int64_t mul64(int32_t a,int32_t b) {
 uint32_t ua=a<0?0u-(uint32_t)a:(uint32_t)a,ub=b<0?0u-(uint32_t)b:(uint32_t)b;
 uint64_t p=umul32(ua,ub); return ((a<0)!=(b<0))?-(int64_t)p:(int64_t)p;
}
static uint32_t isqrt32(uint32_t v) {
 uint32_t r=0,bit=1u<<30; while(bit>v) bit>>=2;
 while(bit) { if(v>=r+bit) { v-=r+bit; r=(r>>1)+bit; } else r>>=1; bit>>=2; }
 return r;
}
static int8_t clamp8(int32_t v) { return (int8_t)(v>127?127:v<-127?-127:v); }
static void ln_q(const int32_t *h,int8_t *out) {
 int32_t s=0,dl[D]; for(int i=0;i<D;i++) s+=h[i];
 int32_t mean=(s+32)>>6; uint64_t acc=0;
 for(int i=0;i<D;i++) { dl[i]=h[i]-mean; acc+=(uint32_t)(dl[i]*dl[i]); }
 uint32_t var=(uint32_t)(acc>>6)+1u,sd=isqrt32(var),R=((1u<<21)+(sd>>1))/sd;
 for(int i=0;i<D;i++) out[i]=clamp8((dl[i]*(int32_t)R+(1<<15))>>16);
}
#define MAXROWS (3*D>GPT_FF?3*D:GPT_FF)
int32_t gpt_logits[GPT_VOCAB>MAXROWS?GPT_VOCAB:MAXROWS] __attribute__((aligned(4)));
#define accb gpt_logits                          /* matvec output buffer = logits buffer */
static void linear(const int8_t *x,const gpt_lin_t *L,unsigned rows,unsigned K,int32_t *y) {
 gpt_matvec(x,L->W,rows,K,accb);
 for(unsigned n=0;n<rows;n++) y[n]=(int32_t)((mul64(accb[n],(int32_t)((uint32_t)L->M[n]<<L->msh))+(1LL<<(GPT_SH-1)))>>GPT_SH)+L->b[n];
}
static void requant(const int32_t *x,int8_t *q,unsigned n,unsigned s) { for(unsigned i=0;i<n;i++) q[i]=clamp8(s?(x[i]+(1<<(s-1)))>>s:x[i]); }
static int32_t gelu_q(int32_t x) {
 int32_t i=(x>>4)+128; if(i<0) return 0; if(i>255) return x;
 int32_t fr=x&15,lo=gpt_gelu[i],hi=gpt_gelu[i+1]; return lo+(((hi-lo)*fr+8)>>4);
}
void gpt_reset(void) { pos=0; }
int gpt_pos(void) { return pos; }
void gpt_set_pos(int p) { if(p>=0 && p<=pos) pos=p; }
void gpt_step(int tok) {
 static int32_t h[D],qkv[3*D],o[D],f[GPT_FF],t[D];
 static int8_t xq[GPT_FF>D?GPT_FF:D] __attribute__((aligned(4)));
 if(pos>=GPT_CTX) pos=GPT_CTX-1;                /* caller re-windows before this happens */
 { int32_t ME=(int32_t)((uint32_t)gpt_MEm[tok]<<GPT_ME_SHIFT); const uint32_t *er=gpt_E+tok*(D/8);
   for(int i=0;i<D;i++) { int32_t e=(int32_t)(er[i>>3]<<(28-4*(i&7)))>>28;
    h[i]=(int32_t)((mul64(e,ME)+(1<<15))>>16)+gpt_wpe[pos*D+i]; } }
 for(int l=0;l<GPT_LAYERS;l++) {
  const gpt_layer_t *Ly=&gpt_layer[l];
  ln_q(h,xq); linear(xq,&Ly->qkv,3*D,D,qkv);
  const int32_t *q=qkv,*k=qkv+D,*v=qkv+2*D;
  for(int i=0;i<D;i++) { kc[l][pos][i]=(int16_t)(k[i]>>3); vc[l][pos][i]=(int16_t)v[i]; }
  for(int hh=0;hh<GPT_HEADS;hh++) {
   int base=hh*HD; int32_t s8[GPT_CTX],mx=-0x7fffffff; uint32_t e[GPT_CTX],tot=0;
   for(int j=0;j<=pos;j++) { int32_t r=0; for(int d=0;d<HD;d++) r+=(q[base+d]>>3)*kc[l][j][base+d]; s8[j]=r>>4; if(s8[j]>mx) mx=s8[j]; }
   for(int j=0;j<=pos;j++) { int32_t dd=(mx-s8[j])>>4; e[j]=gpt_exp[dd>255?255:dd]; tot+=e[j]; }
   for(int j=0;j<=pos;j++) e[j]=((e[j]<<12)+(tot>>1))/tot;
   for(int d=0;d<HD;d++) { int32_t acc=0; for(int j=0;j<=pos;j++) acc+=(int32_t)e[j]*vc[l][j][base+d]; o[base+d]=(acc+2048)>>12; }
  }
  requant(o,xq,D,Ly->s_attn); linear(xq,&Ly->proj,D,D,t); for(int i=0;i<D;i++) h[i]+=t[i];
  ln_q(h,xq); linear(xq,&Ly->fc,GPT_FF,D,f); for(int i=0;i<GPT_FF;i++) f[i]=gelu_q(f[i]);
  requant(f,xq,GPT_FF,Ly->s_gelu); linear(xq,&Ly->fc2,D,GPT_FF,t); for(int i=0;i<D;i++) h[i]+=t[i];
 }
 ln_q(h,xq);
 for(int i=0;i<D;i++) { int32_t u=((xq[i]*gpt_G[i]+128)>>8)+gpt_Bf[i]; o[i]=u; }
 requant(o,xq,D,GPT_S_HEAD);
 gpt_matvec(xq,gpt_E,GPT_VOCAB,D,accb);
 for(int v=0;v<GPT_VOCAB;v++) gpt_logits[v]=accb[v]*(int32_t)gpt_MEm[v];   /* rank-preserving head scale */
 pos++; gpt_steps_total++;
}
