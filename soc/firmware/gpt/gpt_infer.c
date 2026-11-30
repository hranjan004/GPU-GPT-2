/* Bit-exact integer inference for the tiny GPT-2 calculator model.
   Specification: gpt/quantize.py (IntModel). Any change here must be mirrored there. */
#include "gpt_infer.h"
#include "gpt_model.h"
#define D  GPT_D
#define HD (GPT_D/GPT_HEADS)
#ifdef __riscv
#define FASTMEM __attribute__((section(".ebr")))   /* EBR boot RAM, reused after boot */
#else
#define FASTMEM
#endif
static int16_t kc[GPT_LAYERS][GPT_CTX][D] FASTMEM;
static int16_t vc[GPT_LAYERS][GPT_CTX][D];
static int pos;
uint32_t gpt_steps_total;

/* 32x32->64 from four 16x16 products (only 32-bit multiplies; no __muldi3, no recursion risk) */
static uint64_t umul32(uint32_t a,uint32_t b) {
 uint32_t al=a&0xffffu,ah=a>>16,bl=b&0xffffu,bh=b>>16;
 return (uint64_t)(al*bl)+((uint64_t)(ah*bl)<<16)+((uint64_t)(al*bh)<<16)+((uint64_t)(ah*bh)<<32);
}
static int64_t mul64(int32_t a,int32_t b) {
 uint32_t ua=a<0?0u-(uint32_t)a:(uint32_t)a,ub=b<0?0u-(uint32_t)b:(uint32_t)b;
 uint64_t p=umul32(ua,ub);
 return ((a<0)!=(b<0))?-(int64_t)p:(int64_t)p;
}
static uint32_t isqrt32(uint32_t v) {
 uint32_t r=0,bit=1u<<30;
 while(bit>v) bit>>=2;
 while(bit) { if(v>=r+bit) { v-=r+bit; r=(r>>1)+bit; } else r>>=1; bit>>=2; }
 return r;
}
static int8_t clamp8(int32_t v) { return (int8_t)(v>127?127:v<-127?-127:v); }
static void ln_q(const int32_t *h,int8_t *out) {
 int32_t s=0,dl[D];
 for(int i=0;i<D;i++) s+=h[i];
 int32_t mean=(s+32)>>6;
 uint64_t acc=0;
 for(int i=0;i<D;i++) { dl[i]=h[i]-mean; acc+=(uint32_t)(dl[i]*dl[i]); }
 uint32_t var=(uint32_t)(acc>>6)+1u,sd=isqrt32(var),R=((1u<<21)+(sd>>1))/sd;
 for(int i=0;i<D;i++) out[i]=clamp8((dl[i]*(int32_t)R+(1<<15))>>16);
}
static int32_t accb[3*D>GPT_FF?3*D:GPT_FF];
static void linear(const int8_t *x,const int8_t *W,const int32_t *M,const int32_t *b,unsigned rows,unsigned K,int32_t *y) {
 gpt_matvec(x,W,rows,K,accb);
 for(unsigned n=0;n<rows;n++) y[n]=(int32_t)((mul64(accb[n],M[n])+(1LL<<(GPT_SH-1)))>>GPT_SH)+b[n];
}
static void requant(const int32_t *x,int8_t *q,unsigned n,unsigned s) {
 for(unsigned i=0;i<n;i++) q[i]=clamp8(s?(x[i]+(1<<(s-1)))>>s:x[i]);
}
static int32_t gelu_q(int32_t x) {
 int32_t i=(x>>4)+128;
 if(i<0) return 0;
 if(i>255) return x;
 int32_t fr=x&15,lo=gpt_gelu[i],hi=gpt_gelu[i+1];
 return lo+(((hi-lo)*fr+8)>>4);
}
typedef struct { const int8_t *W; const int32_t *M,*b; } lin_t;
#define LIN(n) {n##_W,n##_M,n##_b}
static const lin_t L_qkv[GPT_LAYERS]={LIN(gpt_l0_qkv),LIN(gpt_l1_qkv)
#if GPT_LAYERS>2
 ,LIN(gpt_l2_qkv)
#endif
};
static const lin_t L_proj[GPT_LAYERS]={LIN(gpt_l0_proj),LIN(gpt_l1_proj)
#if GPT_LAYERS>2
 ,LIN(gpt_l2_proj)
#endif
};
static const lin_t L_fc[GPT_LAYERS]={LIN(gpt_l0_fc),LIN(gpt_l1_fc)
#if GPT_LAYERS>2
 ,LIN(gpt_l2_fc)
#endif
};
static const lin_t L_fc2[GPT_LAYERS]={LIN(gpt_l0_fc2),LIN(gpt_l1_fc2)
#if GPT_LAYERS>2
 ,LIN(gpt_l2_fc2)
#endif
};
static const lin_t L_head=LIN(gpt_head);

void gpt_reset(void) { pos=0; }

int gpt_step(int tok) {
 static int32_t h[D],qkv[3*D],o[D],f[GPT_FF],t[D];
 static int8_t xq[GPT_FF>D?GPT_FF:D] __attribute__((aligned(4)));
 for(int i=0;i<D;i++) h[i]=gpt_wte[tok*D+i]+gpt_wpe[pos*D+i];
 for(int l=0;l<GPT_LAYERS;l++) {
  ln_q(h,xq);
  linear(xq,L_qkv[l].W,L_qkv[l].M,L_qkv[l].b,3*D,D,qkv);
  const int32_t *q=qkv,*k=qkv+D,*v=qkv+2*D;
  for(int i=0;i<D;i++) { kc[l][pos][i]=(int16_t)(k[i]>>3); vc[l][pos][i]=(int16_t)v[i]; }
  for(int hh=0;hh<GPT_HEADS;hh++) {
   int base=hh*HD; int32_t s8[GPT_CTX],mx=-0x7fffffff; uint32_t e[GPT_CTX],tot=0;
   for(int j=0;j<=pos;j++) {
    int32_t r=0;
    for(int d=0;d<HD;d++) r+=(q[base+d]>>3)*kc[l][j][base+d];
    s8[j]=r>>4; if(s8[j]>mx) mx=s8[j];
   }
   for(int j=0;j<=pos;j++) { int32_t dd=(mx-s8[j])>>4; e[j]=gpt_exp[dd>255?255:dd]; tot+=e[j]; }
   for(int j=0;j<=pos;j++) e[j]=((e[j]<<12)+(tot>>1))/tot;
   for(int d=0;d<HD;d++) {
    int32_t acc=0;
    for(int j=0;j<=pos;j++) acc+=(int32_t)e[j]*vc[l][j][base+d];
    o[base+d]=(acc+2048)>>12;
   }
  }
  requant(o,xq,D,gpt_s_attn[l]);
  linear(xq,L_proj[l].W,L_proj[l].M,L_proj[l].b,D,D,t);
  for(int i=0;i<D;i++) h[i]+=t[i];
  ln_q(h,xq);
  linear(xq,L_fc[l].W,L_fc[l].M,L_fc[l].b,GPT_FF,D,f);
  for(int i=0;i<GPT_FF;i++) f[i]=gelu_q(f[i]);
  requant(f,xq,GPT_FF,gpt_s_gelu[l]);
  linear(xq,L_fc2[l].W,L_fc2[l].M,L_fc2[l].b,D,GPT_FF,t);
  for(int i=0;i<D;i++) h[i]+=t[i];
 }
 ln_q(h,xq);
 static int32_t logits[GPT_VOCAB];
 linear(xq,L_head.W,L_head.M,L_head.b,GPT_VOCAB,D,logits);
 int best=0;
 for(int i=1;i<GPT_VOCAB;i++) if(logits[i]>logits[best]) best=i;
 pos++; gpt_steps_total++;
 return best;
}

int gpt_generate(const uint8_t *prompt,int plen,int alen,uint8_t *out,void (*progress)(int,int)) {
 int total=plen+alen-1,done=0,nxt=0;
 if(total>GPT_CTX) return -1;
 gpt_reset();
 for(int i=0;i<plen;i++) { nxt=gpt_step(prompt[i]); if(progress) progress(++done,total); }
 for(int i=0;i<alen;i++) {
  out[i]=(uint8_t)nxt;
  if(i+1<alen) { nxt=gpt_step(nxt); if(progress) progress(++done,total); }
 }
 return 0;
}
