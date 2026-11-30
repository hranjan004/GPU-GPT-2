/* libgcc arithmetic helpers for RV32I without the M extension (no external runtime). */
#include <stdint.h>
/* product mod 2^32; loops over the smaller magnitude (most operands here are small signed values) */
unsigned __mulsi3(unsigned a,unsigned b) {
 unsigned neg=0,r=0;
 if((int)a<0) { a=0u-a; neg^=1u; }
 if((int)b<0) { b=0u-b; neg^=1u; }
 if(a<b) { unsigned t=a; a=b; b=t; }
 while(b) { if(b&1u) r+=a; a<<=1; b>>=1; }
 return neg?0u-r:r;
}
/* 64-bit product mod 2^64 from 32-bit multiplies. NOTE: a shift-add loop here was compiled by GCC
   back into a call to __muldi3 itself (infinite recursion) - found by RTL simulation/hardware trace. */
static unsigned long long um32(unsigned a,unsigned b) {
 unsigned al=a&0xffffu,ah=a>>16,bl=b&0xffffu,bh=b>>16;
 return (unsigned long long)(al*bl)+((unsigned long long)(ah*bl)<<16)+((unsigned long long)(al*bh)<<16)+((unsigned long long)(ah*bh)<<32);
}
unsigned long long __muldi3(unsigned long long a,unsigned long long b) {
 unsigned a0=(unsigned)a,a1=(unsigned)(a>>32),b0=(unsigned)b,b1=(unsigned)(b>>32);
 return um32(a0,b0)+((unsigned long long)(a1*b0+a0*b1)<<32);
}
unsigned __udivsi3(unsigned n,unsigned d) {
 unsigned q=0,r=0; for(int i=31;i>=0;i--) { r=(r<<1)|((n>>i)&1u); if(r>=d) { r-=d; q|=1u<<i; } } return q; }
unsigned __umodsi3(unsigned n,unsigned d) { return n-__mulsi3(__udivsi3(n,d),d); }
int __divsi3(int a,int b) { int neg=(a<0)^(b<0); unsigned q=__udivsi3(a<0?-(unsigned)a:(unsigned)a,b<0?-(unsigned)b:(unsigned)b); return neg?-(int)q:(int)q; }
int __modsi3(int a,int b) { return a-(int)__mulsi3((unsigned)__divsi3(a,b),(unsigned)b); }
void *memset(void *p,int c,unsigned n) { unsigned char *d=p; while(n--) *d++=(unsigned char)c; return p; }
void *memcpy(void *dst,const void *src,unsigned n) { unsigned char *d=dst; const unsigned char *s=src; while(n--) *d++=*s++; return dst; }
/* 64-bit variable shifts (GCC helpers), built from 32-bit shifts only */
typedef union { long long ll; struct { unsigned lo,hi; } w; } dw;
long long __ashldi3(long long a,int b) { dw u; u.ll=a; if(b>=32) { u.w.hi=u.w.lo<<(b-32); u.w.lo=0; }
 else if(b) { u.w.hi=(u.w.hi<<b)|(u.w.lo>>(32-b)); u.w.lo<<=b; } return u.ll; }
long long __lshrdi3(long long a,int b) { dw u; u.ll=a; if(b>=32) { u.w.lo=u.w.hi>>(b-32); u.w.hi=0; }
 else if(b) { u.w.lo=(u.w.lo>>b)|(u.w.hi<<(32-b)); u.w.hi>>=b; } return u.ll; }
long long __ashrdi3(long long a,int b) { dw u; u.ll=a; if(b>=32) { u.w.lo=(unsigned)((int)u.w.hi>>(b-32)); u.w.hi=(unsigned)((int)u.w.hi>>31); }
 else if(b) { u.w.lo=(u.w.lo>>b)|(u.w.hi<<(32-b)); u.w.hi=(unsigned)((int)u.w.hi>>b); } return u.ll; }
