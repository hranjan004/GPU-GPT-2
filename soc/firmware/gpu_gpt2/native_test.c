/* Host test: run gpt_word.c on the reference windows exported by quantize_word.py and require the
   identical top-3 ranking at every position. */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "gpt_word.h"
#ifdef GPT_INT4
void gpt_matvec(const int8_t *x,const uint32_t *W,unsigned rows,unsigned K,int32_t *acc) {
 for(unsigned r=0;r<rows;r++) { int32_t s=0; for(unsigned k=0;k<K;k++) s+=x[k]*((int32_t)(W[r*(K/8)+k/8]<<(28-4*(k%8)))>>28); acc[r]=s; } }
#else
void gpt_matvec(const int8_t *x,const int8_t *W,unsigned rows,unsigned K,int32_t *acc) {
 for(unsigned r=0;r<rows;r++) { int32_t s=0; for(unsigned k=0;k<K;k++) s+=x[k]*W[r*K+k]; acc[r]=s; } }
#endif
static void top3(int *t) {
 t[0]=t[1]=t[2]=-1;
 for(int v=0;v<GPT_VOCAB;v++) for(int k=0;k<3;k++) {
  if(t[k]<0 || gpt_logits[v]>gpt_logits[t[k]]) { for(int m=2;m>k;m--) t[m]=t[m-1]; t[k]=v; break; } }
}
int main(int argc,char **argv) {
 FILE *f=fopen(argv[1],"r"); char line[8192]; long n=0,bad=0;
 while(fgets(line,sizeof line,f)) {
  int toks[64],nt=0; char *p=line;
  while(*p && *p!='|') { toks[nt++]=(int)strtol(p,&p,10); while(*p==' ') p++; }
  p++; gpt_reset();
  for(int i=0;i<nt;i++) {
   int a,b,c; while(*p==' ') p++; sscanf(p,"%d,%d,%d",&a,&b,&c); while(*p && *p!=' ') p++;
   gpt_step(toks[i]); int t[3]; top3(t); n++;
   if(t[0]!=a||t[1]!=b||t[2]!=c) { if(bad<5) printf("MISMATCH pos %d python %d,%d,%d c %d,%d,%d\n",i,a,b,c,t[0],t[1],t[2]); bad++; }
  }
 }
 printf("native C vs Python integer reference: %ld positions, %ld top-3 mismatches\n",n,bad);
 return bad!=0;
}
