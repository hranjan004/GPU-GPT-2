/* Host test: run the firmware's integer GPT (gpt_infer.c) on every case in the Python reference
   answer list and require identical answer tokens. Usage: native_test int-reference-answers.tsv [stride] */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "gpt_infer.h"
#include "gpt_model.h"
void gpt_matvec(const int8_t *x,const int8_t *W,unsigned rows,unsigned K,int32_t *acc) {
 for(unsigned r=0;r<rows;r++) { int32_t s=0; for(unsigned k=0;k<K;k++) s+=x[k]*W[r*K+k]; acc[r]=s; }
}
static const char *V="0123456789+-*<>EOPULE=#~.";
static int tok(char c) { const char *voc="0123456789+-*<>EOPUL=#~."; return (int)(strchr(voc,c)-voc); }
int main(int argc,char **argv) {
 FILE *f=fopen(argv[1],"r"); int stride=argc>2?atoi(argv[2]):1;
 char op; int a,b; char ans[32]; long n=0,bad=0,line=0;
 (void)V;
 while(fscanf(f," %c %d %d %31s",&op,&a,&b,ans)==4) {
  if((line++)%stride) continue;
  char p[20];
  if(op=='+') sprintf(p,"%05d+%05d=",a,b); else if(op=='-') sprintf(p,"%03d-%03d=",a,b);
  else if(strchr("*<>",op)) sprintf(p,"%03d%c%d=",a,op,b); else sprintf(p,"%c%03d=",op,a);
  uint8_t pt[20],out[16]; int pl=(int)strlen(p),al=(int)strlen(ans);
  for(int i=0;i<pl;i++) pt[i]=(uint8_t)tok(p[i]);
  gpt_generate(pt,pl,al,out,0);
  char got[32]; const char *voc="0123456789+-*<>EOPUL=#~.";
  for(int i=0;i<al;i++) got[i]=voc[out[i]]; got[al]=0;
  n++; if(strcmp(got,ans)) { if(bad<10) printf("MISMATCH %c %d %d python=%s c=%s\n",op,a,b,ans,got); bad++; }
 }
 printf("native C vs Python integer reference: %ld cases, %ld mismatches\n",n,bad);
 return bad!=0;
}
