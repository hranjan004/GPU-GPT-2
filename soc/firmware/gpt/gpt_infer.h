#ifndef GPT_INFER_H
#define GPT_INFER_H
#include <stdint.h>
/* Platform hook: acc[r] = sum_k x[k]*W[r*K+k] for r<rows (int8 x int8 -> int32).
   Firmware runs each row on the INT8 accelerator; the host test uses plain C. */
void gpt_matvec(const int8_t *x,const int8_t *W,unsigned rows,unsigned K,int32_t *acc);
void gpt_reset(void);
int  gpt_step(int tok);                         /* feed token at next position; returns argmax */
/* Greedy decode: feed prompt, generate alen tokens into out. Returns 0, or -1 if context full.
   progress(i,total) is called after every forward step (may be 0). */
int  gpt_generate(const uint8_t *prompt,int plen,int alen,uint8_t *out,void (*progress)(int,int));
extern uint32_t gpt_steps_total;               /* forward steps executed since boot */
#endif
