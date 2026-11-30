#ifndef GPT_WORD_H
#define GPT_WORD_H
#include <stdint.h>
#include "gpu_model.h"
/* Platform hook (firmware: INT8 accelerator; host test: plain C). acc[r] = sum_k x[k]*W[r*K+k]. */
#ifdef GPT_INT4
/* v2: W packed INT4 (8 per word, nibble l of word t = W[r][8t+l]); firmware runs it on the MATVEC engine */
void gpt_matvec(const int8_t *x,const uint32_t *W,unsigned rows,unsigned K,int32_t *acc);
#else
void gpt_matvec(const int8_t *x,const int8_t *W,unsigned rows,unsigned K,int32_t *acc);
#endif
#ifdef GPT_INT4
extern int32_t gpt_logits[];                /* v2: also the matvec output buffer */
#else
extern int32_t gpt_logits[GPT_VOCAB];
#endif       /* next-token scores after the last gpt_step (rank only) */
void gpt_reset(void);
int  gpt_pos(void);                        /* tokens currently in the KV cache */
void gpt_set_pos(int p);                   /* roll back the KV cache to p tokens (p <= gpt_pos()) */
void gpt_step(int tok);                    /* append token at the next position, fill gpt_logits */
extern uint32_t gpt_steps_total;
#endif
