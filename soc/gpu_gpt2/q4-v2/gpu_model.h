/* GENERATED */
#ifndef GPU_MODEL_H
#define GPU_MODEL_H
#include <stdint.h>
#define GPT_INT4 1
#define GPT_D 64
#define GPT_HEADS 4
#define GPT_LAYERS 2
#define GPT_FF 128
#define GPT_CTX 16
#define GPT_VOCAB 1536
#define GPT_SH 24
#define GPT_S_HEAD 5
#define GPT_ME_SHIFT 7
#define GPT_MODEL_SHA "61a2197eeb535c2c"
#define GPT_PARAMS 166400
typedef struct { const uint32_t *W; const uint16_t *M; const int16_t *b; uint8_t msh; } gpt_lin_t;   /* W packed INT4 (8/word); M=M16<<msh */
typedef struct { gpt_lin_t qkv,proj,fc,fc2; uint8_t s_attn,s_gelu; } gpt_layer_t;
extern const gpt_layer_t gpt_layer[GPT_LAYERS];
extern const uint32_t gpt_E[12288];
extern const uint16_t gpt_MEm[1536];
extern const int16_t gpt_G[64];
extern const int32_t gpt_Bf[64];
extern const int16_t gpt_wpe[1024];
extern const uint16_t gpt_exp[256];
extern const int16_t gpt_gelu[257];
extern const char gpt_vocab_text[9853];   /* NUL-separated words in token order */
#endif
