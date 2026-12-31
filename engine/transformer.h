/* Portable int8 transformer inference with a KV cache and no dynamic allocation. */
#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <stdint.h>

#define MAX_VOCAB   2048
#define MAX_D_MODEL 128
#define MAX_LAYERS  6
#define MAX_HEADS   4
#define MAX_SEQ_LEN 576
#define MAX_D_FF    (4 * MAX_D_MODEL)

typedef struct {
    const float *weight, *bias;
} LayerNorm;

typedef struct {
    int rows, cols;
    const float *scales;     /* one per row */
    const float *bias;
    const int8_t *weights;
} Linear;

typedef struct {
    LayerNorm attn_norm, mlp_norm;
    Linear qkv, attn_out, fc1, fc2;
} Layer;

typedef struct {
    int vocab_size, d_model, n_layers, n_heads, grid_size, patch_size, seq_len;
    const float *token_scales;
    const int8_t *token_weights;
    const float *row_embedding, *col_embedding;
    Layer layers[MAX_LAYERS];
    LayerNorm final_norm;
    const uint8_t *codebook; /* vocab_size patches of patch_size x patch_size pixels */
} Model;

/* About 1.8 MB. Place it in external SDRAM on the microcontroller. */
typedef struct {
    int16_t keys[MAX_LAYERS][MAX_SEQ_LEN][MAX_D_MODEL];
    int16_t values[MAX_LAYERS][MAX_SEQ_LEN][MAX_D_MODEL];
    float key_scales[MAX_LAYERS][MAX_SEQ_LEN];
    float value_scales[MAX_LAYERS][MAX_SEQ_LEN];
} KVCache;

/* Point the model at an exported binary, which must be 4-byte aligned. Returns 0 on success. */
int model_load(Model *model, const void *data);

/* Token that starts every sequence. */
int model_bos_token(const Model *model);

/* Process one token and return vocab_size logits, valid until the next call. */
const float *model_forward(const Model *model, KVCache *cache, int token, int position);

/* Sample from the top_k highest logits. rng_state must be non-zero. */
int sample_token(const float *logits, int vocab_size, int top_k, uint32_t *rng_state);

/* Pixels of one token's patch, in row-major order. */
const uint8_t *model_patch(const Model *model, int token);

#endif
