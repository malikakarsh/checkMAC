#include "transformer.h"

#include <math.h>
#include <string.h>

#ifdef __ARM_FEATURE_DSP
#include <arm_acle.h>
#endif

#define MODEL_MAGIC   0x434D4143u
#define MODEL_VERSION 1u

/* WHY: 512 products of 127 * 32767 still fit in an int32 accumulator. */
#define ACTIVATION_MAX 32767.0f
/* WHY: 32 products of 8191 * 8191 (one attention head) still fit in an int32 accumulator. */
#define ATTENTION_MAX 8191.0f

static float hidden[MAX_D_MODEL];
static float normed[MAX_D_MODEL];
static float projected[3 * MAX_D_MODEL];
static float attended[MAX_D_MODEL];
static float feed_forward[MAX_D_FF];
static float scores[MAX_SEQ_LEN];
static float logits_buffer[MAX_VOCAB];
static float selection[MAX_VOCAB];
static int16_t activations[MAX_D_FF];
static int16_t query[MAX_D_MODEL];

/* ---- Loading ---- */

static const uint8_t *read_floats(const uint8_t *data, const float **out, int count) {
    *out = (const float *)data;
    return data + count * sizeof(float);
}

static const uint8_t *read_norm(const uint8_t *data, LayerNorm *norm, int size) {
    data = read_floats(data, &norm->weight, size);
    return read_floats(data, &norm->bias, size);
}

static const uint8_t *read_linear(const uint8_t *data, Linear *linear, int rows, int cols) {
    linear->rows = rows;
    linear->cols = cols;
    data = read_floats(data, &linear->scales, rows);
    data = read_floats(data, &linear->bias, rows);
    linear->weights = (const int8_t *)data;
    return data + rows * cols;
}

int model_load(Model *model, const void *data) {
    const uint32_t *header = data;
    if (header[0] != MODEL_MAGIC || header[1] != MODEL_VERSION) return -1;
    model->vocab_size = (int)header[2];
    model->d_model = (int)header[3];
    model->n_layers = (int)header[4];
    model->n_heads = (int)header[5];
    model->grid_size = (int)header[6];
    model->patch_size = (int)header[7];
    model->seq_len = model->grid_size * model->grid_size;
    if (model->vocab_size > MAX_VOCAB || model->d_model > MAX_D_MODEL || model->n_layers > MAX_LAYERS ||
        model->n_heads > MAX_HEADS || model->seq_len > MAX_SEQ_LEN) return -2;

    int d = model->d_model;
    const uint8_t *cursor = (const uint8_t *)data + 8 * sizeof(uint32_t);
    cursor = read_floats(cursor, &model->token_scales, model->vocab_size + 1);
    model->token_weights = (const int8_t *)cursor;
    cursor += (model->vocab_size + 1) * d;
    cursor = read_floats(cursor, &model->row_embedding, model->grid_size * d);
    cursor = read_floats(cursor, &model->col_embedding, model->grid_size * d);
    for (int i = 0; i < model->n_layers; i++) {
        Layer *layer = &model->layers[i];
        cursor = read_norm(cursor, &layer->attn_norm, d);
        cursor = read_linear(cursor, &layer->qkv, 3 * d, d);
        cursor = read_linear(cursor, &layer->attn_out, d, d);
        cursor = read_norm(cursor, &layer->mlp_norm, d);
        cursor = read_linear(cursor, &layer->fc1, 4 * d, d);
        cursor = read_linear(cursor, &layer->fc2, d, 4 * d);
    }
    cursor = read_norm(cursor, &model->final_norm, d);
    model->codebook = cursor;
    return 0;
}

int model_bos_token(const Model *model) {
    return model->vocab_size;
}

const uint8_t *model_patch(const Model *model, int token) {
    return model->codebook + token * model->patch_size * model->patch_size;
}

/* ---- Integer kernels ---- */

/* Scale a vector to fill the integer range. Returns the factor that converts it back. */
static float quantize(const float *in, int16_t *out, int size, float limit) {
    float largest = 1e-9f;
    for (int i = 0; i < size; i++) {
        float magnitude = fabsf(in[i]);
        if (magnitude > largest) largest = magnitude;
    }
    float inverse = limit / largest;
    for (int i = 0; i < size; i++) {
        float scaled = in[i] * inverse;
        out[i] = (int16_t)(scaled + (scaled >= 0 ? 0.5f : -0.5f));
    }
    return largest / limit;
}

/* Swap the middle two of every four values.
 * WHY: SXTB16 extracts weights 0,2 then 1,3, so this order lets SMLAD use them directly. */
static void interleave(int16_t *x, int size) {
    for (int i = 0; i < size; i += 4) {
        int16_t swap = x[i + 1];
        x[i + 1] = x[i + 2];
        x[i + 2] = swap;
    }
}

/* Dot product of int8 weights and interleaved int16 activations. size is a multiple of 4. */
static int32_t dot_weights(const int8_t *weights, const int16_t *x, int size) {
    int32_t sum = 0;
#ifdef __ARM_FEATURE_DSP
    const int32_t *w = (const int32_t *)weights;
    const int32_t *pairs = (const int32_t *)x;
    for (int i = 0; i < size; i += 4) {
        uint32_t four = (uint32_t)*w++;
        sum = __smlad(__sxtb16(four), pairs[0], sum);
        sum = __smlad(__sxtb16(__ror(four, 8)), pairs[1], sum);
        pairs += 2;
    }
#else
    for (int i = 0; i < size; i += 4) {
        sum += weights[i] * x[i] + weights[i + 2] * x[i + 1];
        sum += weights[i + 1] * x[i + 2] + weights[i + 3] * x[i + 3];
    }
#endif
    return sum;
}

/* Dot product of two int16 vectors. size is even. */
static int32_t dot_int16(const int16_t *a, const int16_t *b, int size) {
    int32_t sum = 0;
#ifdef __ARM_FEATURE_DSP
    const int32_t *pa = (const int32_t *)a;
    const int32_t *pb = (const int32_t *)b;
    for (int i = 0; i < size; i += 2) sum = __smlad(*pa++, *pb++, sum);
#else
    for (int i = 0; i < size; i++) sum += a[i] * b[i];
#endif
    return sum;
}

/* ---- Layers ---- */

static void linear(const Linear *layer, const float *in, float *out) {
    float in_scale = quantize(in, activations, layer->cols, ACTIVATION_MAX);
    interleave(activations, layer->cols);
    const int8_t *row = layer->weights;
    for (int i = 0; i < layer->rows; i++, row += layer->cols)
        out[i] = (float)dot_weights(row, activations, layer->cols) * (in_scale * layer->scales[i]) + layer->bias[i];
}

static void layer_norm(const LayerNorm *norm, const float *in, float *out, int size) {
    float mean = 0, variance = 0;
    for (int i = 0; i < size; i++) mean += in[i];
    mean /= (float)size;
    for (int i = 0; i < size; i++) variance += (in[i] - mean) * (in[i] - mean);
    float inverse = 1.0f / sqrtf(variance / (float)size + 1e-5f);   /* WHY: 1e-5 matches PyTorch */
    for (int i = 0; i < size; i++) out[i] = (in[i] - mean) * inverse * norm->weight[i] + norm->bias[i];
}

static float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678f));   /* WHY: PyTorch uses the exact erf form */
}

static void softmax(float *x, int size) {
    float largest = x[0], total = 0;
    for (int i = 1; i < size; i++)
        if (x[i] > largest) largest = x[i];
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - largest);   /* WHY: subtracting the maximum prevents overflow */
        total += x[i];
    }
    for (int i = 0; i < size; i++) x[i] /= total;
}

static void attention(const Model *model, KVCache *cache, int layer, int position) {
    int d = model->d_model, d_head = d / model->n_heads;
    float query_scale = quantize(projected, query, d, ATTENTION_MAX);
    cache->key_scales[layer][position] = quantize(projected + d, cache->keys[layer][position], d, ATTENTION_MAX);
    cache->value_scales[layer][position] =
        quantize(projected + 2 * d, cache->values[layer][position], d, ACTIVATION_MAX);

    float normalizer = query_scale / sqrtf((float)d_head);
    memset(attended, 0, (size_t)d * sizeof(float));
    for (int head = 0; head < model->n_heads; head++) {
        int offset = head * d_head;
        for (int t = 0; t <= position; t++)
            scores[t] = (float)dot_int16(query + offset, cache->keys[layer][t] + offset, d_head) *
                        (normalizer * cache->key_scales[layer][t]);
        softmax(scores, position + 1);
        float *out = attended + offset;
        for (int t = 0; t <= position; t++) {
            const int16_t *value = cache->values[layer][t] + offset;
            float weight = scores[t] * cache->value_scales[layer][t];
            for (int i = 0; i < d_head; i++) out[i] += weight * (float)value[i];
        }
    }
}

const float *model_forward(const Model *model, KVCache *cache, int token, int position) {
    int d = model->d_model;
    const int8_t *embedding = model->token_weights + token * d;
    const float *row = model->row_embedding + position / model->grid_size * d;
    const float *col = model->col_embedding + position % model->grid_size * d;
    for (int i = 0; i < d; i++) hidden[i] = (float)embedding[i] * model->token_scales[token] + row[i] + col[i];

    for (int i = 0; i < model->n_layers; i++) {
        const Layer *layer = &model->layers[i];
        layer_norm(&layer->attn_norm, hidden, normed, d);
        linear(&layer->qkv, normed, projected);
        attention(model, cache, i, position);
        linear(&layer->attn_out, attended, normed);
        for (int j = 0; j < d; j++) hidden[j] += normed[j];

        layer_norm(&layer->mlp_norm, hidden, normed, d);
        linear(&layer->fc1, normed, feed_forward);
        for (int j = 0; j < 4 * d; j++) feed_forward[j] = gelu(feed_forward[j]);
        linear(&layer->fc2, feed_forward, normed);
        for (int j = 0; j < d; j++) hidden[j] += normed[j];
    }

    layer_norm(&model->final_norm, hidden, normed, d);
    float in_scale = quantize(normed, activations, d, ACTIVATION_MAX);
    interleave(activations, d);
    for (int i = 0; i < model->vocab_size; i++)
        logits_buffer[i] = (float)dot_weights(model->token_weights + i * d, activations, d) *
                           (in_scale * model->token_scales[i]);
    return logits_buffer;
}

/* ---- Sampling ---- */

/* Quickselect: the k-th largest value. Reorders values. */
static float kth_largest(float *values, int size, int k) {
    int low = 0, high = size - 1, target = k - 1;
    while (low < high) {
        float pivot = values[(low + high) / 2];
        int i = low, j = high;
        while (i <= j) {
            while (values[i] > pivot) i++;
            while (values[j] < pivot) j--;
            if (i <= j) {
                float swap = values[i];
                values[i++] = values[j];
                values[j--] = swap;
            }
        }
        if (target <= j) high = j;
        else if (target >= i) low = i;
        else break;
    }
    return values[target];
}

static float random_unit(uint32_t *state) {
    *state ^= *state << 13;   /* xorshift32 */
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return (float)(*state >> 8) / 16777216.0f;
}

int sample_token(const float *logits, int vocab_size, int top_k, uint32_t *rng_state) {
    memcpy(selection, logits, (size_t)vocab_size * sizeof(float));
    float threshold = kth_largest(selection, vocab_size, top_k);
    float largest = logits[0], total = 0;
    for (int i = 1; i < vocab_size; i++)
        if (logits[i] > largest) largest = logits[i];
    for (int i = 0; i < vocab_size; i++) {
        selection[i] = logits[i] >= threshold ? expf(logits[i] - largest) : 0.0f;
        total += selection[i];
    }
    float remaining = random_unit(rng_state) * total;
    int last = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (selection[i] == 0.0f) continue;
        last = i;
        remaining -= selection[i];
        if (remaining < 0) break;
    }
    return last;
}
