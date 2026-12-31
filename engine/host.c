/* Desktop runner for the engine.
 *   host MODEL generate SEED     print the tokens of one image
 *   host MODEL logits            read int32 token sequences from stdin, write float32 logits to stdout
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "transformer.h"

#define TOP_K 200

static uint32_t model_data[2 * 1024 * 1024 / 4];
static KVCache cache;

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: host MODEL generate SEED | host MODEL logits\n");
        return 1;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file || fread(model_data, 1, sizeof model_data, file) == 0) return 1;
    fclose(file);
    Model model;
    if (model_load(&model, model_data) != 0) return 1;

    if (strcmp(argv[2], "generate") == 0 && argc > 3) {
        uint32_t rng = (uint32_t)strtoul(argv[3], NULL, 10);
        int token = model_bos_token(&model);
        for (int i = 0; i < model.seq_len; i++) {
            token = sample_token(model_forward(&model, &cache, token, i), model.vocab_size, TOP_K, &rng);
            printf("%d ", token);
        }
        printf("\n");
    } else {
        int32_t tokens[MAX_SEQ_LEN];
        while (fread(tokens, sizeof *tokens, (size_t)model.seq_len, stdin) == (size_t)model.seq_len)
            for (int i = 0; i < model.seq_len; i++)
                fwrite(model_forward(&model, &cache, tokens[i], i), sizeof(float), (size_t)model.vocab_size, stdout);
    }
    return 0;
}
