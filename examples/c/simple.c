/* © 2026 Tony dev web. SPDX-License-Identifier: MIT */
/* Smallest use of the C API: load a model, encode two texts, print their cosine similarity.
 *
 *   cc examples/c/simple.c -Iinclude -Ltarget/release -lmoteur_jepa -o simple
 *   ./simple model.gguf "first text" "second text"
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "jepa.h"

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT1 TEXT2\n", argv[0]);
        return 2;
    }
    if (jepa_api_version() != JEPA_API_VERSION) {
        fprintf(stderr, "library API %u, header API %d\n", jepa_api_version(), JEPA_API_VERSION);
        return 1;
    }
    jepa_model * model = jepa_model_load_from_file(argv[1]);
    if (!model) {
        fprintf(stderr, "load failed: %s\n", jepa_last_error());
        return 1;
    }
    const int n = jepa_model_n_embd(model);
    float * v = malloc(sizeof(float) * 2 * n);
    const char * texts[2] = { argv[2], argv[3] };
    if (jepa_encode_batch(model, texts, NULL, 2, v, 2 * n, 0, true) != 2) {
        fprintf(stderr, "encode failed: %s\n", jepa_last_error());
        return 1;
    }
    double dot = 0;
    for (int i = 0; i < n; i++) dot += v[i] * v[n + i];
    char name[256];
    jepa_model_meta_val_str(model, "general.name", name, sizeof name);
    printf("model %s (pioupiou-moteur-jepa %s), %d dimensions\n", name, jepa_version(), n);
    printf("cosine %.6f\n", dot);

    int32_t needed = -jepa_tokenize(model, argv[2], -1, NULL, NULL, 0);
    printf("text 1 has %d features\n", needed);

    free(v);
    jepa_model_free(model);
    return 0;
}
