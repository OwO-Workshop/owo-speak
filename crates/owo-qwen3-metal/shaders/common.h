#ifndef OWO_QWEN3_COMMON_H
#define OWO_QWEN3_COMMON_H

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct EmbedParams {
    uint m;
    uint hidden_size;
    uint group_size;
    uint bits;
    uint vocab_size;
};

struct RmsNormParams {
    uint m;
    uint hidden_size;
    float eps;
};

struct QuantMatParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
};

struct QkNormRopeKvParams {
    uint m;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_ctx;
    float eps;
    float rope_theta;
};

struct SdpaDecodeParams {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint seq_len;
    uint num_splits;
    float scale;
};

struct SdpaPrefillParams {
    uint m;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    float scale;
};

struct SwiGluParams {
    uint total_elems;
};

struct LoraParams {
    uint m;
    uint n;
    uint k;
    uint rank;
    float scale;
};

struct ArgmaxStage1Params {
    uint m;
    uint vocab_size;
    uint num_chunks;
};

struct ArgmaxStage2Params {
    uint m;
    uint num_chunks;
};

struct ArgmaxPair {
    uint token_id;
    float value;
};

struct KvZeroParams {
    uint num_layers;
    uint max_ctx;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint end_pos;
};

#endif // OWO_QWEN3_COMMON_H
