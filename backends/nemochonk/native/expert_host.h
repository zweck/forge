#pragma once
#include <cstdint>
struct ExpertPair {
    const uint8_t *w1, *s1, *w2, *s2;
};
extern "C" void ink_init_expert_lut();
extern "C" void ink_host_experts(const ExpertPair *weights, const uint16_t *low, unsigned pairs,
                                 float *out, uint16_t *out_bf);
