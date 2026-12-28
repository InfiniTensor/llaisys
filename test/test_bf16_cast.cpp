#include "../src/utils/types.hpp"

#include <cassert>
#include <cstring>

static uint16_t to_bf16(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return llaisys::utils::cast<llaisys::bf16_t>(value)._v;
}

int main() {
    // Very small and very large payloads used to round to infinity or zero.
    for (uint32_t bits : {0x7f800001u, 0x7fffffffu, 0xff800001u, 0xffffffffu}) {
        const uint16_t result = to_bf16(bits);
        assert((result & 0x7fc0u) == 0x7fc0u);
        assert((result >> 15) == (bits >> 31));
    }

    assert(to_bf16(0x7f800000u) == 0x7f80u);
    assert(to_bf16(0xff800000u) == 0xff80u);
    assert(to_bf16(0x80000000u) == 0x8000u);
    // Halfway cases still round to the even neighbor.
    assert(to_bf16(0x3f808000u) == 0x3f80u);
    assert(to_bf16(0x3f818000u) == 0x3f82u);
}
