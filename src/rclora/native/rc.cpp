#include <cstddef>
#include <cstdint>

// Row-major input [batch, steps, channels], output [batch, steps, 2*channels].
// re + i*im = (cosine + i*sine) * previous + scale * input.
extern "C" void rclora_rc_f32(const float* input, const float* cosine,
                              const float* sine, const float* scale,
                              float* output, std::int64_t batch,
                              std::int64_t steps, std::int64_t channels) noexcept {
    const auto n = static_cast<std::size_t>(channels);
    const auto t = static_cast<std::size_t>(steps);
    for (std::int64_t b = 0; b < batch; ++b) {
        auto* dest = output + b * t * (2 * n);
        const auto* src = input + b * t * n;
        for (std::size_t k = 0; k < n; ++k) {
            dest[k] = scale[k] * src[k];
            dest[n + k] = 0.0f;
        }
        for (std::size_t i = 1; i < t; ++i) {
            const auto* prev = dest;
            dest += 2 * n;
            src += n;
            for (std::size_t k = 0; k < n; ++k) {
                const float re = prev[k];
                const float im = prev[n + k];
                dest[k] = cosine[k] * re - sine[k] * im + scale[k] * src[k];
                dest[n + k] = sine[k] * re + cosine[k] * im;
            }
        }
    }
}
