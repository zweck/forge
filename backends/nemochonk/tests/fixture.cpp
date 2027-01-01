// Deterministic projections for full graph tests on machines without weights.
// Every layer executes. The scripted vocabulary head isolates the decoder.
#include <cmath>
#include <cstddef>
#include <cstdint>
static unsigned script[64], fallback[64], length, cursor;
extern "C" void ink_reset() { cursor = 0; }
extern "C" int ink_bind(size_t, const uint8_t *, const uint8_t *, size_t,
                        size_t, unsigned) {
  return 0;
}
extern "C" void ink_script(const unsigned *p, unsigned n) {
  cursor = 0;
  length = n > 64 ? 64 : n;
  for (unsigned i = 0; i < length; i++) {
    script[i] = p[i];
    fallback[i] = UINT32_MAX;
  }
}
extern "C" void ink_script_pair(const unsigned *p, const unsigned *fb,
                                unsigned n) {
  cursor = 0;
  length = n > 64 ? 64 : n;
  for (unsigned i = 0; i < length; i++) {
    script[i] = p[i];
    fallback[i] = fb[i];
  }
}
extern "C" uint64_t ink_read(size_t id, size_t row, float *out, size_t n) {
  auto field = id % 2048;
  for (size_t i = 0; i < n; i++) {
    if (id == 147456)
      out[i] = (int((i * 7 + row) % 97) - 48) / 64.f;
    else if (field >= 8 && field <= 10)
      out[i] = .25f;
    else if (n == 3 || n == 24 || n == 512)
      out[i] = 0;
    else
      out[i] = 1;
  }
  return 1;
}
extern "C" uint64_t ink_mv(size_t id, const float *x, size_t n, float *y,
                           size_t m) {
  if (id == 147459) {
    if (cursor >= length)
      return 0;
    auto selected = script[cursor];
    auto alt = fallback[cursor];
    cursor++;
    for (size_t i = 0; i < m; i++) {
      if (selected == 999)
        y[i] = NAN;
      else if (i == selected)
        y[i] = 10.f;
      else if (i == alt)
        y[i] = 8.f;
      else
        y[i] = x[i % n] * .001f;
    }
  } else {
    for (size_t i = 0; i < m; i++)
      y[i] = x[(id + i) % n] * .125f;
  }
  return 1;
}
