#include <wasm_simd128.h>

/* LLVM wasm32 SIMD128 Kernel for Universal-Cognitive-Bus v1.0.0:
 * `ucb_casimir_simd128_norm(steps)`: Vectorized 4-lane SO(3)-gauge-invariant Casimir energy norm
 * and keyed orthogonal Givens inner-product conservation check.
 */
__attribute__((export_name("ucb_casimir_simd128_check")))
float ucb_casimir_simd128_check(int steps) {
    v128_t u = wasm_f32x4_make(0.60f, -0.80f, 0.48f, -0.64f);
    v128_t c = wasm_f32x4_splat(0.8f);
    v128_t s = wasm_f32x4_splat(0.6f);
    v128_t max_drift = wasm_f32x4_splat(0.0f);
    for (int i = 0; i < steps; ++i) {
        v128_t shuf = wasm_i32x4_shuffle(u, u, 1, 0, 3, 2);
        v128_t signs = wasm_f32x4_make(-1.0f, 1.0f, -1.0f, 1.0f);
        v128_t rot = wasm_f32x4_add(wasm_f32x4_mul(c, u), wasm_f32x4_mul(wasm_f32x4_mul(s, signs), shuf));
        v128_t e0 = wasm_f32x4_mul(u, u);
        v128_t e1 = wasm_f32x4_mul(rot, rot);
        v128_t sum0 = wasm_f32x4_add(e0, wasm_i32x4_shuffle(e0, e0, 1, 0, 3, 2));
        v128_t sum1 = wasm_f32x4_add(e1, wasm_i32x4_shuffle(e1, e1, 1, 0, 3, 2));
        v128_t diff = wasm_f32x4_abs(wasm_f32x4_sub(sum0, sum1));
        max_drift = wasm_f32x4_pmax(max_drift, diff);
        u = rot;
    }
    return wasm_f32x4_extract_lane(max_drift, 0) + wasm_f32x4_extract_lane(max_drift, 2);
}
