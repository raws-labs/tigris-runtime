/**
 * @file tigris_fixed_math.h
 * @brief exp, logistic, tanh, erfc and erf for the int8 kernels, in integer
 *        arithmetic.
 *
 * C libraries round these functions differently, and an int8 result close to a
 * rounding boundary then differs between platforms. These give the same bits
 * with every C library, FPU and compiler. Absolute errors are below 2^-23.
 */

#ifndef TIGRIS_FIXED_MATH_H
#define TIGRIS_FIXED_MATH_H

#include <stdint.h>

/* 1.0 in Q61 and in Q62. */
#define TIGRIS_FIXED_ONE_Q61 ((uint64_t)1u << 61)
#define TIGRIS_FIXED_ONE_Q62 ((uint64_t)1u << 62)

/** x in Q48, cut off, for x from 0 to 64. Two 32-bit conversions, because the
 * compiler's 64-bit one computes in software doubles. */
static inline uint64_t tigris_fixed_q48(float x)
{
    float q25 = x * 33554432.0f;
    uint32_t high = (uint32_t)q25;
    float rest = (q25 - (float)high) * 8388608.0f;
    return ((uint64_t)high << 23) + (uint32_t)rest;
}

/** exp(-x) for x in Q48 below 2^55, as the returned Q62 value in [1, 2]
 * times 2^-*halvings. */
static inline uint64_t tigris_fixed_exp_minus(uint64_t x, uint32_t *halvings)
{
    /* 1/k! in Q31 for k = 1 to 11. */
    static const uint32_t inverse_factorial[11] = {
        2147483648u, 1073741824u, 357913941u, 89478485u, 17895697u, 2982616u,
        426088u, 53261u, 5918u, 592u, 54u
    };
    const uint64_t ln2 = 195103586505167u;     /* Q48 */
    const uint32_t inverse_ln2 = 1549082004u;  /* Q30 */
    /* x = n ln 2 - r with r in [0, ln 2); the product is at most one short. */
    uint32_t n = (uint32_t)(((uint64_t)(uint32_t)(x >> 28) * inverse_ln2) >> 50);
    uint64_t multiple = (uint64_t)n * ln2;
    while (multiple < x) {
        multiple += ln2;
        n++;
    }
    /* r and every partial sum stay below 1.5 in Q31 and 0.7 in Q32, so each
     * step is one 32 by 32 bit multiplication. */
    uint32_t r = (uint32_t)((multiple - x) >> 16); /* Q32 */
    uint32_t sum = inverse_factorial[10];
    for (uint32_t k = 10u; k > 0u; k--) {
        sum = inverse_factorial[k - 1u] + (uint32_t)(((uint64_t)sum * r) >> 32);
    }
    *halvings = n;
    return TIGRIS_FIXED_ONE_Q62 + (((uint64_t)sum * r) >> 1);
}

/** exp(x) for x <= 0, within 0.52 units in the last place; 0 below -64. */
static inline float tigris_fixed_exp(float x)
{
    float value = 0.0f;
    if (x >= -64.0f) {
        uint32_t halvings;
        uint32_t q30 = (uint32_t)(tigris_fixed_exp_minus(tigris_fixed_q48(-x), &halvings) >> 32);
        value = (float)q30 * (1.0f / 1073741824.0f);
        while (halvings >= 16u) {
            value *= 1.0f / 65536.0f;
            halvings -= 16u;
        }
        uint32_t scale = (uint32_t)65536u >> halvings;
        value *= (float)scale * (1.0f / 65536.0f);
    }
    return value;
}

/** 1 / (1 + exp(-x)). */
static inline float tigris_fixed_logistic(float x)
{
    float e = tigris_fixed_exp((x < 0.0f) ? x : -x);
    return ((x < 0.0f) ? e : 1.0f) / (1.0f + e);
}

/** tanh(x). */
static inline float tigris_fixed_tanh(float x)
{
    float magnitude = (x < 0.0f) ? -x : x;
    float value = 1.0f;
    if (magnitude < 10.0f) {
        /* (1 - e) / (1 + e) with e = exp(-2 |x|). */
        uint32_t halvings;
        uint64_t e = tigris_fixed_exp_minus(tigris_fixed_q48(2.0f * magnitude), &halvings);
        e >>= halvings;
        uint32_t numerator = (uint32_t)((TIGRIS_FIXED_ONE_Q62 - e) >> 31);
        uint32_t denominator = (uint32_t)((TIGRIS_FIXED_ONE_Q62 + e) >> 32);
        value = ((float)numerator / (float)denominator) * 0.5f;
    }
    return (x < 0.0f) ? -value : value;
}

/** erfc(x) for x >= 0, in Q61; 0 from 4 on. */
static inline uint64_t tigris_fixed_erfc_q61(float x)
{
    /* exp(x^2) erfc(x) as a polynomial in x / 2 - 1, Q30: a degree 18 fit at
     * the Chebyshev nodes of [0, 4]. */
    static const int32_t coefficients[19] = {
        274229019, -229343658, 179541461, -132805730, 93470993, -62937878, 40716541,
        -25377131, 15303746, -9036171, 5142335, -2620651, 1399183, -1079805, 567267,
        29184, -19968, -148049, 71359
    };
    uint64_t value = 0u;
    if (x < 4.0f) {
        float scaled = x * 536870912.0f;
        uint32_t q29 = (uint32_t)scaled;
        int64_t t = ((int64_t)q29 * 2) - 2147483648LL; /* Q31 */
        int64_t sum = coefficients[18];
        for (uint32_t k = 18u; k > 0u; k--) {
            sum = coefficients[k - 1u] + ((sum * t) / 2147483648LL);
        }
        uint32_t halvings;
        uint64_t e = tigris_fixed_exp_minus(((uint64_t)q29 * q29) >> 10, &halvings) >> 31;
        value = (e >> halvings) * (uint64_t)sum;
        if (value > TIGRIS_FIXED_ONE_Q61) {
            value = TIGRIS_FIXED_ONE_Q61;
        }
    }
    return value;
}

/** erfc(x). */
static inline float tigris_fixed_erfc(float x)
{
    uint64_t value = tigris_fixed_erfc_q61((x < 0.0f) ? -x : x);
    if (x < 0.0f) {
        value = TIGRIS_FIXED_ONE_Q62 - value;
    }
    uint32_t q30 = (uint32_t)(value >> 31);
    return (float)q30 * (1.0f / 1073741824.0f);
}

/** erf(x). */
static inline float tigris_fixed_erf(float x)
{
    uint64_t rest = tigris_fixed_erfc_q61((x < 0.0f) ? -x : x);
    uint32_t q31 = (uint32_t)((TIGRIS_FIXED_ONE_Q61 - rest) >> 30);
    float value = (float)q31 * (1.0f / 2147483648.0f);
    return (x < 0.0f) ? -value : value;
}

#endif /* TIGRIS_FIXED_MATH_H */
