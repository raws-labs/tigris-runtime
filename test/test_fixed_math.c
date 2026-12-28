/**
 * @file test_fixed_math.c
 * @brief Accuracy of tigris_fixed_math.h, and int8 kernel results that do not
 *        depend on how the C library rounds.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "tigris.h"
#include "tigris_fixed_math.h"
#include "tigris_kernels_s8.h"
#include "tigris_mem.h"
#include "tigris_mem_internal.h"
#include "test_harness.h"
#include "plan_fixture.h"

/* These replace the C library's functions in this executable, about 0.1 % off. */
float expf(float x) { return (float)(exp((double)x) * (1.001 - 0.001 * (double)x)); }
float expm1f(float x) { return (float)(expm1((double)x) * 1.001); }
float tanhf(float x) { return (float)(tanh((double)x) * 0.999); }
float erff(float x) { return (float)(erf((double)x) * 0.999); }
float erfcf(float x) { return (float)(erfc((double)x) * 0.999); }

static void test_accuracy(void)
{
    printf("  test_accuracy...\n");
    double exp_ulp = 0.0, logistic_error = 0.0, tanh_error = 0.0, erf_error = 0.0, erfc_error = 0.0;
    for (int32_t i = -550000; i <= 550000; i++) {
        float x = (float)i * 1.6e-4f;
        if (x >= -64.0f && x <= 0.0f) {
            double want = exp((double)x);
            int exponent;
            (void)frexp(want, &exponent);
            exp_ulp = fmax(exp_ulp, fabs((double)tigris_fixed_exp(x) - want) / ldexp(1.0, exponent - 24));
        }
        logistic_error = fmax(logistic_error, fabs((double)tigris_fixed_logistic(x) - 1.0 / (1.0 + exp(-(double)x))));
        x *= 0.125f;
        tanh_error = fmax(tanh_error, fabs((double)tigris_fixed_tanh(x) - tanh((double)x)));
        erf_error = fmax(erf_error, fabs((double)tigris_fixed_erf(x) - erf((double)x)));
        erfc_error = fmax(erfc_error, fabs((double)tigris_fixed_erfc(x) - erfc((double)x)));
    }
    printf("    exp %.4f ulp; logistic 2^%.1f, tanh 2^%.1f, erf 2^%.1f, erfc 2^%.1f\n", exp_ulp,
           log2(logistic_error), log2(tanh_error), log2(erf_error), log2(erfc_error));
    TEST_ASSERT(exp_ulp < 0.52, "exp within 0.52 ulp");
    TEST_ASSERT(logistic_error < ldexp(1.0, -23), "logistic within 2^-23");
    TEST_ASSERT(tanh_error < ldexp(1.0, -23), "tanh within 2^-23");
    TEST_ASSERT(erf_error < ldexp(1.0, -23), "erf within 2^-23");
    TEST_ASSERT(erfc_error < ldexp(1.0, -23), "erfc within 2^-23");
}

static void test_ends(void)
{
    printf("  test_ends...\n");
    TEST_ASSERT(tigris_fixed_exp(0.0f) == 1.0f && tigris_fixed_exp(-0.0f) == 1.0f, "exp(0)");
    TEST_ASSERT(tigris_fixed_exp(-64.5f) == 0.0f && tigris_fixed_exp(-INFINITY) == 0.0f, "exp underflows to 0");
    TEST_ASSERT(tigris_fixed_logistic(INFINITY) == 1.0f && tigris_fixed_logistic(-INFINITY) == 0.0f, "logistic ends");
    TEST_ASSERT(tigris_fixed_tanh(0.0f) == 0.0f, "tanh(0)");
    TEST_ASSERT(tigris_fixed_tanh(INFINITY) == 1.0f && tigris_fixed_tanh(-INFINITY) == -1.0f, "tanh ends");
    TEST_ASSERT(tigris_fixed_erf(INFINITY) == 1.0f && tigris_fixed_erf(-INFINITY) == -1.0f, "erf ends");
    TEST_ASSERT(tigris_fixed_erfc(INFINITY) == 0.0f && tigris_fixed_erfc(-INFINITY) == 2.0f, "erfc ends");
    TEST_ASSERT(tigris_fixed_erfc(0.0f) == 1.0f, "erfc(0)");
}

/* Runs one int8 operator on all 256 codes. */
static int run_codes(uint8_t type, uint8_t gelu_tanh, float in_scale, float out_scale, int32_t out_zp,
                     int8_t output[256])
{
    tigris_file_header_t header;
    tigris_tensor_t tensors[2];
    tigris_op_t op;
    tigris_stage_t stage;
    int32_t shapes[8] = {0};
    uint16_t indices[PLAN_FIXTURE_POOL(1)];
    tigris_quant_param_t quant[2];
    tigris_plan_t plan;
    tigris_op_attribute_t attribute = {0, TIGRIS_OP_ATTR_GELU_APPROXIMATE, 1, 0};
    memset(quant, 0, sizeof(quant));
    memset(&plan, 0, sizeof(plan));
    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(&op, 0, sizeof(op));
    memset(&stage, 0, sizeof(stage));
    plan_fixture_chain(&plan, &header, tensors, &op, &stage, indices, shapes, 1, 0);
    header.num_quant_params = 2;
    for (uint16_t i = 0; i < 2; i++) {
        tensors[i].size_bytes = 256;
        tensors[i].shape_off = (uint16_t)(i * 4);
        tensors[i].ndim = 4;
        tensors[i].dtype = 3; /* ONNX INT8 */
        tensors[i].quant_param_idx = i;
        shapes[i * 4] = shapes[i * 4 + 1] = shapes[i * 4 + 2] = 1;
        shapes[i * 4 + 3] = 256;
    }
    quant[0].scale = in_scale;
    quant[1].scale = out_scale;
    quant[1].zero_point = out_zp;
    plan.quant_params = quant;
    op.op_type = type;
    op.weight_idx = op.bias_idx = TIGRIS_NO_WEIGHT;
    if (type == TIGRIS_OP_GELU) {
        plan.op_attributes = &attribute;
        plan.op_attribute_data = &gelu_tanh;
        plan.num_op_attributes = 1;
    }

    void *pointers[2];
    uint8_t fast[1024], slow[16];
    tigris_mem_t mem;
    int8_t input[256];
    for (int32_t i = 0; i < 256; i++) input[i] = (int8_t)(i - 128);
    tigris_mem_init(&mem, pointers, 2, fast, sizeof(fast), slow, sizeof(slow));
    tigris_mem_alloc_fast(&mem, 0, 256);
    tigris_mem_alloc_fast(&mem, 1, 256);
    memcpy(pointers[0], input, sizeof(input));
    int result = tigris_dispatch_kernel_s8(&plan, &op, 0, &mem, NULL);
    memcpy(output, pointers[1], 256);
    return result;
}

static double exact(uint8_t type, uint8_t gelu_tanh, double x)
{
    switch (type) {
    case TIGRIS_OP_SIGMOID: return 1.0 / (1.0 + exp(-x));
    case TIGRIS_OP_TANH: return tanh(x);
    case TIGRIS_OP_ERF: return erf(x);
    case TIGRIS_OP_ELU: return x < 0.0 ? expm1(x) : x;
    default: break;
    }
    return gelu_tanh ? 0.5 * x * (1.0 + tanh(sqrt(2.0 / 3.14159265358979323846) * (x + 0.044715 * x * x * x)))
                     : 0.5 * x * erfc(-x / sqrt(2.0));
}

static int8_t quantized(double value, float scale, int32_t zero_point)
{
    double code = round(value / (double)scale) + zero_point;
    return (int8_t)fmax(-128.0, fmin(127.0, code));
}

static void test_kernels_ignore_libm(void)
{
    printf("  test_kernels_ignore_libm...\n");
    static const struct { const char *name; uint8_t type, gelu_tanh; float out_scale; int32_t out_zp; } ops[] = {
        {"Sigmoid", TIGRIS_OP_SIGMOID, 0, 1.0f / 256.0f, -128},
        {"Tanh", TIGRIS_OP_TANH, 0, 1.0f / 128.0f, 0},
        {"Erf", TIGRIS_OP_ERF, 0, 1.0f / 128.0f, 0},
        {"Elu", TIGRIS_OP_ELU, 0, 0.0123f, -40},
        {"Gelu", TIGRIS_OP_GELU, 0, 0.0123f, -100},
        {"Gelu, tanh form", TIGRIS_OP_GELU, 1, 0.0123f, -100},
    };
    static const float in_scales[] = {0.0117f, 0.0313f, 0.0571f, 0.11f};
    for (size_t k = 0; k < sizeof(ops) / sizeof(ops[0]); k++) {
        int wrong = 0;
        for (size_t s = 0; s < sizeof(in_scales) / sizeof(in_scales[0]); s++) {
            int8_t output[256];
            TEST_ASSERT_EQ(run_codes(ops[k].type, ops[k].gelu_tanh, in_scales[s], ops[k].out_scale,
                                     ops[k].out_zp, output), 0, ops[k].name);
            for (int32_t i = 0; i < 256; i++)
                wrong += output[i] != quantized(exact(ops[k].type, ops[k].gelu_tanh,
                                                      (double)in_scales[s] * (i - 128)),
                                                ops[k].out_scale, ops[k].out_zp);
        }
        TEST_ASSERT_EQ(wrong, 0, ops[k].name);
    }

    /* An output zero point other than -128 takes the float Softmax. */
    int8_t output[256];
    double sum = 0.0;
    int wrong = 0;
    TEST_ASSERT_EQ(run_codes(TIGRIS_OP_SOFTMAX, 0, 0.11f, 0.0005f, -127, output), 0, "Softmax");
    for (int32_t i = 0; i < 256; i++) sum += exp((double)0.11f * (i - 255));
    for (int32_t i = 0; i < 256; i++)
        wrong += output[i] != quantized(exp((double)0.11f * (i - 255)) / sum, 0.0005f, -127);
    TEST_ASSERT_EQ(wrong, 0, "Softmax");
}

int main(void)
{
    test_accuracy();
    test_ends();
    test_kernels_ignore_libm();
    return test_report();
}
