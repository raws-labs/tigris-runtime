/**
 * @file tigris_kernels.c
 * @brief Reference float32 kernels + dispatch.
 *
 * Data layout: NHWC, float32. Also defines the operand resolution, geometry
 * and dtype-generic kernels the int8 kernels share, declared in
 * tigris_binary_operands.h and tigris_kernel_window.h.
 * Weight/bias accessed via tigris_op_weight() / tigris_op_bias().
 */

#include "tigris_kernels.h"

#include "tigris_iface_internal.h"
#include "tigris_kernel_window.h"
#include "tigris_band.h"
#include "tigris_binary_operands.h"
#include "tigris_op_config.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef TIGRIS_COUNT_KERNEL_ROWS
/* Test-only instrumentation: total output rows computed across all kernel
 * dispatches. Incremented by mem->tile.out_h per tiled dispatch so a test can
 * compare the line-buffered roll (new rows only) against the recompute path
 * (full back-propagated range every tile). Never compiled into shipping code. */
unsigned long g_tigris_kernel_rows = 0;
#endif

/* Helpers */

/* The element counts and row offsets below are declared in
 * tigris_kernel_window.h, shared with the int8 kernels. */
uint32_t tigris_tensor_numel(const tigris_plan_t *plan, uint16_t tidx)
{
    const tigris_tensor_t *t = &plan->tensors[tidx];
    const int32_t *shape = tigris_tensor_shape(plan, t);
    uint32_t n = 1;
    for (uint8_t i = 0; i < t->ndim; i++)
        n *= (uint32_t)shape[i];
    return n;
}

uint32_t tigris_tile_numel(const tigris_plan_t *plan, uint16_t tidx, const tigris_mem_t *mem)
{
    if (!mem->tile.active)
        return tigris_tensor_numel(plan, tidx);
    const tigris_tensor_t *t = &plan->tensors[tidx];
    const int32_t *shape = tigris_tensor_shape(plan, t);
    /* Only the selected independent axis shrinks inside a packed band. */
    if (mem->tile.row_tiled) {
        uint8_t axis = tigris_band_axis(plan, t, mem->tile.row_tiled);
        return tigris_tensor_numel(plan, tidx) / (uint32_t)shape[axis] *
               (uint32_t)mem->tile.out_h;
    }
    /* Serialized activations are NHWC or NLC. */
    uint32_t width = t->ndim == 4 ? (uint32_t)mem->tile.out_w : 1u;
    return (uint32_t)shape[0] * (uint32_t)mem->tile.out_h *
           width * (uint32_t)shape[t->ndim - 1];
}

uint32_t tigris_tile_row_elems(const tigris_plan_t *plan, uint16_t tidx,
                               const tigris_mem_t *mem)
{
    const tigris_tensor_t *t = &plan->tensors[tidx];
    const int32_t *shape = tigris_tensor_shape(plan, t);
    uint32_t width = t->ndim == 4 ? (uint32_t)mem->tile.out_w : 1u;
    return width * (uint32_t)shape[t->ndim - 1];
}

void tigris_pointwise_row_offsets(const tigris_plan_t *plan, uint16_t tidx,
                                  const tigris_mem_t *mem, size_t *in_offset, size_t *out_offset)
{
    *in_offset = 0u;
    *out_offset = 0u;
    if (mem->tile.active) {
        uint32_t row_elems = tigris_tile_row_elems(plan, tidx, mem);
        *in_offset = (size_t)mem->tile.in_row_start * row_elems;
        *out_offset = (size_t)mem->tile.out_row_start * row_elems;
    }
}

/** True when two tensor descriptors have the same logical shape. */
static int tensor_shapes_equal(
    const tigris_plan_t *plan,
    const tigris_tensor_t *a,
    const tigris_tensor_t *b)
{
    if (a->ndim != b->ndim)
        return 0;
    if (a->ndim == 0)
        return 1;

    const int32_t *a_shape = tigris_tensor_shape(plan, a);
    const int32_t *b_shape = tigris_tensor_shape(plan, b);
    for (uint8_t i = 0; i < a->ndim; i++) {
        if (a_shape[i] != b_shape[i])
            return 0;
    }
    return 1;
}

/** Validate that a tensor's shape describes exactly its float32 byte size. */
static int tensor_is_f32(const tigris_plan_t *plan, const tigris_tensor_t *t)
{
    /* ONNX TensorProto.DataType.FLOAT == 1. */
    if (!plan || !t || t->dtype != 1)
        return 0;

    uint64_t numel = 1;
    if (t->ndim > 0) {
        const int32_t *shape = tigris_tensor_shape(plan, t);
        if (!shape)
            return 0;
        for (uint8_t i = 0; i < t->ndim; i++) {
            if (shape[i] <= 0)
                return 0;
            numel *= (uint32_t)shape[i];
            if (numel > UINT32_MAX / sizeof(float))
                return 0;
        }
    }
    return (uint32_t)(numel * sizeof(float)) == t->size_bytes;
}

/** Load float32 weight data without assuming the packed blob is aligned. */
static float load_weight_f32(const uint8_t *data, uint32_t index)
{
    float value;
    memcpy(&value, data + (size_t)index * sizeof(value), sizeof(value));
    return value;
}

/** Apply fused activation (float). */
static inline float apply_fused_act_f32(float v, uint8_t fused_act)
{
    if (fused_act == TIGRIS_ACT_RELU)  return v > 0.f ? v : 0.f;
    if (fused_act == TIGRIS_ACT_RELU6) { v = v > 0.f ? v : 0.f; return v < 6.f ? v : 6.f; }
    return v;
}

/** Shift a pointwise (height-preserving) kernel's input/output base pointers
 * to the current sub-range: X by in_row_start rows, Y by out_row_start rows.
 * No-op when tiling is inactive (both offsets are then 0). */
static void apply_pointwise_row_offset_f32(
    const tigris_plan_t *plan, uint16_t tidx, const tigris_mem_t *mem,
    const float **x, float **y)
{
    size_t in_offset, out_offset;
    tigris_pointwise_row_offsets(plan, tidx, mem, &in_offset, &out_offset);
    *x += in_offset;
    *y += out_offset;
}

/** Input and output of a single-input pointwise kernel, shifted to the
 * current sub-range. Returns the tile's element count. */
static uint32_t pointwise_f32_begin(
    const tigris_plan_t *plan, const tigris_op_t *op, const tigris_mem_t *mem,
    const float **x, float **y)
{
    const uint16_t input = tigris_op_inputs(plan, op)[0];
    *x = (const float *)tigris_mem_tensor_ptr(mem, input);
    *y = (float *)tigris_mem_tensor_ptr(mem, tigris_op_outputs(plan, op)[0]);
    uint32_t n = tigris_tile_numel(plan, input, mem);
    apply_pointwise_row_offset_f32(plan, input, mem, x, y);
    return n;
}

/* Declared in tigris_kernel_window.h, shared with the int8 kernels. */
int tigris_float_attribute(const tigris_plan_t *plan, uint16_t op_index,
                           uint8_t type, float *value)
{
    uint8_t length = 0;
    const uint8_t *raw = tigris_op_attribute_data(plan, op_index, type, &length);
    if (!raw) return 0;
    if (length != sizeof(*value)) return -1;
    memcpy(value, raw, sizeof(*value));
    return 1;
}

/* Declared in tigris_kernel_window.h, shared with the int8 kernels. */
int tigris_hard_sigmoid_params(const tigris_plan_t *plan, uint16_t op_index,
                               float params[2])
{
    uint8_t length = 0;
    const uint8_t *raw = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_HARD_SIGMOID, &length);
    if (!raw || length != 2u * sizeof(float)) return -1;
    memcpy(params, raw, 2u * sizeof(float));
    return 0;
}

/* Kernels */

static int kern_conv2d(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    const float *W = (const float *)tigris_op_weight(plan, op);
    const float *B = (const float *)tigris_op_bias(plan, op);

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, IC = w.in_c;
    int OH = w.out_h, OW = w.out_w, OC = w.out_c;
    int KH = w.kernel_h, KW = w.kernel_w, SH = w.stride_h, SW = w.stride_w;
    int PT = w.pad_top, PL = w.pad_left, DH = w.dilation_h, DW = w.dilation_w;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;

    /* Weight layout: [OC, KH, KW, IC] (OHWI) */
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int oh_g = oh + out_row_start;
            int base_h = oh_g * SH - PT - in_row_start;
            int kh0, kh1;
            tap_range(base_h, IH, KH, DH, &kh0, &kh1);
            for (int ow = 0; ow < OW; ow++) {
                int base_w = ow * SW - PL;
                int kw0, kw1;
                tap_range(base_w, IW, KW, DW, &kw0, &kw1);
                for (int oc = 0; oc < OC; oc++) {
                    /* The bias follows the sum, as in TFLite's reference kernels. */
                    float sum = 0.0f;
                    for (int kh = kh0; kh < kh1; kh++) {
                        int ih = base_h + kh * DH;
                        for (int kw = kw0; kw < kw1; kw++) {
                            int iw = base_w + kw * DW;
                            for (int ic = 0; ic < IC; ic++) {
                                float x_val = X[((n * IH + ih) * IW + iw) * IC + ic];
                                float w_val = W[((oc * KH + kh) * KW + kw) * IC + ic];
                                sum += x_val * w_val;
                            }
                        }
                    }
                    Y[((n * OH + oh_g) * OW + ow) * OC + oc] = apply_fused_act_f32(B ? sum + B[oc] : sum, op->fused_act);
                }
            }
        }
    }
    return 0;
}

/** ConvTranspose (transposed convolution) via input-gather.
 * Untiled: runs as a whole standalone stage. group == 1 and dilation == 1
 * are the only supported configuration in scope; output shape (including
 * output_padding) is already resolved by the compiler into y_shape.
 *
 * For each output pixel, gather from the input positions that scattered
 * into it under the forward strided-transpose relation
 * (oh = ih*SH - PT + kh, ow = iw*SW - PL + kw), inverted to solve for
 * kh/kw given oh/ow/ih/iw. tap_range gives the input rows and columns whose
 * tap lies inside the kernel.
 */
static int kern_conv_transpose(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    const float *W = (const float *)tigris_op_weight(plan, op);
    const float *B = (const float *)tigris_op_bias(plan, op);

    /* Under a tile the executor folds the tile's offset into the pads
     * (PT_eff = oh0 + PT - ih0*SH), so the gather runs in tile coordinates.
     * No line-buffered chain runs it, so it has no row starts. */
    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, IC = w.in_c;
    int OH = w.out_h, OW = w.out_w, OC = w.out_c;
    int KH = w.kernel_h, KW = w.kernel_w, SH = w.stride_h, SW = w.stride_w;
    int PT = w.pad_top, PL = w.pad_left;

    /* Weight layout: [OC, KH, KW, IC] (OHWI). The contributions are summed
     * in TFLite's scatter order, by input row, column and channel ascending,
     * and the bias added last, so float results match its reference. */
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int ih0, ih1;
            tap_range(KH - 1 - PT - oh, KH, IH, SH, &ih0, &ih1);
            for (int ow = 0; ow < OW; ow++) {
                int iw0, iw1;
                tap_range(KW - 1 - PL - ow, KW, IW, SW, &iw0, &iw1);
                for (int oc = 0; oc < OC; oc++) {
                    float sum = 0.0f;
                    for (int ih = ih0; ih < ih1; ih++) {
                        int kh = oh + PT - ih * SH;
                        for (int iw = iw0; iw < iw1; iw++) {
                            int kw = ow + PL - iw * SW;
                            for (int ic = 0; ic < IC; ic++) {
                                float x_val = X[((n * IH + ih) * IW + iw) * IC + ic];
                                float w_val = W[((oc * KH + kh) * KW + kw) * IC + ic];
                                sum += x_val * w_val;
                            }
                        }
                    }
                    if (B)
                        sum += B[oc];
                    Y[((n * OH + oh) * OW + ow) * OC + oc] = apply_fused_act_f32(sum, op->fused_act);
                }
            }
        }
    }
    return 0;
}

static int kern_depthwise_conv2d(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    const float *W = (const float *)tigris_op_weight(plan, op);
    const float *B = (const float *)tigris_op_bias(plan, op);

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, C = w.in_c;
    int OH = w.out_h, OW = w.out_w, OC = w.out_c;
    int M = OC / C;
    int KH = w.kernel_h, KW = w.kernel_w, SH = w.stride_h, SW = w.stride_w;
    int PT = w.pad_top, PL = w.pad_left, DH = w.dilation_h, DW = w.dilation_w;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;
    /* Element distance between adjacent taps along the input and weight. */
    int x_step_h = DH * IW * C, x_step_w = DW * C, w_step_h = KW * OC;

    /* Depthwise: group == C, each input channel convolved independently by
     * M filters; output channel oc reads input channel oc / M.
     * Weight layout: [KH, KW, OC] (HWC) */
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int oh_g = oh + out_row_start;
            int base_h = oh_g * SH - PT - in_row_start;
            int kh0, kh1;
            tap_range(base_h, IH, KH, DH, &kh0, &kh1);
            int taps_h = kh1 - kh0;
            for (int ow = 0; ow < OW; ow++) {
                int base_w = ow * SW - PL;
                int kw0, kw1;
                tap_range(base_w, IW, KW, DW, &kw0, &kw1);
                int taps_w = kw1 - kw0;
                /* Element indices of the first tap and of the output pixel. */
                int x_first = ((n * IH + base_h + kh0 * DH) * IW + base_w + kw0 * DW) * C;
                int w_first = (kh0 * KW + kw0) * OC;
                int y_pixel = ((n * OH + oh_g) * OW + ow) * OC;
                for (int oc = 0; oc < OC; oc++) {
                    /* The bias follows the sum, as in TFLite's reference kernels. */
                    float sum = 0.0f;
                    int x_row = x_first + oc / M;
                    int w_row = w_first + oc;
                    for (int th = 0; th < taps_h; th++) {
                        int xi = x_row;
                        int wi = w_row;
                        for (int tw = 0; tw < taps_w; tw++) {
                            sum += X[xi] * W[wi];
                            xi += x_step_w;
                            wi += OC;
                        }
                        x_row += x_step_h;
                        w_row += w_step_h;
                    }
                    Y[y_pixel + oc] = apply_fused_act_f32(B ? sum + B[oc] : sum, op->fused_act);
                }
            }
        }
    }
    return 0;
}

static int kern_relu(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = X[i] > 0.0f ? X[i] : 0.0f;
    return 0;
}

static int kern_relu6(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++) {
        float v = X[i] > 0.0f ? X[i] : 0.0f;
        Y[i] = v < 6.0f ? v : 6.0f;
    }
    return 0;
}

/* TFLite's reference logistic: exp(x) below -9 and 1 above the cutoff where
 * the float result rounds to 1. */
static float logistic_f32(float x)
{
    if (x > 16.619047164916992188f) return 1.0f;
    if (x < -9.0f) return expf(x);
    return 1.0f / (1.0f + expf(-x));
}

static int kern_sigmoid(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = logistic_f32(X[i]);
    return 0;
}

static float elementwise_round(float value)
{
    float base = floorf(value);
    float fraction = value - base;
    if (fraction < 0.5f) return base;
    if (fraction > 0.5f) return base + 1.0f;
    return fmodf(base, 2.0f) == 0.0f ? base : base + 1.0f;
}

static int kern_elementwise_unary_f32(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *input = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float *output = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    uint32_t count = tigris_tile_numel(plan, ins[0], mem);
    if (!input || !output) return -1;
    apply_pointwise_row_offset_f32(plan, ins[0], mem, &input, &output);
    for (uint32_t i = 0; i < count; i++) {
        float value = input[i];
        switch (op->op_type) {
        case TIGRIS_OP_ABS: value = fabsf(value); break;
        case TIGRIS_OP_RSQRT: value = 1.0f / sqrtf(value); break;
        case TIGRIS_OP_NEG: value = -value; break;
        case TIGRIS_OP_EXP: value = expf(value); break;
        case TIGRIS_OP_LOG: value = logf(value); break;
        case TIGRIS_OP_SQRT: value = sqrtf(value); break;
        case TIGRIS_OP_SQUARE: value *= value; break;
        case TIGRIS_OP_FLOOR: value = floorf(value); break;
        case TIGRIS_OP_CEIL: value = ceilf(value); break;
        case TIGRIS_OP_ROUND: value = elementwise_round(value); break;
        case TIGRIS_OP_SIN: value = sinf(value); break;
        case TIGRIS_OP_COS: value = cosf(value); break;
        default: return -1;
        }
        output[i] = value;
    }
    return 0;
}

static int kern_activation_f32(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t input_index = tigris_op_inputs(plan, op)[0];
    const uint16_t output_index = tigris_op_outputs(plan, op)[0];
    const float *input = (const float *)tigris_mem_tensor_ptr(mem, input_index);
    float *output = (float *)tigris_mem_tensor_ptr(mem, output_index);
    if (!input || !output) return -1;
    float alpha = 0.01f;
    if (op->op_type == TIGRIS_OP_LEAKY_RELU &&
        (tigris_float_attribute(plan, op_index, TIGRIS_OP_ATTR_ALPHA, &alpha) < 0 ||
         !isfinite(alpha))) return -1;
    uint32_t count = tigris_tile_numel(plan, input_index, mem);
    apply_pointwise_row_offset_f32(plan, input_index, mem, &input, &output);
    for (uint32_t i = 0; i < count; i++) {
        float value = input[i];
        output[i] = op->op_type == TIGRIS_OP_ELU
            ? (value < 0.0f ? expm1f(value) : value)
            : (value > 0.0f ? value : value * alpha);
    }
    return 0;
}

static int kern_normalization_f32(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t input_index = tigris_op_inputs(plan, op)[0];
    const uint16_t output_index = tigris_op_outputs(plan, op)[0];
    const tigris_tensor_t *tensor = &plan->tensors[input_index];
    const tigris_tensor_t *result = &plan->tensors[output_index];
    if (tensor->ndim == 0u || !tensor_is_f32(plan, tensor) ||
        !tensor_is_f32(plan, result) || !tensor_shapes_equal(plan, tensor, result)) return -1;
    const int32_t *shape = tigris_tensor_shape(plan, tensor);
    int32_t width = shape[tensor->ndim - 1u];
    uint32_t count = tigris_tile_numel(plan, input_index, mem);
    if (width <= 0 || count % (uint32_t)width != 0u) return -1;
    const float *input = (const float *)tigris_mem_tensor_ptr(mem, input_index);
    float *output = (float *)tigris_mem_tensor_ptr(mem, output_index);
    if (!input || !output) return -1;
    float epsilon = 1.0e-6f;
    if (op->op_type == TIGRIS_OP_L2_NORMALIZATION &&
        (tigris_float_attribute(plan, op_index, TIGRIS_OP_ATTR_EPSILON, &epsilon) < 0 ||
         !isfinite(epsilon) || epsilon < 0.0f)) return -1;
    apply_pointwise_row_offset_f32(plan, input_index, mem, &input, &output);
    for (uint32_t row = 0; row < count / (uint32_t)width; row++) {
        const float *x = input + (size_t)row * (size_t)width;
        float *y = output + (size_t)row * (size_t)width;
        float maximum = -FLT_MAX;
        if (op->op_type == TIGRIS_OP_LOG_SOFTMAX) {
            for (int32_t c = 0; c < width; c++)
                if (x[c] > maximum) maximum = x[c];
        }
        float sum = 0.0f;
        for (int32_t c = 0; c < width; c++)
            sum += op->op_type == TIGRIS_OP_LOG_SOFTMAX ? expf(x[c] - maximum) : x[c] * x[c];
        if (op->op_type == TIGRIS_OP_LOG_SOFTMAX) {
            float log_sum = logf(sum);
            for (int32_t c = 0; c < width; c++) y[c] = x[c] - maximum - log_sum;
        } else {
            float norm = sqrtf(sum);
            if (norm < epsilon) norm = epsilon;
            for (int32_t c = 0; c < width; c++) y[c] = norm == 0.0f ? 0.0f : x[c] / norm;
        }
    }
    return 0;
}

/* HardSwish: x * relu6(x + 3) / 6. */
static int kern_hardswish(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++) {
        float gate = X[i] + 3.0f;
        if (gate < 0.0f) gate = 0.0f;
        if (gate > 6.0f) gate = 6.0f;
        Y[i] = X[i] * gate / 6.0f;
    }
    return 0;
}

static int kern_hard_sigmoid(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    float params[2];
    if (tigris_hard_sigmoid_params(plan, op_index, params) < 0) return -1;
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = tigris_hard_sigmoid(X[i], params);
    return 0;
}

static int kern_gelu(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    uint8_t len = 0u;
    const uint8_t *mode = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_GELU_APPROXIMATE, &len);
    if (mode == NULL || len != 1u) return -1;
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = tigris_gelu(X[i], mode[0], tanhf, erfcf);
    return 0;
}

static int kern_erf(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = erff(X[i]);
    return 0;
}

/**
 * Layer normalization over the final stored dimension.
 *
 * The normalizer places the operand in the layout whose last stored axis is
 * the one the model normalizes, so the kernel always walks the trailing axis
 * and a height tile holds whole normalization rows, exactly as for Softmax.
 * Scale is the operator's weight and bias its optional bias, both indexed by
 * position along that axis.
 */
static int kern_layer_norm(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    if (!X || !Y)
        return -1;

    const tigris_tensor_t *in = &plan->tensors[ins[0]];
    const int32_t *shape = tigris_tensor_shape(plan, in);
    if (in->ndim == 0u)
        return -1;
    int32_t width = shape[in->ndim - 1u];
    if (width <= 0)
        return -1;

    uint32_t n = tigris_tile_numel(plan, ins[0], mem);
    apply_pointwise_row_offset_f32(plan, ins[0], mem, &X, &Y);
    if (n % (uint32_t)width != 0u)
        return -1;
    uint32_t rows = n / (uint32_t)width;

    const float *scale = (const float *)tigris_op_weight(plan, op);
    const float *bias = (const float *)tigris_op_bias(plan, op);
    if (!scale)
        return -1;

    float epsilon;
    if (tigris_float_attribute(plan, op_index, TIGRIS_OP_ATTR_EPSILON, &epsilon) != 1)
        return -1;

    for (uint32_t r = 0; r < rows; r++) {
        const float *row = X + (size_t)r * (size_t)width;
        float *out_row = Y + (size_t)r * (size_t)width;
        float sum = 0.0f;
        for (int32_t c = 0; c < width; c++)
            sum += row[c];
        float mean = sum / (float)width;
        float sq = 0.0f;
        for (int32_t c = 0; c < width; c++) {
            float d = row[c] - mean;
            sq += d * d;
        }
        float inv = 1.0f / sqrtf(sq / (float)width + epsilon);
        for (int32_t c = 0; c < width; c++) {
            float norm = (row[c] - mean) * inv;
            out_row[c] = norm * scale[c] + (bias ? bias[c] : 0.0f);
        }
    }
    return 0;
}

static int kern_tanh(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const float *X;
    float *Y;
    uint32_t n = pointwise_f32_begin(plan, op, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = tanhf(X[i]);
    return 0;
}

/* Softmax over the final dimension.  Supported plans use ONNX's default
 * final-axis form; Softmax is deliberately not tileable. */
static int kern_softmax(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    if (!plan || !op || !mem || op->num_inputs != 1 || op->num_outputs != 1)
        return -1;

    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const tigris_tensor_t *x_tensor = &plan->tensors[ins[0]];
    const tigris_tensor_t *y_tensor = &plan->tensors[outs[0]];
    if (!tensor_is_f32(plan, x_tensor) || !tensor_is_f32(plan, y_tensor) ||
        !tensor_shapes_equal(plan, x_tensor, y_tensor) || x_tensor->ndim == 0)
        return -1;

    const int32_t *shape = tigris_tensor_shape(plan, x_tensor);
    const uint32_t classes = (uint32_t)shape[x_tensor->ndim - 1];
    /* Normalization runs along the final stored dimension while a tile cuts
     * stored axis 1, so a tile always holds whole rows and needs nothing from
     * its neighbors. tigris_tile_numel counts in those same terms. */
    const uint32_t count = tigris_tile_numel(plan, ins[0], mem);
    if (classes == 0 || count % classes != 0)
        return -1;

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    if (!X || !Y)
        return -1;
    apply_pointwise_row_offset_f32(plan, ins[0], mem, &X, &Y);

    for (uint32_t row = 0; row < count / classes; row++) {
        const float *x = X + (size_t)row * classes;
        float *y = Y + (size_t)row * classes;
        float maximum = x[0];
        for (uint32_t c = 1; c < classes; c++)
            if (x[c] > maximum) maximum = x[c];

        /* Keep each exponential rather than evaluating it again to
         * normalize. The value, the summation order and the division are
         * unchanged; only the second call to expf goes. Writing into y as we
         * read x is safe in place, since each index is read before it is
         * written and the maximum is already known. */
        float sum = 0.0f;
        for (uint32_t c = 0; c < classes; c++) {
            y[c] = expf(x[c] - maximum);
            sum += y[c];
        }
        if (sum == 0.0f)
            return -1;
        for (uint32_t c = 0; c < classes; c++)
            y[c] = y[c] / sum;
    }
    return 0;
}

static int kern_conv1d(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    const float *W = (const float *)tigris_op_weight(plan, op);
    const float *B = (const float *)tigris_op_bias(plan, op);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);

    /* NLC layout (transposed from NCL) */
    int N  = x_shape[0];
    int IT = x_shape[1];   /* input length (time) */
    int IC = x_shape[2];
    int OT = y_shape[1];   /* output length (time) */
    int OC = y_shape[2];
    int K  = op->spatial.kernel_h;   /* kernel size stored in kernel_h */
    int S  = op->spatial.stride_h  ? op->spatial.stride_h  : 1;
    int D  = op->spatial.dilation_h ? op->spatial.dilation_h : 1;
    int PB = op->spatial.pad_top;    /* pad_begin stored in pad_top */

    if (mem->tile.active) {
        IT = mem->tile.in_h;
        OT = mem->tile.out_h;
        PB = mem->tile.pad_top;
    }

    /* Weight layout: [OC, K, IC] (transposed from [OC, IC, K]) */
    for (int n = 0; n < N; n++) {
        for (int ot = 0; ot < OT; ot++) {
            for (int oc = 0; oc < OC; oc++) {
                /* The bias follows the sum, as in TFLite's reference kernels. */
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    int it = ot * S - PB + k * D;
                    if (it >= 0 && it < IT) {
                        for (int ic = 0; ic < IC; ic++) {
                            sum += X[(n * IT + it) * IC + ic]
                                 * W[(oc * K + k) * IC + ic];
                        }
                    }
                }
                Y[(n * OT + ot) * OC + oc] = apply_fused_act_f32(B ? sum + B[oc] : sum, op->fused_act);
            }
        }
    }
    return 0;
}

/* Elementwise binary operations. Add and Mul commute, so a constant operand can
 * be applied from either side; Sub and Div do not, and the wire format records
 * only that an operand is constant, not which side it was on. Those two
 * therefore take two tensor operands and fail closed on the constant form. */
#define BINARY_ADD 0
#define BINARY_MUL 1
#define BINARY_SUB 2
#define BINARY_DIV 3
#define BINARY_SQUARED_DIFFERENCE 4
#define BINARY_MAXIMUM 5
#define BINARY_MINIMUM 6
#define BINARY_FLOOR_DIV 7
#define BINARY_FLOOR_MOD 8
#define BINARY_PRELU 9

/* One operand's shape, left-padded with 1 to the output's rank. */
static int binary_operand_shape(const int32_t *shape, uint8_t ndim, uint8_t rank,
                                uint32_t *padded)
{
    if (ndim > rank)
        return 0;
    for (uint8_t d = 0; d < rank; d++) {
        int32_t extent = (d < (uint8_t)(rank - ndim)) ? 1 : shape[d - (uint8_t)(rank - ndim)];
        if (extent <= 0)
            return 0;
        padded[d] = (uint32_t)extent;
    }
    return 1;
}

/* How operand k is read against the output: dense, repeating every period
 * elements when every axis ahead of the matching trailing axes is 1, or by
 * output coordinate. */
static int binary_operand_access(tigris_binary_operands_t *out, uint8_t k,
                                 const uint32_t *dims, const uint32_t *y_dims, uint8_t rank)
{
    uint8_t suffix_start = rank;
    uint8_t leading_ones = 1u;
    out->period[k] = 0u;
    out->general[k] = 0u;
    for (uint8_t d = 0; d < rank; d++) {
        if ((dims[d] != 1u) && (dims[d] != y_dims[d]))
            return 0;
    }
    while ((suffix_start > 0u) && (dims[suffix_start - 1u] == y_dims[suffix_start - 1u]))
        suffix_start--;
    if (suffix_start == 0u)
        return 1;
    for (uint8_t d = 0; d < suffix_start; d++) {
        if (dims[d] != 1u)
            leading_ones = 0u;
    }
    if (leading_ones != 0u) {
        uint32_t period = 1u;
        for (uint8_t d = suffix_start; d < rank; d++)
            period *= dims[d];
        out->period[k] = period;
        return 1;
    }
    if (rank > TIGRIS_BROADCAST_MAX_RANK)
        return 0;
    /* A broadcast inside the operand: read by output coordinate. */
    uint32_t stride = 1u;
    out->general[k] = 1u;
    for (uint8_t a = TIGRIS_BROADCAST_MAX_RANK; a > 0u; a--) {
        uint8_t axis = (uint8_t)(a - 1u);
        if (axis < (uint8_t)(TIGRIS_BROADCAST_MAX_RANK - rank)) {
            out->stride[k][axis] = 0u;
        } else {
            uint8_t source = (uint8_t)(axis + rank - TIGRIS_BROADCAST_MAX_RANK);
            out->stride[k][axis] = (dims[source] == 1u) ? 0u : stride;
            stride *= dims[source];
        }
    }
    return 1;
}

/* Declared in tigris_binary_operands.h, shared with the int8 kernels. */
uint32_t tigris_binary_general_index(const tigris_binary_operands_t *operands,
                                     uint8_t k, uint32_t i)
{
    uint32_t index = 0u;
    uint32_t rest = i;
    for (uint8_t a = TIGRIS_BROADCAST_MAX_RANK; a > 0u; a--) {
        uint8_t axis = (uint8_t)(a - 1u);
        index += (rest % operands->dims[axis]) * operands->stride[k][axis];
        rest /= operands->dims[axis];
    }
    return index;
}

int tigris_binary_operands(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    const tigris_mem_t *mem, uint8_t dtype, tigris_binary_operands_t *out)
{
    const uint8_t count_inputs = op != NULL && op->op_type == TIGRIS_OP_SELECT_V2 ? 3u : 2u;
    const int comparison = op != NULL && op->op_type >= TIGRIS_OP_EQUAL && op->op_type <= TIGRIS_OP_GREATER_EQUAL;
    const uint8_t output_dtype = comparison ? 9u : dtype;
    const uint32_t output_element = tigris_dtype_size(output_dtype);
    if ((plan == NULL) || (op == NULL) || (mem == NULL) || (out == NULL) ||
        (plan->header == NULL) || (plan->tensors == NULL) ||
        (plan->index_pool == NULL) || (plan->shape_pool == NULL) ||
        (mem->tensor_ptrs == NULL) ||
        (dtype != 1u && dtype != 3u && dtype != 9u && dtype != 6u) || op->num_outputs != 1u ||
        op->bias_idx != TIGRIS_NO_WEIGHT ||
        (op->num_inputs != count_inputs && op->num_inputs != count_inputs - 1u))
        return 0;

    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t y_index = tigris_op_outputs(plan, op)[0];
    if ((y_index >= plan->header->num_tensors) || (y_index >= mem->num_tensors) ||
        (tigris_mem_tensor_ptr(mem, y_index) == NULL))
        return 0;
    const tigris_tensor_t *y = &plan->tensors[y_index];
    const uint8_t rank = y->ndim == 0u ? 1u : y->ndim;
    uint32_t y_dims[TIGRIS_BINARY_MAX_RANK];
    if ((y->dtype != output_dtype) || (rank == 0u) || (rank > TIGRIS_BINARY_MAX_RANK) ||
        (mem->tile.active && (rank != 3u) && (rank != 4u) && !(mem->tile.row_tiled && rank == 2u)) ||
        !binary_operand_shape(tigris_tensor_shape(plan, y), y->ndim, rank, y_dims))
        return 0;
    uint64_t count = 1u;
    for (uint8_t d = 0; d < rank; d++)
        count *= (uint64_t)y_dims[d];
    if (count * output_element != y->size_bytes)
        return 0;
    out->output = y_index;
    for (uint8_t a = 0; a < TIGRIS_BROADCAST_MAX_RANK; a++) {
        out->dims[a] = (rank > TIGRIS_BROADCAST_MAX_RANK || a < (uint8_t)(TIGRIS_BROADCAST_MAX_RANK - rank)) ? 1u
            : y_dims[a + rank - TIGRIS_BROADCAST_MAX_RANK];
    }

    uint8_t attr_len = 0u;
    const uint8_t *attr = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_CONSTANT_OPERAND, &attr_len);
    uint8_t constant_position = count_inputs;
    const tigris_quant_param_t *constant_quant = NULL;
    uint32_t constant_dims[TIGRIS_BINARY_MAX_RANK];

    if (op->num_inputs == count_inputs) {
        if ((attr != NULL) || (op->weight_idx != TIGRIS_NO_WEIGHT))
            return 0;
    } else {
        if ((op->weight_idx == TIGRIS_NO_WEIGHT) || (plan->weight_entries == NULL) ||
            (op->weight_idx >= plan->header->num_weights))
            return 0;
        constant_position = 1u;
        const uint32_t bytes = plan->weight_entries[op->weight_idx].size_bytes;
        if (attr != NULL) {
            uint16_t quant_index;
            if (((attr_len != TIGRIS_OP_ATTR_CONSTANT_OPERAND_LEN) &&
                 (attr_len != (uint8_t)(TIGRIS_OP_ATTR_CONSTANT_OPERAND_LEN + 4u * rank))) ||
                (attr[0] >= count_inputs) || (attr[1] != 0u))
                return 0;
            constant_position = attr[0];
            quant_index = (uint16_t)((uint16_t)attr[2] | (uint16_t)((uint16_t)attr[3] << 8));
            if (dtype == 3u && !(count_inputs == 3u && constant_position == 0u)) {
                if ((quant_index >= plan->num_quant_params) || (plan->quant_params == NULL))
                    return 0;
                constant_quant = &plan->quant_params[quant_index];
            } else if (quant_index != TIGRIS_NO_QUANT_PARAM) {
                return 0;
            } else {
                constant_quant = NULL;
            }
        } else if ((dtype != 1u) ||
                   ((op->op_type != TIGRIS_OP_ADD) && (op->op_type != TIGRIS_OP_MUL))) {
            return 0;
        } else {
            constant_quant = NULL;
        }
        const uint32_t element = count_inputs == 3u && constant_position == 0u ? 1u : tigris_dtype_size(dtype);
        if ((attr != NULL) && (attr_len != TIGRIS_OP_ATTR_CONSTANT_OPERAND_LEN)) {
            /* The constant's own shape, in stored axis order. */
            for (uint8_t d = 0; d < rank; d++) {
                int32_t extent;
                memcpy(&extent, attr + TIGRIS_OP_ATTR_CONSTANT_OPERAND_LEN + 4u * d,
                       sizeof(extent));
                if (extent <= 0)
                    return 0;
                constant_dims[d] = (uint32_t)extent;
            }
        } else {
            /* One value, one per channel, or one per element. */
            for (uint8_t d = 0; d < rank; d++)
                constant_dims[d] = 1u;
            if (bytes == count * element) {
                for (uint8_t d = 0; d < rank; d++)
                    constant_dims[d] = y_dims[d];
            } else if (bytes == y_dims[rank - 1u] * element) {
                constant_dims[rank - 1u] = y_dims[rank - 1u];
            } else if (bytes != element) {
                return 0;
            } else {
                constant_dims[rank - 1u] = 1u;
            }
        }
        uint64_t constant_count = 1u;
        for (uint8_t d = 0; d < rank; d++)
            constant_count *= (uint64_t)constant_dims[d];
        if (constant_count * element != bytes)
            return 0;
    }

    uint8_t tensor_slot = 0u;
    for (uint8_t k = 0; k < count_inputs; k++) {
        uint32_t dims[TIGRIS_BINARY_MAX_RANK];
        const uint8_t operand_dtype = count_inputs == 3u && k == 0u ? 9u : dtype;
        const uint32_t element = tigris_dtype_size(operand_dtype);
        if (k == constant_position) {
            out->data[k] = (const uint8_t *)tigris_op_weight(plan, op);
            out->quant[k] = constant_quant;
            for (uint8_t d = 0; d < rank; d++)
                dims[d] = constant_dims[d];
        } else {
            const uint16_t index = ins[tensor_slot];
            tensor_slot++;
            if ((index >= plan->header->num_tensors) || (index >= mem->num_tensors))
                return 0;
            const tigris_tensor_t *t = &plan->tensors[index];
            uint64_t numel = 1u;
            if ((t->dtype != operand_dtype) ||
                !binary_operand_shape(tigris_tensor_shape(plan, t), t->ndim, rank, dims))
                return 0;
            for (uint8_t d = 0; d < rank; d++)
                numel *= (uint64_t)dims[d];
            if (numel * element != t->size_bytes)
                return 0;
            out->data[k] = (const uint8_t *)tigris_mem_tensor_ptr(mem, index);
            out->quant[k] = tigris_tensor_quant(plan, t);
        }
        if ((out->data[k] == NULL) || !binary_operand_access(out, k, dims, y_dims, rank))
            return 0;
        if (mem->tile.active && mem->tile.row_tiled >= TIGRIS_BAND_AXIS_BASE) {
            if (rank > TIGRIS_BROADCAST_MAX_RANK) return 0;
            uint8_t band_axis = tigris_band_axis(plan, y, mem->tile.row_tiled);
            uint32_t stride = 1u;
            out->general[k] = 1u;
            for (uint8_t a = TIGRIS_BROADCAST_MAX_RANK; a > 0u; a--) {
                uint8_t axis = (uint8_t)(a - 1u);
                if (axis < (uint8_t)(TIGRIS_BROADCAST_MAX_RANK - rank)) {
                    out->stride[k][axis] = 0u;
                } else {
                    uint8_t d = (uint8_t)(axis + rank - TIGRIS_BROADCAST_MAX_RANK);
                    out->stride[k][axis] = dims[d] == 1u ? 0u : stride;
                    if (d == band_axis && dims[d] != 1u) {
                        if (k == constant_position)
                            out->data[k] += (size_t)mem->tile.out_row_origin * stride * element;
                        else
                            dims[d] = (uint32_t)mem->tile.out_h;
                    }
                    stride *= dims[d];
                }
            }
            continue;
        }
        /* A dense constant carries no row offset, and a general broadcast is
         * never tiled. */
        if (mem->tile.active && ((out->general[k] != 0u) ||
                                 ((k == constant_position) && (out->period[k] == 0u))))
            return 0;
    }
    if (mem->tile.active && mem->tile.row_tiled >= TIGRIS_BAND_AXIS_BASE) {
        uint8_t axis = tigris_band_axis(plan, y, mem->tile.row_tiled);
        out->dims[TIGRIS_BROADCAST_MAX_RANK - rank + axis] = (uint32_t)mem->tile.out_h;
    }
    return 1;
}

/* The element of operand k that output element i reads. */
static inline uint32_t binary_index(const tigris_binary_operands_t *operands, uint8_t k,
                                    uint32_t i)
{
    if (operands->general[k] != 0u)
        return tigris_binary_general_index(operands, k, i);
    return (operands->period[k] != 0u) ? (i % operands->period[k]) : i;
}

static int32_t load_i32(const uint8_t *data, uint32_t i)
{
    int32_t value;
    memcpy(&value, data + (size_t)i * sizeof(value), sizeof(value));
    return value;
}

int tigris_int32_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                         uint16_t op_index, tigris_mem_t *mem)
{
#if TIGRIS_KERNEL_I32
    const uint16_t result = tigris_op_outputs(plan, op)[0];
    uint8_t *y = (uint8_t *)tigris_mem_tensor_ptr(mem, result);
    const uint32_t count = tigris_tensor_numel(plan, result);
    /* Counters and indices are never tiled. */
    if (y == NULL || mem->tile.active) return -1;
    if (op->op_type == TIGRIS_OP_CAST) {
        const uint8_t *x = (const uint8_t *)tigris_mem_tensor_ptr(mem, tigris_op_inputs(plan, op)[0]);
        if (x == NULL || plan->tensors[result].dtype != 1u) return -1;
        for (uint32_t i = 0u; i < count; i++) {
            const float value = (float)load_i32(x, i);
            memcpy(y + (size_t)i * sizeof(value), &value, sizeof(value));
        }
        return 0;
    }
    tigris_binary_operands_t operands;
    if (!tigris_binary_operands(plan, op, op_index, mem, 6u, &operands)) return -1;
    for (uint32_t i = 0u; i < count; i++) {
        const int32_t a = load_i32(operands.data[0], binary_index(&operands, 0u, i));
        const int32_t b = load_i32(operands.data[1], binary_index(&operands, 1u, i));
        int value = 0;
        uint32_t word = 0u;
        switch ((tigris_op_type_t)op->op_type) {
        /* Arithmetic wraps, as two's complement does, rather than overflowing. */
        case TIGRIS_OP_ADD: word = (uint32_t)a + (uint32_t)b; break;
        case TIGRIS_OP_SUB: word = (uint32_t)a - (uint32_t)b; break;
        case TIGRIS_OP_MUL: word = (uint32_t)a * (uint32_t)b; break;
        case TIGRIS_OP_EQUAL: value = a == b; break;
        case TIGRIS_OP_LESS: value = a < b; break;
        case TIGRIS_OP_LESS_EQUAL: value = a <= b; break;
        case TIGRIS_OP_GREATER: value = a > b; break;
        default: value = a >= b; break;
        }
        if (op->op_type == TIGRIS_OP_ADD || op->op_type == TIGRIS_OP_SUB || op->op_type == TIGRIS_OP_MUL)
            memcpy(y + (size_t)i * sizeof(word), &word, sizeof(word));
        else
            y[i] = value ? 1u : 0u;
    }
    return 0;
#else
    (void)plan;
    (void)op;
    (void)op_index;
    (void)mem;
    return -1;
#endif
}

int tigris_bool_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                        uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t result = tigris_op_outputs(plan, op)[0];
    const tigris_tensor_t *output = &plan->tensors[result];
    uint8_t *y = (uint8_t *)tigris_mem_tensor_ptr(mem, result);
    const uint32_t element = tigris_dtype_size(output->dtype);
    const uint32_t count = tigris_tile_numel(plan, result, mem);
    const uint32_t row = mem->tile.active ? tigris_tile_row_elems(plan, result, mem) : 0u;
    if (y == NULL) return -1;
    y += (size_t)mem->tile.out_row_start * row * element;
    if (op->op_type == TIGRIS_OP_CAST || op->op_type == TIGRIS_OP_LOGICAL_NOT) {
        const uint8_t *x = (const uint8_t *)tigris_mem_tensor_ptr(mem, tigris_op_inputs(plan, op)[0]);
        if (x == NULL) return -1;
        x += (size_t)mem->tile.in_row_start * row;
        /* An int8 result quantizes 0.0 and 1.0 by the plan's rule. With scale
         * 1 and zero point 0 that is TFLite's raw bool-to-int8 copy. */
        int8_t levels[2] = {0, 1};
        if (output->dtype == 3u) {
            const tigris_quant_param_t *q = tigris_tensor_quant(plan, output);
            if (q == NULL || !(q->scale > 0.0f) || q->zero_point < -128 || q->zero_point > 127)
                return -1;
            levels[0] = (int8_t)q->zero_point;
            levels[1] = tigris_plan_quantize_value(plan, 1.0f, q);
        }
        for (uint32_t i = 0u; i < count; i++) {
            if (x[i] > 1u) return -1;
            if (op->op_type == TIGRIS_OP_LOGICAL_NOT) y[i] = x[i] == 0u ? 1u : 0u;
            else if (output->dtype == 1u) {
                const float value = (float)x[i];
                memcpy(y + (size_t)i * sizeof(value), &value, sizeof(value));
            } else y[i] = (uint8_t)levels[x[i]];
        }
        return 0;
    }
    const int select = op->op_type == TIGRIS_OP_SELECT_V2;
    const int compare = op->op_type >= TIGRIS_OP_EQUAL && op->op_type <= TIGRIS_OP_GREATER_EQUAL;
    tigris_binary_operands_t operands;
    const uint8_t dtype = select ? output->dtype : compare ? 1u : 9u;
    if (!tigris_binary_operands(plan, op, op_index, mem, dtype, &operands)) return -1;
    const uint8_t arity = select ? 3u : 2u;
    for (uint8_t k = 0u; k < arity; k++) {
        const uint32_t bytes = select && k == 0u ? 1u : tigris_dtype_size(dtype);
        if (operands.period[k] == 0u)
            operands.data[k] += (size_t)mem->tile.in_row_start * row * bytes;
    }
    for (uint32_t i = 0u; i < count; i++) {
        const uint32_t a_index = binary_index(&operands, 0u, i);
        if (select) {
            const uint8_t condition = operands.data[0][a_index];
            if (condition > 1u) return -1;
            const uint8_t k = condition != 0u ? 1u : 2u;
            memcpy(y + (size_t)i * element,
                   operands.data[k] + (size_t)binary_index(&operands, k, i) * element, element);
        } else if (compare) {
            const float a = load_weight_f32(operands.data[0], a_index);
            const float b = load_weight_f32(operands.data[1], binary_index(&operands, 1u, i));
            int value;
            switch (op->op_type) {
            case TIGRIS_OP_EQUAL: value = a == b; break;
            case TIGRIS_OP_LESS: value = a < b; break;
            case TIGRIS_OP_LESS_EQUAL: value = a <= b; break;
            case TIGRIS_OP_GREATER: value = a > b; break;
            default: value = a >= b; break;
            }
            y[i] = value ? 1u : 0u;
        } else {
            const uint8_t a = operands.data[0][a_index];
            const uint8_t b = operands.data[1][binary_index(&operands, 1u, i)];
            if (a > 1u || b > 1u) return -1;
            const int value = (op->op_type == TIGRIS_OP_LOGICAL_AND ? a != 0u && b != 0u : a != 0u || b != 0u) ? 1 : 0;
            y[i] = value ? 1u : 0u;
        }
    }
    return 0;
}

static int kern_add_n_f32(const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *inputs = tigris_op_inputs(plan, op);
    const uint16_t result = tigris_op_outputs(plan, op)[0];
    float *y = (float *)tigris_mem_tensor_ptr(mem, result);
    const uint32_t count = tigris_tile_numel(plan, result, mem);
    const uint32_t row = mem->tile.active ? tigris_tile_row_elems(plan, result, mem) : 0u;
    if (y == NULL) return -1;
    y += (size_t)mem->tile.out_row_start * row;
    for (uint32_t i = 0u; i < count; i++) {
        float value = 0.0f;
        for (uint8_t k = 0u; k < op->num_inputs; k++) {
            const float *x = (const float *)tigris_mem_tensor_ptr(mem, inputs[k]);
            if (x == NULL) return -1;
            value += x[i + (size_t)mem->tile.in_row_start * row];
        }
        y[i] = value;
    }
    return 0;
}

static int kern_binary_f32(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem, int operation)
{
    tigris_binary_operands_t operands;
    if (!tigris_binary_operands(plan, op, op_index, mem, 1u, &operands))
        return -1;
    const uint16_t y_idx = operands.output;
    float *Y = (float *)tigris_mem_tensor_ptr(mem, y_idx);

    uint32_t n = tigris_tile_numel(plan, y_idx, mem);
    if (mem->tile.active) {
        uint32_t row_elems = tigris_tile_row_elems(plan, y_idx, mem);
        for (uint8_t k = 0; k < 2u; k++) {
            if (operands.period[k] == 0u)
                operands.data[k] += (size_t)mem->tile.in_row_start * row_elems * sizeof(float);
        }
        Y += (size_t)mem->tile.out_row_start * row_elems;
    }
    for (uint32_t i = 0; i < n; i++) {
        float a = load_weight_f32(operands.data[0], binary_index(&operands, 0u, i));
        float b = load_weight_f32(operands.data[1], binary_index(&operands, 1u, i));
        float v;
        switch (operation) {
        case BINARY_MUL: v = a * b; break;
        case BINARY_PRELU: v = a >= 0.0f ? a : a * b; break;
        case BINARY_SUB: v = a - b; break;
        case BINARY_DIV: v = a / b; break;
        case BINARY_SQUARED_DIFFERENCE: v = a - b; v *= v; break;
        case BINARY_MAXIMUM: v = a < b ? b : a; break;
        case BINARY_MINIMUM: v = b < a ? b : a; break;
        case BINARY_FLOOR_DIV:
            if (b == 0.0f) return -1;
            v = floorf(a / b);
            break;
        case BINARY_FLOOR_MOD:
            v = fmodf(a, b);
            if (v != 0.0f && ((b < 0.0f) != (v < 0.0f))) v += b;
            break;
        default:         v = a + b; break;
        }
        Y[i] = apply_fused_act_f32(v, op->fused_act);
    }
    return 0;
}

static int kern_global_avg_pool(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);

    /* NHWC layout */
    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    int N  = x_shape[0];
    int H  = x_shape[1];
    int W  = x_shape[2];
    int C  = x_shape[3];
    int HW = H * W;

    /* A band of rows while the executor walks the input, the whole tensor
     * otherwise. The divisor stays the full HW either way, and the band sums
     * add into the accumulator in the same order as the single-pass loop, so
     * both produce the same float. */
    float *acc = (float *)mem->tile.reduce_acc;
    int rows = (mem->tile.active && mem->tile.in_h > 0) ? mem->tile.in_h : H;

    if (mem->tile.active && mem->tile.reduce_channels > 0) {
        N = 1;
        C = mem->tile.reduce_channels;
        rows = mem->tile.reduce_positions;
        W = 1;
    }

    /* Output: [N, 1, 1, C] in NHWC */
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            float sum = (acc && !mem->tile.reduce_first) ? acc[n * C + c] : 0.0f;
            for (int h = 0; h < rows; h++) {
                for (int w = 0; w < W; w++) {
                    sum += X[((n * rows + h) * W + w) * C + c];
                }
            }
            if (acc) {
                acc[n * C + c] = sum;
                if (!mem->tile.reduce_last)
                    continue;
            }
            Y[n * C + c] = sum / (float)HW;
        }
    }
    return 0;
}

static uint32_t independent_band_numel(const tigris_plan_t *plan, uint16_t index,
                                      const tigris_mem_t *mem)
{
    uint32_t count = tigris_tensor_numel(plan, index);
    if (!mem->tile.active) return count;
    const tigris_tensor_t *tensor = &plan->tensors[index];
    uint8_t axis = tigris_band_axis(plan, tensor, mem->tile.row_tiled);
    return count / (uint32_t)tigris_tensor_shape(plan, tensor)[axis] * (uint32_t)mem->tile.out_h;
}

/* The input extents before, on, and after the operator's single axis. */
static int axis_extents(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index, const tigris_mem_t *mem,
    int32_t *outer, int32_t *reduced, int32_t *inner)
{
    const tigris_tensor_t *in = &plan->tensors[tigris_op_inputs(plan, op)[0]];
    uint8_t num_axes = 0u;
    const uint8_t *axes = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_AXES, &num_axes);
    if (axes == NULL || num_axes != 1u || axes[0] >= in->ndim)
        return -1;

    if (mem->tile.active && (
        !tigris_op_independent_band(plan, op, op_index, mem->tile.row_tiled))) return -1;
    const int32_t *shape = tigris_tensor_shape(plan, in);
    int64_t lead = 1;
    int64_t trail = 1;
    for (uint8_t axis = 0; axis < in->ndim; axis++) {
        if (shape[axis] <= 0)
            return -1;
        int32_t extent = mem->tile.active && axis == (tigris_band_axis(plan, in, mem->tile.row_tiled))
                       ? mem->tile.in_h : shape[axis];
        if (extent <= 0) return -1;
        if (axis < axes[0])
            lead *= extent;
        else if (axis > axes[0])
            trail *= extent;
        if (lead > INT32_MAX || trail > INT32_MAX)
            return -1;
    }
    *outer = (int32_t)lead;
    *reduced = shape[axes[0]];
    *inner = (int32_t)trail;
    return 0;
}

/* Declared in tigris_kernel_window.h, shared with the int8 kernels. */
int tigris_rank3_axis_extents(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index, const tigris_mem_t *mem,
    int32_t *outer, int32_t *reduced, int32_t *inner)
{
    const tigris_tensor_t *in = &plan->tensors[tigris_op_inputs(plan, op)[0]];
    if (in->ndim != 3u)
        return -1;
    return axis_extents(plan, op, op_index, mem, outer, reduced, inner);
}

static uint32_t movement_product(const int32_t *shape, uint8_t begin, uint8_t end)
{
    uint32_t result = 1u;
    for (uint8_t a = begin; a < end; a++) result *= (uint32_t)shape[a];
    return result;
}

static int movement_gather(const tigris_plan_t *plan, const tigris_op_t *op,
                           const int32_t *metadata, const uint8_t *input, uint8_t *output,
                           tigris_mem_t *mem, uint16_t op_index)
{
    uint8_t table_length = 0u;
    const uint8_t *table = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_TABLE_SHAPE, &table_length);
    const tigris_tensor_t *source = &plan->tensors[tigris_op_outputs(plan, op)[0]];
    if (!table) source = &plan->tensors[tigris_op_inputs(plan, op)[0]];
    uint8_t rank = table ? (uint8_t)(table_length / 4u) : source->ndim;
    int32_t shape[6];
    if (rank == 0u || rank > 6u) return -1;
    memcpy(shape, table ? (const void *)table : tigris_tensor_shape(plan, source), (size_t)rank * 4u);
    if (mem->tile.active && !table) shape[tigris_band_axis(plan, source, mem->tile.row_tiled)] = mem->tile.in_h;
    const uint8_t *indices;
    uint32_t count;
    uint16_t index_weight = table ? op->bias_idx : op->weight_idx;
    if (index_weight == TIGRIS_NO_WEIGHT) {
        if (op->num_inputs != (table ? 1u : 2u)) return -1;
        uint16_t index = tigris_op_inputs(plan, op)[table ? 0u : 1u];
        if (plan->tensors[index].dtype != 6u) return -1;
        indices = (const uint8_t *)tigris_mem_tensor_ptr(mem, index);
        count = plan->tensors[index].size_bytes / 4u;
        if (table && mem->tile.active) {
            uint8_t axis = tigris_band_axis(plan, &plan->tensors[index], mem->tile.row_tiled);
            const int32_t *index_shape = tigris_tensor_shape(plan, &plan->tensors[index]);
            count = count / (uint32_t)index_shape[axis] * (uint32_t)mem->tile.in_h;
        }
    } else {
        indices = (const uint8_t *)tigris_weight_data(plan, &plan->weight_entries[index_weight]);
        count = plan->weight_entries[index_weight].size_bytes / 4u;
    }
    if (!indices) return -1;
    uint32_t element = tigris_dtype_size(source->dtype);
    if (op->op_type == TIGRIS_OP_GATHER_ND) {
        uint8_t depth = (uint8_t)metadata[metadata[0]];
        if (depth == 0u || depth > 5u || depth > rank) return -1;
        uint32_t inner = movement_product(shape, depth, rank);
        for (uint32_t n = 0u; n < count / depth; n++) {
            int32_t coordinates[5];
            for (uint8_t a = 0u; a < depth; a++) {
                memcpy(&coordinates[a], indices + ((size_t)n * depth + a) * 4u, 4u);
                if (table && coordinates[a] < 0) coordinates[a] += shape[a];
                if (coordinates[a] < 0 || coordinates[a] >= shape[a]) return -1;
            }
            size_t offset = 0u;
            for (uint8_t a = 0u; a < depth; a++)
                offset = offset * (uint32_t)shape[a] + (uint32_t)coordinates[a];
            memcpy(output + (size_t)n * inner * element,
                   input + (size_t)offset * inner * element, (size_t)inner * element);
        }
        return 0;
    }
    uint8_t axis = (uint8_t)metadata[0], batch = (uint8_t)metadata[1];
    uint32_t batches = movement_product(shape, 0u, batch);
    uint32_t outer = movement_product(shape, batch, axis);
    uint32_t inner = movement_product(shape, (uint8_t)(axis + 1u), rank);
    uint32_t per_batch = count / batches;
    const size_t width = (size_t)inner * element;
    for (uint32_t b = 0u; b < batches; b++) {
        for (uint32_t o = 0u; o < outer; o++) {
            for (uint32_t n = 0u; n < per_batch; n++) {
                int32_t coordinate;
                memcpy(&coordinate, indices + ((size_t)b * per_batch + n) * 4u, 4u);
                if (table && coordinate < 0) coordinate += shape[axis];
                if (coordinate < 0 || coordinate >= shape[axis]) return -1;
                const uint8_t *from = input + (size_t)(uint32_t)coordinate * width;
                if (width == 1u) *output = *from;
                else memcpy(output, from, width);
                output += width;
            }
            input += (size_t)(uint32_t)shape[axis] * width;
        }
    }
    return 0;
}

int tigris_movement_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                            uint16_t op_index, tigris_mem_t *mem)
{
    int32_t metadata[19] = {0};
    uint8_t length = 0u;
    const uint8_t *payload = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_MOVEMENT, &length);
    if ((mem->tile.active &&
         !tigris_op_independent_band(plan, op, op_index, mem->tile.row_tiled)) ||
        !payload || length == 0u || length > sizeof(metadata) || length % 4u != 0u ||
        op->num_outputs != 1u) return -1;
    memcpy(metadata, payload, length);
    uint8_t table_length = 0u;
    if (tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_TABLE_SHAPE, &table_length)) {
        uint8_t *output = (uint8_t *)tigris_mem_tensor_ptr(mem, tigris_op_outputs(plan, op)[0]);
        const uint8_t *input = (const uint8_t *)tigris_op_weight(plan, op);
        if (!input || !output) return -1;
        return movement_gather(plan, op, metadata, input, output, mem, op_index);
    }
    if (op->num_inputs == 0u) return -1;
    uint16_t in_idx = tigris_op_inputs(plan, op)[0], out_idx = tigris_op_outputs(plan, op)[0];
    const tigris_tensor_t *source = &plan->tensors[in_idx], *target = &plan->tensors[out_idx];
    int32_t shape[6], out_shape[6];
    if (source->ndim == 0u || source->ndim > 6u || target->ndim > 6u) return -1;
    memcpy(shape, tigris_tensor_shape(plan, source), (size_t)source->ndim * 4u);
    memcpy(out_shape, tigris_tensor_shape(plan, target), (size_t)target->ndim * 4u);
    if (mem->tile.active) {
        shape[tigris_band_axis(plan, source, mem->tile.row_tiled)] = mem->tile.in_h;
        out_shape[tigris_band_axis(plan, target, mem->tile.row_tiled)] = mem->tile.out_h;
    }
    const uint8_t *input = (const uint8_t *)tigris_mem_tensor_ptr(mem, in_idx);
    uint8_t *output = (uint8_t *)tigris_mem_tensor_ptr(mem, out_idx);
    uint32_t element = tigris_dtype_size(source->dtype);
    if (!input || !output ||
        (source->dtype != 1u && source->dtype != 3u) || target->dtype != source->dtype) return -1;
    if (op->op_type == TIGRIS_OP_GATHER || op->op_type == TIGRIS_OP_GATHER_ND ||
        op->op_type == TIGRIS_OP_EMBEDDING_LOOKUP)
        return movement_gather(plan, op, metadata, input, output, mem, op_index);
    if (op->op_type == TIGRIS_OP_DYNAMIC_UPDATE_SLICE) {
        int dynamic = length == (uint32_t)source->ndim * 4u;
        uint8_t operands = op->weight_idx == TIGRIS_NO_WEIGHT ? 2u : 1u;
        if ((!dynamic && length != (uint32_t)source->ndim * 8u) ||
            op->num_inputs != operands + (dynamic ? 1u : 0u)) return -1;
        if (dynamic) {
            const uint8_t *starts = (const uint8_t *)tigris_mem_tensor_ptr(mem, tigris_op_inputs(plan, op)[operands]);
            if (!starts) return -1;
            memmove(metadata + source->ndim, metadata, (size_t)source->ndim * 4u);
            for (uint8_t a = 0u; a < source->ndim; a++) {
                int32_t start;
                memcpy(&start, starts + (size_t)a * 4u, 4u);
                int32_t limit = shape[a] - metadata[source->ndim + a];
                metadata[a] = mem->tile.active && a == tigris_band_axis(plan, source, mem->tile.row_tiled)
                            ? 0 : start < 0 ? 0 : start > limit ? limit : start;
            }
        }
        if (mem->tile.active)
            metadata[source->ndim + (tigris_band_axis(plan, source, mem->tile.row_tiled))] = mem->tile.in_h;
        const int32_t *ushape = metadata + source->ndim;
        const uint8_t *values;
        if (op->weight_idx == TIGRIS_NO_WEIGHT) {
            values = (const uint8_t *)tigris_mem_tensor_ptr(mem, tigris_op_inputs(plan, op)[1]);
        } else values = (const uint8_t *)tigris_op_weight(plan, op);
        if (!values) return -1;
        uint32_t update_count = movement_product(ushape, 0u, source->ndim);
        if (output != input) memcpy(output, input, (size_t)independent_band_numel(plan, in_idx, mem) * element);
        for (uint32_t i = 0u; i < update_count; i++) {
            uint32_t rest = i;
            size_t offset = 0u, stride = 1u;
            for (uint8_t a = source->ndim; a > 0u; a--) {
                uint8_t d = (uint8_t)(a - 1u);
                offset += ((size_t)rest % (uint32_t)ushape[d] + (uint32_t)metadata[d]) * stride;
                rest /= (uint32_t)ushape[d];
                stride *= (uint32_t)shape[d];
            }
            memcpy(output + offset * element, values + (size_t)i * element, element);
        }
        return 0;
    }
    uint32_t shrink = 0u;
    if (op->op_type == TIGRIS_OP_STRIDED_SLICE && length > (uint32_t)source->ndim * 12u)
        shrink = (uint32_t)metadata[3u * source->ndim];
    if (shrink == 0u && target->ndim != source->ndim) return -1;
    const uint32_t count = independent_band_numel(plan, out_idx, mem);
    const uint8_t last = (uint8_t)(source->ndim - 1u);
    uint32_t i = 0u;
    while (i < count) {
        uint32_t rest = i;
        /* Elements from here on that lie next to each other in the input too. */
        uint32_t run = 1u;
        size_t offset = 0u, stride = 1u;
        uint8_t out_axis = target->ndim;
        for (uint8_t a = source->ndim; a > 0u; a--) {
            uint8_t d = (uint8_t)(a - 1u);
            int64_t coordinate = 0;
            if ((shrink & (1u << d)) == 0u) {
                if (out_axis == 0u) return -1;
                out_axis--;
                coordinate = (int64_t)rest % out_shape[out_axis];
                rest /= (uint32_t)out_shape[out_axis];
            }
            if (op->op_type == TIGRIS_OP_STRIDED_SLICE) {
                if (d == last && shrink == 0u && metadata[3u * d + 2u] == 1)
                    run = (uint32_t)(out_shape[d] - coordinate);
                coordinate = metadata[3u * d] + coordinate * metadata[3u * d + 2u];
            } else if (op->op_type == TIGRIS_OP_MIRROR_PAD) {
                coordinate -= metadata[1u + 2u * d];
                if (d == last && coordinate >= 0 && coordinate < shape[d])
                    run = (uint32_t)(shape[d] - coordinate);
                if (coordinate < 0) coordinate = -coordinate - metadata[0];
                else if (coordinate >= shape[d]) coordinate = (int64_t)2 * shape[d] - 2 + metadata[0] - coordinate;
            } else if (op->op_type == TIGRIS_OP_REVERSE_V2) {
                if (((uint32_t)metadata[0] & (1u << d)) != 0u) coordinate = shape[d] - 1 - coordinate;
                else if (d == last) run = (uint32_t)(shape[d] - coordinate);
            } else return -1;
            if (coordinate < 0 || coordinate >= shape[d]) return -1;
            offset += (size_t)coordinate * stride;
            stride *= (uint32_t)shape[d];
        }
        memcpy(output + (size_t)i * element, input + offset * element, (size_t)run * element);
        i += run;
    }
    return 0;
}

int tigris_quantize_execute(const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t x_index = tigris_op_inputs(plan, op)[0];
    const uint16_t y_index = tigris_op_outputs(plan, op)[0];
    const int quantize = op->op_type == TIGRIS_OP_QUANTIZE;
    const tigris_quant_param_t *q =
        tigris_tensor_quant(plan, &plan->tensors[quantize ? y_index : x_index]);
    const uint8_t *x = (const uint8_t *)tigris_mem_tensor_ptr(mem, x_index);
    uint8_t *y = (uint8_t *)tigris_mem_tensor_ptr(mem, y_index);
    const uint32_t count = tigris_tile_numel(plan, y_index, mem);
    if (q == NULL || x == NULL || y == NULL) return -1;
    /* A tile covers the same rows of both; their elements differ in size. */
    if (mem->tile.active) {
        const size_t row = tigris_tile_row_elems(plan, y_index, mem);
        x += (size_t)mem->tile.in_row_start * row * (quantize ? sizeof(float) : 1u);
        y += (size_t)mem->tile.out_row_start * row * (quantize ? 1u : sizeof(float));
    }
    for (uint32_t i = 0u; i < count; i++) {
        if (quantize) {
            float value;
            memcpy(&value, x + (size_t)i * sizeof(value), sizeof(value));
            ((int8_t *)y)[i] = tigris_plan_quantize_value(plan, value, q);
        } else {
            const int32_t level = (int32_t)((const int8_t *)x)[i];
            const float value = (float)((double)q->scale * (double)(level - q->zero_point));
            memcpy(y + (size_t)i * sizeof(value), &value, sizeof(value));
        }
    }
    return 0;
}

/* DetectionPostProcess: TFLite Micro's SSD box decoding and non-max
 * suppression, operation for operation, so its results match bit for bit. */
typedef struct {
    const float *decoded;
    uint32_t boxes;
    float score_threshold;
    float iou_threshold;
    float *keep_scores;
    uint32_t *keep_indices;
    uint32_t *sorted;
    uint8_t *active;
} detection_t;

/* An operand as TFLite Micro's DEQUANTIZE in front of the operator writes it. */
static float detection_value(const void *data, uint8_t dtype, const tigris_quant_param_t *q,
                             size_t i)
{
    if (dtype != 3u)
        return ((const float *)data)[i];
    const int32_t value = (int32_t)((const int8_t *)data)[i];
    return (float)((double)q->scale * (double)(value - q->zero_point));
}

/* std::max and std::min, which keep the first operand when they compare equal. */
static float detection_max(float a, float b) { return a < b ? b : a; }
static float detection_min(float a, float b) { return b < a ? b : a; }

static float detection_iou(const float *boxes, uint32_t i, uint32_t j)
{
    const float *a = &boxes[4u * i];
    const float *b = &boxes[4u * j];
    const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    if (area_a <= 0.0f || area_b <= 0.0f)
        return 0.0f;
    const float height = detection_max(detection_min(a[2], b[2]) - detection_max(a[0], b[0]), 0.0f);
    const float width = detection_max(detection_min(a[3], b[3]) - detection_max(a[1], b[1]), 0.0f);
    const float intersection = height * width;
    return intersection / (area_a + area_b - intersection);
}

/* Indices 0..n-1 by decreasing value, equal values in index order, which is
 * the order TFLite Micro's stable merge sort leaves. */
static void detection_argsort(const float *values, uint32_t n, uint32_t *indices,
                              uint32_t *buffer)
{
    for (uint32_t i = 0u; i < n; i++)
        indices[i] = i;
    for (uint32_t width = 1u; width < n; width *= 2u) {
        for (uint32_t lo = 0u; lo < n; lo += 2u * width) {
            const uint32_t mid = (n - lo > width) ? lo + width : n;
            const uint32_t hi = (n - mid > width) ? mid + width : n;
            uint32_t left = lo;
            uint32_t right = mid;
            for (uint32_t k = lo; k < hi; k++) {
                if (left < mid && (right >= hi || !(values[indices[right]] > values[indices[left]]))) {
                    buffer[k] = indices[left];
                    left++;
                } else {
                    buffer[k] = indices[right];
                    right++;
                }
            }
        }
        memcpy(indices, buffer, (size_t)n * sizeof(uint32_t));
    }
}

/* The first `count` of indices 0..n-1 by decreasing value, equal values in
 * index order, as TFLite Micro's partial sort places them. */
static void detection_partial_argsort(const float *values, uint32_t n, uint32_t count,
                                      uint32_t *indices)
{
    for (uint32_t i = 0u; i < n; i++)
        indices[i] = i;
    for (uint32_t r = 0u; r < count; r++) {
        uint32_t best = r;
        for (uint32_t k = r + 1u; k < n; k++) {
            const uint32_t a = indices[k];
            const uint32_t b = indices[best];
            if (values[a] > values[b] || (!(values[a] < values[b]) && a < b))
                best = k;
        }
        const uint32_t held = indices[r];
        indices[r] = indices[best];
        indices[best] = held;
    }
}

/* Non-max suppression of one score per box: boxes at or above the score
 * threshold in decreasing score, each dropping the later ones it overlaps by
 * more than the IoU threshold; at most `limit` are selected. */
static uint32_t detection_single_class(const detection_t *d, const float *scores,
                                       uint32_t limit, uint32_t *selected)
{
    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < d->boxes; i++) {
        if (scores[i] >= d->score_threshold) {
            d->keep_scores[kept] = scores[i];
            kept++;
        }
    }
    /* The sort borrows the kept indices as its buffer; they are written after. */
    detection_argsort(d->keep_scores, kept, d->sorted, d->keep_indices);
    kept = 0u;
    for (uint32_t i = 0u; i < d->boxes; i++) {
        if (scores[i] >= d->score_threshold) {
            d->keep_indices[kept] = i;
            kept++;
        }
    }
    const uint32_t output_size = kept < limit ? kept : limit;
    uint32_t active = kept;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < kept; i++)
        d->active[i] = 1u;
    for (uint32_t i = 0u; i < kept && active > 0u && count < output_size; i++) {
        if (d->active[i] != 0u) {
            const uint32_t box = d->keep_indices[d->sorted[i]];
            selected[count] = box;
            count++;
            d->active[i] = 0u;
            active--;
            for (uint32_t j = i + 1u; j < kept; j++) {
                if (d->active[j] != 0u &&
                    detection_iou(d->decoded, box, d->keep_indices[d->sorted[j]]) > d->iou_threshold) {
                    d->active[j] = 0u;
                    active--;
                }
            }
        }
    }
    return count;
}

int tigris_detection_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                             uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    uint8_t len = 0u;
    const uint8_t *params = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_DETECTION, &len);
    const float *anchors = (const float *)tigris_op_constant(plan, op_index, 0u);
    const void *encodings = tigris_mem_tensor_ptr(mem, ins[0]);
    const void *scores = tigris_mem_tensor_ptr(mem, ins[1]);
    float *out_boxes = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    float *out_classes = (float *)tigris_mem_tensor_ptr(mem, outs[1]);
    float *out_scores = (float *)tigris_mem_tensor_ptr(mem, outs[2]);
    float *out_count = (float *)tigris_mem_tensor_ptr(mem, outs[3]);
    float *work = (float *)tigris_mem_tensor_ptr(mem, outs[4]);
    if (op->num_inputs != 2u || op->num_outputs != 5u || !params ||
        len != TIGRIS_OP_ATTR_DETECTION_LEN || !anchors || !encodings || !scores ||
        !out_boxes || !out_classes || !out_scores || !out_count || !work)
        return -1;
    uint16_t limits[3];
    float values[6];
    memcpy(limits, params, sizeof(limits));
    memcpy(values, params + 8, sizeof(values));
    const uint32_t detections = limits[0], per_class = limits[1], classes = limits[2];
    const int regular = params[6] != 0u;
    const tigris_tensor_t *encoding_tensor = &plan->tensors[ins[0]];
    const tigris_tensor_t *score_tensor = &plan->tensors[ins[1]];
    const uint8_t dtype = encoding_tensor->dtype;
    const tigris_quant_param_t *eq = tigris_tensor_quant(plan, encoding_tensor);
    const tigris_quant_param_t *sq = tigris_tensor_quant(plan, score_tensor);
    const uint32_t boxes = (uint32_t)tigris_tensor_shape(plan, encoding_tensor)[1];
    const uint32_t columns = (uint32_t)tigris_tensor_shape(plan, score_tensor)[2];
    const uint32_t offset = columns - classes;
    const uint32_t candidates = detections + (regular ? per_class : 0u);
    if (dtype == 3u && (!eq || !sq))
        return -1;

    /* Working memory as TIGRIS_DETECTION_SCRATCH_BYTES counts it. */
    float *decoded = work;
    float *column = decoded + 4u * boxes;
    detection_t d = {decoded, boxes, values[0], values[1], column + boxes, NULL, NULL, NULL};
    d.keep_indices = (uint32_t *)(void *)(d.keep_scores + boxes);
    uint32_t *selected = d.keep_indices + boxes;
    uint32_t *class_of = selected + boxes;
    d.sorted = class_of + boxes;
    uint32_t *after_index = d.sorted + (boxes > candidates ? boxes : candidates);
    float *after_score = (float *)(void *)(after_index + candidates);
    float *sorted_values = after_score + candidates;
    d.active = (uint8_t *)(void *)(sorted_values + detections);

    /* Center-size encodings against center-size anchors, in double. */
    for (uint32_t i = 0u; i < boxes; i++) {
        const double y = (double)detection_value(encodings, dtype, eq, 4u * (size_t)i);
        const double x = (double)detection_value(encodings, dtype, eq, 4u * (size_t)i + 1u);
        const double h = (double)detection_value(encodings, dtype, eq, 4u * (size_t)i + 2u);
        const double w = (double)detection_value(encodings, dtype, eq, 4u * (size_t)i + 3u);
        const float *anchor = &anchors[4u * i];
        const float ycenter = (float)(y / (double)values[2] * (double)anchor[2] + (double)anchor[0]);
        const float xcenter = (float)(x / (double)values[3] * (double)anchor[3] + (double)anchor[1]);
        const float half_h = (float)(0.5 * exp(h / (double)values[4]) * (double)anchor[2]);
        const float half_w = (float)(0.5 * exp(w / (double)values[5]) * (double)anchor[3]);
        decoded[4u * i] = ycenter - half_h;
        decoded[4u * i + 1u] = xcenter - half_w;
        decoded[4u * i + 2u] = ycenter + half_h;
        decoded[4u * i + 3u] = xcenter + half_w;
        /* TFLite Micro fails on a box that is empty or inverted. */
        if (!(decoded[4u * i] < decoded[4u * i + 2u]) || !(decoded[4u * i + 1u] < decoded[4u * i + 3u]))
            return -1;
    }

    uint32_t count = 0u;
    if (regular) {
        /* Per class, its suppressed boxes join the best so far, which keep
         * the highest `detections` scores. */
        for (uint32_t c = 0u; c < classes; c++) {
            for (uint32_t i = 0u; i < boxes; i++)
                column[i] = detection_value(scores, dtype, sq, (size_t)i * columns + c + offset);
            const uint32_t found = detection_single_class(&d, column, per_class, selected);
            uint32_t total = count;
            for (uint32_t i = 0u; i < found; i++) {
                after_index[total] = selected[i] * columns + c + offset;
                after_score[total] = column[selected[i]];
                total++;
            }
            const uint32_t keep = total < detections ? total : detections;
            detection_partial_argsort(after_score, total, keep, d.sorted);
            for (uint32_t r = 0u; r < keep; r++) {
                const uint32_t from = d.sorted[r];
                d.sorted[r] = after_index[from];
                sorted_values[r] = after_score[from];
            }
            for (uint32_t r = 0u; r < keep; r++) {
                after_index[r] = d.sorted[r];
                after_score[r] = sorted_values[r];
            }
            count = keep;
        }
        for (uint32_t r = 0u; r < count; r++) {
            const uint32_t anchor = after_index[r] / columns;
            memcpy(&out_boxes[4u * r], &decoded[4u * anchor], 4u * sizeof(float));
            out_classes[r] = (float)(after_index[r] - anchor * columns - offset);
            out_scores[r] = after_score[r];
        }
    } else {
        /* Each box's best class, first on ties, then one suppression. */
        for (uint32_t i = 0u; i < boxes; i++) {
            uint32_t best = 0u;
            for (uint32_t c = 1u; c < classes; c++) {
                if (detection_value(scores, dtype, sq, (size_t)i * columns + offset + c) >
                    detection_value(scores, dtype, sq, (size_t)i * columns + offset + best))
                    best = c;
            }
            class_of[i] = best;
            column[i] = detection_value(scores, dtype, sq, (size_t)i * columns + offset + best);
        }
        count = detection_single_class(&d, column, detections, selected);
        for (uint32_t r = 0u; r < count; r++) {
            memcpy(&out_boxes[4u * r], &decoded[4u * selected[r]], 4u * sizeof(float));
            out_classes[r] = (float)class_of[selected[r]];
            out_scores[r] = column[selected[r]];
        }
    }
    /* Rows past the count are zero; TFLite Micro's fast form leaves them unwritten. */
    for (uint32_t r = count; r < detections; r++) {
        memset(&out_boxes[4u * r], 0, 4u * sizeof(float));
        out_classes[r] = 0.0f;
        out_scores[r] = 0.0f;
    }
    out_count[0] = (float)count;
    return 0;
}

int tigris_arg_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                       uint16_t op_index, tigris_mem_t *mem)
{
    int32_t outer, reduced, inner;
    if (op->num_inputs != 1u || op->num_outputs != 1u ||
        axis_extents(plan, op, op_index, mem, &outer, &reduced, &inner) != 0)
        return -1;
    uint16_t src = tigris_op_inputs(plan, op)[0];
    uint16_t dst = tigris_op_outputs(plan, op)[0];
    uint8_t dtype = plan->tensors[src].dtype;
    const void *input = tigris_mem_tensor_ptr(mem, src);
    int32_t *output = (int32_t *)tigris_mem_tensor_ptr(mem, dst);
    if (!input || !output || (dtype != 1u && dtype != 3u) ||
        plan->tensors[dst].dtype != 6u ||
        (uint64_t)outer * (uint64_t)inner != independent_band_numel(plan, dst, mem))
        return -1;
    for (int32_t o = 0; o < outer; o++) {
        for (int32_t i = 0; i < inner; i++) {
            size_t base = (size_t)o * (size_t)reduced * (size_t)inner + (size_t)i;
            float best = dtype == 1u ? ((const float *)input)[base] : (float)((const int8_t *)input)[base];
            int32_t index = 0;
            for (int32_t a = 1; a < reduced; a++) {
                size_t pos = base + (size_t)a * (size_t)inner;
                float value = dtype == 1u ? ((const float *)input)[pos] : (float)((const int8_t *)input)[pos];
                if ((op->op_type == TIGRIS_OP_ARG_MAX && value > best) ||
                    (op->op_type == TIGRIS_OP_ARG_MIN && value < best)) {
                    best = value;
                    index = a;
                }
            }
            output[(size_t)o * (size_t)inner + (size_t)i] = index;
        }
    }
    return 0;
}

int tigris_reduce_all_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                              uint16_t op_index, tigris_mem_t *mem)
{
    int32_t outer, reduced, inner;
    if (op->num_inputs != 1u || op->num_outputs != 1u ||
        tigris_rank3_axis_extents(plan, op, op_index, mem, &outer, &reduced, &inner) != 0)
        return -1;
    const uint16_t src = tigris_op_inputs(plan, op)[0];
    const uint16_t dst = tigris_op_outputs(plan, op)[0];
    const uint8_t *x = (const uint8_t *)tigris_mem_tensor_ptr(mem, src);
    uint8_t *y = (uint8_t *)tigris_mem_tensor_ptr(mem, dst);
    if (x == NULL || y == NULL || plan->tensors[src].dtype != 9u || plan->tensors[dst].dtype != 9u ||
        (uint64_t)outer * (uint64_t)inner != independent_band_numel(plan, dst, mem))
        return -1;
    for (int32_t o = 0; o < outer; o++) {
        for (int32_t i = 0; i < inner; i++) {
            uint8_t every = 1u;
            for (int32_t a = 0; a < reduced; a++) {
                const uint8_t value = x[((size_t)o * (size_t)reduced + (size_t)a) * (size_t)inner + (size_t)i];
                if (value > 1u)
                    return -1;
                every &= value;
            }
            y[(size_t)o * (size_t)inner + (size_t)i] = every;
        }
    }
    return 0;
}

static int kern_reduce_f32(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    int32_t outer, reduced, inner;
    if (op->num_inputs != 1u || op->num_outputs != 1u ||
        tigris_rank3_axis_extents(plan, op, op_index, mem, &outer, &reduced, &inner) != 0) return -1;
    const float *input = (const float *)tigris_mem_tensor_ptr(mem, tigris_op_inputs(plan, op)[0]);
    float *output = (float *)tigris_mem_tensor_ptr(mem, tigris_op_outputs(plan, op)[0]);
    if (!input || !output) return -1;
    for (int32_t o = 0; o < outer; o++) {
        const float *src = input + (size_t)o * (size_t)reduced * (size_t)inner;
        float *dst = output + (size_t)o * (size_t)inner;
        for (int32_t i = 0; i < inner; i++) {
            float value = op->op_type == TIGRIS_OP_REDUCE_MAX ? -FLT_MAX
                        : op->op_type == TIGRIS_OP_REDUCE_MIN ? FLT_MAX : 0.0f;
            for (int32_t r = 0; r < reduced; r++) {
                float sample = src[(size_t)r * (size_t)inner + (size_t)i];
                if (op->op_type == TIGRIS_OP_REDUCE_SUM || op->op_type == TIGRIS_OP_REDUCE_MEAN)
                    value = sample + value;
                else if ((op->op_type == TIGRIS_OP_REDUCE_MAX && sample > value) ||
                         (op->op_type == TIGRIS_OP_REDUCE_MIN && sample < value)) value = sample;
            }
            dst[i] = op->op_type == TIGRIS_OP_REDUCE_MEAN ? value / (float)reduced : value;
        }
    }
    return 0;
}

static int kern_cumsum_f32(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    int32_t outer, reduced, inner;
    uint8_t length = 0;
    const uint8_t *options = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_CUMSUM_OPTIONS, &length);
    if (!options || length != 2u || options[0] > 1u || options[1] > 1u ||
        op->num_inputs != 1u || op->num_outputs != 1u ||
        tigris_rank3_axis_extents(plan, op, op_index, mem, &outer, &reduced, &inner) != 0) return -1;
    const uint16_t x = tigris_op_inputs(plan, op)[0];
    const uint16_t y = tigris_op_outputs(plan, op)[0];
    if (!tensor_shapes_equal(plan, &plan->tensors[x], &plan->tensors[y])) return -1;
    const float *input = (const float *)tigris_mem_tensor_ptr(mem, x);
    float *output = (float *)tigris_mem_tensor_ptr(mem, y);
    if (!input || !output) return -1;
    for (int32_t o = 0; o < outer; o++) {
        for (int32_t i = 0; i < inner; i++) {
            float sum = 0.0f;
            for (int32_t r = 0; r < reduced; r++) {
                int32_t step = options[1] != 0u ? reduced - 1 - r : r;
                size_t index = ((size_t)o * (size_t)reduced + (size_t)step) * (size_t)inner + (size_t)i;
                float sample = input[index];
                if (options[0] != 0u) output[index] = sum;
                sum += sample;
                if (options[0] == 0u) output[index] = sum;
            }
        }
    }
    return 0;
}

/* Declared in tigris_binary_operands.h, shared with the int8 kernels. */
int tigris_pad(const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
               const tigris_mem_t *mem, uint32_t element, const uint8_t *fill)
{
    uint8_t len = 0u;
    const uint8_t *pads = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_PADS, &len);
    if ((pads == NULL) || (op->num_inputs != 1u) || (op->num_outputs != 1u) ||
        (mem->tile.active && !tigris_op_independent_band(plan, op, op_index, mem->tile.row_tiled)) || (fill == NULL))
        return -1;
    const uint16_t x_index = tigris_op_inputs(plan, op)[0];
    const uint16_t y_index = tigris_op_outputs(plan, op)[0];
    const tigris_tensor_t *x = &plan->tensors[x_index];
    const tigris_tensor_t *y = &plan->tensors[y_index];
    const uint8_t rank = x->ndim;
    const uint8_t *src = (const uint8_t *)tigris_mem_tensor_ptr(mem, x_index);
    uint8_t *dst = (uint8_t *)tigris_mem_tensor_ptr(mem, y_index);
    if ((src == NULL) || (dst == NULL) || (rank == 0u) || (rank != y->ndim) ||
        (rank > 8u) || ((uint32_t)len != 8u * rank))
        return -1;
    int32_t in_shape[8], out_shape[8];
    memcpy(in_shape, tigris_tensor_shape(plan, x), (size_t)rank * 4u);
    memcpy(out_shape, tigris_tensor_shape(plan, y), (size_t)rank * 4u);
    int32_t lead[8];
    uint64_t out_count = 1u;
    for (uint8_t d = 0; d < rank; d++) {
        int32_t trail;
        memcpy(&lead[d], pads + 8u * d, sizeof(int32_t));
        memcpy(&trail, pads + 8u * d + 4u, sizeof(int32_t));
        if ((lead[d] < 0) || (trail < 0) || (in_shape[d] <= 0) ||
            ((int64_t)in_shape[d] + lead[d] + trail != (int64_t)out_shape[d]))
            return -1;
        out_count *= (uint64_t)out_shape[d];
    }
    if (out_count * element != y->size_bytes)
        return -1;
    if (mem->tile.active) {
        uint8_t axis = tigris_band_axis(plan, x, mem->tile.row_tiled);
        out_count = out_count / (uint32_t)out_shape[axis] * (uint32_t)mem->tile.out_h;
        in_shape[axis] = mem->tile.in_h;
        out_shape[axis] = mem->tile.out_h;
    }
    for (uint64_t i = 0; i < out_count; i++)
        memcpy(dst + i * element, fill, element);
    /* Copy one innermost run per position of the outer input axes. */
    const size_t run = (size_t)in_shape[rank - 1u] * element;
    int32_t position[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (;;) {
        uint64_t in_offset = 0u;
        uint64_t out_offset = 0u;
        for (uint8_t d = 0; d < rank; d++) {
            in_offset = in_offset * (uint64_t)in_shape[d] + (uint64_t)position[d];
            out_offset = out_offset * (uint64_t)out_shape[d] +
                         (uint64_t)(position[d] + lead[d]);
        }
        memcpy(dst + out_offset * element, src + in_offset * element, run);
        uint8_t axis = (uint8_t)(rank - 1u);
        while (axis > 0u) {
            axis--;
            position[axis]++;
            if (position[axis] < in_shape[axis])
                break;
            position[axis] = 0;
            if (axis == 0u)
                return 0;
        }
        if (rank == 1u)
            return 0;
    }
}

static int kern_pad(const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
                    tigris_mem_t *mem)
{
    /* The fill is the operator's weight when the model states one, else 0. */
    const float zero = 0.0f;
    const uint8_t *fill = (const uint8_t *)&zero;
    if (op->weight_idx != TIGRIS_NO_WEIGHT) {
        if (plan->weight_entries[op->weight_idx].size_bytes != sizeof(float))
            return -1;
        fill = (const uint8_t *)tigris_op_weight(plan, op);
    }
    return tigris_pad(plan, op, op_index, mem, sizeof(float), fill);
}

/**
 * Split a tensor into contiguous parts along its outermost stored axis.
 *
 * The loader admits only the split whose parts are runs of the input, so each
 * output is that many bytes taken in order. Nothing is interleaved and no
 * shape arithmetic is needed; the parts differ only in how much they take.
 */
static int kern_split(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const uint8_t *source = (const uint8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    const tigris_tensor_t *input = &plan->tensors[ins[0]];
    const int32_t *in_shape = tigris_tensor_shape(plan, input);
    if (source == NULL || op->spatial.kernel_h >= input->ndim)
        return -1;
    /* Each part is one run per position ahead of the split axis. */
    uint32_t positions = 1;
    for (uint32_t axis = 0; axis < op->spatial.kernel_h; axis++)
        positions *= mem->tile.active && axis == tigris_band_axis(plan, input, mem->tile.row_tiled)
                   ? (uint32_t)mem->tile.in_h : (uint32_t)in_shape[axis];
    uint32_t stride = tigris_tile_numel(plan, ins[0], mem) * tigris_dtype_size(input->dtype) / positions;
    uint32_t offset = 0;
    for (uint8_t i = 0; i < op->num_outputs; i++) {
        const tigris_tensor_t *part = &plan->tensors[outs[i]];
        uint8_t *destination = (uint8_t *)tigris_mem_tensor_ptr(mem, outs[i]);
        uint32_t run = tigris_tile_numel(plan, outs[i], mem) * tigris_dtype_size(part->dtype) / positions;
        if (destination == NULL)
            return -1;
        for (uint32_t q = 0; q < positions; q++)
            memcpy(destination + (size_t)q * run, source + (size_t)q * stride + offset, run);
        offset += run;
    }
    return 0;
}

static int kern_fully_connected(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    const float *W = (const float *)tigris_op_weight(plan, op);
    const float *B = (const float *)tigris_op_bias(plan, op);

    const tigris_tensor_t *y_tensor = &plan->tensors[outs[0]];
    const int32_t *y_shape = tigris_tensor_shape(plan, y_tensor);
    /* Gemm: Y = X * W^T + B. Input [N, IC], weight [OC, IC], output [N, OC].
     * N is 1 for a classifier head and the row count for a linear layer
     * applied per sequence position, which is the same shape the int8 kernel
     * has always accepted. */
    int N, OC;
    if (y_tensor->ndim >= 2) {
        N  = y_shape[0];
        OC = y_shape[1];
    } else {
        N  = 1;
        OC = y_shape[y_tensor->ndim - 1];
    }
    /* A row band computes its own rows against the whole weight, so only the
     * row count changes; the loaded operand already starts at the band. */
    if (mem->tile.active && mem->tile.row_tiled)
        N = (int)mem->tile.out_h;
    /* IC from weight: total weight elements / OC */
    const tigris_weight_entry_t *we = &plan->weight_entries[op->weight_idx];
    int IC = (int)(we->size_bytes / sizeof(float)) / OC;

    for (int n = 0; n < N; n++) {
        for (int oc = 0; oc < OC; oc++) {
            /* The bias follows the sum, as in TFLite's reference kernels. */
            float sum = 0.0f;
            for (int ic = 0; ic < IC; ic++)
                sum += W[oc * IC + ic] * X[n * IC + ic];
            Y[n * OC + oc] = apply_fused_act_f32(B ? sum + B[oc] : sum, op->fused_act);
        }
    }
    return 0;
}

/* Y = A * B with both operands activations. Axes are the model's own: the
 * trailing pair is the matrix, everything before it batches. The loader has
 * already checked that the batch extents agree and that the inner dimensions
 * meet, so this only walks them. MatMul is not in the loader's fused-activation
 * allow-list, so there is no activation to apply here. */
static int kern_matmul(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *A = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    const float *B = (const float *)tigris_mem_tensor_ptr(mem, ins[1]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);

    const tigris_tensor_t *a_tensor = &plan->tensors[ins[0]];
    const tigris_tensor_t *b_tensor = &plan->tensors[ins[1]];
    const int32_t *a_shape = tigris_tensor_shape(plan, a_tensor);
    const int32_t *b_shape = tigris_tensor_shape(plan, b_tensor);

    uint8_t last = (uint8_t)(a_tensor->ndim - 1u);
    int M = a_shape[last - 1u];
    int K = a_shape[last];
    int N = b_shape[last];

    /* A row band hands this kernel a band of the first operand's rows and the
     * whole of the second, and says how many rows in tile.out_h rather than in
     * the shape. The batch count and both inner extents are unchanged: a band
     * cuts the second to last axis and nothing else. */
    if (mem->tile.active && mem->tile.row_tiled && mem->tile.out_h > 0)
        M = mem->tile.out_h;

    int batches = 1;
    for (uint8_t axis = 0; axis + 2u <= last; axis++)
        batches *= a_shape[axis];

    for (int b = 0; b < batches; b++) {
        const float *a = A + (size_t)b * (size_t)M * (size_t)K;
        const float *w = B + (size_t)b * (size_t)K * (size_t)N;
        float *y = Y + (size_t)b * (size_t)M * (size_t)N;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++)
                    sum += a[m * K + k] * w[k * N + n];
                y[m * N + n] = sum;
            }
        }
    }
    return 0;
}

/* GlobalMaxPool: the maximum over every spatial position, per channel. The
 * counterpart of GlobalAveragePool, and like MaxPool it needs no requantization
 * because a maximum is one of the input values. */
static int kern_global_max_pool(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    if (!X || !Y)
        return -1;

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    int N = x_shape[0];
    int H = x_shape[1];
    int W = x_shape[2];
    int C = x_shape[3];

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            float best = X[(n * H * W) * C + c];
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    float v = X[((n * H + h) * W + w) * C + c];
                    if (v > best) best = v;
                }
            }
            Y[n * C + c] = best;
        }
    }
    return 0;
}

static int kern_reshape(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const void *X = tigris_mem_tensor_ptr(mem, ins[0]);
    void       *Y = tigris_mem_tensor_ptr(mem, outs[0]);
    /* A reshape moves no data, so under a tile it moves exactly the tile: the
     * element count the tile holds, not the tensor's. The int8 twin has
     * always done this; the float one copied the whole tensor, which a row
     * band would write past the end of. */
    const tigris_tensor_t *in = &plan->tensors[ins[0]];
    uint32_t elems = tigris_tensor_numel(plan, ins[0]);
    uint32_t sz = in->size_bytes;
    if (elems != 0u)
        sz = (in->size_bytes / elems) * tigris_tile_numel(plan, ins[0], mem);
    if (X != Y)
        memcpy(Y, X, sz);
    return 0;
}

static int kern_max_pool(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, C = w.in_c, OH = w.out_h, OW = w.out_w;
    int KH = w.kernel_h, KW = w.kernel_w, PT = w.pad_top, PL = w.pad_left;
    int SH = w.stride_h ? w.stride_h : 1;
    int SW = w.stride_w ? w.stride_w : 1;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int oh_g = oh + out_row_start;
            int base_h = oh_g * SH - PT - in_row_start;
            int kh0, kh1;
            tap_range(base_h, IH, KH, 1, &kh0, &kh1);
            for (int ow = 0; ow < OW; ow++) {
                int base_w = ow * SW - PL;
                int kw0, kw1;
                tap_range(base_w, IW, KW, 1, &kw0, &kw1);
                for (int c = 0; c < C; c++) {
                    float max_val = -FLT_MAX;
                    for (int kh = kh0; kh < kh1; kh++) {
                        int ih = base_h + kh;
                        for (int kw = kw0; kw < kw1; kw++) {
                            int iw = base_w + kw;
                            float v = X[((n * IH + ih) * IW + iw) * C + c];
                            if (v > max_val) max_val = v;
                        }
                    }
                    Y[((n * OH + oh_g) * OW + ow) * C + c] = max_val;
                }
            }
        }
    }
    return 0;
}

/* ONNX AveragePool with the representable default: exclude padded samples
 * from the divisor. The tiled executor supplies tile-local height and padding
 * so the same bounds checks are valid for full and tiled tensors. */
static int kern_avg_pool(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, C = w.in_c, OH = w.out_h, OW = w.out_w;
    int KH = w.kernel_h, KW = w.kernel_w, PT = w.pad_top, PL = w.pad_left;
    int SH = w.stride_h ? w.stride_h : 1;
    int SW = w.stride_w ? w.stride_w : 1;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;

    if (!X || !Y || KH <= 0 || KW <= 0)
        return -1;

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int oh_g = oh + out_row_start;
            int base_h = oh_g * SH - PT - in_row_start;
            int kh0, kh1;
            tap_range(base_h, IH, KH, 1, &kh0, &kh1);
            for (int ow = 0; ow < OW; ow++) {
                int base_w = ow * SW - PL;
                int kw0, kw1;
                tap_range(base_w, IW, KW, 1, &kw0, &kw1);
                /* The window's sample count is the size of the two ranges,
                 * the same number the per-tap counter arrived at. */
                int count = (kh1 - kh0) * (kw1 - kw0);
                if (count == 0)
                    return -1;
                for (int c = 0; c < C; c++) {
                    float sum = 0.0f;
                    for (int kh = kh0; kh < kh1; kh++) {
                        int ih = base_h + kh;
                        for (int kw = kw0; kw < kw1; kw++) {
                            int iw = base_w + kw;
                            float value = X[((n * IH + ih) * IW + iw) * C + c];
                            sum += op->op_type == TIGRIS_OP_L2_POOL ? value * value : value;
                        }
                    }
                    float value = sum / (float)count;
                    if (op->op_type == TIGRIS_OP_L2_POOL)
                        value = apply_fused_act_f32(sqrtf(value), op->fused_act);
                    Y[((n * OH + oh_g) * OW + ow) * C + c] = value;
                }
            }
        }
    }
    return 0;
}

/* Declared in tigris_kernel_window.h, shared with the int8 kernels. */
int tigris_concat_geometry(const tigris_plan_t *plan, const tigris_op_t *op,
                           const tigris_mem_t *mem, tigris_concat_geometry_t *g)
{
    const tigris_tensor_t *y = &plan->tensors[tigris_op_outputs(plan, op)[0]];
    const int32_t *y_shape = tigris_tensor_shape(plan, y);
    uint8_t rank = y->ndim;
    uint8_t axis = (rank == 4u && op->spatial.kernel_h == 0)
                 ? 3u : (uint8_t)op->spatial.kernel_h;
    int positions = 1;
    int inner = 1;

    if (axis == 0u || axis >= rank || (mem->tile.active && mem->tile.row_tiled < TIGRIS_BAND_LEADING && axis != rank - 1u))
        return -1;
    for (uint8_t j = 0; j < axis; j++)
        positions *= mem->tile.active && mem->tile.row_tiled >= TIGRIS_BAND_LEADING &&
                     j == tigris_band_axis(plan, y, mem->tile.row_tiled)
                   ? mem->tile.out_h : y_shape[j];
    for (uint8_t j = (uint8_t)(axis + 1u); j < rank; j++)
        inner *= mem->tile.active && mem->tile.row_tiled >= TIGRIS_BAND_LEADING &&
                 j == tigris_band_axis(plan, y, mem->tile.row_tiled)
               ? mem->tile.out_h : y_shape[j];
    if (mem->tile.active && mem->tile.row_tiled < TIGRIS_BAND_LEADING) {
        positions = y_shape[0] * mem->tile.out_h;
        if (rank == 4u)
            positions *= mem->tile.out_w;
    }
    g->axis = axis;
    g->positions = positions;
    g->inner = inner;
    g->total = y_shape[axis] * inner;
    return 0;
}

/* A constant leading part, which is how a learned token is prepended to a
 * sequence. The plan names it as the operator's weight and the loader has
 * already checked that its bytes are the ones the inputs leave over, so
 * its extent is whatever they do not cover. */
int tigris_concat_leading(const tigris_plan_t *plan, const tigris_op_t *op, const tigris_mem_t *mem,
                          const tigris_concat_geometry_t *g, void *output, size_t element)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint8_t *constant;
    int leading = g->total;

    if (op->weight_idx == TIGRIS_NO_WEIGHT)
        return 0;
    constant = (const uint8_t *)tigris_op_weight(plan, op);
    for (int i = 0; i < op->num_inputs; i++)
        leading -= tigris_tensor_shape(plan, &plan->tensors[ins[i]])[g->axis] * g->inner;
    if (constant == NULL || mem->tile.active || leading <= 0)
        return -1;
    for (int p = 0; p < g->positions; p++) {
        memcpy((uint8_t *)output + (size_t)p * (size_t)g->total * element,
               constant + (size_t)p * (size_t)leading * element, (size_t)leading * element);
    }
    return leading;
}

static int kern_concat(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    float *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);

    tigris_concat_geometry_t g;
    if (tigris_concat_geometry(plan, op, mem, &g) != 0)
        return -1;

    int out_c_offset = tigris_concat_leading(plan, op, mem, &g, Y, sizeof(float));
    if (out_c_offset < 0)
        return -1;

    for (int i = 0; i < op->num_inputs; i++) {
        const float *Xi = (const float *)tigris_mem_tensor_ptr(mem, ins[i]);
        const int32_t *xi_shape = tigris_tensor_shape(plan, &plan->tensors[ins[i]]);
        int Ci = xi_shape[g.axis] * g.inner;

        if (Xi == NULL)
            return -1;
        for (int q = 0; q < g.positions; q++) {
            memcpy(Y + (size_t)q * g.total + out_c_offset,
                   Xi + (size_t)q * Ci, (size_t)Ci * sizeof(float));
        }
        out_c_offset += Ci;
    }
    return 0;
}

float tigris_resize_explicit_scale(const tigris_plan_t *plan, const tigris_op_t *op, int axis)
{
    float scale = 0.0f;
    if (plan->num_op_attributes > 0u) {
        const uint8_t *data = tigris_op_attribute_data(
            plan, (uint16_t)(op - plan->ops), TIGRIS_OP_ATTR_RESIZE_SCALES, NULL);
        if (data != NULL) memcpy(&scale, data + (size_t)axis * sizeof(float), sizeof(scale));
    }
    return op->spatial.kernel_h == 2 ? 0.0f : scale;
}

float tigris_resize_scale(int input, int output, int convention)
{
    return convention == 2 && output > 1
        ? (float)(input - 1) / (float)(output - 1)
        : (float)input / (float)output;
}

void tigris_resize_position(int index, int input, int output, int convention, float explicit_scale,
                            float *position, int *lower, int *upper)
{
    float scale = explicit_scale > 0.0f ? 1.0f / explicit_scale
                                         : tigris_resize_scale(input, output, convention);
    *position = convention == 0 ? ((float)index + 0.5f) * scale - 0.5f
                               : (float)index * scale;
    int lo = (int)floorf(*position);
    int hi = (int)ceilf(*position);
    *lower = lo > 0 ? lo : 0;
    *upper = hi < input - 1 ? hi : input - 1;
}

int tigris_resize_nearest(int index, int input, int output, int convention, float explicit_scale)
{
    float offset = convention == 3 ? 0.5f : 0.0f;
    float scale = explicit_scale > 0.0f ? 1.0f / explicit_scale
                                         : tigris_resize_scale(input, output, convention);
    float position = ((float)index + offset) * scale;
    int sample = (int)(convention == 2 ? roundf(position) : floorf(position));
    return sample < input ? sample : input - 1;
}

int32_t tigris_resize_scale_s8(int input, int output, int convention, float explicit_scale)
{
    int in_extent = convention == 2 && output > 1 ? input - 1 : input;
    int out_extent = convention == 2 && output > 1 ? output - 1 : output;
    int64_t numerator = (int64_t)1024 * in_extent + (int64_t)out_extent / 2;
    if ((int64_t)1024 * input + (int64_t)output / 2 > INT32_MAX || numerator > INT32_MAX) return -1;
    int64_t scale = numerator / out_extent;
    if (explicit_scale > 0.0f) {
        double scaled_ratio = floor(1024.0 / (double)explicit_scale + 0.5);
        if (scaled_ratio > (double)INT32_MAX) return -1;
        scale = (int64_t)scaled_ratio;
    }
    return (int32_t)scale;
}

int tigris_resize_position_s8(int index, int input, int convention, int32_t scale,
                              int32_t *position, int32_t *lower, int32_t *upper)
{
    if (scale < 0) return 0;
    int64_t scaled = (int64_t)index * scale + (convention == 0 ? (int64_t)scale / 2 : 0);
    if (scaled > INT32_MAX) return 0;
    int64_t pos = scaled - (convention == 0 ? 512 : 0);
    if (pos > INT32_MAX - 1023) return 0;
    int32_t lo = (int32_t)(pos / 1024);
    int32_t hi = (int32_t)((pos + 1023) / 1024);
    *position = (int32_t)pos;
    *lower = lo > 0 ? lo : 0;
    *upper = hi < input - 1 ? hi : input - 1;
    return *lower < input && *upper >= 0;
}

static int resize_uses_integer_coordinates(const tigris_plan_t *plan, const tigris_op_t *op)
{
    const tigris_tensor_t *input = &plan->tensors[tigris_op_inputs(plan, op)[0]];
    const tigris_quant_param_t *iq = tigris_tensor_quant(plan, input);
    const tigris_quant_param_t *oq = tigris_tensor_quant(
        plan, &plan->tensors[tigris_op_outputs(plan, op)[0]]);
    return op->op_type == TIGRIS_OP_RESIZE_LINEAR && input->dtype == 3 &&
        iq != NULL && oq != NULL && iq->scale == oq->scale && iq->zero_point == oq->zero_point;
}

int tigris_resize_source_rows(const tigris_plan_t *plan, const tigris_op_t *op,
                              int first, int end, int32_t *source_first)
{
    int input = tigris_tensor_shape(plan, &plan->tensors[tigris_op_inputs(plan, op)[0]])[1];
    int output = tigris_tensor_shape(plan, &plan->tensors[tigris_op_outputs(plan, op)[0]])[1];
    int mode = op->spatial.kernel_h;
    float explicit_scale = tigris_resize_explicit_scale(plan, op, 0);
    int lo, hi;
    if (op->op_type == TIGRIS_OP_RESIZE) {
        lo = tigris_resize_nearest(first, input, output, mode, explicit_scale);
        hi = tigris_resize_nearest(end - 1, input, output, mode, explicit_scale);
    } else if (resize_uses_integer_coordinates(plan, op)) {
        int32_t position, lower, upper;
        int32_t scale = tigris_resize_scale_s8(input, output, mode, explicit_scale);
        if (!tigris_resize_position_s8(first, input, mode, scale, &position, &lower, &upper))
            return 0;
        lo = lower;
        if (!tigris_resize_position_s8(end - 1, input, mode, scale, &position, &lower, &upper))
            return 0;
        hi = upper;
    } else {
        float position;
        int unused;
        tigris_resize_position(first, input, output, mode, explicit_scale, &position, &lo, &unused);
        tigris_resize_position(end - 1, input, output, mode, explicit_scale, &position, &unused, &hi);
    }
    *source_first = lo;
    return hi - lo + 1;
}

int tigris_resize_max_rows(const tigris_plan_t *plan, const tigris_op_t *op, int rows)
{
    int input = tigris_tensor_shape(plan, &plan->tensors[tigris_op_inputs(plan, op)[0]])[1];
    int output = tigris_tensor_shape(plan, &plan->tensors[tigris_op_outputs(plan, op)[0]])[1];
    float explicit_scale = tigris_resize_explicit_scale(plan, op, 0);
    int taps = op->op_type == TIGRIS_OP_RESIZE_LINEAR ? 2 : 1;
    int64_t span = taps;
    if (rows > 1 && resize_uses_integer_coordinates(plan, op)) {
        int in_extent = op->spatial.kernel_h == 2 && output > 1 ? input - 1 : input;
        int out_extent = op->spatial.kernel_h == 2 && output > 1 ? output - 1 : output;
        int64_t scale = ((int64_t)1024 * in_extent + (int64_t)out_extent / 2) / out_extent;
        if (explicit_scale > 0.0f) scale = (int64_t)floor(1024.0 / (double)explicit_scale + 0.5);
        span += ((int64_t)(rows - 1) * scale + 1023) / 1024;
    } else if (rows > 1) {
        /* One extra row covers float rounding at the two band endpoints. */
        float scale = explicit_scale > 0.0f ? 1.0f / explicit_scale
            : tigris_resize_scale(input, output, op->spatial.kernel_h);
        span += (int64_t)ceil((double)(rows - 1) * (double)scale) + 1;
    }
    return span < input ? (int)span : input;
}

static int kern_resize_linear(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const float *X = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float       *Y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);

    int N  = x_shape[0];
    int IH = x_shape[1];
    int IW = x_shape[2];
    int C  = x_shape[3];
    int OH = y_shape[1];
    int OW = y_shape[2];
    float scale_h = tigris_resize_explicit_scale(plan, op, 0);
    float scale_w = tigris_resize_explicit_scale(plan, op, 1);
    int out_origin = 0;
    int in_origin = 0;

    if (X == NULL || Y == NULL || op->spatial.kernel_h > 2)
        return -1;
    if (mem->tile.active) {
        IH = mem->tile.in_h;
        OH = mem->tile.out_h;
        IW = mem->tile.in_w;
        OW = mem->tile.out_w;
        out_origin = mem->tile.out_row_origin;
        in_origin = mem->tile.in_row_origin;
    }

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            float fy;
            int y0, y1;
            float wy;
            tigris_resize_position(oh + out_origin, x_shape[1], y_shape[1],
                                   op->spatial.kernel_h, scale_h, &fy, &y0, &y1);
            wy = fy - (float)y0;
            y0 -= in_origin;
            y1 -= in_origin;
            if (y0 < 0 || y1 >= IH) return -1;
            for (int ow = 0; ow < OW; ow++) {
                float fx;
                int x0, x1;
                float wx;
                const float *r0;
                const float *r1;
                float *dst;
                tigris_resize_position(ow, x_shape[2], y_shape[2],
                                       op->spatial.kernel_h, scale_w, &fx, &x0, &x1);
                wx = fx - (float)x0;
                r0 = X + ((size_t)(n * IH + y0) * (size_t)IW) * (size_t)C;
                r1 = X + ((size_t)(n * IH + y1) * (size_t)IW) * (size_t)C;
                dst = Y + ((size_t)(n * OH + oh) * (size_t)OW + (size_t)ow) *
                      (size_t)C;
                for (int c = 0; c < C; c++) {
                    dst[c] = r0[(size_t)x0 * C + c] * (1.0f - wy) * (1.0f - wx) +
                             r1[(size_t)x0 * C + c] * wy * (1.0f - wx) +
                             r0[(size_t)x1 * C + c] * (1.0f - wy) * wx +
                             r1[(size_t)x1 * C + c] * wy * wx;
                }
            }
        }
    }
    return 0;
}

/* Declared in tigris_kernel_window.h, shared with the int8 kernels. */
#if TIGRIS_KERNEL_F32_RESIZE || TIGRIS_KERNEL_S8_RESIZE
int tigris_resize_nearest_execute(const tigris_plan_t *plan, const tigris_op_t *op,
                                  tigris_mem_t *mem, uint32_t element,
                                  tigris_pixel_copy_fn copy, const void *ctx)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const uint8_t *X = (const uint8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    uint8_t       *Y = (uint8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);

    int N  = x_shape[0];
    int IH = x_shape[1];
    int IW = x_shape[2];
    int C  = x_shape[3];
    int OH = y_shape[1];
    int OW = y_shape[2];

    if (X == NULL || Y == NULL || op->spatial.kernel_h > 3) return -1;

    /* Under a tile the buffers hold a band, and which source row an output
     * row takes is a function of its global index, not of its position in
     * the band. The executor publishes where the band starts. */
    float scale_h = tigris_resize_explicit_scale(plan, op, 0);
    float scale_w = tigris_resize_explicit_scale(plan, op, 1);
    int out_origin = 0;
    int in_origin = 0;
    if (mem->tile.active) {
        IH = mem->tile.in_h;
        OH = mem->tile.out_h;
        IW = mem->tile.in_w;
        OW = mem->tile.out_w;
        out_origin = mem->tile.out_row_origin;
        in_origin = mem->tile.in_row_origin;
    }

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int ih = tigris_resize_nearest(oh + out_origin, x_shape[1], y_shape[1],
                                           op->spatial.kernel_h, scale_h) - in_origin;
            if (ih < 0 || ih >= IH) return -1;
            for (int ow = 0; ow < OW; ow++) {
                int iw = tigris_resize_nearest(ow, x_shape[2], y_shape[2], op->spatial.kernel_h, scale_w);
                const uint8_t *src = X + (size_t)(((n * IH + ih) * IW + iw) * C) * element;
                uint8_t *dst = Y + (size_t)(((n * OH + oh) * OW + ow) * C) * element;
                if (copy == NULL)
                    memcpy(dst, src, (size_t)C * element);
                else
                    copy(dst, src, C, ctx);
            }
        }
    }
    return 0;
}
#endif

/* The permutation walks below move one element at a time. Handing each of
 * those to memcpy costs a call plus the library's own size descent before a
 * single byte moves: 27 instructions per element on Cortex-M4 against 3 for a
 * typed store. Every dtype the runtime carries is 1 or 4 bytes wide, and a
 * tensor is aligned to at least TIGRIS_TENSOR_ALIGN, so the typed forms cover
 * every plan in practice and memcpy stays for anything else. */
/* Ranks above this fall back to the general index walk rather than carry a
 * larger odometer. */
#define TIGRIS_TRANSPOSE_MAX_RANK 8

static int transpose_elements_are_typed(
    const void *dst, const void *src, uint32_t element_size)
{
    uintptr_t bits = (uintptr_t)dst | (uintptr_t)src;
    if (element_size == 1u)
        return 1;
    if (element_size != 4u)
        return 0;
    return (bits & (uintptr_t)3) == 0u;
}

/* One packed [rows, cols] matrix transposed into [cols, rows]. `typed` is
 * what transpose_elements_are_typed said about this pair of pointers. */
static void transpose_matrix(
    uint8_t *dst, const uint8_t *src,
    int32_t rows, int32_t cols, uint32_t element_size, int typed)
{
    if (typed && element_size == 4u) {
        const uint32_t *s32 = (const uint32_t *)(const void *)src;
        uint32_t *d32 = (uint32_t *)(void *)dst;
        for (int32_t r = 0; r < rows; r++) {
            const uint32_t *row = s32 + (size_t)r * (size_t)cols;
            uint32_t *col = d32 + (size_t)r;
            for (int32_t c = 0; c < cols; c++)
                col[(size_t)c * (size_t)rows] = row[c];
        }
    } else if (typed && element_size == 1u) {
        for (int32_t r = 0; r < rows; r++) {
            const uint8_t *row = src + (size_t)r * (size_t)cols;
            uint8_t *col = dst + (size_t)r;
            for (int32_t c = 0; c < cols; c++)
                col[(size_t)c * (size_t)rows] = row[c];
        }
    } else {
        for (int32_t r = 0; r < rows; r++) {
            for (int32_t c = 0; c < cols; c++) {
                memcpy(dst + ((size_t)c * (size_t)rows + (size_t)r) *
                                 element_size,
                       src + ((size_t)r * (size_t)cols + (size_t)c) *
                                 element_size,
                       element_size);
            }
        }
    }
}

int tigris_transpose_execute(
    const tigris_plan_t *plan, const tigris_op_t *op,
    uint16_t op_index, tigris_mem_t *mem)
{
    if (!plan || !op || !mem || op->num_inputs != 1 || op->num_outputs != 1)
        return -1;
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const tigris_tensor_t *input = &plan->tensors[ins[0]];
    const tigris_tensor_t *output = &plan->tensors[outs[0]];
    uint8_t rank = 0;
    const uint8_t *perm = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_TRANSPOSE_PERM, &rank);
    if (!perm || rank != input->ndim || output->ndim != rank ||
        input->size_bytes != output->size_bytes)
        return -1;
    const uint8_t *src = (const uint8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    uint8_t *dst = (uint8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    if (!src || !dst)
        return -1;
    int32_t input_shape[TIGRIS_TRANSPOSE_MAX_RANK];
    int32_t output_shape[TIGRIS_TRANSPOSE_MAX_RANK];
    if (rank > TIGRIS_TRANSPOSE_MAX_RANK) return -1;
    memcpy(input_shape, tigris_tensor_shape(plan, input), (size_t)rank * sizeof(int32_t));
    memcpy(output_shape, tigris_tensor_shape(plan, output), (size_t)rank * sizeof(int32_t));
    uint32_t elements = 1;
    for (uint8_t axis = 0; axis < rank; axis++) {
        if (output_shape[axis] <= 0 || perm[axis] >= rank)
            return -1;
        elements *= (uint32_t)output_shape[axis];
    }
    if (elements == 0 || input->size_bytes % elements != 0)
        return -1;
    uint32_t element_size = input->size_bytes / elements;
    if (mem->tile.active && mem->tile.row_tiled >= TIGRIS_BAND_AXIS_BASE) {
        if (!tigris_op_independent_band(plan, op, op_index, mem->tile.row_tiled)) return -1;
        uint8_t axis = tigris_band_axis(plan, input, mem->tile.row_tiled);
        elements = elements / (uint32_t)output_shape[axis] * (uint32_t)mem->tile.out_h;
        input_shape[axis] = mem->tile.in_h;
        output_shape[axis] = mem->tile.out_h;
    }

    /* A conversion stage hands this kernel a packed [batch, in_h, in_w] slice
     * of the input and expects a packed [batch, out_h, out_w] slice of the
     * output. Whatever the tensor's rank, the permutation a conversion
     * performs is a plain matrix transpose once the axes that keep their
     * relative order are read as one, so the slice is transposed directly
     * rather than through the general index walk below. */
    if (mem->tile.active && mem->tile.transposed_tile) {
        int32_t batch = mem->tile.transpose_outer;
        int32_t rows = mem->tile.in_h;
        int32_t cols = mem->tile.in_w;
        if (batch <= 0 || rows <= 0 || cols <= 0 ||
            mem->tile.out_h != cols || mem->tile.out_w != rows)
            return -1;
        /* The axes behind the swapped pair travel with the element, so the
         * slice is a matrix of blocks rather than of scalars. The executor
         * states how many elements a position holds, because the slice is a
         * band and the tensor's own shape describes the whole. */
        int32_t block = mem->tile.transpose_block > 0
                            ? mem->tile.transpose_block : 1;
        uint32_t block_size = element_size * (uint32_t)block;
        int typed = transpose_elements_are_typed(dst, src, block_size);
        for (int32_t n = 0; n < batch; n++) {
            const uint8_t *src_n =
                src + (size_t)n * (size_t)rows * (size_t)cols * block_size;
            uint8_t *dst_n =
                dst + (size_t)n * (size_t)rows * (size_t)cols * block_size;
            transpose_matrix(dst_n, src_n, rows, cols, block_size, typed);
        }
        return 0;
    }

    /* The input index the next output element reads is the current one plus a
     * per-axis step, so the walk carries an odometer instead of rebuilding the
     * whole index. What it replaces is a divide and a modulo per axis per
     * element, plus an inner loop that rebuilt each axis stride from scratch,
     * which made the old walk quadratic in the rank. Measured on a rank-4
     * [1,64,64,16] float transpose: 157 instructions per element before, 16.3
     * after, bit-identical over all 65,536. */
    if (rank <= TIGRIS_TRANSPOSE_MAX_RANK) {
        uint32_t input_stride[TIGRIS_TRANSPOSE_MAX_RANK];
        uint32_t step[TIGRIS_TRANSPOSE_MAX_RANK];
        int32_t coordinate[TIGRIS_TRANSPOSE_MAX_RANK];
        uint32_t stride = 1;
        for (uint8_t reverse_axis = rank; reverse_axis > 0u; reverse_axis--) {
            uint8_t axis = reverse_axis - 1u;
            input_stride[axis] = stride;
            stride *= (uint32_t)input_shape[axis];
        }
        for (uint8_t axis = 0; axis < rank; axis++) {
            step[axis] = input_stride[perm[axis]];
            coordinate[axis] = 0;
        }

        int typed = transpose_elements_are_typed(dst, src, element_size);
        uint8_t last = rank - 1u;
        uint32_t input_index = 0;
        for (uint32_t output_index = 0; output_index < elements;
             output_index++) {
            if (typed && element_size == 4u) {
                ((uint32_t *)(void *)dst)[output_index] =
                    ((const uint32_t *)(const void *)src)[input_index];
            } else if (typed && element_size == 1u) {
                dst[output_index] = src[input_index];
            } else {
                memcpy(dst + (size_t)output_index * element_size,
                       src + (size_t)input_index * element_size, element_size);
            }
            /* The last axis carries for one element in output_shape[last],
             * so it is worth stepping without entering the carry loop. */
            coordinate[last]++;
            input_index += step[last];
            if (coordinate[last] >= output_shape[last]) {
                input_index -= step[last] * (uint32_t)output_shape[last];
                coordinate[last] = 0;
                for (uint8_t reverse_axis = last; reverse_axis > 0u;
                     reverse_axis--) {
                    uint8_t axis = reverse_axis - 1u;
                    coordinate[axis]++;
                    input_index += step[axis];
                    if (coordinate[axis] < output_shape[axis])
                        break;
                    input_index -= step[axis] * (uint32_t)output_shape[axis];
                    coordinate[axis] = 0;
                }
            }
        }
        return 0;
    }

    for (uint32_t output_index = 0; output_index < elements; output_index++) {
        uint32_t remainder = output_index;
        uint32_t input_index = 0;
        for (uint8_t reverse_axis = rank; reverse_axis > 0; reverse_axis--) {
            uint8_t output_axis = reverse_axis - 1u;
            uint32_t coordinate = remainder % (uint32_t)output_shape[output_axis];
            remainder /= (uint32_t)output_shape[output_axis];
            uint32_t stride = 1;
            for (uint8_t axis = perm[output_axis] + 1u; axis < rank; axis++)
                stride *= (uint32_t)input_shape[axis];
            input_index += coordinate * stride;
        }
        memcpy(dst + (size_t)output_index * element_size,
               src + (size_t)input_index * element_size, element_size);
    }
    return 0;
}

/* One LSTM gate for unit u: the input projection plus its bias, then the
 * recurrent projection, added as TFLite Micro adds them. */
static float lstm_gate_f32(const float *w_in, const float *w_rec, const float *bias,
                           const float *x, const float *h, size_t features, size_t units,
                           size_t u)
{
    float in = 0.0f, rec = 0.0f;
    for (size_t k = 0; k < features; k++)
        in += x[k] * w_in[u * features + k];
    for (size_t k = 0; k < units; k++)
        rec += h[k] * w_rec[u * units + k];
    return (in + bias[u]) + (rec + 0.0f);
}

/* Unidirectional sequence LSTM in TFLite Micro's order of operations: per
 * step, gates i, f, c, o from the input and the previous hidden state, the
 * cell f * c + i * g, clipped when a clip is set, and the hidden state
 * tanh(c) * o. Each step's hidden state is written to its output row first and
 * becomes the state once every unit has read the previous one. The states
 * start from the state inputs, or without them from the initial constants or
 * zero. */
static int kern_lstm_f32(const tigris_plan_t *plan, const tigris_op_t *op,
                         uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const uint8_t stateful = op->num_inputs == 3u ? 1u : 0u;
    const float *x = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    const float *h_in = stateful ? (const float *)tigris_mem_tensor_ptr(mem, ins[1]) :
                        (const float *)tigris_op_constant(plan, op_index, 12u);
    const float *c_in = stateful ? (const float *)tigris_mem_tensor_ptr(mem, ins[2]) :
                        (const float *)tigris_op_constant(plan, op_index, 13u);
    float *y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    float *h = (float *)tigris_mem_tensor_ptr(mem, outs[1]);
    float *c = (float *)tigris_mem_tensor_ptr(mem, outs[2]);
    const uint8_t *params = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_LSTM, NULL);
    const float *w[12];
    for (uint8_t k = 0u; k < 12u; k++) {
        w[k] = (const float *)tigris_op_constant(plan, op_index, k);
        if (!w[k]) return -1;
    }
    if (!x || (stateful && !h_in) || ((h_in == NULL) != (c_in == NULL)) || !y || !h || !c ||
        !params)
        return -1;
    int32_t time_major;
    float clip;
    memcpy(&time_major, params, sizeof(time_major));
    memcpy(&clip, params + 4, sizeof(clip));
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *ys = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const size_t steps = (size_t)(time_major ? xs[0] : xs[1]);
    const size_t batch = mem->tile.active ? (size_t)mem->tile.out_h :
                         (size_t)(time_major ? xs[1] : xs[0]);
    const size_t features = (size_t)xs[2], units = (size_t)ys[2];
    /* A band reads its rows of the initial constants; state inputs come banded. */
    const size_t origin = (!stateful && mem->tile.active) ? (size_t)mem->tile.out_row_origin : 0u;
    if (h_in) {
        memmove(h, h_in + origin * units, batch * units * sizeof(float));
        memmove(c, c_in + origin * units, batch * units * sizeof(float));
    } else {
        memset(h, 0, batch * units * sizeof(float));
        memset(c, 0, batch * units * sizeof(float));
    }
    for (size_t b = 0; b < batch; b++) {
        float *hb = h + b * units, *cb = c + b * units;
        for (size_t t = 0; t < steps; t++) {
            const size_t row = time_major ? t * batch + b : b * steps + t;
            const float *xt = x + row * features;
            float *yt = y + row * units;
            for (size_t u = 0; u < units; u++) {
                const float i = logistic_f32(lstm_gate_f32(w[0], w[4], w[8], xt, hb, features, units, u));
                const float f = logistic_f32(lstm_gate_f32(w[1], w[5], w[9], xt, hb, features, units, u));
                const float g = tanhf(lstm_gate_f32(w[2], w[6], w[10], xt, hb, features, units, u));
                const float o = logistic_f32(lstm_gate_f32(w[3], w[7], w[11], xt, hb, features, units, u));
                float carried = f * cb[u];
                const float update = i * g;
                carried = carried + update;
                if (clip > 0.0f)
                    carried = fmaxf(fminf(clip, carried), -clip);
                cb[u] = carried;
                yt[u] = tanhf(carried) * o;
            }
            memcpy(hb, yt, units * sizeof(float));
        }
    }
    return 0;
}

/* Row u of the product of the [rows, width] weights w with v, plus the bias. */
static float gru_projection_f32(const float *w, const float *v, size_t width, size_t u,
                                const float *bias)
{
    float sum = bias ? bias[u] : 0.0f;
    for (size_t k = 0; k < width; k++)
        sum += w[u * width + k] * v[k];
    return sum;
}

/* Forward GRU as ONNX defines it, gates z, r, h: z and r are the logistic of
 * the input and recurrent projections with both biases, the candidate the tanh
 * of the input projection plus the recurrent one, taken of r * h before the
 * product (linear_before_reset 0) or multiplied by r after it (1), and the next
 * state (1 - z) * candidate + z * h. Per batch row, the working memory holds
 * the previous state and r * h, so the state is written in place. */
static int kern_gru_f32(const tigris_plan_t *plan, const tigris_op_t *op,
                        uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const uint8_t first = op->num_outputs == 3u ? 1u : 0u;
    const float *x = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    float *y = first ? (float *)tigris_mem_tensor_ptr(mem, outs[0]) : NULL;
    float *h = (float *)tigris_mem_tensor_ptr(mem, outs[first]);
    float *work = (float *)tigris_mem_tensor_ptr(mem, outs[first + 1u]);
    const float *w = (const float *)tigris_op_constant(plan, op_index, 0u);
    const float *r = (const float *)tigris_op_constant(plan, op_index, 1u);
    const float *b = (const float *)tigris_op_constant(plan, op_index, 2u);
    const uint8_t given = op->num_inputs == 2u ? 1u : 0u;
    const float *initial = given ? (const float *)tigris_mem_tensor_ptr(mem, ins[1]) :
                           (const float *)tigris_op_constant(plan, op_index, 3u);
    const uint8_t *params = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_GRU, NULL);
    if (!x || (given && !initial) || (first && !y) || !h || !work || !w || !r || !b || !params)
        return -1;
    int32_t time_major, before_reset;
    memcpy(&time_major, params, sizeof(time_major));
    memcpy(&before_reset, params + 4, sizeof(before_reset));
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *hs = tigris_tensor_shape(plan, &plan->tensors[outs[first]]);
    const size_t steps = (size_t)(time_major ? xs[0] : xs[1]);
    const size_t batch = mem->tile.active ? (size_t)mem->tile.out_h :
                         (size_t)(time_major ? xs[1] : xs[0]);
    /* A band reads its rows of the initial constant; a state input comes banded. */
    const size_t origin = (!given && mem->tile.active) ? (size_t)mem->tile.out_row_origin : 0u;
    const size_t features = (size_t)xs[2], units = (size_t)hs[1];
    const float *wz = w, *wr = w + units * features, *wh = w + 2u * units * features;
    const float *rz = r, *rr = r + units * units, *rh = r + 2u * units * units;
    for (size_t n = 0; n < batch; n++) {
        float *hb = h + n * units, *previous = work + n * 2u * units, *reset = previous + units;
        if (initial)
            memcpy(hb, initial + (origin + n) * units, units * sizeof(float));
        else
            memset(hb, 0, units * sizeof(float));
        for (size_t t = 0; t < steps; t++) {
            const size_t row = time_major ? t * batch + n : n * steps + t;
            const float *xt = x + row * features;
            memcpy(previous, hb, units * sizeof(float));
            if (!before_reset)
                for (size_t u = 0; u < units; u++)
                    reset[u] = logistic_f32(gru_projection_f32(wr, xt, features, u, b + units) +
                                            gru_projection_f32(rr, previous, units, u, b + 4u * units)) *
                               previous[u];
            for (size_t u = 0; u < units; u++) {
                const float z = logistic_f32(gru_projection_f32(wz, xt, features, u, b) +
                                             gru_projection_f32(rz, previous, units, u, b + 3u * units));
                float candidate = gru_projection_f32(wh, xt, features, u, b + 2u * units);
                if (before_reset) {
                    const float gate = logistic_f32(
                        gru_projection_f32(wr, xt, features, u, b + units) +
                        gru_projection_f32(rr, previous, units, u, b + 4u * units));
                    candidate += gate * gru_projection_f32(rh, previous, units, u, b + 5u * units);
                } else {
                    candidate += gru_projection_f32(rh, reset, units, u, b + 5u * units);
                }
                candidate = tanhf(candidate);
                hb[u] = (1.0f - z) * candidate + z * previous[u];
            }
            if (y)
                memcpy(y + row * units, hb, units * sizeof(float));
        }
    }
    return 0;
}

/* SVDF: shift the state left by one element, write each filter's feature
 * projection into its newest slot, then per unit add the bias and the time
 * projections of its rank filters, in TFLite Micro's order of operations. */
static int kern_svdf_f32(const tigris_plan_t *plan, const tigris_op_t *op,
                         uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const float *x = (const float *)tigris_mem_tensor_ptr(mem, ins[0]);
    const float *previous = (const float *)tigris_mem_tensor_ptr(mem, ins[1]);
    float *y = (float *)tigris_mem_tensor_ptr(mem, outs[0]);
    float *state = (float *)tigris_mem_tensor_ptr(mem, outs[1]);
    const float *feature = (const float *)tigris_op_constant(plan, op_index, 0u);
    const float *time = (const float *)tigris_op_constant(plan, op_index, 1u);
    const float *bias = (const float *)tigris_op_constant(plan, op_index, 2u);
    const uint8_t *params = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_SVDF, NULL);
    if (!x || !previous || !y || !state || !feature || !time || !bias || !params)
        return -1;
    int32_t rank;
    memcpy(&rank, params, sizeof(rank));
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *ys = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const int32_t *ss = tigris_tensor_shape(plan, &plan->tensors[ins[1]]);
    const size_t batch = mem->tile.active ? (size_t)mem->tile.out_h : (size_t)xs[0];
    const size_t features = (size_t)xs[1], units = (size_t)ys[1];
    const size_t filters = units * (size_t)rank;
    const size_t memory = (size_t)ss[1] / filters;
    const size_t count = batch * filters * memory;
    memmove(state, previous + 1, (count - 1u) * sizeof(float));
    state[count - 1u] = previous[count - 1u];
    for (size_t b = 0; b < batch; b++) {
        for (size_t f = 0; f < filters; f++) {
            float dot = 0.0f;
            for (size_t k = 0; k < features; k++)
                dot += feature[f * features + k] * x[b * features + k];
            state[(b * filters + f) * memory + memory - 1u] = dot;
        }
    }
    for (size_t b = 0; b < batch; b++) {
        for (size_t u = 0; u < units; u++) {
            float sum = bias[u];
            for (size_t r = 0; r < (size_t)rank; r++) {
                const size_t f = u * (size_t)rank + r;
                float projection = 0.0f;
                for (size_t j = 0; j < memory; j++)
                    projection += time[f * memory + j] * state[(b * filters + f) * memory + j];
                sum += projection;
            }
            if (op->fused_act == TIGRIS_ACT_RELU)
                sum = sum > 0.0f ? sum : 0.0f;
            else if (op->fused_act == TIGRIS_ACT_RELU6)
                sum = sum > 0.0f ? (sum < 6.0f ? sum : 6.0f) : 0.0f;
            y[b * units + u] = sum;
        }
    }
    return 0;
}

/* Dispatch */

/* Declared in tigris_kernel_window.h. A case is built when either dtype's
 * kernel is selected; the loader refuses a plan whose dtype's kernel is not. */
int tigris_dispatch_generic(const tigris_plan_t *plan, const tigris_op_t *op,
                            uint16_t op_index, tigris_mem_t *mem)
{
    /* A build that selects none of these operators reads only op. */
    (void)plan;
    (void)op_index;
    (void)mem;
    switch ((tigris_op_type_t)op->op_type) {
#if TIGRIS_KERNEL_F32_GATHER || TIGRIS_KERNEL_S8_GATHER
    case TIGRIS_OP_GATHER: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_GATHER_ND || TIGRIS_KERNEL_S8_GATHER_ND
    case TIGRIS_OP_GATHER_ND: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_STRIDED_SLICE || TIGRIS_KERNEL_S8_STRIDED_SLICE
    case TIGRIS_OP_STRIDED_SLICE: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_MIRROR_PAD || TIGRIS_KERNEL_S8_MIRROR_PAD
    case TIGRIS_OP_MIRROR_PAD: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_REVERSE_V2 || TIGRIS_KERNEL_S8_REVERSE_V2
    case TIGRIS_OP_REVERSE_V2: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_EMBEDDING_LOOKUP || TIGRIS_KERNEL_S8_EMBEDDING_LOOKUP
    case TIGRIS_OP_EMBEDDING_LOOKUP: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_DYNAMIC_UPDATE_SLICE || TIGRIS_KERNEL_S8_DYNAMIC_UPDATE_SLICE
    case TIGRIS_OP_DYNAMIC_UPDATE_SLICE: return tigris_movement_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_LOGICAL_AND || TIGRIS_KERNEL_S8_LOGICAL_AND
    case TIGRIS_OP_LOGICAL_AND: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_LOGICAL_OR || TIGRIS_KERNEL_S8_LOGICAL_OR
    case TIGRIS_OP_LOGICAL_OR: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_LOGICAL_NOT || TIGRIS_KERNEL_S8_LOGICAL_NOT
    case TIGRIS_OP_LOGICAL_NOT: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_SELECT_V2 || TIGRIS_KERNEL_S8_SELECT_V2
    case TIGRIS_OP_SELECT_V2: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_CAST || TIGRIS_KERNEL_S8_CAST
    case TIGRIS_OP_CAST: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_ARG_MAX || TIGRIS_KERNEL_S8_ARG_MAX
    case TIGRIS_OP_ARG_MAX: return tigris_arg_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_ARG_MIN || TIGRIS_KERNEL_S8_ARG_MIN
    case TIGRIS_OP_ARG_MIN: return tigris_arg_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_TRANSPOSE || TIGRIS_KERNEL_S8_TRANSPOSE
    case TIGRIS_OP_TRANSPOSE: return tigris_transpose_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_REDUCE_ALL || TIGRIS_KERNEL_S8_REDUCE_ALL
    case TIGRIS_OP_REDUCE_ALL: return tigris_reduce_all_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_DETECTION_POSTPROCESS || TIGRIS_KERNEL_S8_DETECTION_POSTPROCESS
    case TIGRIS_OP_DETECTION_POSTPROCESS: return tigris_detection_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_DEQUANTIZE || TIGRIS_KERNEL_S8_DEQUANTIZE
    case TIGRIS_OP_DEQUANTIZE: return tigris_quantize_execute(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SPLIT || TIGRIS_KERNEL_S8_SPLIT
    case TIGRIS_OP_SPLIT: return kern_split(plan, op, mem);
#endif
    default:
        return -1;  /* unsupported op type */
    }
}

int tigris_dispatch_kernel(
    const tigris_plan_t *plan,
    const tigris_op_t   *op,
    uint16_t             op_index,
    tigris_mem_t        *mem,
    void                *user_ctx)
{
    (void)user_ctx;

#ifdef TIGRIS_COUNT_KERNEL_ROWS
    if (mem->tile.active)
        g_tigris_kernel_rows += (unsigned long)mem->tile.out_h;
#endif

    if (tigris_int32_operator(plan, op))
        return tigris_int32_execute(plan, op, op_index, mem);
    switch ((tigris_op_type_t)op->op_type) {
#if TIGRIS_KERNEL_F32_CONV
    case TIGRIS_OP_CONV: return kern_conv2d(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_CONV_TRANSPOSE
    case TIGRIS_OP_CONV_TRANSPOSE: return kern_conv_transpose(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_DEPTHWISE
    case TIGRIS_OP_DEPTHWISE: return kern_depthwise_conv2d(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_RELU
    case TIGRIS_OP_RELU: return kern_relu(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_RELU6
    case TIGRIS_OP_RELU6: return kern_relu6(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SIGMOID
    case TIGRIS_OP_SIGMOID: return kern_sigmoid(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_TANH
    case TIGRIS_OP_TANH: return kern_tanh(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SOFTMAX
    case TIGRIS_OP_SOFTMAX: return kern_softmax(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_LEAKY_RELU
    case TIGRIS_OP_LEAKY_RELU: return kern_activation_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_ELU
    case TIGRIS_OP_ELU: return kern_activation_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_PRELU
    case TIGRIS_OP_PRELU: return kern_binary_f32(plan, op, op_index, mem, BINARY_PRELU);
#endif
#if TIGRIS_KERNEL_F32_LOG_SOFTMAX
    case TIGRIS_OP_LOG_SOFTMAX: return kern_normalization_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_L2_NORMALIZATION
    case TIGRIS_OP_L2_NORMALIZATION: return kern_normalization_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_L2_POOL
    case TIGRIS_OP_L2_POOL: return kern_avg_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_ADD
    case TIGRIS_OP_ADD: return kern_binary_f32(plan, op, op_index, mem, BINARY_ADD);
#endif
#if TIGRIS_KERNEL_F32_MUL
    case TIGRIS_OP_MUL: return kern_binary_f32(plan, op, op_index, mem, BINARY_MUL);
#endif
#if TIGRIS_KERNEL_F32_CONV1D
    case TIGRIS_OP_CONV1D: return kern_conv1d(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_GLOBAL_AVG
    case TIGRIS_OP_GLOBAL_AVG: return kern_global_avg_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_FULLY_CONN
    case TIGRIS_OP_FULLY_CONN: return kern_fully_connected(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_RESHAPE
    case TIGRIS_OP_RESHAPE: return kern_reshape(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_FLATTEN
    case TIGRIS_OP_FLATTEN: return kern_reshape(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_MAX_POOL
    case TIGRIS_OP_MAX_POOL: return kern_max_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_AVG_POOL
    case TIGRIS_OP_AVG_POOL: return kern_avg_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_CONCAT
    case TIGRIS_OP_CONCAT: return kern_concat(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_RESIZE
    case TIGRIS_OP_RESIZE:
        return tigris_resize_nearest_execute(plan, op, mem, sizeof(float), NULL, NULL);
#endif
#if TIGRIS_KERNEL_F32_RESIZE_LINEAR
    case TIGRIS_OP_RESIZE_LINEAR:
                                return kern_resize_linear(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SUB
    case TIGRIS_OP_SUB: return kern_binary_f32(plan, op, op_index, mem, BINARY_SUB);
#endif
#if TIGRIS_KERNEL_F32_GLOBAL_MAX
    case TIGRIS_OP_GLOBAL_MAX: return kern_global_max_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_MATMUL
    case TIGRIS_OP_MATMUL: return kern_matmul(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_GELU
    case TIGRIS_OP_GELU: return kern_gelu(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_HARD_SIGMOID
    case TIGRIS_OP_HARD_SIGMOID: return kern_hard_sigmoid(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_ERF
    case TIGRIS_OP_ERF: return kern_erf(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_ABS
    case TIGRIS_OP_ABS: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_RSQRT
    case TIGRIS_OP_RSQRT: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_NEG
    case TIGRIS_OP_NEG: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_EXP
    case TIGRIS_OP_EXP: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_LOG
    case TIGRIS_OP_LOG: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SQRT
    case TIGRIS_OP_SQRT: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SQUARE
    case TIGRIS_OP_SQUARE: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_FLOOR
    case TIGRIS_OP_FLOOR: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_CEIL
    case TIGRIS_OP_CEIL: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_ROUND
    case TIGRIS_OP_ROUND: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_SIN
    case TIGRIS_OP_SIN: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_COS
    case TIGRIS_OP_COS: return kern_elementwise_unary_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_DIV
    case TIGRIS_OP_DIV: return kern_binary_f32(plan, op, op_index, mem, BINARY_DIV);
#endif
#if TIGRIS_KERNEL_F32_SQUARED_DIFFERENCE
    case TIGRIS_OP_SQUARED_DIFFERENCE: return kern_binary_f32(plan, op, op_index, mem, BINARY_SQUARED_DIFFERENCE);
#endif
#if TIGRIS_KERNEL_F32_MAXIMUM
    case TIGRIS_OP_MAXIMUM: return kern_binary_f32(plan, op, op_index, mem, BINARY_MAXIMUM);
#endif
#if TIGRIS_KERNEL_F32_MINIMUM
    case TIGRIS_OP_MINIMUM: return kern_binary_f32(plan, op, op_index, mem, BINARY_MINIMUM);
#endif
#if TIGRIS_KERNEL_F32_FLOOR_DIV
    case TIGRIS_OP_FLOOR_DIV: return kern_binary_f32(plan, op, op_index, mem, BINARY_FLOOR_DIV);
#endif
#if TIGRIS_KERNEL_F32_FLOOR_MOD
    case TIGRIS_OP_FLOOR_MOD: return kern_binary_f32(plan, op, op_index, mem, BINARY_FLOOR_MOD);
#endif
#if TIGRIS_KERNEL_F32_HARDSWISH
    case TIGRIS_OP_HARDSWISH: return kern_hardswish(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_LAYER_NORM
    case TIGRIS_OP_LAYER_NORM: return kern_layer_norm(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_REDUCE_MEAN
    case TIGRIS_OP_REDUCE_MEAN: return kern_reduce_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_REDUCE_MAX
    case TIGRIS_OP_REDUCE_MAX: return kern_reduce_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_REDUCE_MIN
    case TIGRIS_OP_REDUCE_MIN: return kern_reduce_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_REDUCE_SUM
    case TIGRIS_OP_REDUCE_SUM: return kern_reduce_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_EQUAL
    case TIGRIS_OP_EQUAL: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_LESS
    case TIGRIS_OP_LESS: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_LESS_EQUAL
    case TIGRIS_OP_LESS_EQUAL: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_GREATER
    case TIGRIS_OP_GREATER: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_GREATER_EQUAL
    case TIGRIS_OP_GREATER_EQUAL: return tigris_bool_execute(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_ADD_N
    case TIGRIS_OP_ADD_N: return kern_add_n_f32(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_CUMSUM
    case TIGRIS_OP_CUMSUM: return kern_cumsum_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_SVDF
    case TIGRIS_OP_SVDF: return kern_svdf_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_LSTM
    case TIGRIS_OP_LSTM: return kern_lstm_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_GRU
    case TIGRIS_OP_GRU: return kern_gru_f32(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_F32_QUANTIZE
    case TIGRIS_OP_QUANTIZE: return tigris_quantize_execute(plan, op, mem);
#endif
#if TIGRIS_KERNEL_F32_PAD
    case TIGRIS_OP_PAD: return kern_pad(plan, op, op_index, mem);
#endif
    default:
        return tigris_dispatch_generic(plan, op, op_index, mem);
    }
}
