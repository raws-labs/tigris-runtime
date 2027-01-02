/**
 * @file tigris_kernels_s8.c
 * @brief Reference int8 (symmetric weights, asymmetric activations) kernels + dispatch.
 *
 * All kernels are static. Data layout: NHWC, int8.
 * Quantization parameters accessed via tigris_tensor_quant().
 * Weight/bias data accessed via tigris_op_weight() / tigris_op_bias().
 *
 * Accumulation in int32. Output requantization uses pre-computed
 * Q0.31 multiplier and shift stored in the plan's quant data.
 */

#include "tigris_kernels_s8.h"
#include "tigris_kernels.h"
#include "tigris_accel_policy.h"
#include "tigris_kernel_window.h"
#include "tigris_band.h"
#include "tigris_binary_operands.h"
#include "tigris_fixed_math.h"
#include "tigris_iface_internal.h"
#include "tigris_op_config.h"

#include <math.h>
#include <string.h>

/* Each kernel stays out of line. Inlined, they share one register allocation
 * and one stack frame across the whole dispatcher, so editing any kernel
 * reallocates spill slots in every other one: a four-byte change to the Add
 * kernel moved the frame from 204 to 212 bytes and cost 6.6% on a DS-CNN that
 * contains no Add at all. The call happens once per operator, not per element. */
#if defined(__GNUC__) || defined(__clang__)
#  define TIGRIS_KERNEL_NOINLINE __attribute__((noinline))
#else
#  define TIGRIS_KERNEL_NOINLINE
#endif

/* Helpers */

/** Clamp an int32 to int8 range. */
static inline int8_t clamp_s8(int32_t x)
{
    if (x < -128) return -128;
    if (x > 127) return 127;
    return (int8_t)x;
}

/** Clamp an int32 to [act_min, act_max] range (fused activation). */
static inline int8_t clamp_act(int32_t x, int8_t act_min, int8_t act_max)
{
    if (x < act_min) return act_min;
    if (x > act_max) return act_max;
    return (int8_t)x;
}

/** Load a possibly unaligned int32 bias value from the packed weight blob. */
static inline int32_t load_bias_s32(const uint8_t *bias, uint32_t index)
{
    int32_t value;
    memcpy(&value, bias + (size_t)index * sizeof(value), sizeof(value));
    return value;
}

/* gemmlowp SaturatingRoundingDoublingHighMul - the high 32 bits of 2*a*b with
 * rounding (TFLite/CMSIS-NN/ESP-NN convention). */
static inline int32_t sat_round_dbl_high_mul(int32_t a, int32_t b)
{
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    int64_t ab = (int64_t)a * (int64_t)b;
    int64_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    return (int32_t)((ab + nudge) / ((int64_t)1 << 31));
}

/* gemmlowp RoundingDivideByPOT - round-to-nearest divide by 2^exponent, with the
 * sign-correct tie threshold. */
static inline int32_t round_div_by_pot(int32_t x, int exponent)
{
    if (exponent <= 0) return x;
    /* Beyond 31 bits |x / 2^exponent| <= 1/2, and only -2^31 / 2^32 is a tie,
     * which rounds away from zero. Shifting a uint32 that far is undefined. */
    if (exponent > 31) return (exponent == 32 && x == INT32_MIN) ? -1 : 0;
    uint32_t mask = ((uint32_t)1u << exponent) - 1u;
    uint32_t remainder = (uint32_t)x & mask;
    uint32_t threshold = (mask >> 1) + (x < 0 ? 1u : 0u);
    int32_t quotient = x >= 0 ? (int32_t)((uint32_t)x >> exponent)
                             : -1 - (int32_t)(~(uint32_t)x >> exponent);
    return quotient + (remainder > threshold ? 1 : 0);
}

/* The number of leading zero bits of x, 32 for 0. */
static inline int count_leading_zeros(uint32_t x)
{
    int n = 0;
    if (x == 0u) return 32;
    while ((x & (0x80000000u >> n)) == 0u) n++;
    return n;
}

/**
 * Multiply-by-quantized-multiplier - bit-exact with TFLite/CMSIS-NN gemmlowp.
 * shift > 0 left-shifts the input; shift <= 0 right-shifts the result.
 */
static inline int32_t multiply_by_quantized_multiplier(
    int32_t x, int32_t multiplier, int32_t shift)
{
    int left  = shift > 0 ? shift : 0;
    int right = shift > 0 ? 0 : -shift;
    return round_div_by_pot(
        sat_round_dbl_high_mul(x * ((int32_t)1 << left), multiplier), right);
}

/* TFLite QuantizeMultiplier: frexp(scale) -> (Q0.31 multiplier, shift=exp).
 * Used at runtime where the effective multiplier is not precomputed in the plan
 * (the quantized Mean folds 1/HW into it). */
static inline void compute_quant_mult(double scale, int32_t *mult, int *shift)
{
    if (scale <= 0.0) { *mult = 0; *shift = 0; return; }
    int e;
    double q = frexp(scale, &e);
    int64_t qf = (int64_t)(q * 2147483648.0 + 0.5);  /* round(q * 2^31), q>0 */
    if (qf == ((int64_t)1 << 31)) { qf /= 2; e += 1; }
    *mult = (int32_t)qf;
    *shift = e;
}

/* compute_quant_mult for callers that take any scale: one past the largest left
 * shift of an int32 saturates. */
static inline void compute_saturated_quant_mult(double scale, int32_t *mult, int *shift)
{
    compute_quant_mult(scale, mult, shift);
    if (*shift > 30) { *mult = INT32_MAX; *shift = 30; }
}

/** Fold a positive sample count into a quantized scale for a mean. */
static inline void compute_mean_quant_mult(
    double scale, int32_t count, int32_t *mult, int *shift)
{
    compute_saturated_quant_mult(scale, mult, shift);
    if (count > 1) {
        int s = 0;
        for (uint32_t remaining = (uint32_t)count; remaining > 1u; remaining >>= 1)
            ++s;
        if (s > 32) s = 32;
        int max_s = 31 + *shift;
        if (max_s < 0) max_s = 0;
        if (s > max_s) s = max_s;
        *mult = (int32_t)(((int64_t)*mult << s) / count);
        *shift -= s;
    }
}

/** Vendor/TFLite AveragePool rounding: nearest, with exact ties away from 0. */
static inline int32_t round_divide_away_from_zero(int32_t value, int32_t divisor)
{
    int32_t half = divisor / 2;
    return value > 0 ? (value + half) / divisor
                     : (value - half) / divisor;
}

/**
 * Re-encode the mean of `count` input values, given as their sum of codes
 * minus `count` input zero points, at the output quantization: dequantize,
 * divide, requantize with round() so half ties go away from zero, saturate to
 * int8.
 */
static inline int32_t requantize_mean(
    int32_t centered, int32_t count, float in_scale, float out_scale, int32_t out_zp)
{
    double scaled = ((double)centered * (double)in_scale) /
                    ((double)count * (double)out_scale);
    double quantized = round(scaled) + (double)out_zp;
    if (quantized < -128.0)
        return -128;
    if (quantized > 127.0)
        return 127;
    return (int32_t)quantized;
}

/**
 * The int8 result of averaging `count` samples that sum to `sum`, with TFLite
 * AVERAGE_POOL_2D rounding. With equal input and output quantization this is
 * TFLite's integer division with ties away from zero. Differing quantization
 * goes through requantize_mean, which keeps ties away from zero as the native
 * ESP/CMSIS pool kernels do.
 */
static inline int32_t average_pool_quantize(
    int32_t sum, int32_t count, int same_quant, int32_t input_zp,
    float in_scale, float out_scale, int32_t output_zp,
    int8_t act_min, int8_t act_max)
{
    int32_t q = same_quant
        ? round_divide_away_from_zero(sum, count)
        : requantize_mean(sum - input_zp * count, count, in_scale, out_scale, output_zp);
    return clamp_act(q, act_min, act_max);
}

/** A tensor's quantization, scale 1 and zero point 0 where it states none. */
static inline tigris_quant_param_t quant_or_identity(const tigris_plan_t *plan, uint16_t tensor)
{
    const tigris_quant_param_t *qp = tigris_tensor_quant(plan, &plan->tensors[tensor]);
    tigris_quant_param_t q;
    memset(&q, 0, sizeof(q));
    q.scale = 1.0f;
    return qp ? *qp : q;
}

/** The input and output quantization of a value-preserving operator. */
typedef struct {
    const tigris_plan_t        *plan;
    const tigris_quant_param_t *out_qp;
    int32_t in_zp;
    int32_t out_zp;
    float   in_scale;
    float   out_scale;
    int     same;
} passthrough_quant_t;

static inline passthrough_quant_t passthrough_quant(
    const tigris_plan_t *plan, uint16_t in_idx, uint16_t out_idx)
{
    const tigris_quant_param_t *in_qp =
        tigris_tensor_quant(plan, &plan->tensors[in_idx]);
    const tigris_quant_param_t *out_qp =
        tigris_tensor_quant(plan, &plan->tensors[out_idx]);
    passthrough_quant_t q;
    q.plan = plan;
    q.out_qp = out_qp;
    q.in_zp = in_qp ? in_qp->zero_point : 0;
    q.in_scale = in_qp ? in_qp->scale : 1.0f;
    if (!(q.in_scale > 0.0f))
        q.in_scale = 1.0f;
    /* A tensor with no quantization parameters states nothing to re-encode
     * to, so the pair counts as matching and the value passes through. Only a
     * plan that declares both, and declares them different, asks for the
     * conversion. */
    q.out_zp = q.in_zp;
    q.out_scale = q.in_scale;
    q.same = 1;
    if (in_qp && out_qp && out_qp->scale > 0.0f) {
        q.out_zp = out_qp->zero_point;
        q.out_scale = out_qp->scale;
        q.same = (q.in_scale == q.out_scale) && (q.in_zp == q.out_zp);
    }
    return q;
}

/** Re-encode a value that a kernel carried through unchanged.
 *
 * Max preserves the value, but not its encoding: when the output tensor
 * declares a different scale or zero point from the input's, the same value
 * is a different int8. A plan that rounds ties to even computes it as ONNX
 * does, DequantizeLinear and then QuantizeLinear.
 */
static inline int8_t requantize_passthrough(const passthrough_quant_t *q, int32_t code)
{
    if (q->same)
        return (int8_t)code;
    if (tigris_plan_quantizes_ties_even(q->plan))
        return tigris_plan_quantize_value(q->plan, (float)(code - q->in_zp) * q->in_scale, q->out_qp);
    return (int8_t)requantize_mean(code - q->in_zp, 1, q->in_scale, q->out_scale, q->out_zp);
}

/** requantize_passthrough of every int8 code, indexed by the code as uint8_t. */
static inline void passthrough_table(int8_t table[256], const passthrough_quant_t *q)
{
    for (int32_t code = -128; code <= 127; code++)
        table[(uint8_t)code] = requantize_passthrough(q, code);
}

/** The requantization parameters of an output tensor, resolved once per
 * kernel call rather than once per output element. */
typedef struct {
    const int32_t *multiplier;  /* NULL when the tensor carries no params */
    const int32_t *shift;
    int            per_channel; /* index by the channel, otherwise by 0 */
} requant_params_t;

static inline requant_params_t requant_resolve(
    const tigris_plan_t *plan, const tigris_quant_param_t *qp)
{
    requant_params_t rq;
    rq.multiplier = NULL;
    rq.shift = NULL;
    rq.per_channel = 0;
    if (qp) {
        rq.multiplier = tigris_quant_multipliers(plan, qp);
        rq.shift = tigris_quant_shifts(plan, qp);
        rq.per_channel = qp->num_channels > 1 ? 1 : 0;
    }
    return rq;
}

/* The multiplier and shift a channel requantizes with. A tensor without quant
 * params keeps the (1, 0) the kernels used before, which is a Q0.31 multiply
 * rather than the identity, so the result is unchanged. */
static inline int32_t requant_apply(
    const requant_params_t *rq, int32_t acc, int channel)
{
    int32_t m = 1;
    int32_t sh = 0;
    if (rq->multiplier) {
        int idx = rq->per_channel ? channel : 0;
        m = rq->multiplier[idx];
        sh = rq->shift[idx];
    }
    return multiply_by_quantized_multiplier(acc, m, sh);
}

/** Shift a pointwise (height-preserving) kernel's input/output base pointers
 * to the current sub-range: X by in_row_start rows, Y by out_row_start rows.
 * No-op when tiling is inactive (both offsets are then 0). */
static void apply_pointwise_row_offset_s8(
    const tigris_plan_t *plan, uint16_t tidx, const tigris_mem_t *mem,
    const int8_t **x, int8_t **y)
{
    size_t in_offset, out_offset;
    tigris_pointwise_row_offsets(plan, tidx, mem, &in_offset, &out_offset);
    *x += in_offset;
    *y += out_offset;
}

/* The operands of an int8 binary operator and its output, advanced to the
 * tile's rows. An operand that repeats (one value, or one per channel) is
 * read whole; see tigris_binary_operands. */
static int binary_s8_begin(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    const tigris_mem_t *mem, tigris_binary_operands_t *operands,
    int8_t **y, uint32_t *count)
{
    if (!tigris_binary_operands(plan, op, op_index, mem, 3u, operands))
        return 0;
    const uint16_t result = operands->output;
    *y = (int8_t *)tigris_mem_tensor_ptr(mem, result);
    *count = tigris_tile_numel(plan, result, mem);
    if (mem->tile.active) {
        uint32_t row_elems = tigris_tile_row_elems(plan, result, mem);
        for (uint8_t k = 0; k < 2u; k++) {
            if (operands->period[k] == 0u)
                operands->data[k] += (size_t)mem->tile.in_row_start * row_elems;
        }
        *y += (size_t)mem->tile.out_row_start * row_elems;
    }
    return 1;
}

/* The element of operand k that output element i reads. */
static inline int32_t binary_s8_at(const tigris_binary_operands_t *operands, uint8_t k,
                                   uint32_t i)
{
    uint32_t index = operands->general[k] ? tigris_binary_general_index(operands, k, i)
                   : operands->period[k] ? i % operands->period[k] : i;
    return (int32_t)((const int8_t *)operands->data[k])[index];
}

/* y[i] = f(params, a, b) over the operands' codes at element i. */
static inline void binary_s8_map(const tigris_binary_operands_t *operands, int8_t *y, uint32_t n,
                                 int8_t (*f)(const void *, int32_t, int32_t), const void *params)
{
    const int8_t *a = (const int8_t *)operands->data[0];
    const int8_t *b = (const int8_t *)operands->data[1];
    const uint32_t pa = operands->period[0], pb = operands->period[1];
    if (operands->general[0] || operands->general[1]) {
        for (uint32_t i = 0; i < n; i++)
            y[i] = f(params, binary_s8_at(operands, 0u, i), binary_s8_at(operands, 1u, i));
    } else if (n > 256u && pa + pb == 1u) {
        /* One operand is a single value: a table over the other one's codes. */
        int8_t table[256];
        const int8_t *x = pa ? b : a;
        const int32_t value = pa ? a[0] : b[0];
        for (int32_t code = -128; code < 128; code++)
            table[(uint8_t)code] = pa ? f(params, value, code) : f(params, code, value);
        for (uint32_t i = 0; i < n; i++)
            y[i] = table[(uint8_t)x[i]];
    } else {
        /* A dense operand has period 0, which its index never reaches. */
        uint32_t ia = 0u, ib = 0u;
        for (uint32_t i = 0; i < n; i++) {
            y[i] = f(params, a[ia], b[ib]);
            ia = ia + 1u == pa ? 0u : ia + 1u;
            ib = ib + 1u == pb ? 0u : ib + 1u;
        }
    }
}

static TIGRIS_KERNEL_NOINLINE int kern_comparison_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index, tigris_mem_t *mem)
{
    tigris_binary_operands_t operands;
    int8_t *y = NULL;
    uint32_t count = 0u;
    uint8_t len = 0u;
    const uint8_t *attr = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_COMPARISON_REQUANT, &len);
    int32_t values[5];
    if (attr == NULL || len != sizeof(values) ||
        !binary_s8_begin(plan, op, op_index, mem, &operands, &y, &count) ||
        operands.quant[0] == NULL || operands.quant[1] == NULL) return -1;
    memcpy(values, attr, sizeof(values));
    if (values[0] != 8 || values[1] < 0 || values[3] < 0 ||
        values[2] < -31 || values[2] > 0 || values[4] < -31 || values[4] > 0) return -1;
    for (uint32_t i = 0u; i < count; i++) {
        const int32_t a = multiply_by_quantized_multiplier(
            (binary_s8_at(&operands, 0u, i) - operands.quant[0]->zero_point) * 256,
            values[1], values[2]);
        const int32_t b = multiply_by_quantized_multiplier(
            (binary_s8_at(&operands, 1u, i) - operands.quant[1]->zero_point) * 256,
            values[3], values[4]);
        int value;
        switch (op->op_type) {
        case TIGRIS_OP_EQUAL: value = a == b; break;
        case TIGRIS_OP_LESS: value = a < b; break;
        case TIGRIS_OP_LESS_EQUAL: value = a <= b; break;
        case TIGRIS_OP_GREATER: value = a > b; break;
        default: value = a >= b; break;
        }
        y[i] = value ? 1 : 0;
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_add_n_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *inputs = tigris_op_inputs(plan, op);
    const uint16_t result = tigris_op_outputs(plan, op)[0];
    const tigris_quant_param_t *qx = tigris_tensor_quant(plan, &plan->tensors[inputs[0]]);
    const tigris_quant_param_t *qy = tigris_tensor_quant(plan, &plan->tensors[result]);
    int8_t *y = (int8_t *)tigris_mem_tensor_ptr(mem, result);
    const uint32_t count = tigris_tile_numel(plan, result, mem);
    const uint32_t row = mem->tile.active ? tigris_tile_row_elems(plan, result, mem) : 0u;
    if (qx == NULL || qy == NULL || y == NULL) return -1;
    const int64_t low = (-(int64_t)qx->zero_point + (int64_t)op->num_inputs * (-128 - (int64_t)qx->zero_point)) * 524288;
    const int64_t high = (-(int64_t)qx->zero_point + (int64_t)op->num_inputs * (127 - (int64_t)qx->zero_point)) * 524288;
    const double scale = 2.0 * (double)qx->scale / (1048576.0 * (double)qy->scale);
    if (low < INT32_MIN || high > INT32_MAX || scale <= 0.0 || scale >= 1.0) return -1;
    int32_t multiplier;
    int shift;
    compute_quant_mult(scale, &multiplier, &shift);
    if (shift < -31) { multiplier = 0; shift = 0; }
    y += (size_t)mem->tile.out_row_start * row;
    for (uint32_t i = 0u; i < count; i++) {
        /* Preserve the reference's initial scaled input offset. */
        int32_t value = -qx->zero_point * 524288;
        for (uint8_t k = 0u; k < op->num_inputs; k++) {
            const int8_t *x = (const int8_t *)tigris_mem_tensor_ptr(mem, inputs[k]);
            if (x == NULL) return -1;
            value += ((int32_t)x[i + (size_t)mem->tile.in_row_start * row] - qx->zero_point) * 524288;
        }
        const int32_t scaled = multiply_by_quantized_multiplier(value, multiplier, shift);
        /* Saturate before adding the output offset to avoid an overflowing sum. */
        y[i] = scaled > 127 - qy->zero_point ? 127 : scaled < -128 - qy->zero_point ? -128
               : (int8_t)(scaled + qy->zero_point);
    }
    return 0;
}

/* Int8 Kernels */

static TIGRIS_KERNEL_NOINLINE int kern_conv2d_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t  *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t        *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const uint8_t *B = (const uint8_t *)tigris_op_bias(plan, op);

    /* Input quant param for zero point */
    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;

    /* Output quant param for requantization */
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    requant_params_t rq = requant_resolve(plan, out_qp);

    /* Output qp holds the pre-computed per-channel multiplier/shift for
     * requantization (effective_scale = input_scale * weight_scale / output_scale). */

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, IC = w.in_c;
    int OH = w.out_h, OW = w.out_w, OC = w.out_c;
    int KH = w.kernel_h, KW = w.kernel_w, SH = w.stride_h, SW = w.stride_w;
    int PT = w.pad_top, PL = w.pad_left, DH = w.dilation_h, DW = w.dilation_w;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;

    /* Weight layout: [OC, KH, KW, IC] - OHWI */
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
                    int32_t acc = B ? load_bias_s32(B, (uint32_t)oc) : 0;
                    for (int kh = kh0; kh < kh1; kh++) {
                        int ih = base_h + kh * DH;
                        for (int kw = kw0; kw < kw1; kw++) {
                            int iw = base_w + kw * DW;
                            for (int ic = 0; ic < IC; ic++) {
                                int32_t x_val = (int32_t)X[((n*IH+ih)*IW+iw)*IC+ic] - input_zp;
                                int32_t w_val = (int32_t)W[((oc*KH+kh)*KW+kw)*IC+ic];
                                acc += x_val * w_val;
                            }
                        }
                    }
                    int32_t scaled = requant_apply(&rq, acc, oc);
                    Y[((n*OH+oh_g)*OW+ow)*OC+oc] = clamp_act(scaled + output_zp, op->act_min, op->act_max);
                }
            }
        }
    }
    return 0;
}

/** ConvTranspose (transposed convolution) via input-gather, int8.
 * Same transpose-gather index relation as kern_conv_transpose (f32,
 * tigris_kernels.c): for each output pixel, gather from the input
 * positions that scattered into it under the forward strided-transpose
 * relation (oh = ih*SH - PT + kh, ow = iw*SW - PL + kw), inverted to solve
 * for kh/kw given oh/ow/ih/iw. group == 1 and dilation == 1 are the only
 * supported configuration in scope.
 * Accumulation in int32 with per-channel requantization, matching
 * kern_conv2d_s8.
 */
static TIGRIS_KERNEL_NOINLINE int kern_conv_transpose_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t  *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t        *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const uint8_t *B = (const uint8_t *)tigris_op_bias(plan, op);

    /* Input quant param for zero point */
    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;

    /* Output quant param for requantization */
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    requant_params_t rq = requant_resolve(plan, out_qp);

    /* Tile coordinates and no row starts, as in kern_conv_transpose. */
    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, IC = w.in_c;
    int OH = w.out_h, OW = w.out_w, OC = w.out_c;
    int KH = w.kernel_h, KW = w.kernel_w, SH = w.stride_h, SW = w.stride_w;
    int PT = w.pad_top, PL = w.pad_left;

    /* Weight layout: [OC, KH, KW, IC] (OHWI) */
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int ih0, ih1;
            tap_range(KH - 1 - PT - oh, KH, IH, SH, &ih0, &ih1);
            for (int ow = 0; ow < OW; ow++) {
                int iw0, iw1;
                tap_range(KW - 1 - PL - ow, KW, IW, SW, &iw0, &iw1);
                for (int oc = 0; oc < OC; oc++) {
                    int32_t acc = B ? load_bias_s32(B, (uint32_t)oc) : 0;
                    for (int ih = ih0; ih < ih1; ih++) {
                        int kh = oh + PT - ih * SH;
                        for (int iw = iw0; iw < iw1; iw++) {
                            int kw = ow + PL - iw * SW;
                            for (int ic = 0; ic < IC; ic++) {
                                int32_t x_val = (int32_t)X[((n*IH+ih)*IW+iw)*IC+ic] - input_zp;
                                int32_t w_val = (int32_t)W[((oc*KH+kh)*KW+kw)*IC+ic];
                                acc += x_val * w_val;
                            }
                        }
                    }
                    int32_t scaled = requant_apply(&rq, acc, oc);
                    Y[((n*OH+oh)*OW+ow)*OC+oc] = clamp_act(scaled + output_zp, op->act_min, op->act_max);
                }
            }
        }
    }
    return 0;
}

/* INT8 1D convolution. NLC activation layout, weights [OC, K, IC], per-channel
 * requant - the int8 analogue of kern_conv1d (float) / kern_conv2d_s8. */
static TIGRIS_KERNEL_NOINLINE int kern_conv1d_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t  *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t        *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const uint8_t *B = (const uint8_t *)tigris_op_bias(plan, op);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);

    const tigris_quant_param_t *in_qp  = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    requant_params_t rq = requant_resolve(plan, out_qp);

    /* NLC layout (transposed from NCL) */
    int N  = x_shape[0];
    int IT = x_shape[1];   /* input length (time) */
    int IC = x_shape[2];
    int OT = y_shape[1];   /* output length (time) */
    int OC = y_shape[2];
    int K  = op->spatial.kernel_h;                              /* kernel size in kernel_h */
    int S  = op->spatial.stride_h   ? op->spatial.stride_h   : 1;
    int D  = op->spatial.dilation_h ? op->spatial.dilation_h : 1;
    int PB = op->spatial.pad_top;                              /* pad_begin in pad_top */

    if (mem->tile.active) {
        IT = mem->tile.in_h;
        OT = mem->tile.out_h;
        PB = mem->tile.pad_top;
    }

    for (int n = 0; n < N; n++) {
        for (int ot = 0; ot < OT; ot++) {
            for (int oc = 0; oc < OC; oc++) {
                int32_t acc = B ? load_bias_s32(B, (uint32_t)oc) : 0;
                for (int k = 0; k < K; k++) {
                    int it = ot * S - PB + k * D;
                    if (it < 0 || it >= IT) continue;
                    for (int ic = 0; ic < IC; ic++) {
                        int32_t x_val = (int32_t)X[(n*IT+it)*IC+ic] - input_zp;
                        int32_t w_val = (int32_t)W[(oc*K+k)*IC+ic];
                        acc += x_val * w_val;
                    }
                }
                int32_t scaled = requant_apply(&rq, acc, oc);
                Y[(n*OT+ot)*OC+oc] = clamp_act(scaled + output_zp, op->act_min, op->act_max);
            }
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_depthwise_conv2d_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t  *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t        *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const uint8_t *B = (const uint8_t *)tigris_op_bias(plan, op);

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    requant_params_t rq = requant_resolve(plan, out_qp);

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

    /* Output channel oc reads input channel oc / M, M the channel multiplier.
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
                    int32_t acc = B ? load_bias_s32(B, (uint32_t)oc) : 0;
                    int x_row = x_first + oc / M;
                    int w_row = w_first + oc;
                    for (int th = 0; th < taps_h; th++) {
                        int xi = x_row;
                        int wi = w_row;
                        for (int tw = 0; tw < taps_w; tw++) {
                            acc += ((int32_t)X[xi] - input_zp) * (int32_t)W[wi];
                            xi += x_step_w;
                            wi += OC;
                        }
                        x_row += x_step_h;
                        w_row += w_step_h;
                    }
                    int32_t scaled = requant_apply(&rq, acc, oc);
                    Y[y_pixel + oc] = clamp_act(scaled + output_zp, op->act_min, op->act_max);
                }
            }
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_fully_connected_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t  *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t        *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const uint8_t *B = (const uint8_t *)tigris_op_bias(plan, op);

    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    requant_params_t rq = requant_resolve(plan, out_qp);

    /* Input: [N, IC], Weight: [OC, IC], Output: [N, OC] */
    const tigris_tensor_t *y_tensor = &plan->tensors[outs[0]];
    uint32_t x_numel = tigris_tensor_numel(plan, ins[0]);
    int N, OC;
    if (y_tensor->ndim >= 2) {
        N  = y_shape[0];
        OC = y_shape[1];
    } else {
        N  = 1;
        OC = y_shape[0];
    }
    int IC = (int)(x_numel / (uint32_t)N);
    /* A row band computes its own rows against the whole weight. IC is taken
     * above from the full element count, so the narrowing happens after it. */
    if (mem->tile.active && mem->tile.row_tiled)
        N = (int)mem->tile.out_h;

    /* Compute: [N, OC] */
    for (int n = 0; n < N; n++) {
        for (int oc = 0; oc < OC; oc++) {
            int32_t acc = B ? load_bias_s32(B, (uint32_t)oc) : 0;
            for (int ic = 0; ic < IC; ic++) {
                int32_t x_val = (int32_t)X[n * IC + ic] - input_zp;
                int32_t w_val = (int32_t)W[oc * IC + ic];
                acc += x_val * w_val;
            }
            int32_t scaled = requant_apply(&rq, acc, oc);
            Y[n * OC + oc] = clamp_act(scaled + output_zp, op->act_min, op->act_max);
        }
    }
    return 0;
}

/* Y[i] = table[X[i]] over the elements of a pointwise op's tile. */
static void lut_apply_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem,
    const int8_t table[256])
{
    const uint16_t input = tigris_op_inputs(plan, op)[0];
    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, input);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, tigris_op_outputs(plan, op)[0]);
    uint32_t n = tigris_tile_numel(plan, input, mem);
    apply_pointwise_row_offset_s8(plan, input, mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = table[(uint8_t)X[i]];
}

/* The int8 code of a relu input at another output quantization. TFLite scales
 * by a fixed-point multiplier, which rounds twice where the output scale is
 * more than twice the input's. */
static int8_t relu_code_s8(const passthrough_quant_t *q, int32_t code)
{
    if (q->plan->header->version < TIGRIS_SCHEMA_VERSION_QUANTIZE_RULE ||
        tigris_plan_quantizes_ties_even(q->plan))
        return requantize_passthrough(q, code);
    /* From 2^22 on every code but zero saturates, and the shift stays in range. */
    float ratio = q->in_scale / q->out_scale;
    int32_t multiplier;
    int shift;
    compute_quant_mult(ratio < 4194304.0f ? (double)ratio : 4194304.0, &multiplier, &shift);
    return clamp_s8(multiply_by_quantized_multiplier(code - q->in_zp, multiplier, shift) + q->out_zp);
}

/* Relu and relu6 between two quantizations: re-encoded, then clamped to the
 * output codes of the activation's bounds. */
static void rescaled_relu_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem,
    const passthrough_quant_t *q, int8_t high)
{
    int8_t low = clamp_s8(q->out_zp);
    int8_t table[256];
    for (int32_t code = -128; code <= 127; code++) {
        int8_t v = relu_code_s8(q, code);
        if (v < low) v = low;
        if (v > high) v = high;
        table[(uint8_t)code] = v;
    }
    lut_apply_s8(plan, op, mem, table);
}

static TIGRIS_KERNEL_NOINLINE int kern_relu_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    passthrough_quant_t q = passthrough_quant(plan, ins[0], outs[0]);
    int8_t zp = clamp_s8(q.out_zp);
    if (!q.same) {
        rescaled_relu_s8(plan, op, mem, &q, 127);
        return 0;
    }

    uint32_t n = tigris_tile_numel(plan, ins[0], mem);
    apply_pointwise_row_offset_s8(plan, ins[0], mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++)
        Y[i] = X[i] > zp ? X[i] : zp;
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_relu6_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    /* Quantized relu6: re-encode at the output's scale and zero point, then
     * clamp to the output encoding of 0 and of 6.0, which the plan's rounding
     * rule quantizes. */
    passthrough_quant_t q = passthrough_quant(plan, ins[0], outs[0]);
    tigris_quant_param_t out_qp;
    memset(&out_qp, 0, sizeof(out_qp));
    out_qp.scale = q.out_scale;
    out_qp.zero_point = q.out_zp;
    int8_t lo = clamp_s8(q.out_zp);  /* quantized 0 */
    int8_t hi = tigris_plan_quantize_value(plan, 6.0f, &out_qp);  /* quantized 6 */
    if (!q.same) {
        rescaled_relu_s8(plan, op, mem, &q, hi);
        return 0;
    }

    uint32_t n = tigris_tile_numel(plan, ins[0], mem);
    apply_pointwise_row_offset_s8(plan, ins[0], mem, &X, &Y);
    for (uint32_t i = 0; i < n; i++) {
        int8_t v = X[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        Y[i] = v;
    }
    return 0;
}

/* TFLite's left shift by 20 of an Add operand. */
#define ADD_S8_SCALE ((int32_t)1 << 20)

typedef struct {
    int32_t za, zb, zy;
    int32_t a_mult, a_shift, b_mult, b_shift, y_mult, y_shift;
    int8_t low, high;
    int subtract;
} addsub_s8_t;

static inline int8_t addsub_s8(const void *params, int32_t a, int32_t b)
{
    const addsub_s8_t *p = params;
    int32_t scaled = multiply_by_quantized_multiplier((a - p->za) * ADD_S8_SCALE, p->a_mult, p->a_shift);
    int32_t scaled_b = multiply_by_quantized_multiplier((b - p->zb) * ADD_S8_SCALE, p->b_mult, p->b_shift);
    scaled += p->subtract ? -scaled_b : scaled_b;
    return clamp_act(multiply_by_quantized_multiplier(scaled, p->y_mult, p->y_shift) + p->zy,
                     p->low, p->high);
}

/* Add and Sub differ only in the sign of the second scaled term; everything
 * around it, including the requantization, is identical. */
static TIGRIS_KERNEL_NOINLINE int kern_addsub_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem, int subtract)
{
    tigris_binary_operands_t operands;
    int8_t *Y;
    uint32_t n;
    if (!binary_s8_begin(plan, op, op_index, mem, &operands, &Y, &n))
        return -1;

    const tigris_quant_param_t *qp_a = operands.quant[0];
    const tigris_quant_param_t *qp_b = operands.quant[1];
    const tigris_quant_param_t *qp_y = tigris_tensor_quant(
        plan, &plan->tensors[tigris_op_outputs(plan, op)[0]]);

    float sa = qp_a ? qp_a->scale : 1.0f;
    int32_t za = qp_a ? qp_a->zero_point : 0;
    float sb = qp_b ? qp_b->scale : 1.0f;
    int32_t zb = qp_b ? qp_b->zero_point : 0;
    float sy = qp_y ? qp_y->scale : 1.0f;
    int32_t zy = qp_y ? qp_y->zero_point : 0;

    /* TFLite-exact quantized Add (reference/integer_ops/add.h): shift both inputs
     * left by 20, scale each by an integer multiplier derived from its scale
     * relative to twice-the-max-input-scale, sum, then requantize to the output
     * scale. All integer gemmlowp - bit-exact with tflite/CMSIS-NN. The old float
     * (sa/sy)*(a-za)+... drifted ~1 LSB/op, accumulating to tens of LSB across a
     * residual network like MobileNetV2. */
    int32_t a_mult, b_mult, y_mult;
    int a_shift, b_shift, y_shift;
    uint8_t requant_len = 0u;
    const uint8_t *requant = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_BINARY_REQUANT, &requant_len);
    if (requant != NULL &&
        requant_len == TIGRIS_OP_ATTR_BINARY_REQUANT_LEN) {
        /* The three pairs are compile-time constants of the operand scales,
         * so a plan that states them spares the kernel three frexp-and-round
         * sequences per call and gives a vendor kernel what it needs. */
        int32_t pairs[6];
        memcpy(pairs, requant, sizeof(pairs));
        a_mult = pairs[0]; a_shift = (int)pairs[1];
        b_mult = pairs[2]; b_shift = (int)pairs[3];
        y_mult = pairs[4]; y_shift = (int)pairs[5];
    } else {
        double twice_max = 2.0 * ((sa > sb) ? (double)sa : (double)sb);
        compute_quant_mult((double)sa / twice_max, &a_mult, &a_shift);
        compute_quant_mult((double)sb / twice_max, &b_mult, &b_shift);
        compute_saturated_quant_mult(
            twice_max / ((double)ADD_S8_SCALE * (double)sy),
            &y_mult, &y_shift);
    }

    /* A fused activation is a clamp on the requantized result: the compiler
     * derives the bounds from the output scale and zero point. Older plans
     * carry no bounds for this op, so fall back to the plain int8 range. */
    const int fused = op->fused_act != TIGRIS_ACT_NONE;
    const addsub_s8_t params = {
        za, zb, zy, a_mult, a_shift, b_mult, b_shift, y_mult, y_shift,
        fused ? op->act_min : INT8_MIN, fused ? op->act_max : INT8_MAX, subtract };
    binary_s8_map(&operands, Y, n, addsub_s8, &params);
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_global_avg_pool_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;
    float in_scale = in_qp ? in_qp->scale : 1.0f;
    float out_scale = out_qp ? out_qp->scale : 1.0f;
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;

    /* NHWC: [N, H, W, C] -> [N, 1, 1, C] */
    int N = x_shape[0];
    int H = x_shape[1];
    int W = x_shape[2];
    int C = x_shape[3];
    int HW = H * W;

    /* Guard a missing/zero output scale (unquantized output tensor): degrade to
     * preserving the input quant instead of dividing by zero. */
    if (!(out_scale > 0.0f)) {
        out_scale = in_scale;
        output_zp = input_zp;
    }

    /* TIGRIS_OP_ATTR_POOL_ROUNDING selects TFLite AVERAGE_POOL_2D rounding for
     * a pool that was a whole-map AveragePool; without it the pool is a mean. */
    uint8_t rounding_len = 0u;
    int average = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_POOL_ROUNDING, &rounding_len) != NULL;
    int same_quant = in_scale == out_scale && input_zp == output_zp;

    /* TFLite QuantizedMeanOrSum (reference/reduce.h), bit-exact:
     *   - requant multiplier/shift from (in_scale / out_scale)
     *   - fold the 1/HW mean into the multiplier
     *   - per channel: MBQM(sum(x) - in_zp*HW, mult, shift) + out_zp */
    int32_t mult;
    int shift0;
    compute_mean_quant_mult(
        (double)in_scale / (double)out_scale, HW, &mult, &shift0);

    /* A band of rows while the executor walks the input, the whole tensor
     * otherwise. Only the raw int32 sum is split: the zero-point subtraction
     * and the requantization still run once over the full HW, so a banded
     * reduction yields the same byte as a single pass. */
    int32_t *acc = (int32_t *)mem->tile.reduce_acc;
    int rows = (mem->tile.active && mem->tile.in_h > 0) ? mem->tile.in_h : H;
    int band = rows * W;
    if (mem->tile.active && mem->tile.reduce_channels > 0) {
        N = 1;
        C = mem->tile.reduce_channels;
        band = mem->tile.reduce_positions;
    }

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            /* Walk the channel with a stride-C pointer - no per-element index
             * arithmetic. temp_sum = sum of raw x (TFLite subtracts the zp after). */
            const int8_t *xp = X + (size_t)(n * band) * C + c;
            int32_t sum = (acc && !mem->tile.reduce_first) ? acc[n * C + c] : 0;
            for (int p = 0; p < band; p++) {
                sum += *xp;
                xp += C;
            }
            if (acc) {
                acc[n * C + c] = sum;
                if (!mem->tile.reduce_last)
                    continue;
            }
            if (average) {
                Y[n * C + c] = (int8_t)average_pool_quantize(
                    sum, HW, same_quant, input_zp, in_scale, out_scale,
                    output_zp, op->act_min, op->act_max);
                continue;
            }
            int32_t shifted = sum - input_zp * HW;
            int32_t q = multiply_by_quantized_multiplier(shifted, mult, shift0) + output_zp;
            Y[n * C + c] = clamp_s8(q);
        }
    }
    return 0;
}

/**
 * Mean over one axis of a rank-3 tensor, the int8 twin of the ReduceMean in kern_reduce_f32.
 *
 * Follows TFLite QuantizedMeanOrSum: sum the raw bytes, subtract the zero
 * point once over the full count, and fold the reciprocal into the requant
 * multiplier so the division never leaves the integer domain.
 */
static TIGRIS_KERNEL_NOINLINE int kern_reduce_mean_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const tigris_tensor_t *in = &plan->tensors[ins[0]];
    int32_t outer, reduced, inner;
    if (tigris_rank3_axis_extents(plan, op, op_index, mem, &outer, &reduced, &inner) != 0)
        return -1;

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, in);
    const tigris_quant_param_t *out_qp =
        tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;
    float in_scale = in_qp ? in_qp->scale : 1.0f;
    float out_scale = out_qp ? out_qp->scale : 1.0f;
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    if (!(out_scale > 0.0f)) {
        out_scale = in_scale;
        output_zp = input_zp;
    }

    int32_t mult;
    int shift0;
    compute_mean_quant_mult(
        (double)in_scale / (double)out_scale, (int)reduced, &mult, &shift0);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    for (int32_t o = 0; o < outer; o++) {
        const int8_t *src = X + (size_t)o * (size_t)reduced * (size_t)inner;
        int8_t *dst = Y + (size_t)o * (size_t)inner;
        for (int32_t i = 0; i < inner; i++) {
            const int8_t *xp = src + i;
            int32_t sum = 0;
            for (int32_t r = 0; r < reduced; r++) {
                sum += *xp;
                xp += inner;
            }
            int32_t shifted = sum - input_zp * reduced;
            int32_t q = multiply_by_quantized_multiplier(shifted, mult, shift0) +
                        output_zp;
            dst[i] = clamp_s8(q);
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_pad_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index, tigris_mem_t *mem)
{
    /* The fill is the operator's weight, already quantized to the output,
     * when the model states one; else the output's zero point, a real 0. */
    const tigris_quant_param_t *out_qp =
        tigris_tensor_quant(plan, &plan->tensors[tigris_op_outputs(plan, op)[0]]);
    int8_t zero = (int8_t)(out_qp ? out_qp->zero_point : 0);
    const uint8_t *fill = (const uint8_t *)&zero;
    if (op->weight_idx != TIGRIS_NO_WEIGHT) {
        if (plan->weight_entries[op->weight_idx].size_bytes != 1u)
            return -1;
        fill = (const uint8_t *)tigris_op_weight(plan, op);
    }
    return tigris_pad(plan, op, op_index, mem, 1u, fill);
}

static TIGRIS_KERNEL_NOINLINE int kern_avg_pool_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    const tigris_quant_param_t *in_qp =
        tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp =
        tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t input_zp = in_qp ? in_qp->zero_point : 0;
    int32_t output_zp = out_qp ? out_qp->zero_point : 0;
    float in_scale = in_qp ? in_qp->scale : 1.0f;
    float out_scale = out_qp ? out_qp->scale : 1.0f;
    if (!(in_scale > 0.0f))
        in_scale = 1.0f;
    if (!(out_scale > 0.0f)) {
        out_scale = in_scale;
        output_zp = input_zp;
    }
    int same_quant = in_scale == out_scale && input_zp == output_zp;

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, C = w.in_c, OH = w.out_h, OW = w.out_w;
    int KH = w.kernel_h, KW = w.kernel_w, PT = w.pad_top, PL = w.pad_left;
    int SH = w.stride_h ? w.stride_h : 1;
    int SW = w.stride_w ? w.stride_w : 1;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;
    if (KH <= 0 || KW <= 0)
        return -1;

    /* ONNX AveragePool defaults count_include_pad=0, the only mode representable
     * by the current schema. Both ESP-NN and CMSIS-NN use the same valid-sample
     * divisor. */
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            int oh_g = oh + out_row_start;
            int ih_base = oh_g * SH - PT - in_row_start;
            int kh_start, kh_end;
            tap_range(ih_base, IH, KH, 1, &kh_start, &kh_end);

            for (int ow = 0; ow < OW; ow++) {
                int iw_base = ow * SW - PL;
                int kw_start, kw_end;
                tap_range(iw_base, IW, KW, 1, &kw_start, &kw_end);

                int32_t count = (kh_end - kh_start) * (kw_end - kw_start);
                if (count <= 0)
                    return -1;

                for (int c = 0; c < C; c++) {
                    int32_t sum = 0;
                    for (int kh = kh_start; kh < kh_end; kh++) {
                        int ih = ih_base + kh;
                        for (int kw = kw_start; kw < kw_end; kw++) {
                            int iw = iw_base + kw;
                            sum += X[((n * IH + ih) * IW + iw) * C + c];
                        }
                    }

                    Y[((n * OH + oh_g) * OW + ow) * C + c] = (int8_t)average_pool_quantize(
                        sum, count, same_quant, input_zp, in_scale, out_scale,
                        output_zp, op->act_min, op->act_max);
                }
            }
        }
    }
    return 0;
}

/* Y = A * B with both operands activations. Neither is a weight entry, so
 * both zero points come from the tensor table and the requantization uses the
 * output's own multiplier, which the compiler derived from the product of the
 * two input scales. Axes are the model's own: the trailing pair is the matrix
 * and everything before it batches. */
static TIGRIS_KERNEL_NOINLINE int kern_matmul_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int8_t *A = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    const int8_t *B = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[1]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    const tigris_tensor_t *a_tensor = &plan->tensors[ins[0]];
    const tigris_tensor_t *b_tensor = &plan->tensors[ins[1]];
    const int32_t *a_shape = tigris_tensor_shape(plan, a_tensor);
    const int32_t *b_shape = tigris_tensor_shape(plan, b_tensor);

    const tigris_quant_param_t *qp_a = tigris_tensor_quant(plan, a_tensor);
    const tigris_quant_param_t *qp_b = tigris_tensor_quant(plan, b_tensor);
    const tigris_quant_param_t *qp_y =
        tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t a_zp = qp_a ? qp_a->zero_point : 0;
    int32_t b_zp = qp_b ? qp_b->zero_point : 0;
    int32_t y_zp = qp_y ? qp_y->zero_point : 0;
    requant_params_t rq = requant_resolve(plan, qp_y);

    uint8_t last = (uint8_t)(a_tensor->ndim - 1u);
    int M = a_shape[last - 1u];
    int K = a_shape[last];
    int N = b_shape[last];

    /* A row band states its row count in tile.out_h, not in the shape. See
     * kern_matmul. */
    if (mem->tile.active && mem->tile.row_tiled && mem->tile.out_h > 0)
        M = mem->tile.out_h;

    int batches = 1;
    for (uint8_t axis = 0; axis + 2u <= last; axis++)
        batches *= a_shape[axis];

    for (int b = 0; b < batches; b++) {
        const int8_t *a = A + (size_t)b * (size_t)M * (size_t)K;
        const int8_t *w = B + (size_t)b * (size_t)K * (size_t)N;
        int8_t *y = Y + (size_t)b * (size_t)M * (size_t)N;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                int32_t acc = 0;
                for (int k = 0; k < K; k++) {
                    int32_t av = (int32_t)a[m * K + k] - a_zp;
                    int32_t bv = (int32_t)w[k * N + n] - b_zp;
                    acc += av * bv;
                }
                y[m * N + n] = clamp_act(requant_apply(&rq, acc, 0) + y_zp,
                                         op->act_min, op->act_max);
            }
        }
    }
    return 0;
}

/* GlobalMaxPool: the maximum over every spatial position, per channel. Like
 * MaxPool it needs no requantization, because the result is one of the input
 * values and so already sits in the input's scale and zero point. */
static TIGRIS_KERNEL_NOINLINE int kern_global_max_pool_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    if (!X || !Y)
        return -1;

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    int N = x_shape[0];
    int H = x_shape[1];
    int W = x_shape[2];
    int C = x_shape[3];

    /* Max preserves the value, not its encoding: see kern_max_pool_s8. */
    passthrough_quant_t q = passthrough_quant(plan, ins[0], outs[0]);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            int32_t best = -128;
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    int32_t v = (int32_t)X[((n * H + h) * W + w) * C + c];
                    if (v > best) best = v;
                }
            }
            int32_t out_q = requantize_passthrough(&q, best);
            Y[n * C + c] = clamp_act(out_q, op->act_min, op->act_max);
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_reshape_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    uint32_t n = tigris_tile_numel(plan, ins[0], mem);
    /* A reshape moves no value, so with matching quantization it is a copy or
     * nothing at all. A plan that declares a different output encoding still
     * has to be honored, and then it is a pass over the elements. */
    passthrough_quant_t q = passthrough_quant(plan, ins[0], outs[0]);
    if (!q.same) {
        for (uint32_t i = 0; i < n; i++)
            Y[i] = requantize_passthrough(&q, X[i]);
    } else if (X != Y) {
        memcpy(Y, X, n);
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_max_pool_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    tigris_window_t w;
    tigris_window(plan, op, mem, &w);
    int N = w.n, IH = w.in_h, IW = w.in_w, C = w.in_c, OH = w.out_h, OW = w.out_w;
    int KH = w.kernel_h, KW = w.kernel_w, PT = w.pad_top, PL = w.pad_left;
    int SH = w.stride_h ? w.stride_h : 1;
    int SW = w.stride_w ? w.stride_w : 1;
    int32_t out_row_start = w.out_row_start, in_row_start = w.in_row_start;

    /* Max preserves the value. The encoding is only preserved when the two
     * tensors declare the same quantization, which nothing enforces. */
    passthrough_quant_t q = passthrough_quant(plan, ins[0], outs[0]);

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
                    int8_t max_val = -128;
                    for (int kh = kh0; kh < kh1; kh++) {
                        int ih = base_h + kh;
                        for (int kw = kw0; kw < kw1; kw++) {
                            int iw = base_w + kw;
                            int8_t v = X[((n * IH + ih) * IW + iw) * C + c];
                            if (v > max_val) max_val = v;
                        }
                    }
                    /* Apply the fused activation clamp, as TFLM/CMSIS MaxPool do
                     * (no-op when act range is the full [-128, 127]). */
                    int32_t out_q = requantize_passthrough(&q, max_val);
                    Y[((n * OH + oh_g) * OW + ow) * C + c] =
                        clamp_act(out_q, op->act_min, op->act_max);
                }
            }
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_concat_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    int8_t *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    tigris_concat_geometry_t g;
    int8_t codes[256];

    if (tigris_concat_geometry(plan, op, mem, &g) != 0)
        return -1;
    /* A constant part holds codes at the encoding of the output. */
    int out_c_offset = tigris_concat_leading(plan, op, mem, &g, Y, sizeof(int8_t));
    if (out_c_offset < 0)
        return -1;

    for (int i = 0; i < op->num_inputs; i++) {
        const int8_t *Xi = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[i]);
        const int32_t *xi_shape = tigris_tensor_shape(plan, &plan->tensors[ins[i]]);
        int Ci = xi_shape[g.axis] * g.inner;
        passthrough_quant_t q = passthrough_quant(plan, ins[i], outs[0]);

        if (Xi == NULL)
            return -1;
        /* Past 256 elements, one evaluation per code costs less than one per element. */
        int tabled = !q.same && (size_t)g.positions * (size_t)Ci > sizeof(codes);
        if (tabled)
            passthrough_table(codes, &q);
        for (int p = 0; p < g.positions; p++) {
            const int8_t *src = Xi + (size_t)p * Ci;
            int8_t *dst = Y + (size_t)p * g.total + out_c_offset;
            if (q.same) {
                memcpy(dst, src, (size_t)Ci);
            } else if (tabled) {
                for (int c = 0; c < Ci; c++)
                    dst[c] = codes[(uint8_t)src[c]];
            } else {
                for (int c = 0; c < Ci; c++)
                    dst[c] = requantize_passthrough(&q, src[c]);
            }
        }
        out_c_offset += Ci;
    }
    return 0;
}

/* Built only when selected: tigris_resize_nearest_execute exists only then. */
#if TIGRIS_KERNEL_S8_RESIZE
/* Re-encodes the channels of one pixel at the output quantization. */
static void requantize_pixel(void *dst, const void *src, int count, const void *ctx)
{
    const passthrough_quant_t *q = (const passthrough_quant_t *)ctx;
    const int8_t *from = (const int8_t *)src;
    int8_t *to = (int8_t *)dst;
    for (int c = 0; c < count; c++)
        to[c] = requantize_passthrough(q, from[c]);
}

static TIGRIS_KERNEL_NOINLINE int kern_resize_nearest_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    /* Nearest-neighbor picks a value, it does not compute one, so with
     * matching quantization it is a byte copy. A plan that declares a
     * different output encoding still has to be honored. */
    passthrough_quant_t q = passthrough_quant(
        plan, tigris_op_inputs(plan, op)[0], tigris_op_outputs(plan, op)[0]);
    return tigris_resize_nearest_execute(plan, op, mem, 1u, q.same ? NULL : requantize_pixel, &q);
}
#endif

/* Matching quantization uses TFLite's 10-bit coordinates and one rounding at 2^20. */
static TIGRIS_KERNEL_NOINLINE int kern_resize_linear_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);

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

    if (X == NULL || Y == NULL || in_qp == NULL || out_qp == NULL ||
        op->spatial.kernel_h > 2 || !(out_qp->scale > 0.0f))
        return -1;
    float in_scale = in_qp->scale;
    float in_zp = (float)in_qp->zero_point;
    int integer = in_qp->scale == out_qp->scale && in_qp->zero_point == out_qp->zero_point;
    if (mem->tile.active) {
        IH = mem->tile.in_h;
        OH = mem->tile.out_h;
        IW = mem->tile.in_w;
        OW = mem->tile.out_w;
        out_origin = mem->tile.out_row_origin;
        in_origin = mem->tile.in_row_origin;
    }

    if (integer) {
        int32_t scale_h_10 = tigris_resize_scale_s8(x_shape[1], y_shape[1], op->spatial.kernel_h, scale_h);
        int32_t scale_w_10 = tigris_resize_scale_s8(x_shape[2], y_shape[2], op->spatial.kernel_h, scale_w);
        for (int n = 0; n < N; n++) {
            for (int oh = 0; oh < OH; oh++) {
                int32_t py, gy0, gy1;
                if (!tigris_resize_position_s8(oh + out_origin, x_shape[1],
                                               op->spatial.kernel_h, scale_h_10, &py, &gy0, &gy1))
                    return -1;
                int32_t y0 = gy0 - in_origin;
                int32_t y1 = gy1 - in_origin;
                if (y0 < 0 || y1 > IH - 1)
                    return -1;
                int32_t dy = py - (1 << 10) * gy0;
                for (int ow = 0; ow < OW; ow++) {
                    int32_t px, x0, x1;
                    if (!tigris_resize_position_s8(ow, x_shape[2],
                                                   op->spatial.kernel_h, scale_w_10, &px, &x0, &x1))
                        return -1;
                    int32_t dx = px - (1 << 10) * x0;
                    const int8_t *r0 = X + ((size_t)(n * IH + y0) * (size_t)IW) * (size_t)C;
                    const int8_t *r1 = X + ((size_t)(n * IH + y1) * (size_t)IW) * (size_t)C;
                    int8_t *dst = Y + ((size_t)(n * OH + oh) * (size_t)OW + (size_t)ow) *
                                  (size_t)C;
                    for (int c = 0; c < C; c++) {
                        int64_t sum =
                            (int64_t)r0[(size_t)x0 * C + c] * (int64_t)(((1 << 10) - dy) * ((1 << 10) - dx)) +
                            (int64_t)r1[(size_t)x0 * C + c] * (int64_t)(dy * ((1 << 10) - dx)) +
                            (int64_t)r0[(size_t)x1 * C + c] * (int64_t)(((1 << 10) - dy) * dx) +
                            (int64_t)r1[(size_t)x1 * C + c] * (int64_t)(dy * dx);
                        int64_t half = (sum > 0) ? (1 << 19) : -(1 << 19);
                        dst[c] = clamp_s8((int32_t)((sum + half) / (1 << 20)));
                    }
                }
            }
        }
        return 0;
    }

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < OH; oh++) {
            float fy;
            int y0, y1;
            tigris_resize_position(oh + out_origin, x_shape[1], y_shape[1],
                                   op->spatial.kernel_h, scale_h, &fy, &y0, &y1);
            float wy = fy - (float)y0;
            y0 -= in_origin;
            y1 -= in_origin;
            if (y0 < 0 || y1 >= IH) return -1;
            for (int ow = 0; ow < OW; ow++) {
                float fx;
                int x0, x1;
                tigris_resize_position(ow, x_shape[2], y_shape[2],
                                       op->spatial.kernel_h, scale_w, &fx, &x0, &x1);
                float wx = fx - (float)x0;
                const int8_t *r0 = X + ((size_t)(n * IH + y0) * (size_t)IW) * (size_t)C;
                const int8_t *r1 = X + ((size_t)(n * IH + y1) * (size_t)IW) * (size_t)C;
                int8_t *dst = Y + ((size_t)(n * OH + oh) * (size_t)OW + (size_t)ow) *
                              (size_t)C;
                for (int c = 0; c < C; c++) {
                    float top = ((float)r0[(size_t)x0 * C + c] - in_zp) * (1.0f - wx) +
                                ((float)r0[(size_t)x1 * C + c] - in_zp) * wx;
                    float bot = ((float)r1[(size_t)x0 * C + c] - in_zp) * (1.0f - wx) +
                                ((float)r1[(size_t)x1 * C + c] - in_zp) * wx;
                    float real = (top * (1.0f - wy) + bot * wy) * in_scale;
                    dst[c] = tigris_plan_quantize_value(plan, real, out_qp);
                }
            }
        }
    }
    return 0;
}

/* Sigmoid, Erf and Tanh through a 256-entry table indexed by the input code:
 * f(real), quantized by the plan's rule. A missing quantization reads
 * as scale 1, zero point 0. With `checked`, a missing tensor or an output
 * scale that is not positive is refused; Erf passes `checked`. */
static TIGRIS_KERNEL_NOINLINE int kern_float_lut_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem,
    float (*f)(float), int checked)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    if (checked && (!tigris_mem_tensor_ptr(mem, ins[0]) || !tigris_mem_tensor_ptr(mem, outs[0])))
        return -1;

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t out = quant_or_identity(plan, outs[0]);
    float in_scale = in_qp ? in_qp->scale : 1.0f;
    int32_t in_zp = in_qp ? in_qp->zero_point : 0;
    if (checked && !(out.scale > 0.0f))
        return -1;

    /* Index (uint8_t)code: i=0->0, i=127->127, i=128->-128, i=255->-1. */
    int8_t lut[256];
    for (int i = 0; i < 256; i++) {
        float real = in_scale * (float)((int32_t)(int8_t)i - in_zp);
        lut[i] = tigris_plan_quantize_value(plan, f(real), &out);
    }
    lut_apply_s8(plan, op, mem, lut);
    return 0;
}

/**
 * Layer normalization over the final stored dimension, int8 in and out.
 *
 * The statistics are taken in float from the dequantized row, because a
 * normalization divides by a per-row standard deviation that no fixed
 * multiplier can stand in for. Scale and bias stay float weights, as they are
 * in the plan, and only the result is requantized.
 */
static TIGRIS_KERNEL_NOINLINE int kern_layer_norm_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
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
    apply_pointwise_row_offset_s8(plan, ins[0], mem, &X, &Y);
    if (n % (uint32_t)width != 0u)
        return -1;
    uint32_t rows = n / (uint32_t)width;

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, in);
    const tigris_quant_param_t out = quant_or_identity(plan, outs[0]);
    float in_scale = in_qp ? in_qp->scale : 1.0f;
    int32_t in_zp = in_qp ? in_qp->zero_point : 0;
    if (!(out.scale > 0.0f))
        return -1;

    const float *scale = (const float *)tigris_op_weight(plan, op);
    const float *bias = (const float *)tigris_op_bias(plan, op);
    if (!scale)
        return -1;

    float epsilon;
    if (tigris_float_attribute(plan, op_index, TIGRIS_OP_ATTR_EPSILON, &epsilon) != 1)
        return -1;

    for (uint32_t r = 0; r < rows; r++) {
        const int8_t *row = X + (size_t)r * (size_t)width;
        int8_t *out_row = Y + (size_t)r * (size_t)width;
        float sum = 0.0f;
        for (int32_t c = 0; c < width; c++)
            sum += in_scale * (float)((int32_t)row[c] - in_zp);
        float mean = sum / (float)width;
        float sq = 0.0f;
        for (int32_t c = 0; c < width; c++) {
            float d = in_scale * (float)((int32_t)row[c] - in_zp) - mean;
            sq += d * d;
        }
        float inv = 1.0f / sqrtf(sq / (float)width + epsilon);
        for (int32_t c = 0; c < width; c++) {
            float real = in_scale * (float)((int32_t)row[c] - in_zp);
            float norm = (real - mean) * inv * scale[c] +
                         (bias ? bias[c] : 0.0f);
            out_row[c] = tigris_plan_quantize_value(plan, norm, &out);
        }
    }
    return 0;
}

static int32_t elementwise_shift_left(int32_t value, int shift)
{
    int64_t result = (int64_t)value * ((int64_t)1 << shift);
    if (result > INT32_MAX) return INT32_MAX;
    if (result < INT32_MIN) return INT32_MIN;
    return (int32_t)result;
}

static int32_t elementwise_multiply(int32_t value, int32_t multiplier, int shift)
{
    int left = shift > 0 ? shift : 0;
    int right = shift < 0 ? -shift : 0;
    int32_t product = sat_round_dbl_high_mul(
        elementwise_shift_left(value, left), multiplier);
    if (right > 31) return 0;
    return round_div_by_pot(product, right);
}

static int elementwise_multiplier(double scale, int32_t *multiplier, int *shift)
{
    if (!isfinite(scale) || scale < 0.0) return 0;
    compute_quant_mult(scale, multiplier, shift);
    if (*shift < -31) {
        *shift = 0;
        *multiplier = 0;
    }
    return *shift <= 30;
}

static int elementwise_requantize(
    int32_t value, int32_t multiplier, int shift, int32_t zero, int8_t *output)
{
    /* Reject shifts and products outside the reference fixed-point domain. */
    if (shift < -31 || shift > 30) return 0;
    int left = shift > 0 ? shift : 0;
    int64_t shifted = (int64_t)value * ((int64_t)1 << left);
    if (shifted > INT32_MAX || shifted < INT32_MIN) return 0;
    int32_t result = elementwise_multiply(value, multiplier, shift);
    if (result > 127 - zero) *output = 127;
    else if (result < -128 - zero) *output = -128;
    else *output = (int8_t)(result + zero);
    return 1;
}

static int32_t elementwise_inverse_sqrt(int32_t value, int *output_shift)
{
    *output_shift = 0;
    if (value <= 1) return INT32_MAX;
    int32_t reduced = value;
    int shift = 11;
    while (reduced >= ((int32_t)1 << 29)) {
        reduced /= 4;
        shift++;
    }
    int pairs = (count_leading_zeros((uint32_t)reduced) - 1) / 2 - 1;
    shift -= pairs;
    int32_t normalized = reduced * ((int32_t)1 << (2 * pairs));
    int32_t half = round_div_by_pot(normalized >> 1, 1);
    int32_t estimate = 268435456;
    for (int step = 0; step < 5; step++) {
        int32_t cube = sat_round_dbl_high_mul(
            sat_round_dbl_high_mul(estimate, estimate), estimate);
        cube = elementwise_shift_left(cube, 6);
        int32_t next = sat_round_dbl_high_mul(402653184, estimate) -
                       sat_round_dbl_high_mul(half, cube);
        estimate = elementwise_shift_left(next, 3);
    }
    estimate = sat_round_dbl_high_mul(estimate, 1518500250);
    if (shift < 0) return elementwise_shift_left(estimate, -shift);
    *output_shift = -shift;
    return estimate;
}

static int32_t elementwise_reciprocal(int32_t value, int *shift)
{
    int leading = count_leading_zeros((uint32_t)value);
    uint32_t normalized = ((uint32_t)value << leading) - 0x80000000u;
    int32_t half = (int32_t)(((int64_t)normalized + INT32_MAX + 1) / 2);
    int32_t estimate = 1515870810 + sat_round_dbl_high_mul(half, -1010580540);
    for (int step = 0; step < 3; step++) {
        int32_t error = 536870912 - sat_round_dbl_high_mul(half, estimate);
        estimate += elementwise_shift_left(sat_round_dbl_high_mul(estimate, error), 2);
    }
    *shift = 31 - leading;
    return elementwise_shift_left(estimate, 1);
}

/* A zero denominator gives the quantized infinity of the numerator's sign, and
 * 0 / 0 the lowest code, as ONNX Runtime does. */
static int elementwise_divide(
    int32_t numerator, int32_t denominator, int32_t multiplier, int shift,
    int32_t zero, int8_t *output)
{
    if (denominator == 0) {
        *output = numerator > 0 ? 127 : -128;
        return 1;
    }
    int32_t a = denominator < 0 ? -numerator : numerator;
    int32_t b = denominator < 0 ? -denominator : denominator;
    int reciprocal_shift;
    int32_t inverse = elementwise_reciprocal(b, &reciprocal_shift);
    uint32_t sign_bits = a < 0 ? ~(uint32_t)a : (uint32_t)a;
    int headroom = count_leading_zeros(sign_bits) - 1;
    int32_t scaled = (int32_t)((int64_t)a * ((int64_t)1 << headroom));
    int32_t quotient = sat_round_dbl_high_mul(scaled, inverse);
    int exponent = reciprocal_shift + headroom - shift;
    if (exponent < 0) return 0;
    int32_t result = round_div_by_pot(sat_round_dbl_high_mul(quotient, multiplier), exponent);
    if (result > 127 - zero) *output = 127;
    else if (result < -128 - zero) *output = -128;
    else *output = (int8_t)(result + zero);
    return 1;
}

typedef struct {
    const int8_t *input;
    int8_t *output;
    const tigris_quant_param_t *input_quant;
    const tigris_quant_param_t *output_quant;
    uint32_t count;
    uint32_t width;
} activation_s8_t;

static int activation_s8_begin(
    const tigris_plan_t *plan, const tigris_op_t *op, const tigris_mem_t *mem,
    activation_s8_t *view)
{
    if (op->num_inputs != 1u || op->num_outputs != 1u) return 0;
    uint16_t input_index = tigris_op_inputs(plan, op)[0];
    uint16_t output_index = tigris_op_outputs(plan, op)[0];
    const tigris_tensor_t *input = &plan->tensors[input_index];
    const tigris_tensor_t *output = &plan->tensors[output_index];
    if (input->dtype != 3u || output->dtype != 3u ||
        input->ndim != output->ndim || input->size_bytes != output->size_bytes ||
        (input->ndim == 0u && (op->op_type == TIGRIS_OP_LOG_SOFTMAX ||
                              op->op_type == TIGRIS_OP_L2_NORMALIZATION))) return 0;
    const int32_t *shape = tigris_tensor_shape(plan, input);
    const int32_t *output_shape = tigris_tensor_shape(plan, output);
    for (uint8_t axis = 0; axis < input->ndim; axis++)
        if (shape[axis] <= 0 || shape[axis] != output_shape[axis]) return 0;
    view->input = (const int8_t *)tigris_mem_tensor_ptr(mem, input_index);
    view->output = (int8_t *)tigris_mem_tensor_ptr(mem, output_index);
    view->input_quant = tigris_tensor_quant(plan, input);
    view->output_quant = tigris_tensor_quant(plan, output);
    if (!view->input || !view->output || !view->input_quant || !view->output_quant ||
        !isfinite(view->input_quant->scale) || !isfinite(view->output_quant->scale) ||
        view->input_quant->scale <= 0.0f || view->output_quant->scale <= 0.0f) return 0;
    view->count = tigris_tile_numel(plan, input_index, mem);
    view->width = input->ndim == 0u ? 1u : (uint32_t)shape[input->ndim - 1u];
    if (view->count == 0u || view->count % view->width != 0u) return 0;
    apply_pointwise_row_offset_s8(plan, input_index, mem, &view->input, &view->output);
    return 1;
}

static TIGRIS_KERNEL_NOINLINE int kern_leaky_relu_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    activation_s8_t view;
    if (!activation_s8_begin(plan, op, mem, &view)) return -1;
    float alpha = 0.01f;
    if (tigris_float_attribute(plan, op_index, TIGRIS_OP_ATTR_ALPHA, &alpha) < 0 ||
        !isfinite(alpha)) return -1;
    if (tigris_plan_quantizes_ties_even(plan)) {
        int8_t table[256];
        for (int32_t code = -128; code <= 127; code++) {
            float real = (float)(code - view.input_quant->zero_point) * view.input_quant->scale;
            table[(uint8_t)code] = tigris_plan_quantize_value(
                plan, real < 0.0f ? alpha * real : real, view.output_quant);
        }
        for (uint32_t i = 0; i < view.count; i++) view.output[i] = table[(uint8_t)view.input[i]];
        return 0;
    }
    int32_t multipliers[2];
    int shifts[2];
    float identity_scale = view.input_quant->scale / view.output_quant->scale;
    float alpha_scale = view.input_quant->scale * alpha / view.output_quant->scale;
    if (!elementwise_multiplier((double)identity_scale, &multipliers[0], &shifts[0]) ||
        !elementwise_multiplier((double)fabsf(alpha_scale), &multipliers[1], &shifts[1])) return -1;
    for (uint32_t i = 0; i < view.count; i++) {
        int32_t value = (int32_t)view.input[i] - view.input_quant->zero_point;
        int branch = value < 0 ? 1 : 0;
        int left = shifts[branch] > 0 ? shifts[branch] : 0;
        int64_t shifted = (int64_t)value * ((int64_t)1 << left);
        if (shifted < INT32_MIN || shifted > INT32_MAX) return -1;
        int32_t result = elementwise_multiply(value, multipliers[branch], shifts[branch]);
        if (branch == 1 && alpha_scale < 0.0f) {
            if (result == INT32_MIN) return -1;
            result = -result;
        }
        int64_t offset = (int64_t)result + view.output_quant->zero_point;
        if (offset < INT32_MIN || offset > INT32_MAX) return -1;
        view.output[i] = clamp_s8((int32_t)offset);
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_prelu_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    tigris_binary_operands_t operands;
    int8_t *output;
    uint32_t count;
    if (!binary_s8_begin(plan, op, op_index, mem, &operands, &output, &count)) return -1;
    const tigris_quant_param_t *iq = operands.quant[0];
    const tigris_quant_param_t *aq = operands.quant[1];
    const tigris_quant_param_t *oq = tigris_tensor_quant(plan, &plan->tensors[operands.output]);
    if (!iq || !aq || !oq || iq->scale <= 0.0f || aq->scale <= 0.0f || oq->scale <= 0.0f) return -1;
    int32_t multipliers[2];
    int shifts[2];
    if (!elementwise_multiplier((double)iq->scale / (double)oq->scale, &multipliers[0], &shifts[0]) ||
        !elementwise_multiplier((double)iq->scale * (double)aq->scale / (double)oq->scale,
                                &multipliers[1], &shifts[1])) return -1;
    for (uint32_t i = 0; i < count; i++) {
        int32_t value = binary_s8_at(&operands, 0u, i) - iq->zero_point;
        int branch = value < 0 ? 1 : 0;
        if (branch == 1) value *= binary_s8_at(&operands, 1u, i) - aq->zero_point;
        if (!elementwise_requantize(value, multipliers[branch], shifts[branch],
                                    oq->zero_point, &output[i])) return -1;
    }
    return 0;
}

/* The code of an Elu or Gelu value. TFLite's kernels multiply by the reciprocal
 * of the output scale. The clamp stays in float so tiny output scales cannot
 * overflow int32. */
static int8_t activation_code_s8(
    const tigris_plan_t *plan, float value, const tigris_quant_param_t *oq)
{
    if (tigris_plan_quantizes_ties_even(plan))
        return tigris_plan_quantize_value(plan, value, oq);
    float code = roundf(value * (1.0f / oq->scale)) + (float)oq->zero_point;
    return code > 127.0f ? 127 : code < -128.0f ? -128 : (int8_t)code;
}

static TIGRIS_KERNEL_NOINLINE int kern_elu_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    activation_s8_t view;
    if (!activation_s8_begin(plan, op, mem, &view)) return -1;
    int8_t table[256];
    float inverse_scale = 1.0f / view.output_quant->scale;
    for (int32_t value = -128; value <= 127; value++) {
        float real = view.input_quant->scale * (float)(value - view.input_quant->zero_point);
        float transformed = real < 0.0f ? tigris_fixed_exp(real) - 1.0f : real;
        double level = (double)(transformed * inverse_scale) + (double)view.output_quant->zero_point;
        if (!isfinite(level) || level < (double)INT32_MIN || level > (double)INT32_MAX) return -1;
        table[(uint8_t)(int8_t)value] = activation_code_s8(plan, transformed, view.output_quant);
    }
    for (uint32_t i = 0; i < view.count; i++) view.output[i] = table[(uint8_t)view.input[i]];
    return 0;
}

/* As the float32 kernel does it, in the output's own encoding. */
static int l2_normalize_rows_f32(
    const tigris_plan_t *plan, uint16_t op_index, const activation_s8_t *view)
{
    float epsilon = 1e-6f;
    if (tigris_float_attribute(plan, op_index, TIGRIS_OP_ATTR_EPSILON, &epsilon) < 0) return -1;
    for (uint32_t row = 0; row < view->count / view->width; row++) {
        const int8_t *input = view->input + (size_t)row * view->width;
        int8_t *output = view->output + (size_t)row * view->width;
        int64_t sum = 0;
        for (uint32_t c = 0; c < view->width; c++) {
            int32_t centered = (int32_t)input[c] - view->input_quant->zero_point;
            sum += (int64_t)centered * (int64_t)centered;
        }
        float norm = sqrtf((float)sum) * view->input_quant->scale;
        if (norm < epsilon) norm = epsilon;
        for (uint32_t c = 0; c < view->width; c++) {
            float real = (float)((int32_t)input[c] - view->input_quant->zero_point) *
                         view->input_quant->scale;
            output[c] = tigris_plan_quantize_value(
                plan, norm > 0.0f ? real / norm : 0.0f, view->output_quant);
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_l2_normalization_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    activation_s8_t view;
    if (!activation_s8_begin(plan, op, mem, &view)) return -1;
    if (tigris_plan_quantizes_ties_even(plan)) return l2_normalize_rows_f32(plan, op_index, &view);
    if (view.output_quant->scale != 1.0f / 128.0f || view.output_quant->zero_point != 0) return -1;
    for (uint32_t row = 0; row < view.count / view.width; row++) {
        const int8_t *input = view.input + (size_t)row * view.width;
        int8_t *output = view.output + (size_t)row * view.width;
        int64_t sum = 0;
        for (uint32_t c = 0; c < view.width; c++) {
            int32_t centered = (int32_t)input[c] - view.input_quant->zero_point;
            sum += (int64_t)centered * (int64_t)centered;
            if (sum > INT32_MAX) return -1;
        }
        int shift;
        int32_t inverse = elementwise_inverse_sqrt((int32_t)sum, &shift);
        for (uint32_t c = 0; c < view.width; c++) {
            int32_t centered = (int32_t)input[c] - view.input_quant->zero_point;
            if (!elementwise_requantize(centered, inverse, shift + 7, 0, &output[c])) return -1;
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_elementwise_unary_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int8_t *input = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t *output = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const tigris_quant_param_t *iq = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *oq = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    if (!input || !output || !iq || !oq || iq->scale <= 0.0f || oq->scale <= 0.0f)
        return -1;
    double scale = op->op_type == TIGRIS_OP_ABS
        ? (double)(iq->scale / oq->scale)
        : 1.0 / (double)(sqrtf(iq->scale) * oq->scale);
    int32_t multiplier;
    int shift;
    if (!elementwise_multiplier(scale, &multiplier, &shift)) return -1;
    uint32_t count = tigris_tile_numel(plan, ins[0], mem);
    apply_pointwise_row_offset_s8(plan, ins[0], mem, &input, &output);
    for (uint32_t i = 0; i < count; i++) {
        int32_t value = (int32_t)input[i] - iq->zero_point;
        if (op->op_type == TIGRIS_OP_ABS) {
            value = value < 0 ? -value : value;
            if (iq->scale != oq->scale) {
                if (!elementwise_requantize(value, multiplier, shift, oq->zero_point, &output[i]))
                    return -1;
                continue;
            }
        } else {
            if (value < 0) return -1;
            if (value == 0) {
                output[i] = 127;
                continue;
            }
            int inverse_shift;
            int32_t inverse = elementwise_inverse_sqrt(value, &inverse_shift);
            value = elementwise_multiply(1, inverse, inverse_shift + 20);
            if (!elementwise_requantize(value, multiplier, shift - 20, oq->zero_point, &output[i]))
                return -1;
            continue;
        }
        output[i] = clamp_s8(value + oq->zero_point);
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_elementwise_binary_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    tigris_binary_operands_t operands;
    int8_t *y;
    uint32_t count;
    if (!binary_s8_begin(plan, op, op_index, mem, &operands, &y, &count)) return -1;
    uint16_t out = tigris_op_outputs(plan, op)[0];
    const tigris_quant_param_t *aq = operands.quant[0];
    const tigris_quant_param_t *bq = operands.quant[1];
    const tigris_quant_param_t *yq = tigris_tensor_quant(plan, &plan->tensors[out]);
    if (!aq || !bq || !yq || aq->scale <= 0.0f || bq->scale <= 0.0f || yq->scale <= 0.0f)
        return -1;
    int32_t multipliers[3] = {0, 0, 0};
    int shifts[3] = {0, 0, 0};
    if (op->op_type == TIGRIS_OP_SQUARED_DIFFERENCE) {
        double twice_max = 2.0 * (double)fmaxf(aq->scale, bq->scale);
        if (!elementwise_multiplier((double)aq->scale / twice_max, &multipliers[0], &shifts[0]) ||
            !elementwise_multiplier((double)bq->scale / twice_max, &multipliers[1], &shifts[1]) ||
            !elementwise_multiplier(twice_max * twice_max / (double)(16384.0f * yq->scale),
                                    &multipliers[2], &shifts[2]))
            return -1;
    } else if (op->op_type == TIGRIS_OP_DIV) {
        double scale = (double)(aq->scale / (bq->scale * yq->scale));
        if (!isfinite(scale) || scale < 0.0) return -1;
        compute_quant_mult(scale, &multipliers[2], &shifts[2]);
        if (shifts[2] < -31) {
            multipliers[2] = 0;
            shifts[2] = 0;
        }
    } else if (aq->scale != bq->scale || aq->scale != yq->scale ||
               aq->zero_point != bq->zero_point || aq->zero_point != yq->zero_point) {
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        int32_t av = binary_s8_at(&operands, 0u, i);
        int32_t bv = binary_s8_at(&operands, 1u, i);
        if (op->op_type == TIGRIS_OP_MAXIMUM || op->op_type == TIGRIS_OP_MINIMUM) {
            int32_t result = op->op_type == TIGRIS_OP_MAXIMUM ? (av > bv ? av : bv) : (av < bv ? av : bv);
            y[i] = (int8_t)result;
            continue;
        }
        av -= aq->zero_point;
        bv -= bq->zero_point;
        if (op->op_type == TIGRIS_OP_DIV) {
            if (!elementwise_divide(av, bv, multipliers[2], shifts[2], yq->zero_point, &y[i]))
                return -1;
            continue;
        }
        av = elementwise_multiply(av * 128, multipliers[0], shifts[0]);
        bv = elementwise_multiply(bv * 128, multipliers[1], shifts[1]);
        int32_t difference = av - bv;
        if (!elementwise_requantize(difference * difference, multipliers[2], shifts[2],
                                    yq->zero_point, &y[i]))
            return -1;
    }
    return 0;
}

/* gemmlowp's 16-bit SaturatingRoundingDoublingHighMul, and TFLite's variant
 * that truncates instead of rounding (SQDMULH). */
static inline int32_t sat_round_dbl_high_mul16(int32_t a, int32_t b)
{
    if (a == INT16_MIN && b == INT16_MIN) return INT16_MAX;
    int32_t ab = a * b;
    int32_t nudge = ab >= 0 ? (1 << 14) : (1 - (1 << 14));
    return (ab + nudge) / (1 << 15);
}

static inline int32_t sat_dbl_high_mul16(int32_t a, int32_t b)
{
    if (a == INT16_MIN && b == INT16_MIN) return INT16_MAX;
    return (a * b) / (1 << 15);
}

static inline int32_t sat_left_shift16(int32_t value, int amount)
{
    int64_t result = (int64_t)value * ((int64_t)1 << amount);
    if (result > INT16_MAX) return INT16_MAX;
    if (result < INT16_MIN) return INT16_MIN;
    return (int32_t)result;
}

/* TFLite's DownScaleInt32ToInt16Multiplier. */
static inline int32_t int16_multiplier(int32_t multiplier)
{
    if (multiplier >= INT32_MAX - (1 << 15)) return INT16_MAX;
    return (multiplier + (1 << 15)) >> 16;
}

/* An int8 Quantize from int8: TFLite's Requantize, the input minus its zero
 * point scaled by in_scale / out_scale, the multiplier formed in double. A
 * plan that rounds ties to even re-encodes as ONNX does. */
static TIGRIS_KERNEL_NOINLINE int kern_requantize_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t x_index = tigris_op_inputs(plan, op)[0];
    const uint16_t y_index = tigris_op_outputs(plan, op)[0];
    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[x_index]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[y_index]);
    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, x_index);
    int8_t *Y = (int8_t *)tigris_mem_tensor_ptr(mem, y_index);
    if (in_qp == NULL || out_qp == NULL || X == NULL || Y == NULL)
        return -1;
    if (tigris_plan_quantizes_ties_even(plan)) {
        passthrough_quant_t q = passthrough_quant(plan, x_index, y_index);
        int8_t table[256];
        passthrough_table(table, &q);
        lut_apply_s8(plan, op, mem, table);
        return 0;
    }
    int32_t multiplier;
    int shift;
    compute_saturated_quant_mult((double)in_qp->scale / (double)out_qp->scale, &multiplier, &shift);
    const uint32_t count = tigris_tile_numel(plan, x_index, mem);
    apply_pointwise_row_offset_s8(plan, x_index, mem, &X, &Y);
    for (uint32_t i = 0u; i < count; i++) {
        int32_t value = multiply_by_quantized_multiplier((int32_t)X[i] - in_qp->zero_point,
                                                         multiplier, shift);
        Y[i] = clamp_s8(value + out_qp->zero_point);
    }
    return 0;
}

/* The multipliers and zero points of one HardSwish call. */
typedef struct {
    int32_t in_zp, out_zp;
    int32_t out_mult, reluish_mult;
    int     out_exp, reluish_exp;
} hardswish_params_t;

/* One LUT entry, as TFLite's int8 HARD_SWISH computes it. Kept out of line:
 * inlined into the 256-entry loop, GCC 15 vectorizes the loop and spills its
 * vector temporaries into a frame over the per-frame stack budget. */
static TIGRIS_KERNEL_NOINLINE int8_t hardswish_entry(int code, const hardswish_params_t *p)
{
    int32_t hires = ((int32_t)(int8_t)code - p->in_zp) * (1 << 7);
    int32_t preshift = sat_round_dbl_high_mul16(hires, p->out_mult);
    int32_t reluish = hires;
    if (p->reluish_exp > 0)
        reluish = sat_left_shift16(reluish, p->reluish_exp - 1);
    reluish = sat_round_dbl_high_mul16(reluish, p->reluish_mult);
    if (p->reluish_exp > 0)
        reluish = sat_left_shift16(reluish, 1);
    if (p->reluish_exp < 0)
        reluish = round_div_by_pot(reluish, -p->reluish_exp);
    reluish = (reluish + (1 << 15)) >> 1;
    int32_t value = round_div_by_pot(sat_dbl_high_mul16(reluish, preshift), -p->out_exp);
    return clamp_s8(value + p->out_zp);
}

/* x * HardSigmoid(x) with ONNX's alpha of 1/6 and beta of 1/2. */
static float hardswish_value(float x)
{
    float gate = x * (1.0f / 6.0f) + 0.5f;
    return x * (gate < 0.0f ? 0.0f : gate > 1.0f ? 1.0f : gate);
}

/* HardSwish via a 256-entry LUT, each entry as TFLite's int8 HARD_SWISH
 * computes it: 16-bit fixed point on an input scale 128 times finer, a
 * "relu-ish" factor x/3 saturated to [-1, 1] and mapped to [0, 1], and its
 * product with x requantized to the output. The multipliers are formed in
 * float32, as TFLite forms them. */
static TIGRIS_KERNEL_NOINLINE int kern_hardswish_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);

    float in_scale = in_qp ? in_qp->scale : 1.0f;
    int32_t in_zp = in_qp ? in_qp->zero_point : 0;
    float out_scale = out_qp ? out_qp->scale : 1.0f;
    int32_t out_zp = out_qp ? out_qp->zero_point : 0;

    const float hires_scale = (1.0f / 128.0f) * in_scale;
    int32_t out_mult, reluish_mult;
    int out_exp, reluish_exp;
    compute_quant_mult((double)(hires_scale / out_scale), &out_mult, &out_exp);
    compute_quant_mult((double)(hires_scale / (3.0f / 32768.0f)), &reluish_mult, &reluish_exp);
    /* TFLite refuses an output multiplier of 1 or more; so does this kernel. */
    if (out_exp > 0)
        return -1;
    out_mult = int16_multiplier(out_mult);
    reluish_mult = int16_multiplier(reluish_mult);

    hardswish_params_t hp = { in_zp, out_zp, out_mult, reluish_mult, out_exp, reluish_exp };
    int8_t lut[256];
    for (int i = 0; i < 256; i++)
        lut[i] = hardswish_entry(i, &hp);
    lut_apply_s8(plan, op, mem, lut);
    return 0;
}

/* GELU via a 256-entry LUT: exact (erf) or tanh approximation by attribute. */
static TIGRIS_KERNEL_NOINLINE int kern_gelu_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const tigris_quant_param_t *iq = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *oq = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    uint8_t len = 0u;
    const uint8_t *mode = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_GELU_APPROXIMATE, &len);
    if (mode == NULL || len != 1u || iq == NULL || oq == NULL) return -1;
    int8_t lut[256];
    for (int32_t i = -128; i <= 127; i++) {
        float x = iq->scale * (float)(i - iq->zero_point);
        lut[(uint8_t)(int8_t)i] = activation_code_s8(
            plan, tigris_gelu(x, mode[0], tigris_fixed_tanh, tigris_fixed_erfc), oq);
    }
    lut_apply_s8(plan, op, mem, lut);
    return 0;
}

/* HardSigmoid via a 256-entry LUT: each code dequantized, mapped in float32
 * and quantized as the plan's quantization rule states, as ONNX
 * DequantizeLinear, HardSigmoid and QuantizeLinear compute it. */
static TIGRIS_KERNEL_NOINLINE int kern_hard_sigmoid_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const tigris_quant_param_t *iq = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *oq = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    float params[2];
    if (iq == NULL || oq == NULL || tigris_hard_sigmoid_params(plan, op_index, params) < 0)
        return -1;
    int8_t lut[256];
    for (int32_t i = -128; i <= 127; i++) {
        float y = tigris_hard_sigmoid((float)(i - iq->zero_point) * iq->scale, params);
        lut[(uint8_t)(int8_t)i] = tigris_plan_quantize_value(plan, y, oq);
    }
    lut_apply_s8(plan, op, mem, lut);
    return 0;
}

/* Softmax over the final tensor dimension.  The binary plan format does not
 * carry a Softmax axis attribute; the compiler's supported quantized graphs
 * use ONNX's default/final-axis form.  Keep this scalar reference path for
 * terminal classifiers (and as the accelerator fallback), where correctness
 * matters more than throughput. */
/* Fixed-point int8 Softmax, bit-exact with the TFLite reference kernel and
 * CMSIS-NN arm_softmax_s8. Input differences are Q5.26, exponentials and the
 * reciprocal Q0.31, the sum of exponentials Q12.19 (gemmlowp FixedPoint). */
#define SOFTMAX_DIFF_INT_BITS 5
#define SOFTMAX_ACCUM_INT_BITS 12

/* gemmlowp SaturatingRoundingMultiplyByPOT for a positive exponent. */
static inline int32_t sat_shift_left(int32_t x, int exponent)
{
    int32_t threshold = (int32_t)(((uint32_t)1u << (31 - exponent)) - 1u);
    if (x > threshold) return INT32_MAX;
    if (x < -threshold) return INT32_MIN;
    return (int32_t)((uint32_t)x << exponent);
}

static inline int32_t wrapping_add(int32_t a, int32_t b)
{
    return (int32_t)((uint32_t)a + (uint32_t)b);
}

/* exp(a) for a in [-1/4, 0), Q0.31 in and out: Taylor series around -1/8. */
static int32_t softmax_exp_quarter(int32_t a)
{
    const int32_t exp_minus_one_eighth = 1895147668;
    const int32_t one_third = 715827883;
    int32_t x = wrapping_add(a, (int32_t)1 << 28);
    int32_t x2 = sat_round_dbl_high_mul(x, x);
    int32_t x3 = sat_round_dbl_high_mul(x2, x);
    int32_t x4 = sat_round_dbl_high_mul(x2, x2);
    int32_t x4_over_4 = round_div_by_pot(x4, 2);
    int32_t poly = round_div_by_pot(
        wrapping_add(sat_round_dbl_high_mul(wrapping_add(x4_over_4, x3), one_third), x2), 1);
    return wrapping_add(exp_minus_one_eighth,
                        sat_round_dbl_high_mul(exp_minus_one_eighth, wrapping_add(x, poly)));
}

/* exp(a) for a <= 0, a in Q5.26, result in Q0.31 (gemmlowp exp_on_negative_values). */
static int32_t softmax_exp_negative(int32_t a)
{
    static const int32_t multipliers[7] = {
        1672461947, 1302514674, 790015084, 290630308, 39332535, 720401, 242
    };
    const int32_t one_quarter = (int32_t)1 << 24;
    int32_t a_mod_quarter_minus_quarter = (a & (one_quarter - 1)) - one_quarter;
    int32_t result = softmax_exp_quarter(sat_shift_left(a_mod_quarter_minus_quarter, SOFTMAX_DIFF_INT_BITS));
    int32_t remainder = a_mod_quarter_minus_quarter - a;
    for (int k = 0; k < 7; k++) {
        /* Bit 24 + k of the remainder stands for exp(-2^(k-2)). */
        if ((remainder & ((int32_t)1 << (24 + k))) != 0)
            result = sat_round_dbl_high_mul(result, multipliers[k]);
    }
    return (a == 0) ? INT32_MAX : result;
}

/* 1 / (1 + x) for x in [0, 1), Q0.31 in and out: Newton-Raphson in Q2.29. */
static int32_t softmax_one_over_one_plus_x(int32_t x)
{
    int64_t sum = (int64_t)x + INT32_MAX;
    int32_t half_denominator = (int32_t)((sum + (sum >= 0 ? 1 : -1)) / 2);
    int32_t estimate = wrapping_add(1515870810, sat_round_dbl_high_mul(half_denominator, -1010580540));
    for (int i = 0; i < 3; i++) {
        int32_t product = sat_round_dbl_high_mul(half_denominator, estimate);
        int32_t one_minus_product = wrapping_add((int32_t)1 << 29, -product);
        estimate = wrapping_add(estimate,
            sat_shift_left(sat_round_dbl_high_mul(estimate, one_minus_product), 2));
    }
    return sat_shift_left(estimate, 1);
}

typedef struct {
    int32_t multiplier;
    int left_shift;
    int32_t diff_min;
} softmax_params_t;

/* TFLite PreprocessSoftmaxScaling and CalculateInputRadius for beta = 1.
 * Returns 0 when the input scale is too small for a non-negative shift. */
static int softmax_params(float in_scale, softmax_params_t *p)
{
    double real = (double)in_scale * (double)(1L << (31 - SOFTMAX_DIFF_INT_BITS));
    if (real > 2147483647.0) real = 2147483647.0;
    compute_quant_mult(real, &p->multiplier, &p->left_shift);
    p->diff_min = 0;
    if (p->left_shift < 0 || p->left_shift > 30)
        return 0;
    double radius = ((double)((1 << SOFTMAX_DIFF_INT_BITS) - 1) *
                     (double)(1L << (31 - SOFTMAX_DIFF_INT_BITS))) /
                    (double)(1L << p->left_shift);
    p->diff_min = -(int32_t)floor(radius);
    return 1;
}

static inline int32_t softmax_scaled_diff(int32_t diff, const softmax_params_t *p)
{
    return sat_round_dbl_high_mul(diff * ((int32_t)1 << p->left_shift), p->multiplier);
}

/* One row with output scale 1/256 and zero point -128. */
static void softmax_row_fixed_point(
    const int8_t *x, int8_t *y, uint32_t classes, const softmax_params_t *p)
{
    int32_t max_q = x[0];
    for (uint32_t c = 1; c < classes; c++)
        if (x[c] > max_q) max_q = x[c];

    int32_t sum = 0;
    for (uint32_t c = 0; c < classes; c++) {
        int32_t diff = (int32_t)x[c] - max_q;
        if (diff >= p->diff_min)
            sum = wrapping_add(sum, round_div_by_pot(
                softmax_exp_negative(softmax_scaled_diff(diff, p)), SOFTMAX_ACCUM_INT_BITS));
    }

    int headroom = count_leading_zeros((uint32_t)sum);
    int bits_over_unit = SOFTMAX_ACCUM_INT_BITS - headroom;
    int32_t shifted_sum_minus_one =
        (int32_t)(((uint32_t)sum << headroom) - 0x80000000u);
    int32_t reciprocal = softmax_one_over_one_plus_x(shifted_sum_minus_one);

    for (uint32_t c = 0; c < classes; c++) {
        int32_t diff = (int32_t)x[c] - max_q;
        if (diff >= p->diff_min) {
            int32_t e = softmax_exp_negative(softmax_scaled_diff(diff, p));
            int32_t q = round_div_by_pot(sat_round_dbl_high_mul(reciprocal, e),
                                         bits_over_unit + 31 - 8);
            y[c] = clamp_s8(q - 128);
        } else {
            y[c] = (int8_t)-128;
        }
    }
}

static int32_t log_softmax_saturate(int64_t value)
{
    if (value > INT32_MAX) return INT32_MAX;
    if (value < INT32_MIN) return INT32_MIN;
    return (int32_t)value;
}

static int32_t log_softmax_power(int32_t value, int exponent)
{
    return exponent < 0 ? round_div_by_pot(value, -exponent) : sat_shift_left(value, exponent);
}

/* The fixed-point logarithm maps the Q12.19 sum to Q5.26. */
static int32_t log_softmax_log_sum(int32_t sum)
{
    int headroom_a = count_leading_zeros((uint32_t)sum);
    int32_t r_a = sat_shift_left(sat_round_dbl_high_mul(
        log_softmax_power(sum, headroom_a - 1), 1518500250), 1);
    int32_t power_a = log_softmax_saturate((int64_t)sat_shift_left(12 - headroom_a, 25) + 8388608);
    int32_t z_b = sat_round_dbl_high_mul(sum, 1518500250);
    int headroom_b = count_leading_zeros((uint32_t)z_b) - 1;
    int32_t r_b = log_softmax_power(sum, headroom_b);
    int32_t power_b = log_softmax_saturate((int64_t)sat_shift_left(12 - headroom_b, 25) - 8388608);
    int32_t r = r_a < r_b ? r_a : r_b;
    int32_t power = power_a > power_b ? power_a : power_b;
    int32_t p = (int32_t)(((int64_t)r + 1805811301 + 1) / 2);
    int32_t q = wrapping_add(r, -1805811301);
    q = wrapping_add(q, q);
    int32_t square = sat_round_dbl_high_mul(q, q);
    int32_t numerator = wrapping_add(sat_round_dbl_high_mul(q, r),
        sat_round_dbl_high_mul(sat_round_dbl_high_mul(q, square), 117049297));
    int32_t denominator = wrapping_add(sat_round_dbl_high_mul(p,
        wrapping_add(wrapping_add(1057819769, q), sat_round_dbl_high_mul(127690142, square))),
        sat_round_dbl_high_mul(638450708, q));
    int32_t reciprocal = softmax_one_over_one_plus_x(denominator);
    return sat_shift_left(wrapping_add(sat_round_dbl_high_mul(power, 1488522236),
        sat_round_dbl_high_mul(round_div_by_pot(numerator, 6), reciprocal)), 1);
}

static int log_softmax_row(
    const int8_t *input, int8_t *output, uint32_t width,
    const softmax_params_t *forward, int32_t reverse_multiplier, int reverse_shift)
{
    int32_t maximum = input[0];
    for (uint32_t c = 1; c < width; c++)
        if (input[c] > maximum) maximum = input[c];
    int64_t sum = 0;
    for (uint32_t c = 0; c < width; c++) {
        int32_t diff = (int32_t)input[c] - maximum;
        if (diff >= forward->diff_min) {
            sum += round_div_by_pot(softmax_exp_negative(softmax_scaled_diff(diff, forward)), 12);
            if (sum > INT32_MAX) return -1;
        }
    }
    int32_t log_sum = log_softmax_log_sum((int32_t)sum);
    if (log_sum < 0) return -1;
    int32_t shifted_log_sum = log_sum + INT32_MIN;
    int32_t minimum = elementwise_multiply(shifted_log_sum, reverse_multiplier, reverse_shift);
    if (minimum < forward->diff_min - 1) minimum = forward->diff_min - 1;
    for (uint32_t c = 0; c < width; c++) {
        int32_t diff = (int32_t)input[c] - maximum;
        if (diff > minimum) {
            int64_t centered = (int64_t)softmax_scaled_diff(diff, forward) - log_sum;
            if (centered < INT32_MIN || centered > INT32_MAX) return -1;
            output[c] = clamp_s8(round_div_by_pot((int32_t)centered, 22) + 127);
        } else {
            output[c] = -128;
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_log_softmax_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    activation_s8_t view;
    if (!activation_s8_begin(plan, op, mem, &view) ||
        view.output_quant->scale != 1.0f / 16.0f || view.output_quant->zero_point != 127) return -1;
    softmax_params_t forward;
    if (!softmax_params(view.input_quant->scale, &forward) || forward.left_shift < 1) return -1;
    double reverse = (double)((int32_t)1 << (31 - forward.left_shift)) / (double)forward.multiplier;
    int32_t reverse_multiplier;
    int reverse_shift;
    if (reverse <= 0.0 || reverse >= 1.0 ||
        !elementwise_multiplier(reverse, &reverse_multiplier, &reverse_shift)) return -1;
    for (uint32_t row = 0; row < view.count / view.width; row++) {
        if (log_softmax_row(view.input + (size_t)row * view.width,
                            view.output + (size_t)row * view.width, view.width,
                            &forward, reverse_multiplier, reverse_shift) != 0) return -1;
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_softmax_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    if (!plan || !op || !mem || op->num_inputs != 1 || op->num_outputs != 1)
        return -1;

    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    if (ins[0] >= plan->header->num_tensors || outs[0] >= plan->header->num_tensors ||
        ins[0] >= mem->num_tensors || outs[0] >= mem->num_tensors)
        return -1;

    const tigris_tensor_t *x_tensor = &plan->tensors[ins[0]];
    const tigris_tensor_t *y_tensor = &plan->tensors[outs[0]];
    if (x_tensor->dtype != 3 || y_tensor->dtype != 3 || x_tensor->ndim == 0 ||
        x_tensor->ndim != y_tensor->ndim || x_tensor->size_bytes != y_tensor->size_bytes)
        return -1;

    const int32_t *x_shape = tigris_tensor_shape(plan, x_tensor);
    const int32_t *y_shape = tigris_tensor_shape(plan, y_tensor);
    uint64_t whole = 1;
    for (uint8_t i = 0; i < x_tensor->ndim; i++) {
        if (x_shape[i] <= 0 || x_shape[i] != y_shape[i])
            return -1;
        whole *= (uint32_t)x_shape[i];
        if (whole > UINT32_MAX)
            return -1;
    }
    const uint32_t classes = (uint32_t)x_shape[x_tensor->ndim - 1];
    if (classes == 0 || whole != x_tensor->size_bytes)
        return -1;
    /* Normalization runs along the final stored dimension while a tile cuts
     * stored axis 1, so a tile always holds whole rows and needs nothing from
     * its neighbors. tigris_tile_numel counts in those same terms. */
    const uint32_t count = tigris_tile_numel(plan, ins[0], mem);
    if (count == 0 || count % classes != 0)
        return -1;

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    if (!X || !Y)
        return -1;
    apply_pointwise_row_offset_s8(plan, ins[0], mem, &X, &Y);

    const tigris_quant_param_t *in_qp = tigris_tensor_quant(plan, x_tensor);
    const tigris_quant_param_t out = quant_or_identity(plan, outs[0]);
    const float in_scale = in_qp ? in_qp->scale : 1.0f;
    const int32_t in_zp = in_qp ? in_qp->zero_point : 0;
    if (in_scale <= 0.0f || out.scale <= 0.0f)
        return -1;

    /* TFLite's int8 Softmax output quantization selects its fixed-point
     * kernel. Other output quantizations have no TFLite counterpart and are
     * computed in float. */
    softmax_params_t fixed;
    const int fixed_valid = softmax_params(in_scale, &fixed);
    const int use_fixed = fixed_valid && out.scale == 1.0f / 256.0f && out.zero_point == -128;

    for (uint32_t row = 0; row < (uint32_t)count / classes; row++) {
        const int8_t *x = X + (size_t)row * classes;
        int8_t *y = Y + (size_t)row * classes;
        if (use_fixed) {
            softmax_row_fixed_point(x, y, classes, &fixed);
            continue;
        }
        int32_t max_q = x[0];
        for (uint32_t c = 1; c < classes; c++)
            if (x[c] > max_q) max_q = x[c];

        float sum = 0.0f;
        for (uint32_t c = 0; c < classes; c++)
            sum += tigris_fixed_exp(in_scale * (float)((int32_t)x[c] - max_q));
        if (sum == 0.0f)
            return -1;

        for (uint32_t c = 0; c < classes; c++) {
            float probability = tigris_fixed_exp(in_scale * (float)((int32_t)x[c] - max_q)) / sum;
            y[c] = tigris_plan_quantize_value(plan, probability, &out);
        }
    }
    (void)in_zp; /* Translation invariance cancels the input zero point. */
    return 0;
}

typedef struct {
    int32_t za, zb, zy, mult, shift;
    int8_t low, high;
} mul_s8_t;

static inline int8_t mul_s8(const void *params, int32_t a, int32_t b)
{
    const mul_s8_t *p = params;
    return clamp_act(multiply_by_quantized_multiplier((a - p->za) * (b - p->zb), p->mult, p->shift) + p->zy,
                     p->low, p->high);
}

static TIGRIS_KERNEL_NOINLINE int kern_mul_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    tigris_binary_operands_t operands;
    int8_t *Y;
    uint32_t n;
    if (!binary_s8_begin(plan, op, op_index, mem, &operands, &Y, &n))
        return -1;

    const tigris_quant_param_t *qp_a = operands.quant[0];
    const tigris_quant_param_t *qp_b = operands.quant[1];
    const tigris_quant_param_t *qp_y = tigris_tensor_quant(
        plan, &plan->tensors[tigris_op_outputs(plan, op)[0]]);

    float sa = qp_a ? qp_a->scale : 1.0f;
    int32_t za = qp_a ? qp_a->zero_point : 0;
    float sb = qp_b ? qp_b->scale : 1.0f;
    int32_t zb = qp_b ? qp_b->zero_point : 0;
    float sy = qp_y ? qp_y->scale : 1.0f;
    int32_t zy = qp_y ? qp_y->zero_point : 0;

    /* TFLite-exact quantized Mul (reference/integer_ops/mul.h): the integer
     * product of the offset operands, requantized by one fixed-point multiplier
     * derived in double from the three scales as TFLite's Prepare does. */
    int32_t y_mult;
    int y_shift;
    compute_saturated_quant_mult((double)sa * (double)sb / (double)sy, &y_mult, &y_shift);

    const int fused = op->fused_act != TIGRIS_ACT_NONE;
    const mul_s8_t params = { za, zb, zy, y_mult, y_shift,
                              fused ? op->act_min : INT8_MIN, fused ? op->act_max : INT8_MAX };
    binary_s8_map(&operands, Y, n, mul_s8, &params);
    return 0;
}

typedef struct {
    const int8_t *input;
    int8_t *output;
    const tigris_quant_param_t *input_quant;
    const tigris_quant_param_t *output_quant;
    int32_t outer, reduced, inner;
} reduction_s8_t;

static int reduction_s8_begin(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    const tigris_mem_t *mem, reduction_s8_t *view)
{
    if (op->num_inputs != 1u || op->num_outputs != 1u ||
        tigris_rank3_axis_extents(plan, op, op_index, mem,
                                  &view->outer, &view->reduced, &view->inner) != 0) return 0;
    uint16_t x = tigris_op_inputs(plan, op)[0];
    uint16_t y = tigris_op_outputs(plan, op)[0];
    const tigris_tensor_t *input = &plan->tensors[x];
    const tigris_tensor_t *output = &plan->tensors[y];
    if (input->dtype != 3u || output->dtype != 3u) return 0;
    const int32_t *shape = tigris_tensor_shape(plan, input);
    uint32_t count = 1u;
    for (uint8_t a = 0; a < 3u; a++) {
        if (count > UINT32_MAX / (uint32_t)shape[a]) return 0;
        count *= (uint32_t)shape[a];
    }
    uint32_t outputs = op->op_type == TIGRIS_OP_CUMSUM ? count : count / (uint32_t)view->reduced;
    if (input->size_bytes != count || output->size_bytes != outputs) return 0;
    if (op->op_type == TIGRIS_OP_CUMSUM) {
        const int32_t *out_shape = tigris_tensor_shape(plan, output);
        if (output->ndim != 3u) return 0;
        for (uint8_t a = 0; a < 3u; a++) if (shape[a] != out_shape[a]) return 0;
    }
    view->input = (const int8_t *)tigris_mem_tensor_ptr(mem, x);
    view->output = (int8_t *)tigris_mem_tensor_ptr(mem, y);
    view->input_quant = tigris_tensor_quant(plan, input);
    view->output_quant = tigris_tensor_quant(plan, output);
    if (!view->input || !view->output || !view->input_quant || !view->output_quant ||
        view->output_quant->num_channels != 1u ||
        !isfinite(view->input_quant->scale) || !isfinite(view->output_quant->scale) ||
        view->input_quant->scale <= 0.0f || view->output_quant->scale <= 0.0f ||
        view->input_quant->zero_point < -128 || view->input_quant->zero_point > 127 ||
        view->output_quant->zero_point < -128 || view->output_quant->zero_point > 127) return 0;
    return 1;
}

static int reduction_s8_requantize(
    int32_t value, int32_t multiplier, int shift, int32_t zero, int8_t *output)
{
    int left = shift > 0 ? shift : 0;
    int64_t shifted = (int64_t)value * ((int64_t)1 << left);
    if (shifted < INT32_MIN || shifted > INT32_MAX) return 0;
    int64_t result = (int64_t)elementwise_multiply(value, multiplier, shift) + zero;
    if (result < INT32_MIN || result > INT32_MAX) return 0;
    *output = clamp_s8((int32_t)result);
    return 1;
}

static TIGRIS_KERNEL_NOINLINE int kern_reduce_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    reduction_s8_t view;
    if (!reduction_s8_begin(plan, op, op_index, mem, &view)) return -1;
    int32_t multiplier = 0;
    int shift = 0;
    if (op->op_type == TIGRIS_OP_REDUCE_SUM) {
        if (!elementwise_multiplier((double)view.input_quant->scale / view.output_quant->scale,
                                    &multiplier, &shift)) return -1;
    } else if (view.input_quant->scale != view.output_quant->scale ||
               view.input_quant->zero_point != view.output_quant->zero_point) return -1;
    for (int32_t o = 0; o < view.outer; o++) {
        const int8_t *src = view.input + (size_t)o * (size_t)view.reduced * (size_t)view.inner;
        int8_t *dst = view.output + (size_t)o * (size_t)view.inner;
        for (int32_t i = 0; i < view.inner; i++) {
            int64_t value = 0;
            if (op->op_type == TIGRIS_OP_REDUCE_MAX) value = -128;
            else if (op->op_type == TIGRIS_OP_REDUCE_MIN) value = 127;
            for (int32_t r = 0; r < view.reduced; r++) {
                int32_t sample = src[(size_t)r * (size_t)view.inner + (size_t)i];
                if (op->op_type == TIGRIS_OP_REDUCE_SUM) {
                    value += sample;
                    if (value < INT32_MIN || value > INT32_MAX) return -1;
                } else if ((op->op_type == TIGRIS_OP_REDUCE_MAX && sample > value) ||
                           (op->op_type == TIGRIS_OP_REDUCE_MIN && sample < value)) value = sample;
            }
            if (op->op_type == TIGRIS_OP_REDUCE_SUM) {
                value -= (int64_t)view.input_quant->zero_point * view.reduced;
                if (value < INT32_MIN || value > INT32_MAX ||
                    !reduction_s8_requantize((int32_t)value, multiplier, shift,
                                             view.output_quant->zero_point, &dst[i])) return -1;
            } else dst[i] = (int8_t)value;
        }
    }
    return 0;
}

static TIGRIS_KERNEL_NOINLINE int kern_cumsum_s8(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem)
{
    reduction_s8_t view;
    if (!reduction_s8_begin(plan, op, op_index, mem, &view)) return -1;
    uint8_t length = 0;
    const uint8_t *options = tigris_op_attribute_data(
        plan, op_index, TIGRIS_OP_ATTR_CUMSUM_OPTIONS, &length);
    if (!options || length != 2u || options[0] > 1u || options[1] > 1u) return -1;
    double scale = (2.0 * view.input_quant->scale) / (1048576.0 * view.output_quant->scale);
    int32_t multiplier;
    int shift;
    if (scale <= 0.0 || scale >= 1.0 || !elementwise_multiplier(scale, &multiplier, &shift) ||
        shift > 0) return -1;
    int32_t initial = sat_round_dbl_high_mul(-view.input_quant->zero_point * 1048576, 1073741824);
    for (int32_t o = 0; o < view.outer; o++) {
        for (int32_t i = 0; i < view.inner; i++) {
            /* The reference seeds the accumulator with the scaled input offset. */
            int64_t sum = initial;
            for (int32_t r = 0; r < view.reduced; r++) {
                int32_t step = options[1] != 0u ? view.reduced - 1 - r : r;
                size_t index = ((size_t)o * (size_t)view.reduced + (size_t)step) * (size_t)view.inner + (size_t)i;
                int32_t sample = (int32_t)view.input[index] - view.input_quant->zero_point;
                int32_t scaled = sat_round_dbl_high_mul(sample * 1048576, 1073741824);
                int32_t value = (int32_t)sum;
                sum += scaled;
                if (sum < INT32_MIN || sum > INT32_MAX) return -1;
                if (options[0] == 0u) value = (int32_t)sum;
                if (!reduction_s8_requantize(value, multiplier, shift,
                                             view.output_quant->zero_point, &view.output[index])) return -1;
            }
        }
    }
    return 0;
}

/* int8 SVDF with int16 state and time weights, as TFLite Micro's integer
 * reference: the state shifts left by one element, each filter's projection of
 * the input is requantized into its newest slot, and each unit's bias plus its
 * filters' time projections is requantized to the output. TFLite Micro adds the
 * accumulators in plain int32, which is undefined on overflow; here they wrap,
 * which is what that code does on every target it runs on. */
static int kern_svdf_s8(const tigris_plan_t *plan, const tigris_op_t *op,
                        uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int8_t *x = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    const int16_t *previous = (const int16_t *)tigris_mem_tensor_ptr(mem, ins[1]);
    int8_t *y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    int16_t *state = (int16_t *)tigris_mem_tensor_ptr(mem, outs[1]);
    const int8_t *feature = (const int8_t *)tigris_op_constant(plan, op_index, 0u);
    const int16_t *time = (const int16_t *)tigris_op_constant(plan, op_index, 1u);
    const int32_t *bias = (const int32_t *)tigris_op_constant(plan, op_index, 2u);
    const uint8_t *params = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_SVDF, NULL);
    const tigris_quant_param_t *xq = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *yq = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    if (!x || !previous || !y || !state || !feature || !time || !bias || !params || !xq || !yq)
        return -1;
    int32_t values[6];
    memcpy(values, params, sizeof(values));
    const int32_t rank = values[0], state_zero = values[1];
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *ys = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const int32_t *ss = tigris_tensor_shape(plan, &plan->tensors[ins[1]]);
    const size_t batch = mem->tile.active ? (size_t)mem->tile.out_h : (size_t)xs[0];
    const size_t features = (size_t)xs[1], units = (size_t)ys[1];
    const size_t filters = units * (size_t)rank;
    const size_t memory = (size_t)ss[1] / filters;
    const size_t count = batch * filters * memory;
    memmove(state, previous + 1, (count - 1u) * sizeof(int16_t));
    state[count - 1u] = previous[count - 1u];
    for (size_t b = 0; b < batch; b++) {
        for (size_t f = 0; f < filters; f++) {
            int32_t dot = 0;
            for (size_t c = 0; c < features; c++)
                dot += (int32_t)feature[f * features + c] *
                       ((int32_t)x[b * features + c] - xq->zero_point);
            dot = multiply_by_quantized_multiplier(dot, values[2], values[3]);
            dot = dot < INT16_MIN ? INT16_MIN : (dot > INT16_MAX ? INT16_MAX : dot);
            state[(b * filters + f) * memory + memory - 1u] =
                (int16_t)(uint16_t)(uint32_t)wrapping_add(state_zero, dot);
        }
    }
    for (size_t b = 0; b < batch; b++) {
        for (size_t u = 0; u < units; u++) {
            int32_t sum = bias[u];
            for (size_t r = 0; r < (size_t)rank; r++) {
                const size_t f = u * (size_t)rank + r;
                int32_t projection = 0;
                for (size_t j = 0; j < memory; j++)
                    projection = wrapping_add(projection,
                        (int32_t)time[f * memory + j] *
                        ((int32_t)state[(b * filters + f) * memory + j] - state_zero));
                sum = wrapping_add(sum, projection);
            }
            int32_t result = multiply_by_quantized_multiplier(sum, values[4], values[5]) +
                             yq->zero_point;
            y[b * units + u] = (int8_t)(result < -128 ? -128 : (result > 127 ? 127 : result));
        }
    }
    return 0;
}

/* TFLite's sigmoid table for its int16 logistic and tanh: 256 samples of
 * sigmoid over [0, 10.7) in Q0.16, interpolated linearly. */
static const uint16_t lstm_sigmoid_table[256] = {
    32768, 33451, 34133, 34813, 35493, 36169, 36843, 37513, 38180, 38841, 39498, 40149,
    40794, 41432, 42064, 42688, 43304, 43912, 44511, 45102, 45683, 46255, 46817, 47369,
    47911, 48443, 48964, 49475, 49975, 50464, 50942, 51409, 51865, 52311, 52745, 53169,
    53581, 53983, 54374, 54755, 55125, 55485, 55834, 56174, 56503, 56823, 57133, 57433,
    57724, 58007, 58280, 58544, 58800, 59048, 59288, 59519, 59743, 59959, 60168, 60370,
    60565, 60753, 60935, 61110, 61279, 61441, 61599, 61750, 61896, 62036, 62172, 62302,
    62428, 62549, 62666, 62778, 62886, 62990, 63090, 63186, 63279, 63368, 63454, 63536,
    63615, 63691, 63765, 63835, 63903, 63968, 64030, 64090, 64148, 64204, 64257, 64308,
    64357, 64405, 64450, 64494, 64536, 64576, 64614, 64652, 64687, 64721, 64754, 64786,
    64816, 64845, 64873, 64900, 64926, 64950, 64974, 64997, 65019, 65039, 65060, 65079,
    65097, 65115, 65132, 65149, 65164, 65179, 65194, 65208, 65221, 65234, 65246, 65258,
    65269, 65280, 65291, 65301, 65310, 65319, 65328, 65337, 65345, 65352, 65360, 65367,
    65374, 65381, 65387, 65393, 65399, 65404, 65410, 65415, 65420, 65425, 65429, 65433,
    65438, 65442, 65445, 65449, 65453, 65456, 65459, 65462, 65465, 65468, 65471, 65474,
    65476, 65479, 65481, 65483, 65485, 65488, 65489, 65491, 65493, 65495, 65497, 65498,
    65500, 65501, 65503, 65504, 65505, 65507, 65508, 65509, 65510, 65511, 65512, 65513,
    65514, 65515, 65516, 65517, 65517, 65518, 65519, 65520, 65520, 65521, 65522, 65522,
    65523, 65523, 65524, 65524, 65525, 65525, 65526, 65526, 65526, 65527, 65527, 65528,
    65528, 65528, 65529, 65529, 65529, 65529, 65530, 65530, 65530, 65530, 65531, 65531,
    65531, 65531, 65531, 65532, 65532, 65532, 65532, 65532, 65532, 65533, 65533, 65533,
    65533, 65533, 65533, 65533, 65533, 65534, 65534, 65534, 65534, 65534, 65534, 65534,
    65534, 65534, 65534, 65535,
};

/* floor(x / 2^n), the arithmetic right shift TFLite relies on. */
static int32_t floor_shift(int32_t x, int32_t n)
{
    return x >= 0 ? x >> n : -((-(x + 1)) >> n) - 1;
}

static int16_t saturate_s16(int32_t x)
{
    return (int16_t)(x < INT16_MIN ? INT16_MIN : (x > INT16_MAX ? INT16_MAX : x));
}

/* TFLite's int16 logistic on a Q3.12 input, giving Q0.15. */
static int16_t lstm_sigmoid_s16(int16_t value)
{
    const int32_t input = (int32_t)value * 3;
    const uint32_t magnitude = (uint32_t)(input < 0 ? -input : input);
    const uint32_t index = magnitude >> 9;
    uint32_t result;
    if (index >= 255u) {
        result = 0x7FFFu << 10;
    } else {
        const uint32_t low = lstm_sigmoid_table[index], high = lstm_sigmoid_table[index + 1u];
        result = (low << 9) + (magnitude & 0x1FFu) * (high - low);
    }
    result = input >= 0 ? result + (1u << 9) : (1u << 25) - result + (1u << 9) - 1u;
    return (int16_t)(result >> 10);
}

/* TFLite's int16 tanh: the input scaled by multiplier / 2^shift (3 * 2^shift
 * when the multiplier is 0), giving Q0.15. */
static int16_t lstm_tanh_s16(int16_t value, int32_t input_multiplier, int32_t input_shift)
{
    const int32_t multiplier = input_multiplier == 0 ? 3 << input_shift : input_multiplier;
    const int32_t shift = input_multiplier == 0 ? 0 : input_shift;
    const int32_t round = shift > 0 ? 1 << (shift - 1) : 0;
    const int32_t input = floor_shift((int32_t)value * multiplier + round, shift);
    const uint32_t magnitude = (uint32_t)(input < 0 ? -input : input);
    const uint32_t index = magnitude >> 8;
    int32_t result;
    if (index >= 255u) {
        result = 0xFFFF << 8;
    } else {
        const uint32_t low = lstm_sigmoid_table[index], high = lstm_sigmoid_table[index + 1u];
        result = (int32_t)((low << 8) + (magnitude & 0xFFu) * (high - low));
    }
    result = input >= 0 ? result - (1 << 23) + (1 << 7) : -result + (1 << 23) + (1 << 7) - 1;
    return (int16_t)floor_shift(result, 8);
}

/* One int8 projection into the 2^-12 gate scale, saturated to int16. */
static int32_t lstm_projection_s8(const int8_t *weights, const int8_t *values, size_t width,
                                  int32_t zero_point, const int32_t *bias, size_t unit,
                                  const int32_t *pair)
{
    int32_t acc = 0;
    for (size_t k = 0; k < width; k++)
        acc += (int32_t)weights[unit * width + k] * ((int32_t)values[k] - zero_point);
    if (bias) acc += bias[unit];
    return saturate_s16(multiply_by_quantized_multiplier(acc, pair[0], pair[1]));
}

/* An int16 product requantized to int16, offset 0. */
static int16_t lstm_product_s16(int16_t a, int16_t b, const int32_t *pair)
{
    return saturate_s16(multiply_by_quantized_multiplier((int32_t)a * (int32_t)b, pair[0], pair[1]));
}

/* int8 sequence LSTM with an int16 cell, as TFLite Micro's integer reference:
 * gates in 2^-12 through int16 sigmoid or tanh into 2^-15, the cell f * c +
 * i * g at its power-of-two scale, clipped when a clip is set, and the hidden
 * state tanh(c) * o requantized to int8. */
static int kern_lstm_s8(const tigris_plan_t *plan, const tigris_op_t *op,
                        uint16_t op_index, tigris_mem_t *mem)
{
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int8_t *x = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    const int8_t *h_in = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[1]);
    const int16_t *c_in = (const int16_t *)tigris_mem_tensor_ptr(mem, ins[2]);
    int8_t *y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    int8_t *h = (int8_t *)tigris_mem_tensor_ptr(mem, outs[1]);
    int16_t *c = (int16_t *)tigris_mem_tensor_ptr(mem, outs[2]);
    uint8_t len = 0u;
    const uint8_t *params = tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_LSTM, &len);
    const int8_t *w[8];
    const int32_t *bias[4];
    for (uint8_t k = 0u; k < 8u; k++) {
        w[k] = (const int8_t *)tigris_op_constant(plan, op_index, k);
        if (!w[k]) return -1;
    }
    for (uint8_t k = 0u; k < 4u; k++) {
        bias[k] = (const int32_t *)tigris_op_constant(plan, op_index, (uint8_t)(8u + k));
        if (!bias[k]) return -1;
    }
    if (!x || !h_in || !c_in || !y || !h || !c || !params || len != 112u)
        return -1;
    int32_t v[28];
    memcpy(v, params, sizeof(v));
    const int32_t time_major = v[0], x_zero = v[2], h_zero = v[3], power = v[4];
    /* TFLite clips whenever the float clip is set, even at 0 cell units. */
    float clip_set;
    memcpy(&clip_set, &v[1], sizeof(clip_set));
    const int16_t clip = (int16_t)v[5];
    const int32_t *gate = &v[6];   /* per gate: input pair, recurrent pair */
    const int32_t *forget_product = &v[22], *input_product = &v[24], *output_product = &v[26];
    int32_t tanh_shift = 15 + power - 3, tanh_multiplier = 0;
    if (tanh_shift < 0) {
        tanh_shift = -tanh_shift;
        tanh_multiplier = 3;
    }
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *ys = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const size_t steps = (size_t)(time_major ? xs[0] : xs[1]);
    const size_t batch = mem->tile.active ? (size_t)mem->tile.out_h :
                         (size_t)(time_major ? xs[1] : xs[0]);
    const size_t features = (size_t)xs[2], units = (size_t)ys[2];
    memmove(h, h_in, batch * units);
    memmove(c, c_in, batch * units * sizeof(int16_t));
    for (size_t b = 0; b < batch; b++) {
        int8_t *hb = h + b * units;
        int16_t *cb = c + b * units;
        for (size_t t = 0; t < steps; t++) {
            const size_t row = time_major ? t * batch + b : b * steps + t;
            const int8_t *xt = x + row * features;
            int8_t *yt = y + row * units;
            for (size_t u = 0; u < units; u++) {
                int16_t g[4];
                for (uint8_t k = 0u; k < 4u; k++) {
                    const int32_t *pair = &gate[4u * k];
                    int32_t sum = lstm_projection_s8(w[k], xt, features, x_zero, bias[k], u, pair) +
                                  lstm_projection_s8(w[4u + k], hb, units, h_zero, NULL, u, pair + 2);
                    g[k] = saturate_s16(sum);
                    g[k] = k == 2u ? lstm_tanh_s16(g[k], 0, 0) : lstm_sigmoid_s16(g[k]);
                }
                int16_t carried = lstm_product_s16(g[1], cb[u], forget_product);
                const int16_t update = lstm_product_s16(g[0], g[2], input_product);
                carried = saturate_s16((int32_t)carried + (int32_t)update);
                if (clip_set > 0.0f)
                    carried = carried > clip ? clip : (carried < (int16_t)-clip ? (int16_t)-clip : carried);
                cb[u] = carried;
                const int16_t squashed = lstm_tanh_s16(carried, tanh_multiplier, tanh_shift);
                int32_t out = multiply_by_quantized_multiplier(
                    (int32_t)squashed * (int32_t)g[3], output_product[0], output_product[1]) + h_zero;
                yt[u] = (int8_t)(out < -128 ? -128 : (out > 127 ? 127 : out));
            }
            memcpy(hb, yt, units);
        }
    }
    return 0;
}

/* Dispatch */

int tigris_dispatch_kernel_s8(
    const tigris_plan_t *plan,
    const tigris_op_t   *op,
    uint16_t             op_index,
    tigris_mem_t        *mem,
    void                *user_ctx)
{
    (void)user_ctx;

    if (tigris_float_operator(plan, op))
        return tigris_dispatch_kernel(plan, op, op_index, mem, user_ctx);

#ifdef TIGRIS_COUNT_KERNEL_ROWS
    extern unsigned long g_tigris_kernel_rows;
    if (mem->tile.active)
        g_tigris_kernel_rows += (unsigned long)mem->tile.out_h;
#endif

    if (tigris_int32_operator(plan, op))
        return tigris_int32_execute(plan, op, op_index, mem);
    switch ((tigris_op_type_t)op->op_type) {
#if TIGRIS_KERNEL_S8_CONV
    case TIGRIS_OP_CONV: return kern_conv2d_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_DEPTHWISE
    case TIGRIS_OP_DEPTHWISE: return kern_depthwise_conv2d_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_FULLY_CONN
    case TIGRIS_OP_FULLY_CONN: return kern_fully_connected_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_RELU
    case TIGRIS_OP_RELU: return kern_relu_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_RELU6
    case TIGRIS_OP_RELU6: return kern_relu6_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_ADD
    case TIGRIS_OP_ADD: return kern_addsub_s8(plan, op, op_index, mem, 0);
#endif
#if TIGRIS_KERNEL_S8_GLOBAL_AVG
    case TIGRIS_OP_GLOBAL_AVG: return kern_global_avg_pool_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_AVG_POOL
    case TIGRIS_OP_AVG_POOL: return kern_avg_pool_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_RESHAPE
    case TIGRIS_OP_RESHAPE: return kern_reshape_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_FLATTEN
    case TIGRIS_OP_FLATTEN: return kern_reshape_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_MAX_POOL
    case TIGRIS_OP_MAX_POOL: return kern_max_pool_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_CONCAT
    case TIGRIS_OP_CONCAT: return kern_concat_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_RESIZE
    case TIGRIS_OP_RESIZE: return kern_resize_nearest_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_SIGMOID
    case TIGRIS_OP_SIGMOID: return kern_float_lut_s8(plan, op, mem, tigris_fixed_logistic, 0);
#endif
#if TIGRIS_KERNEL_S8_GELU
    case TIGRIS_OP_GELU: return kern_gelu_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_HARD_SIGMOID
    case TIGRIS_OP_HARD_SIGMOID: return kern_hard_sigmoid_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_TANH
    case TIGRIS_OP_TANH: return kern_float_lut_s8(plan, op, mem, tigris_fixed_tanh, 0);
#endif
#if TIGRIS_KERNEL_S8_SOFTMAX
    case TIGRIS_OP_SOFTMAX: return kern_softmax_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_LEAKY_RELU
    case TIGRIS_OP_LEAKY_RELU: return kern_leaky_relu_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_PRELU
    case TIGRIS_OP_PRELU: return kern_prelu_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_ELU
    case TIGRIS_OP_ELU: return kern_elu_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_LOG_SOFTMAX
    case TIGRIS_OP_LOG_SOFTMAX: return kern_log_softmax_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_L2_NORMALIZATION
    case TIGRIS_OP_L2_NORMALIZATION: return kern_l2_normalization_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_MUL
    case TIGRIS_OP_MUL: return kern_mul_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_CONV1D
    case TIGRIS_OP_CONV1D: return kern_conv1d_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_CONV_TRANSPOSE
    case TIGRIS_OP_CONV_TRANSPOSE: return kern_conv_transpose_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_SUB
    case TIGRIS_OP_SUB: return kern_addsub_s8(plan, op, op_index, mem, 1);
#endif
#if TIGRIS_KERNEL_S8_GLOBAL_MAX
    case TIGRIS_OP_GLOBAL_MAX: return kern_global_max_pool_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_MATMUL
    case TIGRIS_OP_MATMUL: return kern_matmul_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_ERF
    case TIGRIS_OP_ERF: return kern_float_lut_s8(plan, op, mem, tigris_fixed_erf, 1);
#endif
#if TIGRIS_KERNEL_S8_HARDSWISH
    case TIGRIS_OP_HARDSWISH:
        return tigris_plan_quantizes_ties_even(plan)
            ? kern_float_lut_s8(plan, op, mem, hardswish_value, 1)
            : kern_hardswish_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_ABS
    case TIGRIS_OP_ABS:
        return tigris_plan_quantizes_ties_even(plan)
            ? kern_float_lut_s8(plan, op, mem, fabsf, 1)
            : kern_elementwise_unary_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_RSQRT
    case TIGRIS_OP_RSQRT: return kern_elementwise_unary_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_DIV
    case TIGRIS_OP_DIV: return kern_elementwise_binary_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_SQUARED_DIFFERENCE
    case TIGRIS_OP_SQUARED_DIFFERENCE: return kern_elementwise_binary_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_MAXIMUM
    case TIGRIS_OP_MAXIMUM: return kern_elementwise_binary_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_MINIMUM
    case TIGRIS_OP_MINIMUM: return kern_elementwise_binary_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_RESIZE_LINEAR
    case TIGRIS_OP_RESIZE_LINEAR: return kern_resize_linear_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_LAYER_NORM
    case TIGRIS_OP_LAYER_NORM: return kern_layer_norm_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_REDUCE_MEAN
    case TIGRIS_OP_REDUCE_MEAN: return kern_reduce_mean_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_REDUCE_MAX
    case TIGRIS_OP_REDUCE_MAX: return kern_reduce_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_REDUCE_MIN
    case TIGRIS_OP_REDUCE_MIN: return kern_reduce_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_REDUCE_SUM
    case TIGRIS_OP_REDUCE_SUM: return kern_reduce_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_EQUAL
    case TIGRIS_OP_EQUAL: return kern_comparison_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_LESS
    case TIGRIS_OP_LESS: return kern_comparison_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_LESS_EQUAL
    case TIGRIS_OP_LESS_EQUAL: return kern_comparison_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_GREATER
    case TIGRIS_OP_GREATER: return kern_comparison_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_GREATER_EQUAL
    case TIGRIS_OP_GREATER_EQUAL: return kern_comparison_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_ADD_N
    case TIGRIS_OP_ADD_N: return kern_add_n_s8(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_SVDF
    case TIGRIS_OP_SVDF: return kern_svdf_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_LSTM
    case TIGRIS_OP_LSTM: return kern_lstm_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_QUANTIZE
    case TIGRIS_OP_QUANTIZE:
        if (plan->tensors[tigris_op_inputs(plan, op)[0]].dtype == 3u)
            return kern_requantize_s8(plan, op, mem);
        return tigris_quantize_execute(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_CUMSUM
    case TIGRIS_OP_CUMSUM: return kern_cumsum_s8(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_PAD
    case TIGRIS_OP_PAD: return kern_pad_s8(plan, op, op_index, mem);
#endif
    default:
        return tigris_dispatch_generic(plan, op, op_index, mem);
    }
}

/* Optional accelerator pre-routing. This lives with s8_ref so integrations
 * that enumerate the runtime sources explicitly do not need a new
 * translation unit merely to use the fallback policy. */

static uint16_t effective_dilation(uint16_t dilation)
{
    return dilation ? dilation : 1u;
}

static int32_t depthwise_multiplier(const tigris_plan_t *plan, const tigris_op_t *op)
{
    const tigris_tensor_t *x = &plan->tensors[tigris_op_inputs(plan, op)[0]];
    const tigris_tensor_t *y = &plan->tensors[tigris_op_outputs(plan, op)[0]];
    int32_t c = tigris_tensor_shape(plan, x)[3];
    return c > 0 ? tigris_tensor_shape(plan, y)[3] / c : 0;
}

static int is_conv_or_depthwise(const tigris_op_t *op)
{
    return op && (op->op_type == TIGRIS_OP_CONV ||
                  op->op_type == TIGRIS_OP_DEPTHWISE);
}

static int cmsis_tiled_spatial_uses_reference(const tigris_op_t *op)
{
    if (!op)
        return 0;

    switch ((tigris_op_type_t)op->op_type) {
    case TIGRIS_OP_CONV:
    case TIGRIS_OP_DEPTHWISE:
        /* Height, rolled and 2D tiles run on the CMSIS-NN adapter, which
         * honors the tile context (tigris_accel_tile_view) like the ESP-NN
         * adapter does. Dilated tiles still fall back to the reference kernel
         * until native dilated-tile parity is covered. */
        return (effective_dilation(op->spatial.dilation_h) != 1u ||
                effective_dilation(op->spatial.dilation_w) != 1u);
    case TIGRIS_OP_AVG_POOL:
    case TIGRIS_OP_GLOBAL_AVG:
    case TIGRIS_OP_MAX_POOL:
        return 1;
    default:
        return 0;
    }
}

/* Whether the CMSIS-NN kernel a Conv or Depthwise call gets does not cover its pads or extents. */
static int cmsis_call_uses_reference(
    const tigris_plan_t *plan, const tigris_op_t *op, const tigris_mem_t *mem)
{
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[tigris_op_inputs(plan, op)[0]]);
    const int32_t *ys = tigris_tensor_shape(plan, &plan->tensors[tigris_op_outputs(plan, op)[0]]);
    const int depthwise = op->op_type == TIGRIS_OP_DEPTHWISE;
    tigris_accel_tile_view_t v;
    tigris_accel_tile_view(op, mem, xs, ys, &v);
    const int32_t eh = (op->spatial.kernel_h - 1) * (int32_t)effective_dilation(op->spatial.dilation_h) + 1;
    const int32_t ew = (op->spatial.kernel_w - 1) * (int32_t)effective_dilation(op->spatial.dilation_w) + 1;
    const int32_t span_h = (v.out_h - 1) * op->spatial.stride_h + eh;
    const int32_t span_w = (v.out_w - 1) * op->spatial.stride_w + ew;
    const int32_t bottom = span_h - v.in_h - v.pad_top;
    const int32_t right = span_w - v.in_w - v.pad_left;

    /* Conv indexes rows and columns with uint16_t, Depthwise with int16_t. */
    const int32_t limit = depthwise ? INT16_MAX : UINT16_MAX;
    if (v.in_h > limit || v.in_w > limit || span_h > limit || span_w > limit)
        return 1;
    /* The 1x1 kernels take no pads; a Depthwise of one channel can run as a Conv. */
    if (eh == 1 && ew == 1 && v.pad_top == 0 && v.pad_left == 0 && (!depthwise || xs[3] == 1))
        return bottom > 0 || right > 0;
    /* The DSP kernel clears whole pad rows, past its scratch when they exceed the
     * kernel; the 3x3 kernel takes one column of right pad. */
    return depthwise && (v.pad_top > eh || bottom > eh ||
                         (eh == 3 && ew == 3 && v.pad_top <= 1 && v.pad_left <= 1 && right > 1));
}

static int pool_quantization_is_compatible(
    const tigris_plan_t *plan, const tigris_op_t *op)
{
    if (!op || (op->op_type != TIGRIS_OP_AVG_POOL &&
                op->op_type != TIGRIS_OP_GLOBAL_AVG))
        return 1;
    if (!plan)
        return 0;

    const uint16_t *ins = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const tigris_quant_param_t *in_qp =
        tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp =
        tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    float in_scale = in_qp ? in_qp->scale : 1.0f;
    float out_scale = out_qp ? out_qp->scale : 1.0f;
    int32_t in_zp = in_qp ? in_qp->zero_point : 0;
    int32_t out_zp = out_qp ? out_qp->zero_point : 0;

    return in_scale > 0.0f && out_scale > 0.0f &&
           in_scale == out_scale && in_zp == out_zp;
}

int tigris_accel_esp_pad_workspace_fits(
    int32_t input_h,
    int32_t input_w,
    int32_t input_c,
    uint16_t pad_top,
    uint16_t pad_bottom,
    uint16_t pad_left,
    uint16_t pad_right,
    uint32_t workspace_bytes,
    uint32_t *required_bytes)
{
    if (required_bytes)
        *required_bytes = 0;
    if (input_h <= 0 || input_w <= 0 || input_c <= 0)
        return 0;

    uint64_t padded_h = (uint64_t)(uint32_t)input_h +
                        pad_top + pad_bottom;
    uint64_t padded_w = (uint64_t)(uint32_t)input_w +
                        pad_left + pad_right;
    if (padded_h > INT32_MAX || padded_w > INT32_MAX ||
        padded_h > UINT32_MAX / padded_w)
        return 0;
    uint64_t area = padded_h * padded_w;
    if (area > UINT32_MAX / (uint32_t)input_c)
        return 0;
    uint64_t needed = area * (uint32_t)input_c;

    if (required_bytes)
        *required_bytes = (uint32_t)needed;
    return needed <= workspace_bytes;
}

/* The most rows an op of a stage that runs whole writes in one band when its
 * output goes over its input: those that fit beside the input. 0 where the
 * plan or the op's pads rule such a band out. */
static int32_t overwriting_band_rows(const tigris_plan_t *plan, const tigris_op_t *op, uint32_t fast_size)
{
    if (plan->header->version < TIGRIS_SCHEMA_VERSION_V12 ||
        (plan->header->flags & TIGRIS_FLAG_OVERWRITE_INPUTS) == 0u ||
        (op->spatial.pad_top == 0u && op->spatial.pad_bottom == 0u))
        return 0;
    const uint32_t held = plan->tensors[tigris_op_inputs(plan, op)[0]].size_bytes;
    const tigris_tensor_t *out = &plan->tensors[tigris_op_outputs(plan, op)[0]];
    const int32_t rows = tigris_tensor_shape(plan, out)[1];
    if (rows <= 1)
        return 0;
    const uint32_t fit = fast_size > held ? (fast_size - held) / (out->size_bytes / (uint32_t)rows) : 0u;
    return fit < 1u ? 1 : fit < (uint32_t)rows ? (int32_t)fit : rows;
}

int tigris_accel_esp_conv_tile_input_dims(
    const tigris_plan_t *plan,
    uint16_t             op_index,
    uint32_t             fast_size,
    int32_t              input_h,
    int32_t              input_w,
    int32_t              stride_h,
    int32_t              stride_w,
    int32_t              eff_kh,
    int32_t              eff_kw,
    int32_t             *tile_h,
    int32_t             *tile_w)
{
    *tile_h = input_h;
    *tile_w = input_w;
    for (uint16_t s = 0; s < plan->header->num_stages; s++) {
        const tigris_stage_t *st = &plan->stages[s];
        const uint16_t *sops = tigris_stage_ops(plan, st);
        int in_stage = 0;
        for (uint16_t j = 0; j < st->ops_count; j++) {
            if (sops[j] == op_index) {
                in_stage = 1;
                break;
            }
        }
        if (!in_stage)
            continue;

        int32_t th;
        int32_t tw = input_w;   /* width is tiled only on the 2D path */
        if (st->chain_len > 0) {
            /* Rows this op writes on an interior tile: the head's tile height
             * carried back through every later spatial op of the chain. */
            th = (int32_t)plan->stages[st->chain_id].chain_tile_h;
            if (th < 1)
                th = 1;   /* the executor runs a tile height of 0 as 1 */
            int found = 0;
            for (int32_t t = (int32_t)st->chain_id + (int32_t)st->chain_len - 1;
                 !found && t >= (int32_t)s; t--) {
                const tigris_stage_t *member = &plan->stages[t];
                const uint16_t *mops = tigris_stage_ops(plan, member);
                for (int32_t j = (int32_t)member->ops_count - 1; j >= 0; j--) {
                    const tigris_op_t *later = &plan->ops[mops[j]];
                    if (mops[j] == op_index) {
                        found = 1;
                        break;
                    }
                    if (tigris_height_spatial_op(later->op_type)) {
                        int32_t lsh = later->spatial.stride_h ? later->spatial.stride_h : 1;
                        int32_t ldh = later->spatial.dilation_h ? later->spatial.dilation_h : 1;
                        th = (th - 1) * lsh + ((int32_t)later->spatial.kernel_h - 1) * ldh + 1;
                    }
                }
            }
        } else {
            tigris_tile_plan_v10_t tp = tigris_stage_tiles(plan, st);
            if (tp.tileable) {
                th = (int32_t)(tp.output_band_extent ? tp.output_band_extent : tp.input_band_extent);
                if (tp.axis == TIGRIS_TILE_AXIS_HW)   /* 2D: width also tiled */
                    tw = (int32_t)tp.output_width_extent;
            } else {
                th = overwriting_band_rows(plan, &plan->ops[op_index], fast_size);
                if (th == 0)
                    return 0;       /* one call: keep full dims */
            }
        }
        if (th <= 0)
            th = input_h;
        if (tw <= 0)
            tw = input_w;

        int32_t cih = (th - 1) * stride_h + eff_kh;
        int32_t ciw = (tw - 1) * stride_w + eff_kw;
        if (cih < 1) cih = 1;
        if (ciw < 1) ciw = 1;
        if (cih > input_h) cih = input_h;
        if (ciw > input_w) ciw = input_w;
        *tile_h = cih;
        *tile_w = ciw;
        return 1;
    }
    return 0;
}

int tigris_accel_row_band(
    int32_t   in_h,
    uint16_t  pad_top,
    uint16_t  stride_h,
    uint16_t  kernel_h,
    int32_t   out_start,
    int32_t   out_rows,
    int32_t  *in_start,
    int32_t  *in_rows,
    uint16_t *band_pad_top)
{
    if (!in_start || !in_rows || !band_pad_top || in_h <= 0 ||
        stride_h == 0u || kernel_h == 0u || out_start < 0 || out_rows <= 0)
        return 0;

    /* The band's first window starts `lead` padding rows above the input when
     * lead is positive, and -lead rows into it otherwise; `end` is one past
     * the last row its last window reads. */
    int64_t first_row = (int64_t)out_start * (int64_t)stride_h;
    int64_t lead = (int64_t)pad_top - first_row;
    int64_t end = first_row + ((int64_t)out_rows - 1) * (int64_t)stride_h
                - (int64_t)pad_top + (int64_t)kernel_h;
    int64_t start = 0;
    int64_t pad = 0;
    if (lead > 0)
        pad = lead;
    else
        start = -lead;
    int64_t stop = (end < (int64_t)in_h) ? end : (int64_t)in_h;
    if (stop <= start || pad > (int64_t)UINT16_MAX)
        return 0;

    *in_start = (int32_t)start;
    *in_rows = (int32_t)(stop - start);
    *band_pad_top = (uint16_t)pad;
    return 1;
}

int32_t tigris_accel_next_aligned_band(int32_t band, int32_t row_bytes,
                                       uint32_t align)
{
    if (band <= 1 || row_bytes <= 0 || align == 0u ||
        (align & (align - 1u)) != 0u)
        return 0;
    uint32_t step = 1u;
    while (((step * (uint32_t)row_bytes) & (align - 1u)) != 0u)
        step <<= 1;
    int32_t half = band / 2;
    return half - (int32_t)((uint32_t)half % step);
}

void tigris_accel_tile_view(
    const tigris_op_t        *op,
    const tigris_mem_t       *mem,
    const int32_t            *x_shape,
    const int32_t            *y_shape,
    tigris_accel_tile_view_t *view)
{
    const tigris_tile_ctx_t *tile = &mem->tile;
    view->in_h = x_shape[1];
    view->in_w = x_shape[2];
    view->out_h = y_shape[1];
    view->out_w = y_shape[2];
    view->pad_top = op->spatial.pad_top;
    view->pad_bottom = op->spatial.pad_bottom;
    view->pad_left = op->spatial.pad_left;
    view->pad_right = op->spatial.pad_right;
    view->in_offset = 0;
    view->out_offset = 0;
    if (tile->active == 0u)
        return;

    view->in_h = tile->in_h;
    view->out_h = tile->out_h;
    view->pad_top = tile->pad_top;
    view->pad_bottom = tile->pad_bottom;
    if (tile->width_tiled != 0u) {
        view->in_w = tile->in_w;
        view->out_w = tile->out_w;
        view->pad_left = tile->pad_left;
        view->pad_right = tile->pad_right;
    }
    int32_t delta = tile->out_row_start * (int32_t)op->spatial.stride_h
                  - tile->in_row_start;
    view->in_offset = delta * view->in_w * x_shape[3];
    view->out_offset = tile->out_row_start * view->out_w * y_shape[3];
    view->in_h -= delta;
}

int tigris_accel_channel_quant(
    const tigris_plan_t *plan,
    const tigris_quant_param_t *qp,
    uint32_t channels,
    int32_t *buffer,
    uint32_t capacity,
    const int32_t **multipliers,
    const int32_t **shifts)
{
    if (!plan || !multipliers || !shifts || channels == 0u)
        return 0;

    if (qp && qp->num_channels == channels) {
        *multipliers = tigris_quant_multipliers(plan, qp);
        *shifts = tigris_quant_shifts(plan, qp);
        return 1;
    }

    if ((qp && qp->num_channels != 1u) || !buffer || channels > capacity)
        return 0;

    int32_t multiplier = qp ? tigris_quant_multipliers(plan, qp)[0] : 1;
    int32_t shift = qp ? tigris_quant_shifts(plan, qp)[0] : 0;
    for (uint32_t channel = 0; channel < channels; channel++) {
        buffer[channel] = multiplier;
        buffer[capacity + channel] = shift;
    }
    *multipliers = buffer;
    *shifts = buffer + capacity;
    return 1;
}

static int is_accel_binary(const tigris_op_t *op)
{
    return op->op_type == TIGRIS_OP_MUL || op->op_type == TIGRIS_OP_MAXIMUM ||
           op->op_type == TIGRIS_OP_MINIMUM;
}

/* Whether t holds one value per channel of y, more than one. */
static int is_channel_operand(const tigris_plan_t *plan, const tigris_tensor_t *t,
                              const tigris_tensor_t *y)
{
    const int32_t *shape = tigris_tensor_shape(plan, t);
    int32_t leading = 1;
    for (uint8_t i = 0; i + 1u < t->ndim; i++)
        leading *= shape[i] == 1 ? 1 : 0;
    return t->ndim >= 2u && t->ndim == y->ndim && leading == 1 && shape[t->ndim - 1u] > 1 &&
           shape[t->ndim - 1u] == tigris_tensor_shape(plan, y)[t->ndim - 1u];
}

static int is_same_shape(const tigris_plan_t *plan, const tigris_tensor_t *t, const tigris_tensor_t *y)
{
    return t->ndim == y->ndim && t->size_bytes == y->size_bytes &&
           memcmp(tigris_tensor_shape(plan, t), tigris_tensor_shape(plan, y), t->ndim * sizeof(int32_t)) == 0;
}

int tigris_accel_binary_params(const tigris_plan_t *plan, const tigris_op_t *op,
                               uint16_t op_index, const tigris_mem_t *mem,
                               tigris_accel_binary_t *params)
{
    if (!plan || !op || !params || op->num_inputs != 2 || op->num_outputs != 1 ||
        op->weight_idx != TIGRIS_NO_WEIGHT || op->bias_idx != TIGRIS_NO_WEIGHT)
        return 0;
    const uint16_t *ins = tigris_op_inputs(plan, op);
    const tigris_tensor_t *a = &plan->tensors[ins[0]];
    const tigris_tensor_t *b = &plan->tensors[ins[1]];
    const tigris_tensor_t *y = &plan->tensors[tigris_op_outputs(plan, op)[0]];
    if (a->dtype != 3 || b->dtype != 3 || y->dtype != 3 || y->size_bytes > INT32_MAX ||
        ((a->flags | b->flags) & TIGRIS_TENSOR_CONSTANT) != 0)
        return 0;
    const int mul = op->op_type == TIGRIS_OP_MUL;
    const int same_a = is_same_shape(plan, a, y), same_b = is_same_shape(plan, b, y);
    const uint8_t first = same_a ? 0u : 1u;     /* the operand passed as input1 */
    if (!(same_a && same_b) &&
        !(mul && ((same_a && is_channel_operand(plan, b, y)) || (same_b && is_channel_operand(plan, a, y)))))
        return 0;
    const tigris_quant_param_t *qp[2] = {tigris_tensor_quant(plan, a), tigris_tensor_quant(plan, b)};
    const tigris_quant_param_t *yq = tigris_tensor_quant(plan, y);
    if (!qp[0] || !qp[1] || !yq || yq->num_channels != 1)
        return 0;
    memset(params, 0, sizeof(*params));
    if (mul) {
        double scale = (double)qp[0]->scale * (double)qp[1]->scale / (double)yq->scale;
        if (!isfinite(scale) || scale <= 0.0) return 0;
        int shift;
        compute_quant_mult(scale, &params->multiplier, &shift);
        if (shift < -31 || shift > 15) return 0;
        params->shift = shift;
    } else if (op->op_type == TIGRIS_OP_MAXIMUM || op->op_type == TIGRIS_OP_MINIMUM) {
        if (qp[0]->scale != qp[1]->scale || qp[0]->scale != yq->scale ||
            qp[0]->zero_point != qp[1]->zero_point || qp[0]->zero_point != yq->zero_point)
            return 0;
    } else {
        return 0;
    }
    params->input1_offset = -qp[first]->zero_point;
    params->input2_offset = -qp[1u - first]->zero_point;
    params->output_offset = yq->zero_point;
    params->activation_min = op->fused_act == TIGRIS_ACT_NONE ? -128 : op->act_min;
    params->activation_max = op->fused_act == TIGRIS_ACT_NONE ? 127 : op->act_max;
    if (mem != NULL) {
        tigris_binary_operands_t operands;
        uint32_t n;
        if (!binary_s8_begin(plan, op, op_index, mem, &operands, &params->output, &n))
            return 0;
        params->input1 = (const int8_t *)operands.data[first];
        params->input2 = (const int8_t *)operands.data[1u - first];
        const uint32_t period = operands.period[1u - first];
        params->count = (int32_t)(period ? period : n);
        params->rows = (int32_t)(period ? n / period : 1u);
    }
    return 1;
}

tigris_accel_route_t tigris_accel_pre_route(
    tigris_accel_backend_t backend,
    const tigris_plan_t   *plan,
    const tigris_op_t     *op,
    uint16_t               op_index,
    int                    tile_active)
{
    if (plan && op && tigris_float_operator(plan, op))
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    if (op && op->op_type >= TIGRIS_OP_EQUAL && op->op_type <= TIGRIS_OP_REDUCE_ALL)
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    if (backend == TIGRIS_ACCEL_CMSIS_NN && tile_active &&
        cmsis_tiled_spatial_uses_reference(op))
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    if (backend == TIGRIS_ACCEL_ESP_NN && tile_active && op &&
        op->op_type == TIGRIS_OP_AVG_POOL)
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    if ((backend == TIGRIS_ACCEL_ESP_NN ||
         backend == TIGRIS_ACCEL_CMSIS_NN) &&
        !pool_quantization_is_compatible(plan, op))
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    /* The reference GlobalAveragePool rescales in float; esp_nn_avg_pool_s8 does not. */
    if (backend == TIGRIS_ACCEL_ESP_NN && op &&
        op->op_type == TIGRIS_OP_GLOBAL_AVG)
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    /* arm_avgpool_s8 rounds like AVERAGE_POOL_2D; without this attribute the pool is a mean. */
    if (backend == TIGRIS_ACCEL_CMSIS_NN && op &&
        op->op_type == TIGRIS_OP_GLOBAL_AVG &&
        tigris_op_attribute_data(plan, op_index, TIGRIS_OP_ATTR_POOL_ROUNDING, NULL) == NULL)
        return TIGRIS_ACCEL_ROUTE_S8_REF;

#ifdef CMSIS_NN_USE_SINGLE_ROUNDING
    if (backend == TIGRIS_ACCEL_CMSIS_NN && plan && op &&
        (op->op_type == TIGRIS_OP_MUL ||
         (op->op_type == TIGRIS_OP_DEPTHWISE &&
          tigris_tensor_shape(plan, &plan->tensors[tigris_op_inputs(plan, op)[0]])[3] !=
          tigris_tensor_shape(plan, &plan->tensors[tigris_op_outputs(plan, op)[0]])[3])))
        return TIGRIS_ACCEL_ROUTE_S8_REF;
#endif

    if (backend == TIGRIS_ACCEL_ESP_NN && is_conv_or_depthwise(op) &&
        (effective_dilation(op->spatial.dilation_h) != 1u ||
         effective_dilation(op->spatial.dilation_w) != 1u))
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    /* ESP-NN depthwise has no batch dimension. */
    if ((backend == TIGRIS_ACCEL_ESP_NN || backend == TIGRIS_ACCEL_CMSIS_NN) &&
        op && op->op_type == TIGRIS_OP_DEPTHWISE && plan &&
        (depthwise_multiplier(plan, op) < 1 ||
         (backend == TIGRIS_ACCEL_ESP_NN && depthwise_multiplier(plan, op) > 1 &&
          tigris_tensor_shape(plan, &plan->tensors[tigris_op_inputs(plan, op)[0]])[0] != 1)))
        return TIGRIS_ACCEL_ROUTE_S8_REF;

    if (op && is_accel_binary(op)) {
        tigris_accel_binary_t params;
        if ((backend == TIGRIS_ACCEL_ESP_NN && op->op_type != TIGRIS_OP_MUL) ||
            !tigris_accel_binary_params(plan, op, op_index, NULL, &params))
            return TIGRIS_ACCEL_ROUTE_S8_REF;
    }

    return TIGRIS_ACCEL_ROUTE_ADAPTER;
}

tigris_accel_tile_kind_t tigris_accel_tile_kind(const tigris_tile_ctx_t *tile)
{
    /* The executor sets one geometry per call; the order below only decides
     * synthetic combinations, and matches the routing they had before. */
    tigris_accel_tile_kind_t kind = TIGRIS_ACCEL_TILE_HEIGHT;
    if (tile->active == 0u)
        kind = TIGRIS_ACCEL_TILE_NONE;
    else if (tile->row_tiled != 0u)
        kind = TIGRIS_ACCEL_TILE_ROW_BAND;
    else if (tile->width_tiled != 0u)
        kind = TIGRIS_ACCEL_TILE_2D;
    else if (tile->out_row_start != 0 || tile->in_row_start != 0)
        kind = TIGRIS_ACCEL_TILE_ROLLED;
    else if (tile->transposed_tile != 0u)
        kind = TIGRIS_ACCEL_TILE_TRANSPOSED;
    else if (tile->reduce_acc != NULL)
        kind = tile->reduce_channels != 0 ? TIGRIS_ACCEL_TILE_REDUCE_GROUPED
                                          : TIGRIS_ACCEL_TILE_REDUCE_INPUT;
    return kind;
}

/* A tile kind without a case is a build error: -Wswitch-enum (MSVC C4061)
 * names a missing enumerator even beside the default that MISRA 16.4 asks for. */
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch-enum"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(default : 4061)
#pragma warning(error : 4061)
#endif
int tigris_accel_try_s8_ref(
    tigris_accel_backend_t backend,
    const tigris_plan_t   *plan,
    const tigris_op_t     *op,
    uint16_t               op_index,
    tigris_mem_t          *mem,
    void                  *user_ctx,
    int                   *handled)
{
    if (!plan || !op || !mem || !handled)
        return -1;

    /* int32 arithmetic has no vendor kernel. */
    if (tigris_int32_operator(plan, op)) {
        *handled = 1;
        return tigris_int32_execute(plan, op, op_index, mem);
    }

    /* Every tile kind is routed here by name. */
    int reference = 0;
    switch (tigris_accel_tile_kind(&mem->tile)) {
    case TIGRIS_ACCEL_TILE_ROW_BAND:
        /* A row band hands the kernel a buffer holding only the band's rows,
         * and says so in mem->tile.out_h rather than in the tensor shape. The
         * FullyConnected adapters take their row count from there, and so does
         * tigris_accel_binary_params. Every other adapter would read and write
         * the whole tensor, so it routes to the s8 reference kernel. */
        reference = op->op_type != TIGRIS_OP_FULLY_CONN && !is_accel_binary(op);
        break;
    case TIGRIS_ACCEL_TILE_2D:
    case TIGRIS_ACCEL_TILE_ROLLED:
        /* The Conv/Depthwise adapters take the packed-width tile (in_w, out_w,
         * pad_left; the right pad is implicit) and fold the line-buffer roll
         * (out_row_start, in_row_start) into their data pointers, see
         * tigris_accel_tile_view, and the binary adapters do the same in
         * tigris_accel_binary_params. Every other adapter ignores both. */
        reference = !is_conv_or_depthwise(op) && !is_accel_binary(op);
        break;
    case TIGRIS_ACCEL_TILE_NONE:
    case TIGRIS_ACCEL_TILE_HEIGHT:
    case TIGRIS_ACCEL_TILE_REDUCE_INPUT:
    case TIGRIS_ACCEL_TILE_REDUCE_GROUPED:
    case TIGRIS_ACCEL_TILE_TRANSPOSED:
        /* The operator policy decides, told whether a tile is active. */
        reference = 0;
        break;
    default:
        /* Unreachable: tigris_accel_tile_kind returns a named kind. */
        reference = 1;
        break;
    }

    if (!reference)
        reference = tigris_accel_pre_route(
                        backend, plan, op, op_index, mem->tile.active) ==
                    TIGRIS_ACCEL_ROUTE_S8_REF;
    if (!reference && backend == TIGRIS_ACCEL_CMSIS_NN && is_conv_or_depthwise(op))
        reference = cmsis_call_uses_reference(plan, op, mem);
    *handled = reference;
    if (!reference)
        return 0;

    return tigris_dispatch_kernel_s8(
        plan, op, op_index, mem, user_ctx);
}
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
