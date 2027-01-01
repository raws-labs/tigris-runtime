/**
 * @file tigris_kernels_cmsis_nn.c
 * @brief CMSIS-NN accelerated int8 kernel adapter for TiGrIS runtime.
 *
 * Thin adapter mapping TiGrIS plan structures to CMSIS-NN API calls.
 * Unsupported ops fall back to the reference tigris_dispatch_kernel_s8().
 *
 * CMSIS-NN API reference: https://github.com/ARM-software/CMSIS-NN
 * Data layout: NHWC (matches CMSIS-NN convention).
 *
 * CMSIS-NN requires a scratch buffer (cmsis_nn_context) for some ops.
 * This adapter allocates scratch from the fast arena's remaining space.
 */

#ifdef TIGRIS_HAS_CMSIS_NN

#include "tigris_kernels_cmsis_nn.h"
#include "tigris_accel_policy.h"
#include "tigris_kernels_s8.h"
#include "tigris_mem_internal.h"
#include "tigris_op_config.h"

#include "arm_nnfunctions.h"
#include <limits.h>
#include <string.h>

/* Scratch reservation.
 *
 * tigris_cmsis_nn_prepare() reserves a single 16-aligned scratch buffer, sized
 * to the largest CMSIS-NN kernel buffer across the plan, carved from the TOP of
 * the fast arena (mirrors tigris_esp_nn_prepare). Kernels then use that buffer
 * instead of stack VLAs - so the per-op CMSIS scratch (conv im2col can be many
 * KB on large models) can never overflow the stack.
 *
 * tigris_cmsis_nn_prepare_with_slow() reserves only what the operators need
 * whose stage leaves too little slow memory free; the others borrow theirs
 * from the executor (tigris_mem_t.lent) while their stage runs.
 *
 * A plan with a positive scratch query must be prepared before dispatch. */
static uint8_t  *s_scratch = NULL;       /* arena region set by prepare(), or NULL */
static uint32_t  s_scratch_size = 0;
static int32_t  *s_quant_buf = NULL;     /* per-tensor to per-channel expansion */
static uint32_t  s_quant_channels = 0;
static uint32_t  s_workspace_size = 0;
static tigris_mem_t *s_prepared_mem = NULL;
static uint32_t s_prepared_fast_size = 0;
static uint8_t   s_zero_scratch[16]
    __attribute__((aligned(16)));

static void cmsis_partition_workspace(
    uint8_t *workspace, uint32_t workspace_size, uint32_t quant_bytes)
{
    s_quant_buf = NULL;
    s_quant_channels = 0;
    if (quant_bytes) {
        s_quant_buf = (int32_t *)workspace;
        s_quant_channels = quant_bytes / (2u * sizeof(int32_t));
    }
    s_scratch = workspace + quant_bytes;
    s_scratch_size = workspace_size - quant_bytes;
}

/* Return a 16-aligned scratch buffer of at least `need` bytes, or NULL. */
static uint8_t *cmsis_scratch(const tigris_mem_t *mem, uint32_t need)
{
    if (s_scratch && need <= s_scratch_size)
        return s_scratch;
    if (mem->lent && need <= mem->lent_size)
        return mem->lent;
    if (need == 0)
        return s_zero_scratch;
    return NULL;
}

static int cmsis_per_channel_quant(
    const tigris_plan_t *plan, const tigris_quant_param_t *qp,
    uint32_t channels, cmsis_nn_per_channel_quant_params *quant)
{
    const int32_t *multipliers = NULL;
    const int32_t *shifts = NULL;
    if (!quant || !tigris_accel_channel_quant(plan, qp, channels, s_quant_buf,
                                              s_quant_channels, &multipliers, &shifts))
        return -1;
    /* MISRA 11.8 deviation: CMSIS-NN declares these fields non-const but
     * only reads them, so the read-only arrays are passed as is. */
    quant->multiplier = (int32_t *)multipliers;
    quant->shift = (int32_t *)shifts;
    return 0;
}

/* Conv2D and Depthwise Conv2D
 *
 * The call covers the current tile (tigris_accel_tile_view). CMSIS-NN takes
 * only the leading pads: rows and columns past the input extent read as the
 * input zero point, which covers the bottom and right pads of an edge tile. */

/* Stride, pads, dilation (0 reads as 1) and filter dims of a Conv call, for
 * sizing and dispatch; dispatch adds the offsets and the activation. */
static void cmsis_conv_setup(
    const tigris_op_t *op, const cmsis_nn_dims *input, const cmsis_nn_dims *output,
    int32_t pad_top, int32_t pad_left, cmsis_nn_conv_params *params, cmsis_nn_dims *filter)
{
    *params = (cmsis_nn_conv_params){
        .stride   = { .w = op->spatial.stride_w, .h = op->spatial.stride_h },
        .padding  = { .w = pad_left, .h = pad_top },
        .dilation = { .w = op->spatial.dilation_w ? op->spatial.dilation_w : 1,
                      .h = op->spatial.dilation_h ? op->spatial.dilation_h : 1 },
    };
    *filter = (cmsis_nn_dims){ .n = output->c, .h = op->spatial.kernel_h,
                               .w = op->spatial.kernel_w, .c = input->c };
}

/* The same for a Depthwise call; depthwise weights are [KH, KW, OC]. */
static void cmsis_dw_setup(
    const tigris_op_t *op, const cmsis_nn_dims *input, const cmsis_nn_dims *output,
    int32_t pad_top, int32_t pad_left, cmsis_nn_dw_conv_params *params, cmsis_nn_dims *filter)
{
    *params = (cmsis_nn_dw_conv_params){
        .ch_mult  = output->c / input->c,
        .stride   = { .w = op->spatial.stride_w, .h = op->spatial.stride_h },
        .padding  = { .w = pad_left, .h = pad_top },
        .dilation = { .w = op->spatial.dilation_w ? op->spatial.dilation_w : 1,
                      .h = op->spatial.dilation_h ? op->spatial.dilation_h : 1 },
    };
    *filter = (cmsis_nn_dims){ .n = 1, .h = op->spatial.kernel_h,
                               .w = op->spatial.kernel_w, .c = output->c };
}

#if defined(ARM_MATH_MVEI)
/* Whether the MVE 1xN kernel would run and fail: right pads it does not take,
 * or any width tile, whose pads differ from tile to tile. */
static int cmsis_row_kernel_fails(
    cmsis_nn_tile stride, cmsis_nn_tile pad, cmsis_nn_tile dilation, int width_tiled,
    const cmsis_nn_dims *input, const cmsis_nn_dims *filter, const cmsis_nn_dims *output)
{
    if (input->h != 1 || filter->h != 1 || dilation.w != 1 || (stride.w * input->c) % 4 != 0)
        return 0;
    if (filter->w == 1 && pad.w == 0 && pad.h == 0 && dilation.h == 1)
        return 0;    /* the 1x1 kernels */
    int32_t right = (output->w - 1) * stride.w + filter->w - input->w - pad.w;
    return width_tiled || pad.h != 0 || output->h != 1 || (right != pad.w && right != pad.w + 1) ||
           (stride.w != 1 && right > 1);
}

/* Bytes of zeros for a missing Depthwise bias: the MVE kernel works in blocks
 * of 124 channels and offsets the bias pointer without a check. */
static int32_t cmsis_dw_zero_bias(const int32_t *bias, const cmsis_nn_dims *input, const cmsis_nn_dims *output)
{
    return !bias && input->c == output->c && output->c > 124 ? (output->c * 4 + 15) & ~15 : 0;
}

/* Whether the plan runs an operator in tiles that split its width. */
static int cmsis_width_tiled(const tigris_plan_t *plan, uint16_t index)
{
    for (uint16_t s = 0; s < plan->header->num_stages; s++) {
        const tigris_stage_t *stage = &plan->stages[s];
        if (tigris_stage_tiles(plan, stage).axis != TIGRIS_TILE_AXIS_HW)
            continue;
        const uint16_t *ops = tigris_stage_ops(plan, stage);
        for (uint16_t i = 0; i < stage->ops_count; i++)
            if (ops[i] == index)
                return 1;
    }
    return 0;
}
#endif

static int adapt_conv2d(
    const tigris_plan_t *plan, const tigris_op_t *op, const tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const tigris_quant_param_t *in_qp  = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);

    tigris_accel_tile_view_t v;
    tigris_accel_tile_view(op, mem, x_shape, y_shape, &v);
    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]) + v.in_offset;
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]) + v.out_offset;
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const int32_t *B = (const int32_t *)tigris_op_bias(plan, op);

    int N = x_shape[0], OC = y_shape[3];
    cmsis_nn_dims input_dims  = { .n = N, .h = v.in_h, .w = v.in_w, .c = x_shape[3] };
    cmsis_nn_dims output_dims = { .n = N, .h = v.out_h, .w = v.out_w, .c = OC };
    cmsis_nn_dims bias_dims   = { .n = 1, .h = 1, .w = 1, .c = OC };
    cmsis_nn_dims filter_dims;
    cmsis_nn_conv_params conv_params;
    cmsis_conv_setup(op, &input_dims, &output_dims, v.pad_top, v.pad_left,
                     &conv_params, &filter_dims);
    conv_params.input_offset = in_qp ? -in_qp->zero_point : 0;
    conv_params.output_offset = out_qp ? out_qp->zero_point : 0;
    conv_params.activation = (cmsis_nn_activation){ .min = op->act_min, .max = op->act_max };

    cmsis_nn_per_channel_quant_params quant;
    if (OC <= 0 || cmsis_per_channel_quant(
            plan, out_qp, (uint32_t)OC, &quant) != 0)
        return -1;

    /* The wrapper picks the kernel per shape: arm_convolve_1x1_s8_fast for
     * 1x1 / stride-1 / pad-0 / dilation-1, the 1xN kernel for row convs, and
     * im2col otherwise. The fast/DSP/MVE paths read weights, bias and scratch
     * with wide loads: weights are 16-aligned by the compiler, scratch here. */
    int32_t buf_size = arm_convolve_wrapper_s8_get_buffer_size(
        &conv_params, &input_dims, &filter_dims, &output_dims);
#if defined(ARM_MATH_MVEI)
    const int general = cmsis_row_kernel_fails(
        conv_params.stride, conv_params.padding, conv_params.dilation,
        mem->tile.active && mem->tile.width_tiled, &input_dims, &filter_dims, &output_dims);
    if (general)
        buf_size = arm_convolve_s8_get_buffer_size(&input_dims, &filter_dims);
#endif
    uint8_t *scratch = cmsis_scratch(mem, buf_size > 0 ? (uint32_t)buf_size : 0);
    if (!scratch)
        return -1;
    cmsis_nn_context ctx = { .buf = scratch, .size = buf_size };

#if defined(ARM_MATH_MVEI)
    if (general)
        return arm_convolve_s8(&ctx, &conv_params, &quant, &input_dims, X, &filter_dims, W,
                               &bias_dims, B, NULL, &output_dims, Y) == ARM_CMSIS_NN_SUCCESS ? 0 : -1;
#endif
    arm_cmsis_nn_status status = arm_convolve_wrapper_s8(
        &ctx, &conv_params, &quant,
        &input_dims, X,
        &filter_dims, W,
        &bias_dims, B,
        &output_dims, Y);

    return (status == ARM_CMSIS_NN_SUCCESS) ? 0 : -1;
}

static int adapt_depthwise_conv2d(
    const tigris_plan_t *plan, const tigris_op_t *op, const tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const tigris_quant_param_t *in_qp  = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);

    tigris_accel_tile_view_t v;
    tigris_accel_tile_view(op, mem, x_shape, y_shape, &v);
    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]) + v.in_offset;
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]) + v.out_offset;
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const int32_t *B = (const int32_t *)tigris_op_bias(plan, op);

    int N = x_shape[0], C = x_shape[3], OC = y_shape[3];
    cmsis_nn_per_channel_quant_params quant;
    if (C <= 0 || cmsis_per_channel_quant(
            plan, out_qp, (uint32_t)OC, &quant) != 0)
        return -1;

    cmsis_nn_dims input_dims  = { .n = N, .h = v.in_h, .w = v.in_w, .c = C };
    cmsis_nn_dims output_dims = { .n = N, .h = v.out_h, .w = v.out_w, .c = OC };
    cmsis_nn_dims bias_dims   = { .n = 1, .h = 1, .w = 1, .c = OC };
    cmsis_nn_dims filter_dims;
    cmsis_nn_dw_conv_params dw_params;
    cmsis_dw_setup(op, &input_dims, &output_dims, v.pad_top, v.pad_left,
                   &dw_params, &filter_dims);
    /* A 1D signal is a column one element wide. The same bytes read as one
     * row take CMSIS-NN fewer instructions. */
    if (C > 1 && v.in_w == 1 && v.out_w == 1 && filter_dims.w == 1 && v.pad_left == 0) {
        input_dims.w = input_dims.h; input_dims.h = 1;
        output_dims.w = output_dims.h; output_dims.h = 1;
        filter_dims.w = filter_dims.h; filter_dims.h = 1;
        dw_params.stride.w = dw_params.stride.h; dw_params.stride.h = 1;
        dw_params.dilation.w = dw_params.dilation.h; dw_params.dilation.h = 1;
        dw_params.padding.w = dw_params.padding.h; dw_params.padding.h = 0;
    }
    dw_params.input_offset = in_qp ? -in_qp->zero_point : 0;
    dw_params.output_offset = out_qp ? out_qp->zero_point : 0;
    dw_params.activation = (cmsis_nn_activation){ .min = op->act_min, .max = op->act_max };

    /* The wrapper picks the DSP/MVE kernel for 3x3 / stride-1 / ch_mult-1,
     * which needs the same alignment as the Conv kernels. */
    int32_t buf_size = arm_depthwise_conv_wrapper_s8_get_buffer_size(
        &dw_params, &input_dims, &filter_dims, &output_dims);
#if defined(ARM_MATH_MVEI)
    /* With one input channel the wrapper runs a Conv, which can take the 1xN kernel. */
    const int general = C == 1 && OC > 1 && cmsis_row_kernel_fails(
        dw_params.stride, dw_params.padding, dw_params.dilation,
        mem->tile.active && mem->tile.width_tiled, &input_dims, &filter_dims, &output_dims);
    if (general)
        buf_size = 0;
    const int32_t zeros = cmsis_dw_zero_bias(B, &input_dims, &output_dims);
    buf_size += zeros;
#endif
    uint8_t *scratch = cmsis_scratch(mem, buf_size > 0 ? (uint32_t)buf_size : 0);
    if (!scratch)
        return -1;
    cmsis_nn_context ctx = { .buf = scratch, .size = buf_size };

#if defined(ARM_MATH_MVEI)
    if (zeros > 0) {
        B = memset(scratch, 0, (size_t)zeros);
        ctx = (cmsis_nn_context){ .buf = scratch + zeros, .size = buf_size - zeros };
    }
    if (general)
        return arm_depthwise_conv_s8(&ctx, &dw_params, &quant, &input_dims, X, &filter_dims, W,
                                     &bias_dims, B, &output_dims, Y) == ARM_CMSIS_NN_SUCCESS ? 0 : -1;
#endif
    arm_cmsis_nn_status status = arm_depthwise_conv_wrapper_s8(
        &ctx, &dw_params, &quant,
        &input_dims, X,
        &filter_dims, W,
        &bias_dims, B,
        &output_dims, Y);

    return (status == ARM_CMSIS_NN_SUCCESS) ? 0 : -1;
}

/* Fully Connected */

static int adapt_fully_connected(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t  *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t        *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);
    const int8_t  *W = (const int8_t *)tigris_op_weight(plan, op);
    const int32_t *B = (const int32_t *)tigris_op_bias(plan, op);

    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const tigris_tensor_t *y_tensor = &plan->tensors[outs[0]];

    const tigris_quant_param_t *in_qp  = tigris_tensor_quant(plan, &plan->tensors[ins[0]]);
    const tigris_quant_param_t *out_qp = tigris_tensor_quant(plan, &plan->tensors[outs[0]]);

    int N  = (y_tensor->ndim >= 2) ? y_shape[0] : 1;
    int OC = (y_tensor->ndim >= 2) ? y_shape[1] : y_shape[0];

    const tigris_tensor_t *x_tensor = &plan->tensors[ins[0]];
    const int32_t *x_shape = tigris_tensor_shape(plan, x_tensor);
    uint32_t x_numel = 1;
    for (uint8_t i = 0; i < x_tensor->ndim; i++)
        x_numel *= (uint32_t)x_shape[i];
    int IC = (int)(x_numel / (uint32_t)N);
    if (mem->tile.active && mem->tile.row_tiled)
        N = (int)mem->tile.out_h;

    /* TFLite FC weights are commonly per-channel (one scale per output class).
     * The compiler already emits the per-output-channel multiplier/shift as two
     * contiguous arrays in the plan's quant_data, so pass them to CMSIS-NN by
     * pointer - no per-inference copy onto the stack. */
    int per_channel = (out_qp && out_qp->num_channels > 1);

    cmsis_nn_fc_params fc_params = {
        .input_offset  = in_qp  ? -in_qp->zero_point  : 0,
        .filter_offset = 0,  /* symmetric weight quant */
        .output_offset = out_qp ? out_qp->zero_point : 0,
        .activation = { .min = op->act_min, .max = op->act_max },
    };

    /* CMSIS-NN FC filter_dims format is [N, C] where N = accumulation depth
     * (IC) and C = output depth (OC) - NOT the conv [C_OUT,..,C_IN] layout. */
    cmsis_nn_dims input_dims  = { .n = N,  .h = 1, .w = 1, .c = IC };
    cmsis_nn_dims filter_dims = { .n = IC, .h = 1, .w = 1, .c = OC };
    cmsis_nn_dims bias_dims   = { .n = 1,  .h = 1, .w = 1, .c = OC };
    cmsis_nn_dims output_dims = { .n = N,  .h = 1, .w = 1, .c = OC };

    int32_t buf_size = arm_fully_connected_s8_get_buffer_size(&filter_dims);
    uint8_t *scratch = cmsis_scratch(mem, buf_size > 0 ? (uint32_t)buf_size : 0);
    if (!scratch)
        return -1;
    cmsis_nn_context ctx = { .buf = scratch, .size = buf_size };
    if (buf_size > 0) {
        /* The MVE kernels take the kernel sums (input_offset folded) and the
         * bias from ctx->buf and ignore their bias argument. */
        arm_vector_sum_s8((int32_t *)scratch, IC, OC, W,
                          fc_params.input_offset, 0, B);
    }

    arm_cmsis_nn_status status;
    if (per_channel) {
        /* MISRA 11.8 deviation: read-only plan arrays, see cmsis_per_channel_quant. */
        cmsis_nn_per_channel_quant_params quant = {
            .multiplier = (int32_t *)tigris_quant_multipliers(plan, out_qp),
            .shift      = (int32_t *)tigris_quant_shifts(plan, out_qp) };
        status = arm_fully_connected_per_channel_s8(
            &ctx, &fc_params, &quant, &input_dims, X,
            &filter_dims, W, &bias_dims, B, &output_dims, Y);
    } else {
        cmsis_nn_per_tensor_quant_params quant = {
            .multiplier = out_qp ? tigris_quant_multipliers(plan, out_qp)[0] : 1,
            .shift      = out_qp ? tigris_quant_shifts(plan, out_qp)[0] : 0 };
        status = arm_fully_connected_s8(
            &ctx, &fc_params, &quant, &input_dims, X,
            &filter_dims, W, &bias_dims, B, &output_dims, Y);
    }

    return (status == ARM_CMSIS_NN_SUCCESS) ? 0 : -1;
}

/* Average Pool / Global Average Pool */

static int adapt_avg_pool(
    const tigris_plan_t *plan, const tigris_op_t *op, tigris_mem_t *mem)
{
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);

    const int8_t *X = (const int8_t *)tigris_mem_tensor_ptr(mem, ins[0]);
    int8_t       *Y = (int8_t *)tigris_mem_tensor_ptr(mem, outs[0]);

    const int32_t *x_shape = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *y_shape = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);

    int N  = x_shape[0];
    int IH = x_shape[1], IW = x_shape[2], C = x_shape[3];
    int OH = y_shape[1], OW = y_shape[2];

    cmsis_nn_pool_params pool_params;
    pool_params.activation.min = op->act_min;
    pool_params.activation.max = op->act_max;

    if ((tigris_op_type_t)op->op_type == TIGRIS_OP_GLOBAL_AVG) {
        pool_params.stride.h  = 1;
        pool_params.stride.w  = 1;
        pool_params.padding.h = 0;
        pool_params.padding.w = 0;
    } else {
        pool_params.stride.h  = op->spatial.stride_h;
        pool_params.stride.w  = op->spatial.stride_w;
        pool_params.padding.h = op->spatial.pad_top;
        pool_params.padding.w = op->spatial.pad_left;
    }

    int FH = ((tigris_op_type_t)op->op_type == TIGRIS_OP_GLOBAL_AVG) ? IH : op->spatial.kernel_h;
    int FW = ((tigris_op_type_t)op->op_type == TIGRIS_OP_GLOBAL_AVG) ? IW : op->spatial.kernel_w;

    cmsis_nn_dims input_dims  = { .n = N, .h = IH, .w = IW, .c = C };
    cmsis_nn_dims filter_dims = { .n = 1, .h = FH, .w = FW, .c = 1 };
    cmsis_nn_dims output_dims = { .n = N, .h = OH, .w = OW, .c = C };

    int32_t buf_size = arm_avgpool_s8_get_buffer_size(OW, C);
    uint8_t *scratch = cmsis_scratch(mem, buf_size > 0 ? (uint32_t)buf_size : 0);
    if (!scratch)
        return -1;
    cmsis_nn_context ctx = { .buf = scratch, .size = buf_size };

    arm_cmsis_nn_status status = arm_avgpool_s8(
        &ctx, &pool_params,
        &input_dims, X,
        &filter_dims,
        &output_dims, Y);

    return (status == ARM_CMSIS_NN_SUCCESS) ? 0 : -1;
}

/* Scratch sizing and reservation. */

/* Scratch bytes the vendor kernel of an operator asks for, rounded up to 16,
 * or UINT32_MAX. Raises *channels to the output channels whose quantization a
 * call expands. */
static uint32_t cmsis_op_scratch(const tigris_plan_t *plan, uint16_t index, uint32_t *channels)
{
    const tigris_op_t *op = &plan->ops[index];
    if (tigris_accel_pre_route(TIGRIS_ACCEL_CMSIS_NN, plan, op, index, 0) ==
        TIGRIS_ACCEL_ROUTE_S8_REF)
        return 0;
    const uint16_t *ins  = tigris_op_inputs(plan, op);
    const uint16_t *outs = tigris_op_outputs(plan, op);
    const int32_t *xs = tigris_tensor_shape(plan, &plan->tensors[ins[0]]);
    const int32_t *ys = tigris_tensor_shape(plan, &plan->tensors[outs[0]]);
    const tigris_quant_param_t *out_qp =
        tigris_tensor_quant(plan, &plan->tensors[outs[0]]);
    int32_t s = 0;

    switch ((tigris_op_type_t)op->op_type) {
    case TIGRIS_OP_CONV:
    case TIGRIS_OP_DEPTHWISE: {
        cmsis_nn_dims id = { .n = xs[0], .h = xs[1], .w = xs[2], .c = xs[3] };
        cmsis_nn_dims od = { .n = ys[0], .h = ys[1], .w = ys[2], .c = ys[3] };
        cmsis_nn_dims fd;
        if ((tigris_op_type_t)op->op_type == TIGRIS_OP_CONV) {
            cmsis_nn_conv_params cp;
            cmsis_conv_setup(op, &id, &od, op->spatial.pad_top,
                             op->spatial.pad_left, &cp, &fd);
            s = arm_convolve_wrapper_s8_get_buffer_size(&cp, &id, &fd, &od);
#if defined(ARM_MATH_MVEI)
            if (cmsis_row_kernel_fails(cp.stride, cp.padding, cp.dilation,
                                       id.h == 1 && cmsis_width_tiled(plan, index), &id, &fd, &od))
                s = arm_convolve_s8_get_buffer_size(&id, &fd);
#endif
        } else {
            cmsis_nn_dw_conv_params dp;
            cmsis_dw_setup(op, &id, &od, op->spatial.pad_top,
                           op->spatial.pad_left, &dp, &fd);
            s = arm_depthwise_conv_wrapper_s8_get_buffer_size(&dp, &id, &fd, &od);
#if defined(ARM_MATH_MVEI)
            if (s >= 0)
                s += cmsis_dw_zero_bias((const int32_t *)tigris_op_bias(plan, op), &id, &od);
#endif
        }
        /* tigris_accel_channel_quant expands a per-tensor multiplier
         * unless it already covers every output channel. */
        if ((!out_qp || (out_qp->num_channels == 1u && ys[3] > 1)) && ys[3] > 0 &&
            (uint32_t)ys[3] > *channels)
            *channels = (uint32_t)ys[3];
        break;
    }
    case TIGRIS_OP_FULLY_CONN: {
        int OC = (plan->tensors[outs[0]].ndim >= 2) ? ys[1] : ys[0];
        const tigris_tensor_t *xt = &plan->tensors[ins[0]];
        int N = (plan->tensors[outs[0]].ndim >= 2) ? ys[0] : 1;
        if (N <= 0 || xt->size_bytes > (uint32_t)INT_MAX)
            return UINT32_MAX;
        cmsis_nn_dims fd = { .n = (int)(xt->size_bytes / (uint32_t)N),
                             .h = 1, .w = 1, .c = OC };
        s = arm_fully_connected_s8_get_buffer_size(&fd);
        break;
    }
    case TIGRIS_OP_AVG_POOL:
    case TIGRIS_OP_GLOBAL_AVG:
        s = arm_avgpool_s8_get_buffer_size(ys[2], xs[3]);
        break;
    default:
        break;
    }
    if (s < 0 || s > INT32_MAX - 15)
        return UINT32_MAX;
    return ((uint32_t)s + 15u) & ~15u;
}

/* The workspace to reserve: the largest scratch and the largest quantization
 * expansion. Scratch a stage's free part of `slow_size` bytes holds is left out. */
static uint32_t cmsis_workspace_required(
    const tigris_plan_t *plan, uint32_t slow_size, uint32_t *quant_bytes_out)
{
    if (!plan || !plan->header ||
        (plan->header->num_ops > 0 &&
         (!plan->ops || !plan->tensors || !plan->index_pool ||
          !plan->shape_pool)))
        return UINT32_MAX;

    uint32_t kernel_bytes = 0;
    uint32_t channels = 0;
    for (uint16_t i = 0; i < plan->header->num_ops; i++) {
        uint32_t bytes = cmsis_op_scratch(plan, i, &channels);
        if (bytes == UINT32_MAX)
            return UINT32_MAX;
        if (bytes > kernel_bytes && slow_size == 0u)
            kernel_bytes = bytes;
    }
    for (uint16_t s = 0; slow_size > 0u && s < plan->header->num_stages; s++) {
        const tigris_stage_t *stage = &plan->stages[s];
        const uint32_t room = tigris_stage_slow_free(stage, slow_size);
        const uint16_t *ops = tigris_stage_ops(plan, stage);
        for (uint16_t i = 0; i < stage->ops_count; i++) {
            uint32_t bytes = cmsis_op_scratch(plan, ops[i], &channels);
            if (bytes > kernel_bytes && bytes > room)
                kernel_bytes = bytes;
        }
    }

    if (channels > (UINT32_MAX - 15u) / (2u * sizeof(int32_t)))
        return UINT32_MAX;
    uint32_t quant_bytes = (channels * 2u * sizeof(int32_t) + 15u) & ~15u;
    if (quant_bytes > UINT32_MAX - kernel_bytes)
        return UINT32_MAX;
    if (quant_bytes_out)
        *quant_bytes_out = quant_bytes;
    return kernel_bytes + quant_bytes;
}

/* What an operator borrows: its scratch, where the reservation is smaller. */
static uint32_t cmsis_borrow(const tigris_plan_t *plan, uint16_t index)
{
    uint32_t channels = 0;
    uint32_t bytes = cmsis_op_scratch(plan, index, &channels);
    return bytes > s_scratch_size ? bytes : 0u;
}

uint32_t tigris_cmsis_nn_scratch_required(const tigris_plan_t *plan)
{
    return cmsis_workspace_required(plan, 0u, NULL);
}

uint32_t tigris_cmsis_nn_fast_arena_required_with_slow(
    const tigris_plan_t *plan, uint32_t slow_size)
{
    uint32_t core = tigris_fast_arena_required(plan);
    uint32_t scratch = cmsis_workspace_required(plan, slow_size & ~15u, NULL);
    if (core == UINT32_MAX || scratch == UINT32_MAX)
        return UINT32_MAX;
    if (scratch == 0)
        return core;
    if (core > UINT32_MAX - 15u)
        return UINT32_MAX;

    uint32_t aligned_core = (core + 15u) & ~15u;
    if (scratch > UINT32_MAX - aligned_core)
        return UINT32_MAX;
    return aligned_core + scratch;
}

uint32_t tigris_cmsis_nn_fast_arena_required(const tigris_plan_t *plan)
{
    return tigris_cmsis_nn_fast_arena_required_with_slow(plan, 0u);
}

static int cmsis_prepare(const tigris_plan_t *plan, tigris_mem_t *mem, uint32_t slow_size)
{
    uint32_t quant_bytes = 0;
    uint32_t want = cmsis_workspace_required(plan, slow_size, &quant_bytes);
    if (want == UINT32_MAX)
        return -1;

    if (s_prepared_mem) {
        /* The adapter has one global CMSIS context. Never silently shrink a
         * second arena or replace a reservation which may still be in use. */
        if (s_prepared_mem != mem || want > s_workspace_size)
            return -1;
        cmsis_partition_workspace(
            mem->fast_base + mem->fast_size, s_workspace_size, quant_bytes);
        return 0;
    }

    if (want == 0)                    /* no op needs a reservation */
        return 0;

    uint32_t total_required = tigris_cmsis_nn_fast_arena_required_with_slow(plan, slow_size);
    if (total_required == UINT32_MAX || mem->fast_size < total_required)
        return -1;

    /* Carve a 16-aligned region from the top of the fast arena, reducing
     * fast_size so the executor's activation allocations never overlap it. */
    uint32_t new_size = (mem->fast_size - want) & ~15u;
    uint8_t *workspace = mem->fast_base + new_size;
    s_workspace_size = mem->fast_size - new_size; /* >= want, aligned base */
    cmsis_partition_workspace(workspace, s_workspace_size, quant_bytes);
    s_prepared_mem = mem;
    s_prepared_fast_size = mem->fast_size;
    mem->fast_size = new_size;
    return 0;
}

int tigris_cmsis_nn_prepare(const tigris_plan_t *plan, tigris_mem_t *mem)
{
    if (!plan || !plan->header || !mem || !mem->fast_base)
        return -1;
    if (cmsis_prepare(plan, mem, 0u) != 0)
        return -1;
    mem->borrow = NULL;
    return 0;
}

int tigris_cmsis_nn_prepare_with_slow(const tigris_plan_t *plan, tigris_mem_t *mem)
{
    if (!plan || !plan->header || !mem || !mem->fast_base)
        return -1;
    if (cmsis_prepare(plan, mem, tigris_mem_slow_room(mem)) != 0)
        return -1;
    mem->borrow = cmsis_borrow;
    return 0;
}

int tigris_cmsis_nn_deinit(tigris_mem_t *mem)
{
    if (mem && s_prepared_mem != mem && mem->borrow == cmsis_borrow) {
        mem->borrow = NULL;            /* nothing was reserved */
        return 0;
    }
    if (!mem || s_prepared_mem != mem)
        return -1;
    mem->fast_size = s_prepared_fast_size;
    mem->borrow = NULL;
    s_scratch = NULL;
    s_scratch_size = 0;
    s_quant_buf = NULL;
    s_quant_channels = 0;
    s_workspace_size = 0;
    s_prepared_mem = NULL;
    s_prepared_fast_size = 0;
    return 0;
}

static int adapt_binary(const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
                        tigris_mem_t *mem)
{
    tigris_accel_binary_t p;
    if (!tigris_accel_binary_params(plan, op, op_index, mem, &p)) return -1;
    arm_cmsis_nn_status status = ARM_CMSIS_NN_SUCCESS;
    if (op->op_type == TIGRIS_OP_MUL) {
        for (int32_t row = 0; row < p.rows && status == ARM_CMSIS_NN_SUCCESS; row++)
            status = arm_elementwise_mul_s8(p.input1 + row * p.count, p.input2,
                        p.input1_offset, p.input2_offset, p.output + row * p.count,
                        p.output_offset, p.multiplier, p.shift,
                        p.activation_min, p.activation_max, p.count);
    } else {
        cmsis_nn_context ctx = { .buf = NULL, .size = 0 };
        cmsis_nn_dims dims = { .n = 1, .h = 1, .w = 1, .c = p.count };
        status = op->op_type == TIGRIS_OP_MAXIMUM
            ? arm_maximum_s8(&ctx, p.input1, &dims, p.input2, &dims, p.output, &dims)
            : arm_minimum_s8(&ctx, p.input1, &dims, p.input2, &dims, p.output, &dims);
    }
    return status == ARM_CMSIS_NN_SUCCESS ? 0 : -1;
}

/* Dispatch */

int tigris_dispatch_kernel_cmsis_nn(
    const tigris_plan_t *plan,
    const tigris_op_t   *op,
    uint16_t             op_index,
    tigris_mem_t        *mem,
    void                *user_ctx)
{
    /* CMSIS-NN's vendored generic Conv/Depthwise kernels explicitly consume
     * dilation.h/.w, so non-tiled dilation remains native. The shared policy
     * routes tiled spatial ops, pooling that requires requantization or
     * rounds as a mean, and the single-rounding exceptions to s8_ref before
     * any vendor call. */
    int handled = 0;
    int route_rc = tigris_accel_try_s8_ref(
        TIGRIS_ACCEL_CMSIS_NN, plan, op, op_index, mem, user_ctx, &handled);
    if (handled)
        return route_rc;

    switch ((tigris_op_type_t)op->op_type) {
#if TIGRIS_KERNEL_S8_CONV
    case TIGRIS_OP_CONV: return adapt_conv2d(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_DEPTHWISE
    case TIGRIS_OP_DEPTHWISE: return adapt_depthwise_conv2d(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_FULLY_CONN
    case TIGRIS_OP_FULLY_CONN: return adapt_fully_connected(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_AVG_POOL
    case TIGRIS_OP_AVG_POOL: return adapt_avg_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_GLOBAL_AVG
    case TIGRIS_OP_GLOBAL_AVG: return adapt_avg_pool(plan, op, mem);
#endif
#if TIGRIS_KERNEL_S8_MUL
    case TIGRIS_OP_MUL: return adapt_binary(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_MAXIMUM
    case TIGRIS_OP_MAXIMUM: return adapt_binary(plan, op, op_index, mem);
#endif
#if TIGRIS_KERNEL_S8_MINIMUM
    case TIGRIS_OP_MINIMUM: return adapt_binary(plan, op, op_index, mem);
#endif

    /* Ops without CMSIS-NN equivalent: fall back to reference s8 kernels */
    default:
        return tigris_dispatch_kernel_s8(plan, op, op_index, mem, user_ctx);
    }
}

#else
/* ISO C forbids empty translation units */
typedef int tigris_kernels_cmsis_nn_unused_;
#endif /* TIGRIS_HAS_CMSIS_NN */
