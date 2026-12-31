/**
 * @file tigris_accel_policy.h
 * @brief Host-testable pre-routing policy for optional int8 accelerators.
 */

#ifndef TIGRIS_ACCEL_POLICY_H
#define TIGRIS_ACCEL_POLICY_H

#include "tigris_executor.h"

typedef enum {
    TIGRIS_ACCEL_ESP_NN,
    TIGRIS_ACCEL_CMSIS_NN,
} tigris_accel_backend_t;

typedef enum {
    TIGRIS_ACCEL_ROUTE_ADAPTER,
    TIGRIS_ACCEL_ROUTE_S8_REF,
} tigris_accel_route_t;

/** What a vendor kernel takes for an int8 Mul, Max or Min. */
typedef struct {
    int32_t input1_offset;
    int32_t input2_offset;
    int32_t output_offset;
    int32_t multiplier;
    int32_t shift;
    int32_t activation_min;
    int32_t activation_max;
    const int8_t *input1;
    const int8_t *input2;
    int8_t *output;
    int32_t rows;       /* times input2 is read; 1 unless a Mul repeats it per position */
    int32_t count;      /* elements of input2 */
} tigris_accel_binary_t;

/**
 * Fill `params` for a binary op with a vendor kernel: two int8 tensors of the
 * output's shape or, for Mul, one of them with one value per channel, which
 * becomes input2. The data pointers, rows and count describe the call `mem`
 * holds, tile included, and stay unset when `mem` is NULL.
 *
 * @return 1 when the op has the vendor kernel's form, otherwise 0.
 */
int tigris_accel_binary_params(const tigris_plan_t *plan, const tigris_op_t *op,
                               uint16_t op_index, const tigris_mem_t *mem,
                               tigris_accel_binary_t *params);

/**
 * Decide whether an op must bypass an accelerated adapter.
 *
 * ESP-NN's Conv/Depthwise APIs used by this runtime encode only unit dilation,
 * so either effective dilation axis above one routes to s8_ref. CMSIS-NN's
 * generic Conv/Depthwise implementations honor dilation. Both native
 * AveragePool adapters preserve input quantization and therefore route to
 * s8_ref when output quantization differs. arm_avgpool_s8 rounds like TFLite
 * AVERAGE_POOL_2D, so a CMSIS-NN GlobalAveragePool without
 * TIGRIS_OP_ATTR_POOL_ROUNDING (a mean) routes to s8_ref. A build with
 * CMSIS_NN_USE_SINGLE_ROUNDING routes CMSIS-NN Mul and a Depthwise whose
 * output channels differ from its input channels to s8_ref. Non-tile-aware
 * pooling/spatial adapter paths also route to the reference kernel here.
 *
 * @param op_index  Index of op in the plan, for its typed attributes.
 */
tigris_accel_route_t tigris_accel_pre_route(
    tigris_accel_backend_t backend,
    const tigris_plan_t   *plan,
    const tigris_op_t     *op,
    uint16_t               op_index,
    int                    tile_active);

/**
 * Validate the workspace required to pre-pad an ESP-NN Conv input.
 *
 * The ESP adapter uses this for asymmetric padding, which ESP-NN cannot encode
 * directly. Overflow, invalid dimensions, and undersized workspace all return
 * false so dispatch can fall back to s8_ref without changing padding semantics.
 *
 * @param required_bytes  Optional exact byte count (one byte per int8 sample).
 * @return 1 when workspace_bytes is sufficient, otherwise 0.
 */
int tigris_accel_esp_pad_workspace_fits(
    int32_t input_h,
    int32_t input_w,
    int32_t input_c,
    uint16_t pad_top,
    uint16_t pad_bottom,
    uint16_t pad_left,
    uint16_t pad_right,
    uint32_t workspace_bytes,
    uint32_t *required_bytes);

/**
 * Largest input rect an ESP-NN Conv sees in one call at inference.
 *
 * For an op in a tiled stage or chain this is the tile's input rect; edge
 * tiles of a symmetric op are asymmetric, so the asymmetric-pad workspace is
 * sized for this rect plus the op's pads. A padded op of any other stage runs
 * in bands of rows where it writes over its input in a fast arena of fast_size
 * bytes, and the rect is that of the tallest band. Otherwise it is the full
 * tensor.
 *
 * @return 1 for an op in a tiled stage or chain or one that may run in bands,
 *         also when its rect clamps to the full tensor, and 0 otherwise
 *         (*tile_h, *tile_w hold the full dims).
 */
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
    int32_t             *tile_w);

/**
 * Input window of a band of output rows of a padded 2D window op.
 *
 * Output rows [out_start, out_start + out_rows) of an op whose input holds
 * in_h rows behind pad_top leading padding rows read the input rows
 * [*in_start, *in_start + *in_rows), preceded by *band_pad_top padding rows.
 * Trailing padding stays implicit: window rows past in_h are padding, as in
 * the unsplit call. Running the op on that window yields exactly those output
 * rows of the unsplit op.
 *
 * @return 1 on success; 0 for invalid arguments or a band whose windows hold
 *         no input row, which must not be run as a band.
 */
int tigris_accel_row_band(
    int32_t   in_h,
    uint16_t  pad_top,
    uint16_t  stride_h,
    uint16_t  kernel_h,
    int32_t   out_start,
    int32_t   out_rows,
    int32_t  *in_start,
    int32_t  *in_rows,
    uint16_t *band_pad_top);

/**
 * Next smaller row band that keeps every band start aligned.
 *
 * Halves band and rounds it down to a multiple of the smallest row count
 * whose rows of row_bytes bytes span a multiple of align bytes, so the bands
 * of the result split an output that starts aligned into bands that each
 * start aligned.
 *
 * @param align  Alignment in bytes, a power of two.
 * @return the smaller band; 0 when none keeps the alignment or for invalid
 *         arguments.
 */
int32_t tigris_accel_next_aligned_band(int32_t band, int32_t row_bytes,
                                       uint32_t align);

/** Extents, pads and data offsets of one Conv or Depthwise adapter call. */
typedef struct {
    int32_t  in_h;
    int32_t  in_w;
    int32_t  out_h;
    int32_t  out_w;
    uint16_t pad_top;
    uint16_t pad_bottom;
    uint16_t pad_left;
    uint16_t pad_right;
    int32_t  in_offset;   /* elements from the input tensor pointer */
    int32_t  out_offset;  /* elements from the output tensor pointer */
} tigris_accel_tile_view_t;

/**
 * The part of an NHWC Conv or Depthwise op that the current call computes.
 *
 * Untiled, this is the whole tensors with the op's pads. An active tile sets
 * the heights and the top and bottom pads from the tile, and a 2D tile also
 * the widths and the left and right pads. A line-buffer roll writes from
 * output row out_row_start and reads from input row
 * out_row_start * stride_h - in_row_start, which the offsets hold and in_h
 * excludes.
 */
void tigris_accel_tile_view(
    const tigris_op_t        *op,
    const tigris_mem_t       *mem,
    const int32_t            *x_shape,
    const int32_t            *y_shape,
    tigris_accel_tile_view_t *view);

/**
 * Per-channel requantization arrays for an op with `channels` output channels.
 *
 * A quant param with one entry per channel is returned in place. A per-tensor
 * param, or none (multiplier 1, shift 0), is copied to every channel of
 * `buffer`, which holds `capacity` multipliers followed by `capacity` shifts.
 *
 * @return 1 on success; 0 for zero channels, a param with another channel
 *         count, or a missing or too small buffer.
 */
int tigris_accel_channel_quant(
    const tigris_plan_t *plan,
    const tigris_quant_param_t *qp,
    uint32_t channels,
    int32_t *buffer,
    uint32_t capacity,
    const int32_t **multipliers,
    const int32_t **shifts);

/** Geometry of one kernel call, derived from the executor's tile context. */
typedef enum {
    TIGRIS_ACCEL_TILE_NONE,            /* untiled: whole tensors */
    TIGRIS_ACCEL_TILE_HEIGHT,          /* output-row tile, standalone or chain */
    TIGRIS_ACCEL_TILE_2D,              /* tile over height and width */
    TIGRIS_ACCEL_TILE_ROLLED,          /* chain tile with line-buffer roll offsets */
    TIGRIS_ACCEL_TILE_ROW_BAND,        /* row band of a non-spatial op */
    TIGRIS_ACCEL_TILE_REDUCE_INPUT,    /* global reduction walked along its input */
    TIGRIS_ACCEL_TILE_REDUCE_GROUPED,  /* reduction over packed channel groups */
    TIGRIS_ACCEL_TILE_TRANSPOSED,      /* layout conversion tiled along output rows */
} tigris_accel_tile_kind_t;

/**
 * Classify the current call. A context names one geometry per executor path;
 * for a context with several flags set, row band precedes 2D, which precedes
 * a roll, a transposed tile, and the reductions.
 */
tigris_accel_tile_kind_t tigris_accel_tile_kind(const tigris_tile_ctx_t *tile);

/**
 * Execute the reference route selected by tigris_accel_pre_route(), or by the
 * pads and extents of the current call: a CMSIS-NN Conv or Depthwise whose
 * vendor kernel does not cover them runs on s8_ref, tile by tile.
 *
 * @param handled  Set to 1 when s8_ref ran, or 0 when the caller should invoke
 *                 its accelerated adapter.
 * @return Kernel result when handled, otherwise 0.
 */
int tigris_accel_try_s8_ref(
    tigris_accel_backend_t backend,
    const tigris_plan_t   *plan,
    const tigris_op_t     *op,
    uint16_t               op_index,
    tigris_mem_t          *mem,
    void                  *user_ctx,
    int                   *handled);

#endif /* TIGRIS_ACCEL_POLICY_H */
