/**
 * @file tigris_mem.c
 * @brief Arena allocator and tensor pointer table - zero malloc.
 */

#include "tigris_mem.h"
#include "tigris_executor.h"
#include "tigris_mem_internal.h"

#include <string.h>

/* Helpers */

#if (TIGRIS_TENSOR_ALIGN == 0) || \
    ((TIGRIS_TENSOR_ALIGN & (TIGRIS_TENSOR_ALIGN - 1u)) != 0)
#error "TIGRIS_TENSOR_ALIGN must be a non-zero power of two"
#endif

/** Align a uint32_t size without allowing the addition to wrap. */
static int align_up_u32(uint32_t value, uint32_t *aligned)
{
    const uint32_t mask = (uint32_t)TIGRIS_TENSOR_ALIGN - 1u;
    if (!aligned || value > UINT32_MAX - mask)
        return 0;

    *aligned = (value + mask) & ~mask;
    return 1;
}

static uint32_t saturating_add_u32(uint32_t a, uint32_t b)
{
    return (b > UINT32_MAX - a) ? UINT32_MAX : a + b;
}

#ifdef TIGRIS_TRACE
void tigris_mem_set_trace(tigris_mem_t *mem, tigris_trace_fn fn, void *ctx)
{
    if (mem) {
        mem->trace_fn = fn;
        mem->trace_ctx = ctx;
    }
}

void tigris_trace_emit(tigris_mem_t *mem, tigris_trace_kind_t kind, uint8_t pool,
    uint16_t tensor, uint16_t op, uint32_t offset, uint32_t src_offset,
    uint32_t bytes, int32_t row0, int32_t row1, int32_t col0, int32_t col1)
{
    if (mem->trace_fn) {
        const tigris_trace_event_t event = {
            (uint8_t)kind, pool, mem->trace_path, 0u, mem->trace_stage, tensor, op, 0u,
            offset, src_offset, bytes, row0, row1, col0, col1,
            mem->fast_used, mem->slow_used
        };
        mem->trace_fn(&event, mem->trace_ctx);
    }
}
#endif

/* Public API */

tigris_mem_error_t tigris_mem_init(
    tigris_mem_t *mem,
    void **tensor_ptrs, uint16_t num_tensors,
    void *fast_buf, uint32_t fast_size,
    void *slow_buf, uint32_t slow_size)
{
    if (!mem || !tensor_ptrs || !fast_buf || (!slow_buf && slow_size != 0u))
        return TIGRIS_MEM_ERR_NULL;

    /* Align initial bump offset so first allocation respects TIGRIS_TENSOR_ALIGN,
     * even if the caller-provided buffer base isn't aligned. */
    uint32_t mask = TIGRIS_TENSOR_ALIGN - 1u;
    uint32_t fast_adj = (TIGRIS_TENSOR_ALIGN - ((uintptr_t)fast_buf & mask)) & mask;
    uint32_t slow_adj = (TIGRIS_TENSOR_ALIGN - ((uintptr_t)slow_buf & mask)) & mask;

    /* An unaligned buffer may be too small to reach its first aligned address. */
    if (fast_adj > fast_size || slow_adj > slow_size)
        return TIGRIS_MEM_ERR_OOM;

    mem->tensor_ptrs = tensor_ptrs;
    mem->num_tensors = num_tensors;
    mem->fast_base   = (uint8_t *)fast_buf;
    mem->fast_size   = fast_size;
    mem->slow_base   = (uint8_t *)slow_buf;
    mem->slow_size   = slow_size;
    mem->fast_used     = fast_adj;
    mem->fast_reserved = fast_adj;
    mem->fast_peak     = fast_adj;
    mem->slow_used     = slow_adj;
    mem->slow_next     = slow_adj;
    mem->slow_end      = slow_size;
    mem->slow_peak     = slow_adj;
    mem->stats         = NULL;
    mem->input_rows    = NULL;
    mem->input_ctx     = NULL;
    mem->borrow        = NULL;
    mem->lent          = NULL;
    mem->lent_size     = 0u;
#ifdef TIGRIS_TRACE
    mem->trace_fn = NULL;
    mem->trace_ctx = NULL;
    mem->trace_stage = TIGRIS_TRACE_NONE_U16;
    mem->trace_path = TIGRIS_TRACE_PATH_NORMAL;
#endif

    memset(tensor_ptrs, 0, (size_t)num_tensors * sizeof(void *));
    memset(&mem->tile, 0, sizeof(mem->tile));
    return TIGRIS_MEM_OK;
}

/* Place a tensor in [*first, *end) of an arena: at the start, or at the end where `from_end`. */
static tigris_mem_error_t alloc_in(
    tigris_mem_t *mem, uint16_t tensor_idx, uint32_t size_bytes,
    uint8_t *base, uint32_t *first, uint32_t *end, int from_end)
{
    if (!mem->tensor_ptrs)
        return TIGRIS_MEM_ERR_NULL;
    /* An absent slow buffer has no capacity. */
    if (!base)
        return *end == 0u ? TIGRIS_MEM_ERR_OOM : TIGRIS_MEM_ERR_NULL;
    if (tensor_idx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    uint32_t aligned;
    if (!align_up_u32(size_bytes, &aligned))
        return TIGRIS_MEM_ERR_OOM;
    if (*first > *end || aligned > *end - *first)
        return TIGRIS_MEM_ERR_OOM;

    uint32_t at = *first;
    if (from_end) {
        /* *first is aligned, so whole steps from it are. */
        at += (*end - *first - aligned) & ~(TIGRIS_TENSOR_ALIGN - 1u);
        *end = at;
    } else {
        *first += aligned;
    }
    mem->tensor_ptrs[tensor_idx] = base + at;
    int fast = first == &mem->fast_used;
    if (fast)
        tigris_mem_note_fast_peak(mem);
    else {
        mem->slow_used += aligned;
        if (mem->slow_used > mem->slow_peak)
            mem->slow_peak = mem->slow_used;
    }
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_ALLOC,
        fast ? TIGRIS_TRACE_POOL_FAST : TIGRIS_TRACE_POOL_SLOW,
        tensor_idx, TIGRIS_TRACE_NONE_U16, at, 0u, aligned,
        -1, -1, -1, -1);
    return TIGRIS_MEM_OK;
}

tigris_mem_error_t tigris_mem_alloc_fast(
    tigris_mem_t *mem, uint16_t tensor_idx, uint32_t size_bytes)
{
    if (!mem) return TIGRIS_MEM_ERR_NULL;
    uint32_t end = mem->fast_size;
    return alloc_in(mem, tensor_idx, size_bytes, mem->fast_base, &mem->fast_used, &end, 0);
}

tigris_mem_error_t tigris_mem_alloc_slow(
    tigris_mem_t *mem, uint16_t tensor_idx, uint32_t size_bytes)
{
    if (!mem) return TIGRIS_MEM_ERR_NULL;
    /* Above other tensors, the end of the pool leaves the free bytes in one piece. */
    return alloc_in(mem, tensor_idx, size_bytes, mem->slow_base, &mem->slow_next, &mem->slow_end,
                    mem->slow_end == mem->slow_size && mem->slow_next > 0u);
}

tigris_mem_error_t tigris_mem_load(
    tigris_mem_t *mem, uint16_t tensor_idx, uint32_t size_bytes)
{
    if (!mem) return TIGRIS_MEM_ERR_NULL;
    if (tensor_idx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    void *src = mem->tensor_ptrs[tensor_idx];
    if (!src) return TIGRIS_MEM_ERR_NOT_SET;

    tigris_mem_error_t err = tigris_mem_alloc_fast(mem, tensor_idx, size_bytes);
    if (err != TIGRIS_MEM_OK) return err;

    memcpy(mem->tensor_ptrs[tensor_idx], src, size_bytes);
    if (mem->stats) mem->stats->loads_bytes += size_bytes;
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_LOAD, TIGRIS_TRACE_POOL_FAST,
        tensor_idx, TIGRIS_TRACE_NONE_U16,
        TIGRIS_TRACE_OFFSET(mem->tensor_ptrs[tensor_idx], mem->fast_base),
        TIGRIS_TRACE_OFFSET(src, mem->slow_base), size_bytes, -1, -1, -1, -1);
    return TIGRIS_MEM_OK;
}

tigris_mem_error_t tigris_mem_spill(
    tigris_mem_t *mem, uint16_t tensor_idx, uint32_t size_bytes)
{
    if (!mem) return TIGRIS_MEM_ERR_NULL;
    if (tensor_idx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    void *src = mem->tensor_ptrs[tensor_idx];
    if (!src) return TIGRIS_MEM_ERR_NOT_SET;

    tigris_mem_error_t err = tigris_mem_alloc_slow(mem, tensor_idx, size_bytes);
    if (err != TIGRIS_MEM_OK) return err;

    memcpy(mem->tensor_ptrs[tensor_idx], src, size_bytes);
    if (mem->stats) mem->stats->spills_bytes += size_bytes;
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_SPILL, TIGRIS_TRACE_POOL_SLOW,
        tensor_idx, TIGRIS_TRACE_NONE_U16,
        TIGRIS_TRACE_OFFSET(mem->tensor_ptrs[tensor_idx], mem->slow_base),
        TIGRIS_TRACE_OFFSET(src, mem->fast_base), size_bytes, -1, -1, -1, -1);
    return TIGRIS_MEM_OK;
}

tigris_mem_error_t tigris_mem_load_tile(
    tigris_mem_t *mem, const tigris_plan_t *plan,
    uint16_t tensor_idx, int32_t h_start, int32_t h_end)
{
    if (!mem || !plan) return TIGRIS_MEM_ERR_NULL;
    if (tensor_idx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    const tigris_tensor_t *t = &plan->tensors[tensor_idx];
    const int32_t *shape = tigris_tensor_shape(plan, t);

    if (t->ndim < 2 || t->ndim > 4)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    /* Serialized activations are NHWC [N,H,W,C] or NLC [N,L,C]. A rank-2
     * matrix is the same memory as [1, rows, 1, cols], which is what lets a
     * row band of one take the same row helper. */
    int32_t N = t->ndim == 2 ? 1 : shape[0];
    int32_t H = t->ndim == 2 ? shape[0] : shape[1];
    int32_t W = t->ndim == 4 ? shape[2] : 1;
    int32_t C = shape[t->ndim - 1];

    /* Fail closed on an out-of-range row window rather than reading past the
     * source tensor. A correct tile plan always requests rows within [0, H]; a
     * malformed or mis-tiled plan (e.g. a strided stage that loaded a
     * post-spatial output-resolution operand at input rows) must not OOB-read.
     * Mirrors the bounds guard in tigris_mem_load_tile_2d. */
    if (h_start < 0 || h_end <= h_start || h_end > H)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    int32_t tile_h = h_end - h_start;
    uint32_t elem_size = t->size_bytes / (uint32_t)(N * H * W * C);
    uint32_t row_bytes = (uint32_t)W * (uint32_t)C * elem_size;
    uint32_t tile_rows_bytes = (uint32_t)tile_h * row_bytes;
    uint32_t tile_bytes = (uint32_t)N * tile_rows_bytes;

    /* Source is in slow */
    uint8_t *slow_ptr = (uint8_t *)mem->tensor_ptrs[tensor_idx];
    if (!slow_ptr) return TIGRIS_MEM_ERR_NOT_SET;

    /* Alloc tile in fast */
    tigris_mem_error_t err = tigris_mem_alloc_fast(mem, tensor_idx, tile_bytes);
    if (err != TIGRIS_MEM_OK) return err;

    uint8_t *fast_ptr = (uint8_t *)mem->tensor_ptrs[tensor_idx];

    /* NHWC rows and NLC length ranges are contiguous per batch. */
    uint32_t full_batch_bytes = (uint32_t)H * row_bytes;
    uint32_t src_row_off = (uint32_t)h_start * row_bytes;

    for (int32_t n = 0; n < N; n++) {
        memcpy(fast_ptr + (uint32_t)n * tile_rows_bytes,
               slow_ptr + (uint32_t)n * full_batch_bytes + src_row_off,
               tile_rows_bytes);
    }

    if (mem->stats) mem->stats->loads_bytes += tile_bytes;
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_LOAD, TIGRIS_TRACE_POOL_FAST,
        tensor_idx, TIGRIS_TRACE_NONE_U16, TIGRIS_TRACE_OFFSET(fast_ptr, mem->fast_base),
        TIGRIS_TRACE_OFFSET(slow_ptr, mem->slow_base) + src_row_off, tile_bytes, h_start, h_end, -1, -1);
    return TIGRIS_MEM_OK;
}

tigris_mem_error_t tigris_mem_spill_tile(
    tigris_mem_t *mem, const tigris_plan_t *plan,
    uint16_t tensor_idx, void *slow_base, int32_t h_start, int32_t h_end)
{
    if (!mem || !plan || !slow_base) return TIGRIS_MEM_ERR_NULL;
    if (tensor_idx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    const tigris_tensor_t *t = &plan->tensors[tensor_idx];
    const int32_t *shape = tigris_tensor_shape(plan, t);

    if (t->ndim < 2 || t->ndim > 4)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    /* Serialized activations are NHWC [N,H,W,C] or NLC [N,L,C]. A rank-2
     * matrix is the same memory as [1, rows, 1, cols], which is what lets a
     * row band of one take the same row helper. */
    int32_t N = t->ndim == 2 ? 1 : shape[0];
    int32_t H = t->ndim == 2 ? shape[0] : shape[1];
    int32_t W = t->ndim == 4 ? shape[2] : 1;
    int32_t C = shape[t->ndim - 1];

    /* Same guard the load path and both 2D primitives apply, so the whole set
     * of tile transfers refuses an out-of-range row window rather than
     * writing past the destination tensor. */
    if (h_start < 0 || h_end <= h_start || h_end > H)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    int32_t tile_h = h_end - h_start;
    uint32_t elem_size = t->size_bytes / (uint32_t)(N * H * W * C);
    uint32_t row_bytes = (uint32_t)W * (uint32_t)C * elem_size;

    uint8_t *fast_ptr = (uint8_t *)mem->tensor_ptrs[tensor_idx];
    if (!fast_ptr) return TIGRIS_MEM_ERR_NOT_SET;

    uint8_t *slow_ptr = (uint8_t *)slow_base;
    uint32_t full_batch_bytes = (uint32_t)H * row_bytes;
    uint32_t tile_rows_bytes = (uint32_t)tile_h * row_bytes;
    uint32_t dst_row_off = (uint32_t)h_start * row_bytes;

    for (int32_t n = 0; n < N; n++) {
        memcpy(slow_ptr + (uint32_t)n * full_batch_bytes + dst_row_off,
               fast_ptr + (uint32_t)n * tile_rows_bytes,
               tile_rows_bytes);
    }

    /* Restore pointer to slow base */
    mem->tensor_ptrs[tensor_idx] = slow_base;
    if (mem->stats) mem->stats->spills_bytes += (uint32_t)N * tile_rows_bytes;
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_SPILL, TIGRIS_TRACE_POOL_SLOW,
        tensor_idx, TIGRIS_TRACE_NONE_U16, TIGRIS_TRACE_OFFSET(slow_ptr, mem->slow_base) + dst_row_off,
        TIGRIS_TRACE_OFFSET(fast_ptr, mem->fast_base), (uint32_t)N * tile_rows_bytes, h_start, h_end, -1, -1);
    return TIGRIS_MEM_OK;
}

tigris_mem_error_t tigris_mem_load_tile_2d(
    tigris_mem_t *mem, const tigris_plan_t *plan,
    uint16_t tidx, int32_t h0, int32_t h1, int32_t w0, int32_t w1)
{
    if (!mem || !plan) return TIGRIS_MEM_ERR_NULL;
    if (tidx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    const tigris_tensor_t *t = &plan->tensors[tidx];
    const int32_t *shape = tigris_tensor_shape(plan, t);

    /* Only rank-4 NHWC tensors have a width axis to slice. */
    /* A rank-3 tensor is the same memory as rank 4 with a single channel:
     * [N, H, W] and [N, H, W, 1] have identical strides. Saying so here is what
     * lets a rank-3 tensor take a rectangle, which a transposed spill needs. */
    if (t->ndim != 3 && t->ndim != 4)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    int32_t N = shape[0];
    int32_t H = shape[1];
    int32_t W = shape[2];
    int32_t C = t->ndim == 4 ? shape[3] : 1;

    if (h0 < 0 || h1 <= h0 || h1 > H || w0 < 0 || w1 <= w0 || w1 > W)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    int32_t tile_h = h1 - h0;
    int32_t tile_w = w1 - w0;
    uint32_t elem_size = t->size_bytes / (uint32_t)(N * H * W * C);
    uint32_t full_row_bytes = (uint32_t)W * (uint32_t)C * elem_size;      /* slow src stride */
    uint32_t tile_row_bytes = (uint32_t)tile_w * (uint32_t)C * elem_size; /* packed dst row */
    uint32_t tile_rows_bytes = (uint32_t)tile_h * tile_row_bytes;
    uint32_t tile_bytes = (uint32_t)N * tile_rows_bytes;

    /* Source is in slow, same resolution as the 1D load: tensor_ptrs[tidx]
     * already holds the slow base for this tensor. */
    uint8_t *slow_ptr = (uint8_t *)mem->tensor_ptrs[tidx];
    if (!slow_ptr) return TIGRIS_MEM_ERR_NOT_SET;

    /* Alloc the packed tile in fast, same allocation path as the 1D load. */
    tigris_mem_error_t err = tigris_mem_alloc_fast(mem, tidx, tile_bytes);
    if (err != TIGRIS_MEM_OK) return err;

    uint8_t *fast_ptr = (uint8_t *)mem->tensor_ptrs[tidx];

    uint32_t full_batch_bytes = (uint32_t)H * full_row_bytes;
    uint32_t src_col_off = (uint32_t)w0 * (uint32_t)C * elem_size;

    for (int32_t n = 0; n < N; n++) {
        for (int32_t r = 0; r < tile_h; r++) {
            memcpy(fast_ptr + (uint32_t)n * tile_rows_bytes + (uint32_t)r * tile_row_bytes,
                   slow_ptr + (uint32_t)n * full_batch_bytes
                            + (uint32_t)(h0 + r) * full_row_bytes
                            + src_col_off,
                   tile_row_bytes);
        }
    }

    if (mem->stats) mem->stats->loads_bytes += tile_bytes;
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_LOAD, TIGRIS_TRACE_POOL_FAST,
        tidx, TIGRIS_TRACE_NONE_U16, TIGRIS_TRACE_OFFSET(fast_ptr, mem->fast_base),
        TIGRIS_TRACE_OFFSET(slow_ptr, mem->slow_base) + (uint32_t)h0 * full_row_bytes + src_col_off, tile_bytes, h0, h1, w0, w1);
    return TIGRIS_MEM_OK;
}

tigris_mem_error_t tigris_mem_spill_tile_2d(
    tigris_mem_t *mem, const tigris_plan_t *plan,
    uint16_t tidx, void *slow_base,
    int32_t h0, int32_t h1, int32_t w0, int32_t w1)
{
    if (!mem || !plan || !slow_base) return TIGRIS_MEM_ERR_NULL;
    if (tidx >= mem->num_tensors) return TIGRIS_MEM_ERR_BAD_INDEX;

    const tigris_tensor_t *t = &plan->tensors[tidx];
    const int32_t *shape = tigris_tensor_shape(plan, t);

    /* A rank-3 tensor is the same memory as rank 4 with a single channel:
     * [N, H, W] and [N, H, W, 1] have identical strides. Saying so here is what
     * lets a rank-3 tensor take a rectangle, which a transposed spill needs. */
    if (t->ndim != 3 && t->ndim != 4)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    int32_t N = shape[0];
    int32_t H = shape[1];
    int32_t W = shape[2];
    int32_t C = t->ndim == 4 ? shape[3] : 1;

    if (h0 < 0 || h1 <= h0 || h1 > H || w0 < 0 || w1 <= w0 || w1 > W)
        return TIGRIS_MEM_ERR_BAD_INDEX;

    int32_t tile_h = h1 - h0;
    int32_t tile_w = w1 - w0;
    uint32_t elem_size = t->size_bytes / (uint32_t)(N * H * W * C);
    uint32_t full_row_bytes = (uint32_t)W * (uint32_t)C * elem_size;      /* slow dst stride */
    uint32_t tile_row_bytes = (uint32_t)tile_w * (uint32_t)C * elem_size; /* packed src row */
    uint32_t tile_rows_bytes = (uint32_t)tile_h * tile_row_bytes;

    uint8_t *fast_ptr = (uint8_t *)mem->tensor_ptrs[tidx];
    if (!fast_ptr) return TIGRIS_MEM_ERR_NOT_SET;

    uint8_t *slow_ptr = (uint8_t *)slow_base;
    uint32_t full_batch_bytes = (uint32_t)H * full_row_bytes;
    uint32_t dst_col_off = (uint32_t)w0 * (uint32_t)C * elem_size;

    for (int32_t n = 0; n < N; n++) {
        for (int32_t r = 0; r < tile_h; r++) {
            memcpy(slow_ptr + (uint32_t)n * full_batch_bytes
                             + (uint32_t)(h0 + r) * full_row_bytes
                             + dst_col_off,
                   fast_ptr + (uint32_t)n * tile_rows_bytes + (uint32_t)r * tile_row_bytes,
                   tile_row_bytes);
        }
    }

    /* Restore pointer to slow base */
    mem->tensor_ptrs[tidx] = slow_base;
    if (mem->stats) mem->stats->spills_bytes += (uint32_t)N * tile_rows_bytes;
    TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_SPILL, TIGRIS_TRACE_POOL_SLOW,
        tidx, TIGRIS_TRACE_NONE_U16, TIGRIS_TRACE_OFFSET(slow_ptr, mem->slow_base) + (uint32_t)h0 * full_row_bytes + dst_col_off,
        TIGRIS_TRACE_OFFSET(fast_ptr, mem->fast_base), (uint32_t)N * tile_rows_bytes, h0, h1, w0, w1);
    return TIGRIS_MEM_OK;
}

void tigris_mem_reset_fast(tigris_mem_t *mem)
{
    if (mem) {
        mem->fast_used = mem->fast_reserved;
        TIGRIS_TRACE_EMIT(mem, TIGRIS_TRACE_RESET, TIGRIS_TRACE_POOL_FAST,
            TIGRIS_TRACE_NONE_U16, TIGRIS_TRACE_NONE_U16, mem->fast_used,
            0u, 0u, -1, -1, -1, -1);
    }
}

const char *tigris_mem_error_str(tigris_mem_error_t err)
{
    switch (err) {
        case TIGRIS_MEM_OK:            return "OK";
        case TIGRIS_MEM_ERR_NULL:      return "null pointer argument";
        case TIGRIS_MEM_ERR_OOM:       return "out of memory";
        case TIGRIS_MEM_ERR_BAD_INDEX: return "tensor index out of range";
        case TIGRIS_MEM_ERR_NOT_SET:   return "tensor pointer not set";
        default:                       return "unknown error";
    }
}

uint32_t tigris_weight_decompression_overhead(const tigris_plan_t *plan)
{
    if (!plan || !plan->weight_blocks || plan->num_weight_blocks == 0)
        return 0;

    uint32_t max_required = 0;

    /* A standalone execution group holds one block. This pass is also a
     * conservative fallback for blocks whose stage metadata is unavailable. */
    for (uint16_t i = 0; i < plan->num_weight_blocks; i++) {
        const tigris_weight_block_t *wb = &plan->weight_blocks[i];
        if (wb->compressed_size == 0)
            continue;

        uint32_t aligned;
        if (!align_up_u32(wb->uncompressed_size, &aligned))
            return UINT32_MAX;
        if (aligned > max_required)
            max_required = aligned;
    }

    if (!plan->header || !plan->stages)
        return max_required;

    /* Chain heads decompress the first block for every stage in the chain
     * before executing any tile, so those aligned sizes are simultaneous. */
    for (uint16_t s = 0; s < plan->header->num_stages; s++) {
        const tigris_stage_t *stage = &plan->stages[s];
        if (stage->chain_len < 2 || stage->chain_id != s ||
            stage->chain_len > plan->header->num_stages - s)
            continue;

        uint32_t chain_required = 0;
        for (uint16_t c = 0; c < stage->chain_len; c++) {
            uint16_t stage_idx = (uint16_t)(s + c);
            for (uint16_t i = 0; i < plan->num_weight_blocks; i++) {
                const tigris_weight_block_t *wb = &plan->weight_blocks[i];
                if (wb->stage_idx != stage_idx || wb->compressed_size == 0)
                    continue;

                uint32_t aligned;
                if (!align_up_u32(wb->uncompressed_size, &aligned))
                    return UINT32_MAX;
                chain_required = saturating_add_u32(chain_required, aligned);
                if (chain_required == UINT32_MAX)
                    return UINT32_MAX;
                break;  /* executor uses the first block for a stage */
            }
        }

        if (chain_required > max_required)
            max_required = chain_required;
    }

    return max_required;
}

uint32_t tigris_fast_arena_required(const tigris_plan_t *plan)
{
    if (!plan || !plan->header)
        return UINT32_MAX;

    uint32_t overhead = tigris_weight_decompression_overhead(plan);
    if (overhead == UINT32_MAX)
        return UINT32_MAX;
    uint32_t activations = plan->header->version >= TIGRIS_SCHEMA_VERSION_SCHEDULED_PEAK
        ? plan->scheduled_peak : plan->header->budget;
    return saturating_add_u32(activations, overhead);
}
