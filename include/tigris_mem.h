/**
 * @file tigris_mem.h
 * @brief Memory manager API - arena allocator + tensor pointer table.
 */

#ifndef TIGRIS_MEM_H
#define TIGRIS_MEM_H

#include <stdint.h>
#include <stddef.h>

#ifdef TIGRIS_TRACE
#include "tigris_trace.h"
#endif

#include "tigris.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Error codes */

/** Memory manager error codes. */
typedef enum {
    TIGRIS_MEM_OK           =  0,   /**< Success */
    TIGRIS_MEM_ERR_NULL     = -1,   /**< Null pointer argument */
    TIGRIS_MEM_ERR_OOM      = -2,   /**< Out of memory in arena */
    TIGRIS_MEM_ERR_BAD_INDEX= -3,   /**< Tensor index >= num_tensors */
    TIGRIS_MEM_ERR_NOT_SET  = -4,   /**< Tensor pointer is NULL */
} tigris_mem_error_t;

/* Tile context */

/** Runtime-only per-tile spatial context, active during tiled execution. */
typedef struct {
    uint8_t  active;       /* 0=full tensor, 1=tile active */
    uint8_t  _pad0;
    uint16_t pad_top;      /* effective top padding for this tile */
    uint16_t pad_bottom;   /* effective bottom padding */
    uint16_t _pad1;
    int32_t  in_h;         /* tile input H (with halo) */
    int32_t  out_h;        /* tile output H (core) */
    int32_t  in_w;         /* input W (same as full, for convenience) */
    int32_t  out_w;        /* output W */
    /* New-row offsets for line-buffered chains: a kernel computes exactly
     * out_h output rows, writing them starting at out_row_start in the
     * (possibly larger, persistent) output buffer, and reading input rows
     * starting at in_row_start in the input buffer handed to it. Both
     * default to 0, which reduces every existing full-tile kernel call to
     * today's behavior byte-for-byte. Set by the roll loop to skip
     * recomputing already-rolled overlap rows. */
    int32_t  out_row_start; /* rows already written before this call */
    int32_t  in_row_start;  /* rows already consumed before this call */
    /* Where this tile sits in the whole tensor. A kernel that resamples has
     * to know which output rows it is producing, because the source row is a
     * function of the global index rather than of the position in the tile.
     * Everything that maps rows one to one ignores these, and they are zero
     * on the untiled path, so no existing kernel changes behavior. */
    int32_t  out_row_origin; /* global index of this tile's first output row */
    int32_t  in_row_origin;  /* global index of this tile's first input row */
    /* 2D (HW axis) tile geometry. Consulted only when width_tiled == 1;
     * default to 0 like every other field above, so 1D-height and
     * non-tiled paths stay byte-identical. */
    uint16_t pad_left;      /* effective left padding for this tile */
    uint16_t pad_right;     /* effective right padding for this tile */
    uint8_t  width_tiled;   /* 0=height-only tile, 1=2D (HW) tile active */
    /* Running accumulator for a reduction tiled along its input. A global
     * reduction collapses the axis the output-driven tile loop walks, so the
     * executor walks the input instead and hands the kernel one partial per
     * (batch, channel): int32 for the int8 kernels, float for the float32
     * ones. reduce_first selects initialization over continuation,
     * reduce_last selects writing the output tensor. NULL and zero on every
     * other path, where the kernel reduces the whole tensor as before. */
    void    *reduce_acc;
    uint8_t  reduce_first;
    uint8_t  reduce_last;
    int32_t  reduce_channels;  /* packed channel count, 0 for whole channels */
    int32_t  reduce_positions; /* packed spatial positions, 0 for row bands */
    /* A layout conversion tiled along its output rows. The kernel is handed a
     * packed [N, in_h, in_w] input gathered from a column range and writes a
     * packed [N, out_h, out_w] output, so it walks the tile extents above
     * rather than the tensor's own. Zero on every other path. */
    uint8_t  transposed_tile;
    /* Band geometry: height, matrix rows, leading, batch, time-major batch,
     * trailing, or a stored axis. in_h/out_h hold the band extent. */
    uint8_t  row_tiled;
    /* The batch a banded transpose spans. A transpose the band path accepts
     * swaps two adjacent groups of axes and leaves the rest in order, so the
     * axes ahead of the swapped pair are a batch the band repeats over and the
     * axes behind it are a block that travels with the element. in_h and in_w
     * are the two swapped extents, and these are the batch and the block.
     * Both zero on every other path. */
    int32_t  transpose_outer;
    int32_t  transpose_block;
} tigris_tile_ctx_t;

/* Streamed input */

/**
 * Supplies `rows` rows of the model input, from row `first_row` on, into dst.
 *
 * The rows are packed in the dtype and layout the plan stores,
 * size_bytes / shape[1] bytes each; tigris_input_convert() converts from the
 * dtype the model declares. A run asks for rows in ascending order and for
 * none twice. It leaves out rows that no band reads.
 *
 * @return 0, or any other value to stop the run with TIGRIS_EXEC_ERR_INPUT.
 */
typedef int (*tigris_input_rows_fn)(void *ctx, int32_t first_row, int32_t rows, void *dst);

/* Borrowed slow memory */

/**
 * Bytes of slow memory the kernel of plan->ops[op_index] works in, 0 for none.
 *
 * The executor sets that many bytes of slow memory aside at tigris_mem_t.lent,
 * aligned to 16, while the operator's stage or chain runs. They hold no
 * tensor, and a kernel may leave anything in them.
 */
typedef uint32_t (*tigris_borrow_fn)(const tigris_plan_t *plan, uint16_t op_index);

/* Tensor alignment */

/**
 * Minimum alignment for tensor allocations (bytes, must be power of 2).
 * Auto-detected from target architecture, override with -DTIGRIS_TENSOR_ALIGN=N.
 * Compiled plans size allocations for at most 32 bytes, so an auto-detected
 * value above 32 (SVE) stops the build; an explicit value is not checked here.
 */
#ifndef TIGRIS_TENSOR_ALIGN
  #if defined(__ARM_FEATURE_SVE)
    #define TIGRIS_TENSOR_ALIGN 64   /* SVE (variable-length, 64 safe) */
  #elif defined(__aarch64__)
    #define TIGRIS_TENSOR_ALIGN 16   /* NEON */
  #elif defined(__x86_64__)
    #define TIGRIS_TENSOR_ALIGN 32   /* AVX2 */
  #elif defined(__riscv_vector)
    #define TIGRIS_TENSOR_ALIGN 16   /* RVV */
  #elif defined(__XTENSA__)
    #define TIGRIS_TENSOR_ALIGN 16   /* ESP-NN kernels read and write 16-byte vectors */
  #elif defined(__ARM_NEON)
    #define TIGRIS_TENSOR_ALIGN 16   /* 32-bit ARM with NEON */
  #elif defined(__ARM_FEATURE_DSP)
    #define TIGRIS_TENSOR_ALIGN 16   /* Cortex-M4/M7/M33: CMSIS-NN opt kernels need aligned buffers */
  #else
    #define TIGRIS_TENSOR_ALIGN 4    /* Cortex-M0, 8-bit MCUs, etc. */
  #endif
  #if TIGRIS_TENSOR_ALIGN > 32
    #error "Auto-detected TIGRIS_TENSOR_ALIGN is above 32, the largest alignment compiled plans are sized for; define TIGRIS_TENSOR_ALIGN, for example -DTIGRIS_TENSOR_ALIGN=32"
  #endif
#endif

/* Memory manager state */

/** Memory manager state - dual-arena allocator with tensor pointer table. */
typedef struct {
    void       **tensor_ptrs;       /* [num_tensors] - current data ptr per tensor */
    uint16_t     num_tensors;
    uint8_t     *fast_base;         /* fast arena buffer */
    uint32_t     fast_size;         /* capacity in bytes */
    uint32_t     fast_used;         /* bump offset */
    uint32_t     fast_reserved;    /* bytes reserved at start (survives reset) */
    uint32_t     fast_peak;         /* observed high-water mark for fast_used */
    uint8_t     *slow_base;         /* slow buffer */
    uint32_t     slow_size;         /* capacity in bytes */
    uint32_t     slow_used;         /* bytes its tensors hold */
    uint32_t     slow_next;         /* offset of the next allocation */
    uint32_t     slow_end;          /* end of the free gap slow_next lies in */
    uint32_t     slow_peak;         /* observed high-water mark for slow_used */
    struct tigris_exec_stats *stats; /* active run only; NULL outside execution */
    tigris_input_rows_fn input_rows; /* source of a streamed model input, or NULL */
    void        *input_ctx;
    tigris_borrow_fn borrow;        /* slow memory a kernel works in, or NULL */
    uint8_t     *lent;              /* set aside for the running stage, or NULL */
    uint32_t     lent_size;
#ifdef TIGRIS_TRACE
    tigris_trace_fn trace_fn;
    void *trace_ctx;
    uint16_t trace_stage;
    uint8_t trace_path;
#endif
    tigris_tile_ctx_t tile;         /* per-tile context (active during tiled execution) */
} tigris_mem_t;

/**
 * Record a new fast-arena high-water mark if fast_used grew.
 * Called at every site that increases fast_used (the bump allocator and the
 * executor's direct scratch/weight bumps) so fast_peak is the observed arena
 * high-water mark, not a compile-time estimate. Execution honors serialized
 * stage working sets even when the caller supplies a larger arena.
 */
static inline void tigris_mem_note_fast_peak(tigris_mem_t *mem)
{
    if (mem && mem->fast_used > mem->fast_peak)
        mem->fast_peak = mem->fast_used;
}

#ifdef TIGRIS_TRACE
/* Called synchronously; the event is valid only during the callback. NULL disables it. */
void tigris_mem_set_trace(tigris_mem_t *mem, tigris_trace_fn fn, void *ctx);

/* Shared by the allocator and executor; offsets describe actual transfers. */
void tigris_trace_emit(tigris_mem_t *mem, tigris_trace_kind_t kind, uint8_t pool,
    uint16_t tensor, uint16_t op, uint32_t offset, uint32_t src_offset,
    uint32_t bytes, int32_t row0, int32_t row1, int32_t col0, int32_t col1);
#define TIGRIS_TRACE_OFFSET(ptr, base) \
    ((uint32_t)((uintptr_t)(const void *)(ptr) - (uintptr_t)(const void *)(base)))
#define TIGRIS_TRACE_EMIT(...) tigris_trace_emit(__VA_ARGS__)
#else
#define TIGRIS_TRACE_EMIT(...) ((void)0)
#endif

/* API */

/**
 * Initialize the memory manager. Zeroes all tensor pointers.
 * Aligns the initial bump offset to TIGRIS_TENSOR_ALIGN.
 *
 * @param mem          Memory manager to initialize.
 * @param tensor_ptrs  Caller-owned array of void* (one per tensor).
 * @param num_tensors  Number of tensors in the plan.
 * @param fast_buf     Fast arena buffer (SRAM on embedded targets).
 * @param fast_size    Size of fast_buf in bytes.
 * @param slow_buf     Slow buffer (PSRAM or heap on embedded targets), or NULL
 *                     when slow_size is 0.
 * @param slow_size    Size of slow_buf in bytes.
 * @return TIGRIS_MEM_OK on success, TIGRIS_MEM_ERR_NULL for a null argument,
 *         or TIGRIS_MEM_ERR_OOM if an unaligned buffer is too small to reach
 *         its first aligned allocation address.
 */
tigris_mem_error_t tigris_mem_init(
    tigris_mem_t *mem,
    void **tensor_ptrs, uint16_t num_tensors,
    void *fast_buf, uint32_t fast_size,
    void *slow_buf, uint32_t slow_size);

/**
 * Allocate in the slow buffer's open gap, set tensor_ptrs[tensor_idx].
 *
 * @param mem         Memory manager.
 * @param tensor_idx  Tensor index to allocate for.
 * @param size_bytes  Number of bytes to allocate.
 * @return TIGRIS_MEM_OK, TIGRIS_MEM_ERR_NULL, TIGRIS_MEM_ERR_OOM, or
 *         TIGRIS_MEM_ERR_BAD_INDEX.
 */
tigris_mem_error_t tigris_mem_alloc_slow(
    tigris_mem_t *mem, uint16_t tensor_idx, uint32_t size_bytes);

/**
 * Return a human-readable string for a memory error code.
 *
 * @param err  Memory error code.
 * @return Static string describing the error.
 */
const char *tigris_mem_error_str(tigris_mem_error_t err);

/* Inline helpers */

/**
 * Get the current data pointer for a tensor.
 *
 * @param mem  Memory manager (read-only).
 * @param idx  Tensor index.
 * @return Pointer to tensor data, or NULL if not allocated or index is invalid.
 */
static inline void *tigris_mem_tensor_ptr(const tigris_mem_t *mem, uint16_t idx)
{
    if (!mem || idx >= mem->num_tensors) return NULL;
    return mem->tensor_ptrs[idx];
}

#ifdef __cplusplus
}
#endif

#endif /* TIGRIS_MEM_H */
