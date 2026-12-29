#ifndef TIGRIS_HOST_H
#define TIGRIS_HOST_H

#include <stdint.h>

#if defined(_WIN32)
# if defined(TIGRIS_HOST_BUILD)
#  define TIGRIS_HOST_API __declspec(dllexport)
# else
#  define TIGRIS_HOST_API __declspec(dllimport)
# endif
#else
# define TIGRIS_HOST_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tigris_host tigris_host_t;

TIGRIS_HOST_API uint32_t tigris_host_abi(void);
TIGRIS_HOST_API const char *tigris_host_version(void);

/* Calls return NULL on success or a static error string. Creation copies the
 * plan and allocates all storage. A zero slow capacity selects a conservative
 * host allocation; it is not a compiled slow-memory requirement. */
TIGRIS_HOST_API const char *tigris_host_create(
    const void *data, uint32_t size, uint32_t slow_capacity, tigris_host_t **out);
TIGRIS_HOST_API void tigris_host_destroy(tigris_host_t *host);

/* Loads a plan as a target's loader does, without creating a session: NULL
 * when it loads, else the loader's error message. This library is built with
 * every TIGRIS_MAX_* limit at 65535, which no plan exceeds. When required is
 * not NULL, its five entries receive what the plan asks of a target build:
 * tensors, stage inputs, stage outputs, chain stages and spatial operators per
 * chained stage, as TIGRIS_MAX_* values; all zero when the plan is refused. */
TIGRIS_HOST_API const char *tigris_host_check(const void *data, uint32_t size, uint16_t *required);

/* Tensors use stored axis order and declared interface dtype. output is 0 for
 * inputs and 1 for outputs. Invalid queries return zero or NULL. */
TIGRIS_HOST_API uint32_t tigris_host_tensor_count(const tigris_host_t *host, int output);
TIGRIS_HOST_API const char *tigris_host_tensor_name(const tigris_host_t *host, int output, uint32_t index);
TIGRIS_HOST_API uint32_t tigris_host_tensor_bytes(const tigris_host_t *host, int output, uint32_t index);
TIGRIS_HOST_API uint32_t tigris_host_tensor_dtype(const tigris_host_t *host, int output, uint32_t index);
TIGRIS_HOST_API uint32_t tigris_host_tensor_rank(const tigris_host_t *host, int output, uint32_t index);
TIGRIS_HOST_API int32_t tigris_host_tensor_dim(const tigris_host_t *host, int output, uint32_t index, uint32_t axis);

/* Every run resets the arenas. Distinct sessions can execute concurrently;
 * callers must serialize access to a single session. No allocation occurs here. */
TIGRIS_HOST_API const char *tigris_host_run(
    tigris_host_t *host,
    const void *const *inputs, const uint32_t *input_sizes, uint32_t input_count,
    void *const *outputs, const uint32_t *output_sizes, uint32_t output_count);

enum {
    TIGRIS_HOST_FAST_CAPACITY = 0, TIGRIS_HOST_SLOW_CAPACITY = 1,
    TIGRIS_HOST_FAST_PEAK = 2, TIGRIS_HOST_SLOW_PEAK = 3,
    TIGRIS_HOST_WORKSPACE_BYTES = 4,
    TIGRIS_HOST_LOAD_BYTES = 5, TIGRIS_HOST_SPILL_BYTES = 6,
    TIGRIS_HOST_WEIGHT_BYTES = 7, TIGRIS_HOST_COPY_BYTES = 8,
    TIGRIS_HOST_COMPACTIONS = 9, TIGRIS_HOST_TILES = 10,
    TIGRIS_HOST_TENSOR_ALIGN = 11
};
/* Peaks cover execution arenas, not process memory. Metrics 5 to 10 describe
 * the last run. */
TIGRIS_HOST_API uint64_t tigris_host_metric(const tigris_host_t *host, uint32_t metric);
/* With skip nonzero the next runs move every tensor but compute nothing: their
 * metrics and events are those of a full run, their outputs undefined. A plan
 * with control flow still computes, as its values choose what runs. */
TIGRIS_HOST_API void tigris_host_skip_kernels(tigris_host_t *host, int skip);
/* Records the next runs' execution events into a caller-owned array of
 * `capacity` tigris_trace_event_t records (include/tigris_trace.h); NULL or a
 * zero capacity stops recording. A run never writes past `capacity`, and
 * tigris_host_trace_count reports how many events the last run emitted, so a
 * count above the capacity means the array was too small. */
TIGRIS_HOST_API void tigris_host_trace_buffer(tigris_host_t *host, void *events, uint32_t capacity);
TIGRIS_HOST_API uint32_t tigris_host_trace_count(const tigris_host_t *host);

/* Returns every variable a stateful plan keeps to its initial value; NULL on
 * success, else an error message. A stateless plan has nothing to reset. */
TIGRIS_HOST_API const char *tigris_host_reset_state(tigris_host_t *host);

/* Bytes of the variables a stateful plan keeps across runs; 0 for a stateless
 * plan. Saving copies them into a caller-owned buffer of exactly that size and
 * restoring copies them back, so the next run starts from the saved values;
 * both return NULL on success, else an error message. */
TIGRIS_HOST_API uint32_t tigris_host_state_bytes(const tigris_host_t *host);
TIGRIS_HOST_API const char *tigris_host_save_state(const tigris_host_t *host, void *state, uint32_t size);
TIGRIS_HOST_API const char *tigris_host_restore_state(tigris_host_t *host, const void *state, uint32_t size);

#ifdef __cplusplus
}
#endif
#endif
