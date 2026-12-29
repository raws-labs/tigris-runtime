#include "tigris_host.h"

#include <stdlib.h>
#include <string.h>

#include "tigris_executor.h"
#include "tigris_iface.h"
#include "tigris_kernels.h"
#include "tigris_kernels_s8.h"
#include "tigris_loader.h"
#include "tigris_trace.h"

/* Each count a limit applies to is a u16 in the plan, so at 65535 no plan stops at a limit. */
#if TIGRIS_MAX_TENSORS != 65535u || TIGRIS_MAX_STAGE_INPUTS != 65535u || \
    TIGRIS_MAX_STAGE_OUTPUTS != 65535u || TIGRIS_MAX_CHAIN_STAGES != 65535u || \
    TIGRIS_MAX_SUBGRAPHS != 65535u || TIGRIS_MAX_SUBGRAPH_DEPTH != 65535u || \
    TIGRIS_MAX_SPATIAL_OPS_PER_STAGE != 65535u
#error "the host library must be built with every TIGRIS_MAX_* limit at 65535"
#endif

struct tigris_host {
    tigris_plan_t plan;
    tigris_mem_t mem;
    tigris_kernel_fn kernels;      /* of the plan's dtype */
    tigris_kernel_fn dispatch;     /* what runs call: kernels, or no_kernel */
    tigris_exec_stats_t stats;
    void *plan_allocation;
    void *fast_allocation;
    void *slow_allocation;
    void *workspace;
    size_t workspace_size;
    void *state;          /* variables kept across runs, NULL for a stateless plan */
    size_t state_size;
    tigris_trace_event_t *trace;   /* caller-owned event array, NULL when not recording */
    uint32_t trace_capacity;
    uint32_t trace_count;          /* events the last run emitted */
};

static int no_kernel(const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
                     tigris_mem_t *mem, void *user_ctx)
{
    (void)plan; (void)op; (void)op_index; (void)mem; (void)user_ctx;
    return 0;
}

static void record_event(const tigris_trace_event_t *event, void *ctx)
{
    tigris_host_t *host = (tigris_host_t *)ctx;
    if (host->trace_count < host->trace_capacity)
        host->trace[host->trace_count] = *event;
    if (host->trace_count < UINT32_MAX)
        host->trace_count++;
}

static void *allocate_aligned(uint32_t size, void **allocation)
{
    size_t alignment = TIGRIS_TENSOR_ALIGN;
    uintptr_t address;
    if (size == 0u || (uint64_t)size + alignment - 1u > SIZE_MAX)
        return NULL;
    *allocation = malloc((size_t)size + alignment - 1u);
    if (!*allocation)
        return NULL;
    address = (uintptr_t)*allocation;
    return (void *)((address + alignment - 1u) & ~(uintptr_t)(alignment - 1u));
}

uint32_t tigris_host_abi(void) { return 4u; }
const char *tigris_host_version(void) { return TIGRIS_HOST_VERSION; }

void tigris_host_destroy(tigris_host_t *host)
{
    if (host) {
        free(host->workspace);
        free(host->state);
        free(host->mem.tensor_ptrs);
        free(host->slow_allocation);
        free(host->fast_allocation);
        free(host->plan_allocation);
        free(host);
    }
}

const char *tigris_host_create(
    const void *data, uint32_t size, uint32_t slow_capacity, tigris_host_t **out)
{
    tigris_host_t *host;
    uint8_t *plan_data;
    void *fast;
    void *slow;
    void **pointers;
    uint8_t dtype;
    uint32_t fast_capacity;
    uint64_t slow_required = 0;
    tigris_error_t loaded;
    const char *error = "Host allocation failed";
    if (!out)
        return "Missing session destination";
    *out = NULL;
    if (!data || size == 0u)
        return "Missing plan data";
    host = calloc(1, sizeof(*host));
    if (!host)
        return error;
    plan_data = allocate_aligned(size, &host->plan_allocation);
    if (!plan_data)
        goto fail;
    memcpy(plan_data, data, size);
    loaded = tigris_plan_load(plan_data, size, &host->plan);
    if (loaded != TIGRIS_OK) {
        error = tigris_error_str(loaded);
        goto fail;
    }
    if (host->plan.header->num_model_inputs == 0u ||
        host->plan.header->num_model_outputs == 0u ||
        host->plan.header->num_stages == 0u || host->plan.header->budget == 0u) {
        error = "Host execution requires model inputs, outputs, stages, and a fast budget";
        goto fail;
    }
    dtype = tigris_plan_data_dtype(&host->plan);
    if (dtype != TIGRIS_DTYPE_FLOAT32 && dtype != TIGRIS_DTYPE_INT8) {
        error = "Host execution supports float32 and int8 plans";
        goto fail;
    }
    for (uint16_t i = 0; i < host->plan.header->num_tensors; ++i) {
        const tigris_tensor_t *tensor = &host->plan.tensors[i];
        slow_required += (uint64_t)tensor->size_bytes + TIGRIS_TENSOR_ALIGN;
    }
    /* Keep room for live tensors and a second copy during arena movement. */
    slow_required *= 2u;
    if (slow_capacity == 0u) {
        if (slow_required > UINT32_MAX) {
            error = "Host slow capacity exceeds the runtime limit";
            goto fail;
        }
        slow_capacity = (uint32_t)slow_required;
    }
    fast_capacity = tigris_fast_arena_required(&host->plan);
    host->workspace_size = tigris_executor_workspace_required(&host->plan);
    if (fast_capacity == UINT32_MAX || host->workspace_size == 0u) {
        error = "Unrepresentable host memory requirements";
        goto fail;
    }
    fast = allocate_aligned(fast_capacity, &host->fast_allocation);
    slow = allocate_aligned(slow_capacity, &host->slow_allocation);
    host->workspace = malloc(host->workspace_size);
    pointers = calloc(host->plan.header->num_tensors, sizeof(*pointers));
    host->mem.tensor_ptrs = pointers;
    if (!fast || !slow || !host->workspace || !pointers)
        goto fail;
    if (tigris_mem_init(&host->mem, pointers, host->plan.header->num_tensors,
                        fast, fast_capacity, slow, slow_capacity) != TIGRIS_MEM_OK) {
        error = "Host arena initialization failed";
        goto fail;
    }
    host->state_size = tigris_state_required(&host->plan);
    if (host->state_size > 0u) {
        host->state = malloc(host->state_size);
        if (!host->state ||
            tigris_state_init(&host->plan, host->state, host->state_size) != TIGRIS_EXEC_OK) {
            error = "Host state initialization failed";
            goto fail;
        }
    }
    host->kernels = dtype == TIGRIS_DTYPE_FLOAT32 ? tigris_dispatch_kernel : tigris_dispatch_kernel_s8;
    host->dispatch = host->kernels;
    *out = host;
    return NULL;
fail:
    tigris_host_destroy(host);
    return error;
}

const char *tigris_host_check(const void *data, uint32_t size, uint16_t *required)
{
    tigris_plan_t plan;
    tigris_plan_limits_t needs;
    void *allocation = NULL;
    uint8_t *plan_data;
    tigris_error_t loaded;
    if (required)
        memset(required, 0, 5u * sizeof(*required));
    if (!data || size == 0u)
        return "Missing plan data";
    plan_data = allocate_aligned(size, &allocation);
    if (!plan_data)
        return "Host allocation failed";
    memcpy(plan_data, data, size);
    loaded = tigris_plan_load_ex(plan_data, size, &plan, &needs);
    free(allocation);
    if (loaded != TIGRIS_OK)
        return tigris_error_str(loaded);
    if (required) {
        required[0] = needs.tensors;
        required[1] = needs.stage_inputs;
        required[2] = needs.stage_outputs;
        required[3] = needs.chain_stages;
        required[4] = needs.spatial_ops_per_stage;
    }
    return NULL;
}

uint32_t tigris_host_tensor_count(const tigris_host_t *host, int output)
{
    if (!host || (output != 0 && output != 1))
        return 0u;
    return output ? host->plan.header->num_model_outputs : host->plan.header->num_model_inputs;
}

static const tigris_tensor_t *tensor_at(const tigris_host_t *host, int output, uint32_t index)
{
    uint16_t id;
    if (index >= tigris_host_tensor_count(host, output))
        return NULL;
    id = output ? host->plan.model_outputs[index] : host->plan.model_inputs[index];
    return &host->plan.tensors[id];
}

const char *tigris_host_tensor_name(const tigris_host_t *host, int output, uint32_t index)
{
    const tigris_tensor_t *tensor = tensor_at(host, output, index);
    return tensor ? tigris_tensor_name(&host->plan, tensor) : NULL;
}

uint32_t tigris_host_tensor_bytes(const tigris_host_t *host, int output, uint32_t index)
{
    if (!tensor_at(host, output, index))
        return 0u;
    return tigris_iface_bytes(&host->plan, output ? host->plan.model_outputs[index] : host->plan.model_inputs[index]);
}

uint32_t tigris_host_tensor_dtype(const tigris_host_t *host, int output, uint32_t index)
{
    const tigris_tensor_t *tensor = tensor_at(host, output, index);
    return tensor ? tigris_tensor_declared_dtype(tensor) : 0u;
}

uint32_t tigris_host_tensor_rank(const tigris_host_t *host, int output, uint32_t index)
{
    const tigris_tensor_t *tensor = tensor_at(host, output, index);
    return tensor ? tensor->ndim : 0u;
}

int32_t tigris_host_tensor_dim(const tigris_host_t *host, int output, uint32_t index, uint32_t axis)
{
    const tigris_tensor_t *tensor = tensor_at(host, output, index);
    return tensor && axis < tensor->ndim ? tigris_tensor_shape(&host->plan, tensor)[axis] : 0;
}

/* The rows of a streamed input, from the caller's whole array. */
typedef struct {
    const tigris_plan_t *plan;
    const uint8_t *data;
} row_source_t;

static int read_rows(void *ctx, int32_t first_row, int32_t rows, void *dst)
{
    const row_source_t *source = (const row_source_t *)ctx;
    const uint16_t index = source->plan->model_inputs[0];
    const tigris_tensor_t *tensor = &source->plan->tensors[index];
    const uint32_t extent = (uint32_t)tigris_tensor_shape(source->plan, tensor)[1];
    const uint32_t row_bytes = tigris_iface_bytes(source->plan, index) / extent;
    const uint32_t row_elements = tensor->size_bytes / tigris_dtype_size(tensor->dtype) / extent;
    return tigris_input_convert(source->plan, index, source->data + (size_t)first_row * row_bytes,
                                (uint32_t)rows * row_elements, dst) != TIGRIS_OK;
}

const char *tigris_host_run(
    tigris_host_t *host,
    const void *const *inputs, const uint32_t *input_sizes, uint32_t input_count,
    void *const *outputs, const uint32_t *output_sizes, uint32_t output_count)
{
    tigris_exec_error_t executed;
    if (!host || !inputs || !input_sizes || !outputs || !output_sizes)
        return "Missing session or tensor buffers";
    if (input_count != tigris_host_tensor_count(host, 0) ||
        output_count != tigris_host_tensor_count(host, 1))
        return "Tensor count does not match model interface";
    for (uint32_t i = 0; i < input_count; ++i)
        if (!inputs[i] || input_sizes[i] != tigris_host_tensor_bytes(host, 0, i))
            return "Input byte count does not match model interface";
    for (uint32_t i = 0; i < output_count; ++i)
        if (!outputs[i] || output_sizes[i] != tigris_host_tensor_bytes(host, 1, i))
            return "Output byte count does not match model interface";
    memset(&host->stats, 0, sizeof(host->stats));
    if (tigris_mem_init(&host->mem, host->mem.tensor_ptrs, host->plan.header->num_tensors,
                       host->mem.fast_base, host->mem.fast_size,
                       host->mem.slow_base, host->mem.slow_size) != TIGRIS_MEM_OK)
        return "Host arena reset failed";
    host->trace_count = 0u;
    tigris_mem_set_trace(&host->mem, host->trace ? record_event : NULL, host);
    row_source_t source = {&host->plan, (const uint8_t *)inputs[0]};
    const int streams = tigris_plan_streams_input(&host->plan);
    if (streams)
        tigris_input_stream(&host->mem, read_rows, &source);
    for (uint32_t i = 0; i < input_count && !streams; ++i) {
        uint16_t index = host->plan.model_inputs[i];
        tigris_error_t written =
            tigris_input_write(&host->plan, &host->mem, index, inputs[i], input_sizes[i]);
        if (written != TIGRIS_OK)
            return tigris_error_str(written);
    }
    executed = tigris_run_with_state(&host->plan, &host->mem, host->dispatch, NULL, &host->stats,
                                     host->workspace, host->workspace_size,
                                     host->state, host->state_size);
    tigris_input_stream(&host->mem, NULL, NULL);
    if (executed != TIGRIS_EXEC_OK)
        return tigris_exec_error_str(executed);
    for (uint32_t i = 0; i < output_count; ++i) {
        tigris_error_t read = tigris_output_read(&host->plan, &host->mem,
                                               host->plan.model_outputs[i], outputs[i], output_sizes[i]);
        if (read != TIGRIS_OK)
            return tigris_error_str(read);
    }
    return NULL;
}

const char *tigris_host_reset_state(tigris_host_t *host)
{
    if (!host)
        return "Missing session";
    if (tigris_state_init(&host->plan, host->state, host->state_size) != TIGRIS_EXEC_OK)
        return "Host state reset failed";
    return NULL;
}

uint32_t tigris_host_state_bytes(const tigris_host_t *host)
{
    return host ? (uint32_t)host->state_size : 0u;
}

static const char *check_state_buffer(const tigris_host_t *host, const void *state, uint32_t size)
{
    if (!host)
        return "Missing session";
    if (size != host->state_size)
        return "State byte count does not match the plan";
    if (size != 0u && !state)
        return "Missing state buffer";
    return NULL;
}

const char *tigris_host_save_state(const tigris_host_t *host, void *state, uint32_t size)
{
    const char *error = check_state_buffer(host, state, size);
    if (!error && size != 0u)
        memcpy(state, host->state, size);
    return error;
}

const char *tigris_host_restore_state(tigris_host_t *host, const void *state, uint32_t size)
{
    const char *error = check_state_buffer(host, state, size);
    if (!error && size != 0u)
        memcpy(host->state, state, size);
    return error;
}

uint64_t tigris_host_metric(const tigris_host_t *host, uint32_t metric)
{
    if (!host)
        return 0u;
    switch (metric) {
    case TIGRIS_HOST_FAST_CAPACITY: return host->mem.fast_size;
    case TIGRIS_HOST_SLOW_CAPACITY: return host->mem.slow_size;
    case TIGRIS_HOST_FAST_PEAK: return host->mem.fast_peak;
    case TIGRIS_HOST_SLOW_PEAK: return host->stats.slow_peak;
    case TIGRIS_HOST_WORKSPACE_BYTES: return host->workspace_size;
    case TIGRIS_HOST_LOAD_BYTES: return host->stats.loads_bytes;
    case TIGRIS_HOST_SPILL_BYTES: return host->stats.spills_bytes;
    case TIGRIS_HOST_WEIGHT_BYTES: return host->stats.weight_bytes;
    case TIGRIS_HOST_COPY_BYTES: return host->stats.copy_bytes;
    case TIGRIS_HOST_COMPACTIONS: return host->stats.compactions;
    case TIGRIS_HOST_TILES: return host->stats.total_tiles;
    case TIGRIS_HOST_TENSOR_ALIGN: return TIGRIS_TENSOR_ALIGN;
    default: return 0u;
    }
}

void tigris_host_skip_kernels(tigris_host_t *host, int skip)
{
    if (host)
        host->dispatch = skip && host->plan.num_subgraphs == 0u ? no_kernel : host->kernels;
}

void tigris_host_trace_buffer(tigris_host_t *host, void *events, uint32_t capacity)
{
    if (!host)
        return;
    host->trace = capacity ? (tigris_trace_event_t *)events : NULL;
    host->trace_capacity = host->trace ? capacity : 0u;
}

uint32_t tigris_host_trace_count(const tigris_host_t *host)
{
    return host ? host->trace_count : 0u;
}
