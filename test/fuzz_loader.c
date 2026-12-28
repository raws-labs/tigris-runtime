/**
 * @file fuzz_loader.c
 * @brief LibFuzzer entry point: loads a plan and runs it when it is accepted.
 *
 * A plan that loads must be safe to run. Damaged weights and scales may give
 * wrong numbers, so the kernels are built without the checks for signed
 * overflow and float conversions; the loader keeps them.
 */

#define _POSIX_C_SOURCE 200112L /* posix_memalign */

#include "tigris_executor.h"
#include "tigris_iface.h"
#include "tigris_kernels_s8.h"
#include "tigris_loader.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ALIGNMENT 64u
#define SLOW_SIZE 400000u
#define MAX_TENSOR_BYTES 200000u
#define MAX_OPS 40u

/* Every buffer has its own allocation, so that a stray access is seen. */
static void *buffer(size_t size)
{
    void *data = NULL;
    if (posix_memalign(&data, ALIGNMENT, size + 1u) != 0)
        abort();
    memset(data, 1, size);
    return data;
}

/* Small plans only, and no loop: its data may never end it. */
static int runs_quickly(const tigris_plan_t *plan)
{
    uint64_t bytes = 0u;
    for (uint32_t i = 0u; i < plan->header->num_tensors; i++)
        bytes += plan->tensors[i].size_bytes;
    for (uint32_t i = 0u; i < plan->header->num_ops; i++)
        if (plan->ops[i].op_type == TIGRIS_OP_WHILE)
            return 0;
    return bytes <= MAX_TENSOR_BYTES && plan->header->num_ops <= MAX_OPS &&
           plan->header->budget <= MAX_TENSOR_BYTES;
}

static void run(const tigris_plan_t *plan)
{
    static uint8_t workspace[1u << 18];
    const uint16_t tensors = plan->header->num_tensors;
    const uint32_t fast_size = plan->header->budget != 0u ? plan->header->budget : MAX_TENSOR_BYTES;
    uint8_t *fast = (uint8_t *)buffer(fast_size);
    uint8_t *slow = (uint8_t *)buffer(SLOW_SIZE);
    void **pointers = (void **)buffer(tensors * sizeof(*pointers));
    tigris_mem_t mem;

    int ready = tigris_mem_init(&mem, pointers, tensors, fast, fast_size, slow, SLOW_SIZE) == TIGRIS_MEM_OK;
    for (uint8_t i = 0u; i < plan->header->num_model_inputs && ready; i++)
        ready = tigris_input_alloc(plan, &mem, plan->model_inputs[i]) == TIGRIS_OK;
    if (ready)
        (void)tigris_run_with_workspace_buffer(plan, &mem, tigris_dispatch_kernel_s8, NULL, NULL,
                                               workspace, sizeof(workspace));
    free(pointers);
    free(slow);
    free(fast);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    tigris_plan_t plan;

    if (size > UINT32_MAX)
        return 0;

    uint8_t *bytes = (uint8_t *)buffer(size);
    memcpy(bytes, data, size);
    if (tigris_plan_load(bytes, (uint32_t)size, &plan) == TIGRIS_OK && runs_quickly(&plan))
        run(&plan);
    free(bytes);
    return 0;
}
