/**
 * @file test_executor.c
 * @brief Native POSIX tests for the memory manager and stage executor.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tigris.h"
#include "tigris_loader.h"
#include "tigris_mem.h"
#include "tigris_mem_internal.h"
#include "tigris_executor.h"
#include "tigris_iface.h"
#include "tigris_kernels.h"
#include "tigris_kernels_s8.h"
#include "tigris_accel_policy.h"
#include "test_harness.h"

/* Alignment helper */

#define ALIGN_UP(x) (((x) + (TIGRIS_TENSOR_ALIGN - 1u)) & ~(TIGRIS_TENSOR_ALIGN - 1u))

#include "trace_assert.h"
#include "plan_fixture.h"

/* Memory manager tests (no fixtures needed) */

static void test_mem_init(void)
{
    printf("  test_mem_init...\n");
    tigris_mem_t mem;
    void *ptrs[4];
    /* Use aligned buffers so initial offset is 0 */
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];

    tigris_mem_error_t err = tigris_mem_init(&mem, ptrs, 4, fast, 256, slow, 256);
    TEST_ASSERT_EQ(err, TIGRIS_MEM_OK, "init ok");
    TEST_ASSERT_EQ(mem.num_tensors, 4, "num_tensors");
    TEST_ASSERT_EQ(mem.fast_used, 0, "fast_used=0");
    TEST_ASSERT_EQ(mem.slow_used, 0, "slow_used=0");
    for (int i = 0; i < 4; i++) {
        TEST_ASSERT(ptrs[i] == NULL, "ptrs zeroed");
    }
}

static void test_mem_init_null(void)
{
    printf("  test_mem_init_null...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t buf[64];

    TEST_ASSERT_EQ(tigris_mem_init(NULL, ptrs, 2, buf, 64, buf, 64),
                   TIGRIS_MEM_ERR_NULL, "null mem");
    TEST_ASSERT_EQ(tigris_mem_init(&mem, NULL, 2, buf, 64, buf, 64),
                   TIGRIS_MEM_ERR_NULL, "null ptrs");
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 2, NULL, 64, buf, 64),
                   TIGRIS_MEM_ERR_NULL, "null fast");
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 2, buf, 64, NULL, 64),
                   TIGRIS_MEM_ERR_NULL, "null slow");
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 2, buf, 64, NULL, 0),
                   TIGRIS_MEM_OK, "no slow buffer of no size");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, 1), TIGRIS_MEM_ERR_OOM,
                   "no slow buffer holds nothing");
}

static void test_mem_init_unalignable_buffer(void)
{
    printf("  test_mem_init_unalignable_buffer...\n");
    tigris_mem_t mem;
    void *ptrs[1];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[TIGRIS_TENSOR_ALIGN + 1];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[TIGRIS_TENSOR_ALIGN + 1];

#if TIGRIS_TENSOR_ALIGN > 1
    TEST_ASSERT_EQ(
        tigris_mem_init(&mem, ptrs, 1, fast + 1, 1, slow, sizeof(slow)),
        TIGRIS_MEM_ERR_OOM, "fast buffer cannot reach alignment");
    TEST_ASSERT_EQ(
        tigris_mem_init(&mem, ptrs, 1, fast, sizeof(fast), slow + 1, 1),
        TIGRIS_MEM_ERR_OOM, "slow buffer cannot reach alignment");
#else
    TEST_ASSERT_EQ(
        tigris_mem_init(&mem, ptrs, 1, fast + 1, 1, slow, sizeof(slow)),
        TIGRIS_MEM_OK, "alignment-one fast buffer remains usable");
    TEST_ASSERT_EQ(
        tigris_mem_init(&mem, ptrs, 1, fast, sizeof(fast), slow + 1, 1),
        TIGRIS_MEM_OK, "alignment-one slow buffer remains usable");
#endif
}

static void test_mem_alloc_null(void)
{
    printf("  test_mem_alloc_null...\n");
    tigris_mem_t invalid;
    memset(&invalid, 0, sizeof(invalid));
    invalid.num_tensors = 1;

    TEST_ASSERT_EQ(tigris_mem_alloc_fast(NULL, 0, 1), TIGRIS_MEM_ERR_NULL,
                   "fast null mem");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(NULL, 0, 1), TIGRIS_MEM_ERR_NULL,
                   "slow null mem");
    TEST_ASSERT_EQ(tigris_mem_alloc_fast(&invalid, 0, 1), TIGRIS_MEM_ERR_NULL,
                   "fast uninitialised arenas");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&invalid, 0, 1), TIGRIS_MEM_ERR_NULL,
                   "slow uninitialised arenas");
}

static void test_mem_alloc_fast(void)
{
    printf("  test_mem_alloc_fast...\n");
    tigris_mem_t mem;
    void *ptrs[4];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_init(&mem, ptrs, 4, fast, 256, slow, 256);

    tigris_mem_error_t err = tigris_mem_alloc_fast(&mem, 0, 64);
    TEST_ASSERT_EQ(err, TIGRIS_MEM_OK, "alloc ok");
    TEST_ASSERT(ptrs[0] == fast, "ptr points to fast base");
    TEST_ASSERT_EQ(mem.fast_used, ALIGN_UP(64), "fast_used after 64B alloc");

    err = tigris_mem_alloc_fast(&mem, 1, 32);
    TEST_ASSERT_EQ(err, TIGRIS_MEM_OK, "second alloc ok");
    TEST_ASSERT(ptrs[1] == fast + ALIGN_UP(64), "ptr points to fast+aligned(64)");
    TEST_ASSERT_EQ(mem.fast_used, ALIGN_UP(64) + ALIGN_UP(32), "fast_used after 64+32B allocs");
}

static void test_mem_alloc_fast_oom(void)
{
    printf("  test_mem_alloc_fast_oom...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[64];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[64];
    tigris_mem_init(&mem, ptrs, 2, fast, 64, slow, 64);

    TEST_ASSERT_EQ(tigris_mem_alloc_fast(&mem, 0, 65), TIGRIS_MEM_ERR_OOM, "oom");
}

static void test_mem_alloc_slow(void)
{
    printf("  test_mem_alloc_slow...\n");
    tigris_mem_t mem;
    void *ptrs[4];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_init(&mem, ptrs, 4, fast, 256, slow, 256);

    tigris_mem_error_t err = tigris_mem_alloc_slow(&mem, 2, 100);
    TEST_ASSERT_EQ(err, TIGRIS_MEM_OK, "alloc ok");
    TEST_ASSERT(ptrs[2] == slow, "ptr points to slow base");
    TEST_ASSERT_EQ(mem.slow_used, ALIGN_UP(100), "slow_used after 100B alloc");
}

static void test_mem_alloc_slow_oom(void)
{
    printf("  test_mem_alloc_slow_oom...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[64];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[64];
    tigris_mem_init(&mem, ptrs, 2, fast, 64, slow, 64);

    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, 65), TIGRIS_MEM_ERR_OOM, "oom");
}

static void test_mem_alloc_alignment_overflow(void)
{
    printf("  test_mem_alloc_alignment_overflow...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[64];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[64];
    tigris_mem_init(&mem, ptrs, 2, fast, sizeof(fast), slow, sizeof(slow));

    TEST_ASSERT_EQ(tigris_mem_alloc_fast(&mem, 0, UINT32_MAX),
                   TIGRIS_MEM_ERR_OOM, "fast alignment overflow");
    TEST_ASSERT_EQ(mem.fast_used, 0, "fast offset unchanged after overflow");
    TEST_ASSERT(ptrs[0] == NULL, "fast pointer unchanged after overflow");

    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 1, UINT32_MAX),
                   TIGRIS_MEM_ERR_OOM, "slow alignment overflow");
    TEST_ASSERT_EQ(mem.slow_used, 0, "slow offset unchanged after overflow");
    TEST_ASSERT(ptrs[1] == NULL, "slow pointer unchanged after overflow");
}

static void test_mem_bad_index(void)
{
    printf("  test_mem_bad_index...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[64];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[64];
    tigris_mem_init(&mem, ptrs, 2, fast, 64, slow, 64);

    TEST_ASSERT_EQ(tigris_mem_alloc_fast(&mem, 2, 8), TIGRIS_MEM_ERR_BAD_INDEX,
                   "fast bad idx");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 99, 8), TIGRIS_MEM_ERR_BAD_INDEX,
                   "slow bad idx");
    TEST_ASSERT_EQ(tigris_mem_load(&mem, 5, 8), TIGRIS_MEM_ERR_BAD_INDEX,
                   "load bad idx");
    TEST_ASSERT_EQ(tigris_mem_spill(&mem, 5, 8), TIGRIS_MEM_ERR_BAD_INDEX,
                   "spill bad idx");
}

static void test_mem_reset(void)
{
    printf("  test_mem_reset...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[128];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[128];
    tigris_mem_init(&mem, ptrs, 2, fast, 128, slow, 128);

    tigris_mem_alloc_fast(&mem, 0, 64);
    TEST_ASSERT_EQ(mem.fast_used, 64, "used before reset");

    tigris_mem_reset_fast(&mem);
    TEST_ASSERT_EQ(mem.fast_used, 0, "used after reset");
    /* tensor_ptrs are NOT reset - that's the caller's responsibility */
}

static void test_mem_load(void)
{
    printf("  test_mem_load...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_init(&mem, ptrs, 2, fast, 256, slow, 256);

    /* Alloc in slow and write test data */
    tigris_mem_alloc_slow(&mem, 0, 16);
    memset(ptrs[0], 0xAB, 16);

    /* Load: should copy slow -> fast */
    tigris_mem_error_t err = tigris_mem_load(&mem, 0, 16);
    TEST_ASSERT_EQ(err, TIGRIS_MEM_OK, "load ok");
    TEST_ASSERT(ptrs[0] >= (void *)fast && ptrs[0] < (void *)(fast + 256),
                "ptr now in fast");

    /* Verify data was copied */
    uint8_t *data = (uint8_t *)ptrs[0];
    int match = 1;
    for (int i = 0; i < 16; i++) {
        if (data[i] != 0xAB) { match = 0; break; }
    }
    TEST_ASSERT(match, "data matches after load");
}

static void test_mem_load_not_set(void)
{
    printf("  test_mem_load_not_set...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[64];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[64];
    tigris_mem_init(&mem, ptrs, 2, fast, 64, slow, 64);

    TEST_ASSERT_EQ(tigris_mem_load(&mem, 0, 16), TIGRIS_MEM_ERR_NOT_SET,
                   "load null src");
}

static void test_mem_spill(void)
{
    printf("  test_mem_spill...\n");
    tigris_mem_t mem;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_init(&mem, ptrs, 2, fast, 256, slow, 256);

    /* Alloc in fast and write test data */
    tigris_mem_alloc_fast(&mem, 1, 32);
    memset(ptrs[1], 0xCD, 32);

    /* Spill: should copy fast -> slow */
    tigris_mem_error_t err = tigris_mem_spill(&mem, 1, 32);
    TEST_ASSERT_EQ(err, TIGRIS_MEM_OK, "spill ok");
    TEST_ASSERT(ptrs[1] >= (void *)slow && ptrs[1] < (void *)(slow + 256),
                "ptr now in slow");

    /* Verify data was copied */
    uint8_t *data = (uint8_t *)ptrs[1];
    int match = 1;
    for (int i = 0; i < 32; i++) {
        if (data[i] != 0xCD) { match = 0; break; }
    }
    TEST_ASSERT(match, "data matches after spill");
}

static void test_mem_alignment(void)
{
    printf("  test_mem_alignment...\n");
    tigris_mem_t mem;
    void *ptrs[4];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_init(&mem, ptrs, 4, fast, 256, slow, 256);

    /* Alloc odd sizes - pointers should be TIGRIS_TENSOR_ALIGN-byte aligned */
    tigris_mem_alloc_fast(&mem, 0, 1);
    TEST_ASSERT_EQ(mem.fast_used, ALIGN_UP(1), "1 byte aligned up");

    tigris_mem_alloc_fast(&mem, 1, 7);
    TEST_ASSERT_EQ(mem.fast_used, ALIGN_UP(1) + ALIGN_UP(7), "1+7 bytes aligned up");

    tigris_mem_alloc_slow(&mem, 2, 3);
    TEST_ASSERT_EQ(mem.slow_used, ALIGN_UP(3), "3 bytes aligned up");

    tigris_mem_alloc_slow(&mem, 3, 13);
    TEST_ASSERT_EQ(mem.slow_used, ALIGN_UP(3) + ALIGN_UP(13), "3+13 bytes aligned up");

    /* All pointers are TIGRIS_TENSOR_ALIGN-byte aligned */
    for (int i = 0; i < 4; i++) {
        TEST_ASSERT(((uintptr_t)ptrs[i] % TIGRIS_TENSOR_ALIGN) == 0, "pointer aligned");
    }
}

static void test_mem_error_strings(void)
{
    printf("  test_mem_error_strings...\n");
    TEST_ASSERT(strlen(tigris_mem_error_str(TIGRIS_MEM_OK)) > 0, "OK string");
    TEST_ASSERT(strlen(tigris_mem_error_str(TIGRIS_MEM_ERR_OOM)) > 0, "OOM string");
    TEST_ASSERT(strlen(tigris_mem_error_str(TIGRIS_MEM_ERR_NOT_SET)) > 0, "NOT_SET string");
    TEST_ASSERT(strlen(tigris_mem_error_str((tigris_mem_error_t)999)) > 0, "unknown string");
}

/* Executor tests */

/* Kernel for calls that are rejected before any dispatch. */
static int stub_kernel(
    const tigris_plan_t *plan,
    const tigris_op_t   *op,
    uint16_t             op_index,
    tigris_mem_t        *mem,
    void                *user_ctx)
{
    (void)plan;
    (void)op;
    (void)op_index;
    (void)mem;
    (void)user_ctx;
    return 0;
}

static void test_exec_null_args(void)
{
    printf("  test_exec_null_args...\n");
    tigris_plan_t plan;
    tigris_mem_t mem;
    memset(&plan, 0, sizeof(plan));
    memset(&mem, 0, sizeof(mem));

    TEST_ASSERT_EQ(tigris_run(NULL, &mem, stub_kernel, NULL, NULL),
                   TIGRIS_EXEC_ERR_NULL, "null plan");
    TEST_ASSERT_EQ(tigris_run(&plan, NULL, stub_kernel, NULL, NULL),
                   TIGRIS_EXEC_ERR_NULL, "null mem");
    TEST_ASSERT_EQ(tigris_run(&plan, &mem, NULL, NULL, NULL),
                   TIGRIS_EXEC_ERR_NULL, "null kernel");
    tigris_exec_stats_t stats;
    memset(&stats, 0xff, sizeof(stats));
    TEST_ASSERT_EQ(tigris_run(NULL, &mem, stub_kernel, NULL, &stats),
                   TIGRIS_EXEC_ERR_NULL, "null plan with stats");
    TEST_ASSERT(stats.stages_normal == 0u && stats.loads_bytes == 0u && stats.copy_bytes == 0u,
                "stats zeroed for a run refused on its arguments");
    TEST_ASSERT_EQ(tigris_run_with_workspace(
                       &plan, &mem, stub_kernel, NULL, NULL, NULL),
                   TIGRIS_EXEC_ERR_WORKSPACE, "null explicit workspace");
    memset(&stats, 0xff, sizeof(stats));
    TEST_ASSERT_EQ(tigris_run_with_workspace(
                       &plan, &mem, stub_kernel, NULL, &stats, NULL),
                   TIGRIS_EXEC_ERR_WORKSPACE, "null explicit workspace with stats");
    TEST_ASSERT(stats.stages_normal == 0u && stats.loads_bytes == 0u && stats.copy_bytes == 0u,
                "stats zeroed for a run without a workspace");
}

static void test_exec_workspace_contract(void)
{
    printf("  test_exec_workspace_contract...\n");
    tigris_executor_workspace_t workspace;
    tigris_plan_t empty_plan;
    memset(&empty_plan, 0, sizeof(empty_plan));

    TEST_ASSERT_EQ(tigris_executor_workspace_size(), sizeof(workspace),
                   "workspace query matches public type");
    TEST_ASSERT(sizeof(workspace) == TIGRIS_EXECUTOR_WORKSPACE_BYTES,
                "workspace has configured byte size");
    TEST_ASSERT(((uintptr_t)&workspace % __alignof__(void *)) == 0,
                "workspace is pointer aligned");
    TEST_ASSERT_EQ(tigris_executor_workspace_required(NULL), 0,
                   "null plan has no workspace requirement");
    TEST_ASSERT_EQ(tigris_executor_workspace_required(&empty_plan), 0,
                   "incomplete plan has no workspace requirement");
    TEST_ASSERT(strlen(tigris_exec_error_str(TIGRIS_EXEC_ERR_WORKSPACE)) > 0,
                "workspace error string");
}

static void test_exec_workspace_chain_sizing(void)
{
    printf("  test_exec_workspace_chain_sizing...\n");
    tigris_file_header_t header;
    tigris_op_t ops[3];
    tigris_stage_t stages[2];
    tigris_plan_t plan;
    const uint16_t indices[] = {
        0, 1,       /* stage 0 ops */
        0, 1,       /* stage 0 inputs */
        2,          /* stage 0 output */
        2,          /* stage 1 op */
        2,          /* stage 1 input */
        2, 3, 4,    /* stage 1 outputs */
    };

    memset(&header, 0, sizeof(header));
    memset(ops, 0, sizeof(ops));
    memset(stages, 0, sizeof(stages));
    memset(&plan, 0, sizeof(plan));
    header.num_tensors = 5;
    header.num_ops = 3;
    header.num_stages = 2;
    ops[0].op_type = TIGRIS_OP_CONV;
    ops[1].op_type = TIGRIS_OP_AVG_POOL;
    ops[2].op_type = TIGRIS_OP_CONV;
    stages[0].ops_off = 0;
    stages[0].ops_count = 2;
    stages[0].inputs_off = 2;
    stages[0].inputs_count = 2;
    stages[0].outputs_off = 4;
    stages[0].outputs_count = 1;
    stages[0].chain_id = 0;
    stages[0].chain_len = 2;
    stages[1].ops_off = 5;
    stages[1].ops_count = 1;
    stages[1].inputs_off = 6;
    stages[1].inputs_count = 1;
    stages[1].outputs_off = 7;
    stages[1].outputs_count = 3;
    stages[1].chain_id = 0;
    stages[1].chain_len = 2;
    plan.header = &header;
    plan.ops = ops;
    plan.stages = stages;
    plan.index_pool = indices;

    /* Two spatial operators in the first stage and one in the second: three
     * entries, not the longest stage's two for each chain stage. */
    TEST_ASSERT_EQ(
        tigris_executor_workspace_required(&plan),
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(5, 2, 3, 2, 3, 0),
        "query includes pool in actual chain spatial capacity");

    stages[0]._reserved1 = TIGRIS_STAGE_FLAG_LINE_BUFFERED;
    TEST_ASSERT_EQ(
        tigris_executor_workspace_required(&plan),
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(5, 2, 3, 2, 3, 0),
        "line-buffered flag on head stage does not change workspace sizing");
}

/** Helper: compute sum of all non-constant tensor sizes for slow buffer sizing. */
static uint32_t total_tensor_bytes(const tigris_plan_t *plan)
{
    uint32_t total = 0;
    for (uint16_t i = 0; i < plan->header->num_tensors; i++) {
        if (!(plan->tensors[i].flags & TIGRIS_TENSOR_CONSTANT))
            total += plan->tensors[i].size_bytes;
    }
    return total;
}

/*
 * A minimal 2-stage streaming chain plan: AveragePool 3x3 stride 2 into
 * MaxPool 3x3 stride 2, float32, input [1,1,64,64]. Compiled with the
 * sibling compiler (feature/linebuffer-chains) at a 4K budget, which is
 * small enough that detect_and_solve_chains() forms a real recomputing
 * chain and sets STAGE_FLAG_LINE_BUFFERED on the head stage (stage 0).
 * Used to exercise exec_chain_tiled's real execution path, not just
 * workspace sizing. Regenerate with (from ../tigris, same branch):
 *
 *   python3 -c "
 *   import sys; sys.path.insert(0, 'scripts')
 *   from contract_cases.chains import _tiled_pool_chain_case
 *   from tigris.pipeline import plan_model
 *   from tigris.emitters.binary.writer import emit_binary
 *   import tempfile, onnx, os
 *   case = _tiled_pool_chain_case()
 *   with tempfile.TemporaryDirectory() as d:
 *       p = os.path.join(d, 'm.onnx')
 *       onnx.save(case.compile_model, p)
 *       ag = plan_model(p, (case.mem_budget,))
 *       emit_binary(ag, 'pool_chain.tgrs')
 *   "
 */
static const uint8_t k_line_buffered_chain_plan[] = {
    0x54, 0x47, 0x52, 0x53, 0x05, 0x00, 0x00, 0x00, 0xaf, 0x01, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x10, 0x00, 0x00, 0x00, 0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0xa0, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0xf0, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x30, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x30, 0x01, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x50, 0x01, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00,
    0x00, 0x00, 0x04, 0x01, 0x02, 0xff, 0xff, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x04, 0x00, 0x00, 0x04, 0x00, 0x04, 0x01, 0x04, 0xff, 0xff, 0x00,
    0x0f, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x08, 0x00, 0x04, 0x01,
    0x00, 0xff, 0xff, 0x00, 0x17, 0x00, 0x00, 0x00, 0x06, 0x01, 0x01, 0x00,
    0x02, 0x00, 0x03, 0x00, 0x03, 0x03, 0x02, 0x02, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0xff, 0xff,
    0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x25, 0x00, 0x00, 0x00, 0x05, 0x01,
    0x01, 0x01, 0x04, 0x00, 0x05, 0x00, 0x03, 0x03, 0x02, 0x02, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0xff, 0xff, 0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x50, 0x00, 0x00, 0x06, 0x00, 0x01, 0x00, 0x07, 0x00, 0x01, 0x00,
    0x08, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x02, 0x00, 0x01, 0x00, 0x00, 0x14, 0x00, 0x00, 0x09, 0x00, 0x01, 0x00,
    0x0a, 0x00, 0x01, 0x00, 0x0b, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00,
    0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x20, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x6d, 0x00, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x00, 0x6f, 0x75, 0x74, 0x70,
    0x75, 0x74, 0x00, 0x61, 0x76, 0x65, 0x72, 0x61, 0x67, 0x65, 0x00, 0x41,
    0x76, 0x65, 0x72, 0x61, 0x67, 0x65, 0x50, 0x6f, 0x6f, 0x6c, 0x5f, 0x30,
    0x00, 0x4d, 0x61, 0x78, 0x50, 0x6f, 0x6f, 0x6c, 0x5f, 0x31, 0x00,
};

/**
 * Run a loaded plan to completion with the real float32 reference kernels,
 * filling model inputs with a deterministic non-constant pattern, and
 * return a newly malloc'd copy of the concatenated model-output bytes
 * (caller frees). On any failure, records a failed assertion and returns
 * NULL with *out_len set to 0.
 */
static uint8_t *run_plan_capture_output(const tigris_plan_t *plan, uint32_t *out_len,
                                        tigris_kernel_fn kernel)
{
    *out_len = 0;

    uint16_t nt = plan->header->num_tensors;
    void **ptrs = (void **)calloc(nt, sizeof(void *));

    uint32_t fast_size = plan->header->budget;
    fast_size += tigris_weight_decompression_overhead(plan);
    uint8_t *fast_buf = (uint8_t *)malloc(fast_size);

    uint32_t slow_size = total_tensor_bytes(plan) * 2;
    uint8_t *slow_buf = (uint8_t *)malloc(slow_size);

    tigris_mem_t mem;
    tigris_mem_error_t merr = tigris_mem_init(&mem, ptrs, nt,
                                              fast_buf, fast_size,
                                              slow_buf, slow_size);
    TEST_ASSERT_EQ(merr, TIGRIS_MEM_OK, "run_plan_capture_output: mem init");

    for (uint8_t i = 0; i < plan->header->num_model_inputs; i++) {
        uint16_t tidx = plan->model_inputs[i];
        uint32_t sz = plan->tensors[tidx].size_bytes;
        merr = tigris_mem_alloc_slow(&mem, tidx, sz);
        TEST_ASSERT_EQ(merr, TIGRIS_MEM_OK, "run_plan_capture_output: alloc input");

        /* Deterministic, non-constant fill. Float inputs (ONNX dtype 1) get a
         * smooth float ramp; int8 inputs (ONNX dtype 3) get a byte ramp. The
         * flag-on vs flag-off comparison only needs identical, non-trivial
         * inputs, so the exact pattern is immaterial as long as it varies. */
        if (plan->tensors[tidx].dtype == 1) {
            uint32_t num_floats = sz / sizeof(float);
            float *data = (float *)ptrs[tidx];
            for (uint32_t j = 0; j < num_floats; j++)
                data[j] = ((float)(j % 17) - 8.0f) * 0.25f;
        } else {
            int8_t *data = (int8_t *)ptrs[tidx];
            for (uint32_t j = 0; j < sz; j++)
                data[j] = (int8_t)(((j * 73u + 17u) % 201u) - 100u);
        }
    }

    tigris_executor_workspace_t workspace;
    tigris_exec_error_t eerr = tigris_run_with_workspace(
        plan, &mem, kernel, NULL, NULL, &workspace);
    TEST_ASSERT_EQ(eerr, TIGRIS_EXEC_OK, "run_plan_capture_output: inference completed");

    uint8_t *out = NULL;
    if (eerr == TIGRIS_EXEC_OK) {
        uint32_t total = 0;
        for (uint8_t i = 0; i < plan->header->num_model_outputs; i++)
            total += plan->tensors[plan->model_outputs[i]].size_bytes;
        out = (uint8_t *)malloc(total);
        uint32_t off = 0;
        for (uint8_t i = 0; i < plan->header->num_model_outputs; i++) {
            uint16_t tidx = plan->model_outputs[i];
            memcpy(out + off, ptrs[tidx], plan->tensors[tidx].size_bytes);
            off += plan->tensors[tidx].size_bytes;
        }
        *out_len = total;
    }

    free(ptrs);
    free(fast_buf);
    free(slow_buf);
    return out;
}

#ifdef TIGRIS_COUNT_KERNEL_ROWS
extern unsigned long g_tigris_kernel_rows;
extern int32_t g_tigris_chain_tile_h;
extern int32_t g_tigris_chain_num_tiles;
extern int32_t g_tigris_interior_clamps;
#endif

/*
 * A real 3-stage streaming chain: three padded 3x3 stride-1 Conv stages,
 * float32, input [1,3,64,64] -> [1,8,64,64]. Each stage composes a halo of 2
 * (eff_kh - stride), so intermediate tiles overlap and the recompute path
 * re-derives those halo rows every tile. Compiled from the sibling compiler
 * with a 28K execution budget; the runtime re-derives a tile
 * height of 3 against that budget, giving 22 tiles of output height 64 - tile
 * 0, interior tiles, and a partial last tile of 1 row. Regenerate with
 * (from ../tigris, same branch):
 *
 *   python3 -c "
 *   import sys, os, tempfile
 *   sys.path.insert(0, os.path.abspath('src')); sys.path.insert(0, os.path.abspath('scripts'))
 *   from contract_cases.chains import _tiled_chain_case
 *   from tigris.pipeline import plan_model
 *   from tigris.emitters.binary.writer import emit_binary
 *   import onnx
 *   case = _tiled_chain_case()
 *   with tempfile.TemporaryDirectory() as d:
 *       p = os.path.join(d, 'm.onnx'); onnx.save(case.compile_model, p)
 *       ag = plan_model(p, ('28K',))
 *       emit_binary(ag, 'linebuf_conv_chain.tgrs')
 *   "
 *
 * The head stage's _reserved1 in this fixture is 0; the test sets the
 * line-buffered bit itself so it can drive both paths from one plan.
 */
static const uint8_t k_linebuf_conv_chain_plan[] = {
    0x54, 0x47, 0x52, 0x53, 0x05, 0x00, 0x00, 0x00, 0xf0, 0x0a, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x04, 0x00, 0x03, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0xc0, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0xa0, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0xa0, 0x01, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x10, 0x02, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x5c, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
    0x00, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x04, 0x01, 0x02, 0xff, 0xff, 0x00,
    0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x04, 0x00, 0x04, 0x01,
    0x04, 0xff, 0xff, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x08, 0x00, 0x04, 0x01, 0x00, 0xff, 0xff, 0x00, 0x1d, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x0c, 0x00, 0x04, 0x01, 0x00, 0xff, 0xff, 0x00,
    0x22, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
    0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x80,
    0x7f, 0x00, 0x29, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x04, 0x00,
    0x05, 0x00, 0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0xff, 0xff,
    0x00, 0x80, 0x7f, 0x00, 0x30, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02,
    0x06, 0x00, 0x07, 0x00, 0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x02, 0x00,
    0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x01, 0x00,
    0x08, 0x00, 0x01, 0x00, 0x09, 0x00, 0x01, 0x00, 0x0a, 0x00, 0x01, 0x00,
    0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x0b, 0x00, 0x01, 0x00, 0x0c, 0x00, 0x01, 0x00,
    0x0d, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x0e, 0x00, 0x01, 0x00,
    0x0f, 0x00, 0x01, 0x00, 0x10, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x03, 0x00, 0x03, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
    0x02, 0x00, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x6d, 0x00, 0x77, 0x30, 0x00, 0x77, 0x31, 0x00, 0x77, 0x32, 0x00, 0x69,
    0x6e, 0x70, 0x75, 0x74, 0x00, 0x6f, 0x75, 0x74, 0x70, 0x75, 0x74, 0x00,
    0x6d, 0x69, 0x64, 0x30, 0x00, 0x6d, 0x69, 0x64, 0x31, 0x00, 0x43, 0x6f,
    0x6e, 0x76, 0x5f, 0x30, 0x00, 0x43, 0x6f, 0x6e, 0x76, 0x5f, 0x31, 0x00,
    0x43, 0x6f, 0x6e, 0x76, 0x5f, 0x32, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xb0, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0xb0, 0x01, 0x00, 0x00,
    0x40, 0x02, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0xf0, 0x03, 0x00, 0x00,
    0x80, 0x04, 0x00, 0x00, 0xae, 0xfd, 0x80, 0x38, 0x82, 0x25, 0xfe, 0xbc,
    0x6a, 0xaf, 0xc2, 0xbd, 0x7b, 0xbb, 0x74, 0x3c, 0xa9, 0xa3, 0xc8, 0x3c,
    0x75, 0x0c, 0x84, 0xbd, 0xe0, 0x92, 0x60, 0xbc, 0x51, 0x2e, 0x92, 0x3c,
    0xfb, 0x97, 0xbc, 0xbd, 0xa9, 0x64, 0x36, 0xbd, 0xf1, 0xb5, 0xac, 0x3b,
    0x2f, 0x96, 0x40, 0xbc, 0xb0, 0x3b, 0xba, 0xbc, 0x53, 0x8f, 0x3e, 0xbd,
    0x59, 0xc9, 0x81, 0xbd, 0xd7, 0x16, 0x4b, 0xbd, 0x6a, 0xb4, 0xbf, 0xba,
    0x42, 0x38, 0x5e, 0x3c, 0x1c, 0x14, 0x45, 0x3b, 0xea, 0x65, 0x0e, 0x3d,
    0x16, 0x69, 0x00, 0x3c, 0xf0, 0x3c, 0x89, 0x3d, 0xc7, 0xa5, 0x89, 0xbd,
    0x43, 0x22, 0x19, 0xbc, 0x98, 0x9b, 0xc9, 0xbc, 0x7e, 0x70, 0xbb, 0xbc,
    0xac, 0xdb, 0x00, 0xbe, 0x0b, 0xa6, 0xdc, 0xbc, 0x5e, 0x22, 0xd5, 0xba,
    0x78, 0x6d, 0x9e, 0xbd, 0x8b, 0xed, 0x1e, 0xbb, 0x80, 0x1f, 0x35, 0x3d,
    0x67, 0x00, 0x30, 0x3d, 0x3c, 0xa5, 0xb9, 0x3b, 0xf1, 0x0a, 0xef, 0xbc,
    0xb5, 0x8c, 0xc3, 0x3b, 0x97, 0xaf, 0x9c, 0xbd, 0x32, 0x03, 0xb7, 0xbb,
    0x86, 0x5f, 0x03, 0xbd, 0x10, 0xb0, 0xc3, 0xbc, 0x05, 0xfc, 0xb4, 0x3b,
    0xb8, 0xd7, 0xcc, 0x3d, 0x95, 0x66, 0x48, 0xbd, 0x08, 0x00, 0x51, 0x3b,
    0x5d, 0x1c, 0x1c, 0x3d, 0x5e, 0xa6, 0x25, 0xbd, 0x35, 0xe4, 0x7a, 0xbd,
    0x47, 0x9d, 0x75, 0xbd, 0xa4, 0x45, 0x59, 0x3d, 0x0e, 0x7f, 0x79, 0x3b,
    0xbe, 0x2c, 0x74, 0x3b, 0x13, 0x62, 0x25, 0xbd, 0xbe, 0x24, 0x8b, 0x3d,
    0x49, 0x36, 0xec, 0x3c, 0x7b, 0xa6, 0x1a, 0xbc, 0x2f, 0x23, 0x73, 0xbd,
    0xe1, 0xb6, 0xbd, 0xbc, 0x2a, 0xdc, 0x0b, 0x3d, 0x2d, 0x48, 0xed, 0xbc,
    0x18, 0x65, 0x9f, 0xbb, 0xc6, 0xf6, 0x59, 0xbb, 0x47, 0xb9, 0x20, 0xbc,
    0xe5, 0xb7, 0x80, 0x3d, 0xfd, 0xa6, 0x08, 0x3d, 0x1c, 0x11, 0x38, 0x3d,
    0x9f, 0x30, 0x0d, 0x3d, 0x02, 0x4e, 0x93, 0x3d, 0x9e, 0x8a, 0x6a, 0x3d,
    0xd0, 0x06, 0x86, 0xbc, 0x29, 0x60, 0x0a, 0xbd, 0x7d, 0x87, 0x87, 0xbd,
    0xfc, 0xf7, 0x96, 0xbc, 0x41, 0x69, 0x26, 0x3c, 0x25, 0xbe, 0x22, 0xbd,
    0xc7, 0xf5, 0x4c, 0xbc, 0x52, 0xc5, 0xbd, 0xbc, 0x5f, 0x7c, 0x04, 0x3d,
    0x69, 0x02, 0x9c, 0x3d, 0x3e, 0x84, 0xd0, 0x3b, 0x17, 0x06, 0xcc, 0xbd,
    0xab, 0x51, 0xaf, 0xbc, 0x65, 0xc6, 0x78, 0xbc, 0x43, 0x3a, 0x9e, 0xba,
    0xed, 0x6a, 0xd0, 0xbd, 0xa5, 0x6b, 0x90, 0x3c, 0x6a, 0xe2, 0x08, 0x3d,
    0x6e, 0x6d, 0x79, 0xbc, 0xcc, 0xde, 0xc5, 0xbb, 0xe8, 0x35, 0x8b, 0xbc,
    0x20, 0x4e, 0x38, 0xbd, 0x80, 0x9d, 0x21, 0xbc, 0xb9, 0x79, 0x57, 0x3d,
    0x5d, 0x64, 0x06, 0x3c, 0x34, 0x29, 0x64, 0xbd, 0xd7, 0x8b, 0x8d, 0xb9,
    0xf3, 0xdc, 0xe5, 0x3d, 0xa2, 0x03, 0x17, 0xba, 0x13, 0xf4, 0xee, 0x3c,
    0x40, 0x56, 0x2a, 0xbd, 0xdd, 0xb0, 0xb5, 0xbc, 0xfe, 0x2f, 0x84, 0xbd,
    0x3a, 0x91, 0xff, 0xbc, 0xae, 0xd2, 0x6e, 0x3d, 0x0a, 0x00, 0x8e, 0x3c,
    0x54, 0x44, 0x28, 0x3c, 0xa6, 0xc0, 0x05, 0x3d, 0x42, 0xdf, 0xac, 0xbd,
    0x31, 0xf0, 0xc9, 0x3c, 0x09, 0x83, 0x10, 0xbc, 0xa1, 0xb5, 0x2f, 0xbd,
    0x1c, 0xf7, 0xd9, 0xbd, 0x7d, 0xa1, 0x93, 0x3d, 0xb8, 0xb2, 0x28, 0xbc,
    0x4b, 0x14, 0x47, 0x3d, 0xab, 0x62, 0x2d, 0x3d, 0x28, 0xa1, 0x57, 0xbb,
    0x4a, 0xdd, 0x0f, 0x3d, 0xbf, 0xe5, 0x1d, 0x3c, 0xdf, 0xcc, 0xb2, 0xbd,
    0x68, 0x64, 0x60, 0xbc, 0x44, 0xf4, 0xd4, 0x3c, 0xdb, 0x51, 0x92, 0x3b,
    0xe4, 0xfa, 0x1a, 0x3d, 0x88, 0xf6, 0x02, 0xbc, 0x62, 0xb2, 0x53, 0xbd,
    0xd1, 0x15, 0xf2, 0xbc, 0x65, 0x28, 0x2d, 0xbd, 0x11, 0xb6, 0x47, 0xbd,
    0x0d, 0xbb, 0x81, 0xbb, 0x91, 0x54, 0xc2, 0xbb, 0x91, 0x89, 0x1f, 0x3d,
    0x96, 0xfd, 0x60, 0x3d, 0x82, 0x41, 0xe7, 0x3a, 0xb8, 0x91, 0xcc, 0xbd,
    0xeb, 0x8c, 0xd6, 0x3b, 0x58, 0x5e, 0xde, 0xbc, 0x5d, 0xf5, 0x57, 0xbd,
    0x56, 0xb6, 0x67, 0xbd, 0x35, 0x5f, 0x9d, 0xbd, 0xa1, 0xbd, 0x27, 0xbb,
    0x35, 0xdc, 0x54, 0x3c, 0x83, 0x9e, 0x94, 0x3c, 0x5f, 0xd3, 0x7f, 0x3d,
    0x94, 0x77, 0x22, 0xbd, 0x43, 0x38, 0x00, 0xbd, 0x9c, 0xa4, 0xd0, 0x39,
    0xcc, 0x1a, 0x90, 0x3d, 0x93, 0x47, 0xba, 0x3c, 0xcc, 0xd6, 0x82, 0xbd,
    0x95, 0xb5, 0x99, 0xbc, 0x60, 0xe4, 0x94, 0xbd, 0x6d, 0xe5, 0xdc, 0xbc,
    0x51, 0xb9, 0x80, 0x3d, 0x25, 0xb2, 0x75, 0xbc, 0x33, 0xd2, 0x2a, 0xbc,
    0xf3, 0x21, 0xea, 0xbb, 0x03, 0x75, 0xfc, 0xbb, 0x82, 0x2a, 0x8d, 0xbd,
    0xc2, 0x71, 0x01, 0xbd, 0xc9, 0xf8, 0x62, 0xbd, 0x1d, 0xd2, 0x45, 0x3d,
    0xf7, 0x3d, 0x25, 0xbd, 0x12, 0x54, 0xb4, 0xbd, 0xcf, 0x0e, 0x79, 0xbd,
    0xee, 0xa5, 0x2e, 0x3a, 0x20, 0x60, 0xa9, 0x3d, 0x53, 0x83, 0x16, 0x3d,
    0x2b, 0xc2, 0x88, 0x3d, 0xbe, 0x36, 0x0e, 0xbd, 0xf4, 0x77, 0x09, 0xbd,
    0x5e, 0xa4, 0x99, 0xba, 0xc8, 0xb5, 0xcf, 0xbc, 0x6f, 0xcf, 0x85, 0xbc,
    0xdf, 0xe0, 0x57, 0xbd, 0xc3, 0x19, 0x6a, 0x3b, 0xce, 0xf1, 0x6e, 0x3c,
    0x7c, 0x78, 0xe5, 0xbc, 0x3b, 0x2b, 0x8a, 0x3c, 0xca, 0x12, 0x1a, 0xbd,
    0xf1, 0x72, 0xdd, 0xba, 0x6d, 0xb1, 0xb4, 0xbc, 0xbe, 0xd6, 0xe6, 0xbc,
    0xf9, 0x9e, 0xba, 0xbc, 0x83, 0xeb, 0xac, 0xbd, 0x91, 0x0f, 0xd0, 0xbc,
    0x7b, 0x83, 0x8d, 0xbd, 0x1c, 0x22, 0x9b, 0x3d, 0x83, 0x4c, 0x27, 0x3d,
    0x79, 0x0a, 0x01, 0x3d, 0xb7, 0x76, 0x42, 0x3d, 0x61, 0x4d, 0x7f, 0xbd,
    0xe2, 0xdf, 0x4f, 0xbd, 0x3a, 0x4a, 0x77, 0xbc, 0xaa, 0xed, 0x45, 0x3d,
    0x1b, 0x7b, 0x30, 0x3d, 0x94, 0x99, 0x22, 0xba, 0x12, 0x20, 0xf8, 0xbb,
    0x61, 0x89, 0xe6, 0xbb, 0x88, 0x50, 0xca, 0x3c, 0xe7, 0xf9, 0x2b, 0x3d,
    0x96, 0xa1, 0x91, 0x3a, 0xa4, 0xf4, 0xdd, 0x3c, 0xcd, 0xea, 0x32, 0x3d,
    0x29, 0x53, 0xa8, 0xbd, 0xeb, 0xf2, 0x70, 0x3d, 0x1f, 0x0a, 0x20, 0x3d,
    0x13, 0x69, 0xc0, 0x3d, 0xdf, 0x0f, 0xd8, 0xbd, 0x60, 0x5e, 0x0b, 0x3d,
    0x01, 0x3a, 0x2a, 0x3d, 0xd9, 0x01, 0x98, 0x3d, 0xf2, 0x6a, 0x54, 0x3c,
    0x8c, 0xb6, 0x9c, 0x3c, 0x08, 0xb3, 0x3c, 0x3d, 0x40, 0x88, 0x6a, 0xbd,
    0x95, 0x71, 0x11, 0x3b, 0xa4, 0x5c, 0x49, 0xbc, 0x9b, 0x83, 0xa6, 0x3c,
    0x61, 0x60, 0xcf, 0x3d, 0xab, 0xcc, 0x84, 0x3b, 0x9b, 0x8a, 0xfc, 0x3a,
    0x8c, 0x9b, 0x4a, 0xbd, 0x21, 0x9f, 0x8e, 0xbd, 0xb5, 0x27, 0x6e, 0xbc,
    0xcd, 0x3b, 0x30, 0xbd, 0x3c, 0xc5, 0x06, 0xbd, 0xa8, 0xd7, 0x35, 0x3d,
    0xb5, 0x74, 0x6c, 0x3d, 0x59, 0xfb, 0x9a, 0xbd, 0xa1, 0x9a, 0x4c, 0xbd,
    0xf9, 0x9d, 0x92, 0xbb, 0xfd, 0xb8, 0x8c, 0xba, 0x0e, 0x86, 0x08, 0xbc,
    0x92, 0x95, 0x35, 0xbd, 0xf6, 0xe3, 0x37, 0xba, 0x94, 0x52, 0xe1, 0xbd,
    0x85, 0x01, 0x47, 0xbd, 0x03, 0x14, 0x20, 0x3c, 0x4f, 0x77, 0x94, 0xbd,
    0x89, 0xbc, 0x0d, 0xbd, 0xe0, 0x4a, 0xa8, 0xbd, 0x6b, 0x5a, 0x20, 0xbd,
    0xd2, 0x7e, 0xbc, 0xbc, 0xd2, 0x9a, 0xc9, 0xbd, 0x81, 0x20, 0xcf, 0x3c,
    0x42, 0xd8, 0x91, 0x3c, 0xf1, 0x34, 0x18, 0x3d, 0x41, 0x79, 0x26, 0xbe,
    0xe7, 0x30, 0x49, 0xbb, 0xfe, 0x29, 0x8b, 0x3c, 0xf0, 0x21, 0x87, 0xbb,
    0xa0, 0x22, 0xd9, 0xbc, 0x79, 0x8e, 0x88, 0x3d, 0x74, 0xf2, 0x24, 0x3d,
    0xa0, 0xe4, 0xc0, 0xb9, 0x25, 0x03, 0x49, 0xbb, 0x0b, 0x67, 0x1a, 0x3b,
    0xe1, 0x54, 0xe2, 0x3c, 0xca, 0xa4, 0x87, 0xbd, 0xe3, 0x57, 0x88, 0x3b,
    0x2a, 0x23, 0x70, 0xbd, 0x8e, 0xb4, 0x30, 0x3c, 0x74, 0x54, 0xb0, 0x3d,
    0x43, 0x8b, 0x5c, 0xbd, 0xc4, 0xa7, 0x40, 0xbd, 0x56, 0x94, 0x55, 0xbd,
    0xb0, 0x8b, 0x95, 0x3d, 0x2b, 0xa6, 0x5c, 0xbc, 0xb2, 0x8c, 0x67, 0x3d,
    0xa3, 0x59, 0xd1, 0x3c, 0x48, 0xe2, 0xbd, 0xbc, 0x92, 0x07, 0x12, 0xbc,
    0xb3, 0x20, 0x01, 0x3c, 0x41, 0x22, 0x0c, 0xbd, 0x6a, 0x0c, 0x1e, 0x3d,
    0x5b, 0x52, 0x73, 0x3d, 0xaf, 0x48, 0x1d, 0x3b, 0x04, 0x05, 0x60, 0x3d,
    0x10, 0x1b, 0x9b, 0x3c, 0x38, 0xfb, 0x88, 0x3c, 0x00, 0x2f, 0x2f, 0xbb,
    0xd6, 0x27, 0x82, 0xbd, 0x72, 0xd0, 0x05, 0xbe, 0x2d, 0x9f, 0x91, 0xb9,
    0xf3, 0xa8, 0xfb, 0x3a, 0x6c, 0x7a, 0xe1, 0xbb, 0x45, 0x20, 0x4d, 0x3c,
    0x08, 0x91, 0x9c, 0x3d, 0xf7, 0x6d, 0xe3, 0xbc, 0x9d, 0x71, 0x4e, 0xbc,
    0x04, 0x8a, 0xcf, 0x3c, 0x36, 0x8f, 0xb3, 0x3b, 0xba, 0x82, 0x9f, 0xbc,
    0x1b, 0xca, 0x26, 0xbc, 0x84, 0x59, 0x5d, 0x3b, 0xd3, 0x1f, 0xa3, 0xbd,
    0x24, 0x09, 0xba, 0xbd, 0x2c, 0xf1, 0x31, 0x3b, 0xcc, 0xcb, 0x8d, 0xbc,
    0x9d, 0xd6, 0x40, 0xbc, 0x2b, 0xad, 0xa0, 0x3d, 0xb4, 0xcf, 0x9a, 0x3d,
    0x57, 0x22, 0x63, 0xbd, 0xef, 0xfa, 0x2e, 0xbd, 0xca, 0x7e, 0x45, 0x3d,
    0x1a, 0x9c, 0xe3, 0x3c, 0x8a, 0x17, 0x5b, 0xbb, 0xbb, 0x29, 0x35, 0x3d,
    0x3e, 0xc5, 0x3b, 0x3d, 0xe8, 0x8f, 0x3f, 0xbb, 0xd8, 0xec, 0x32, 0x3d,
    0x90, 0xd1, 0x1d, 0xbd, 0x8b, 0xfd, 0x08, 0x3d, 0xa9, 0x51, 0xed, 0xbc,
    0x83, 0xc8, 0xa0, 0xbc, 0xbd, 0x5b, 0xec, 0x3c, 0xab, 0x77, 0xb4, 0x3b,
    0x35, 0x0c, 0x02, 0xbd, 0x39, 0x28, 0x3a, 0xbc, 0x37, 0x1a, 0x9c, 0x3d,
    0x4e, 0x87, 0x30, 0x3c, 0xf3, 0x1d, 0xa4, 0x3d, 0x43, 0x12, 0x35, 0xbc,
    0xf4, 0x72, 0x80, 0xbc, 0xd8, 0x67, 0xf6, 0xbc, 0xd9, 0xb2, 0x82, 0x3c,
    0x16, 0xe9, 0xc7, 0x3d, 0x2f, 0x82, 0xce, 0xbc, 0x41, 0xd2, 0x1c, 0x3c,
    0x78, 0x61, 0x7f, 0xbd, 0xf0, 0x28, 0x21, 0xbc, 0x0f, 0x6d, 0x6f, 0x3c,
    0x4c, 0xc2, 0xd4, 0xb8, 0x11, 0xb3, 0x62, 0xbd, 0x2a, 0xe5, 0xf2, 0xbc,
    0xed, 0x30, 0x28, 0xbc, 0x1d, 0x7e, 0x4b, 0xbd, 0xb6, 0x09, 0x83, 0x3d,
    0x24, 0x92, 0x8a, 0xbd, 0x41, 0xae, 0x2f, 0x3c, 0xe7, 0xca, 0xbc, 0x3c,
    0xd1, 0x6f, 0x39, 0xbd, 0x6f, 0xaa, 0x08, 0x3b, 0xc2, 0x16, 0x73, 0x3c,
    0x8b, 0x63, 0xce, 0x3d, 0x48, 0x76, 0x5d, 0x3d, 0xe1, 0x76, 0x97, 0x3d,
    0x5d, 0xc1, 0x74, 0xbc, 0x02, 0x72, 0x53, 0xbc, 0x21, 0x18, 0x9c, 0x3d,
    0x6f, 0x86, 0x44, 0x3d, 0x58, 0xa4, 0x03, 0xbb, 0x39, 0x32, 0x26, 0xbc,
    0xb3, 0x70, 0x54, 0x3c, 0xb7, 0xf0, 0x40, 0xbd, 0x90, 0x3d, 0x29, 0x3c,
    0x88, 0x00, 0x56, 0xbd, 0x4b, 0xab, 0xe2, 0x3c, 0x4e, 0x2e, 0x2f, 0xbd,
    0x72, 0x93, 0x89, 0xbb, 0xfd, 0x3d, 0xce, 0x3c, 0x0f, 0xa3, 0x10, 0x3d,
    0x9d, 0xba, 0x6f, 0xbd, 0xcb, 0x2b, 0xc2, 0xbc, 0xe3, 0x93, 0xbf, 0x3d,
    0xf9, 0xa8, 0xf5, 0xbb, 0x4b, 0xcf, 0x37, 0xbb, 0x64, 0xbf, 0xd2, 0x3c,
    0xcb, 0x78, 0xf2, 0x3c, 0xea, 0x1a, 0xaf, 0xbd, 0x38, 0xd4, 0x10, 0xbc,
    0xf7, 0x61, 0xd8, 0xbb, 0x48, 0xe1, 0x36, 0x3b, 0xb7, 0x1a, 0x98, 0xbc,
    0xc5, 0xd4, 0x6b, 0xbd, 0xe6, 0x41, 0x9f, 0xbc, 0x97, 0xa8, 0xac, 0xbd,
    0x6f, 0x01, 0x0b, 0xbd, 0xec, 0xa2, 0xbe, 0x3b, 0x00, 0xea, 0x8a, 0xbc,
    0x40, 0xe8, 0x9e, 0x3c, 0xcc, 0x6c, 0x02, 0x3d, 0x04, 0xb5, 0x6b, 0xbd,
    0x42, 0x17, 0x85, 0xbd, 0x02, 0x57, 0xc7, 0xbd, 0x0d, 0x31, 0xe7, 0x3d,
    0x73, 0xc2, 0x63, 0x3d, 0x05, 0xda, 0x93, 0xbd, 0xfc, 0x48, 0x90, 0xbd,
    0x9f, 0xb5, 0x31, 0x3c, 0x7f, 0xa1, 0x59, 0x3d, 0xf9, 0xac, 0x22, 0x3d,
    0xb6, 0x07, 0x2f, 0x3d, 0x59, 0x9a, 0x1f, 0xbd, 0x35, 0x28, 0x5e, 0x3d,
    0xf9, 0xa8, 0x1c, 0xbc, 0x95, 0x4b, 0x31, 0x3c, 0x2b, 0x80, 0x78, 0xbd,
    0x17, 0x3e, 0x72, 0xbc, 0x17, 0x79, 0x49, 0x3d, 0x79, 0x26, 0x4d, 0x3d,
    0xd4, 0x9e, 0x3e, 0xbd, 0xcb, 0xb2, 0x66, 0xbd, 0xb7, 0x2d, 0x80, 0xbd,
    0x07, 0x79, 0xb1, 0xbd, 0xe2, 0xf5, 0x24, 0x3d, 0x0b, 0xe4, 0x01, 0x3e,
    0x9a, 0x97, 0x5b, 0x3d, 0x00, 0x97, 0x20, 0xbd, 0x41, 0xfc, 0xbd, 0x3c,
    0x6b, 0xbb, 0x0f, 0xbc, 0xf3, 0x21, 0x8a, 0x3c, 0x62, 0xa2, 0x0f, 0x3c,
    0xc0, 0x76, 0xc2, 0xbd, 0x3b, 0x90, 0xa2, 0x3d, 0x18, 0xcd, 0x55, 0xbd,
    0x1e, 0x9a, 0xa0, 0x3c, 0x78, 0x01, 0x8a, 0x3d, 0xc4, 0x90, 0x04, 0xbd,
    0x49, 0x74, 0xcd, 0xbc, 0x1f, 0x73, 0x9a, 0xbc, 0xae, 0xf3, 0xf4, 0x3c,
    0xfd, 0x37, 0x06, 0x3c, 0x86, 0x08, 0xbc, 0xbc, 0xa2, 0xc6, 0x52, 0x3d,
    0xee, 0x8e, 0x89, 0x3d, 0x81, 0x25, 0xab, 0xbd, 0xd5, 0x43, 0x22, 0xbb,
    0x04, 0x5b, 0x2c, 0x3c, 0xf4, 0x29, 0x9d, 0xbc, 0x88, 0xd2, 0x9c, 0xbc,
    0xc5, 0x9a, 0xdb, 0xbc, 0xb6, 0x6d, 0x29, 0xbd, 0x90, 0x1e, 0x48, 0xbd,
    0x67, 0xec, 0xfd, 0xbb, 0x05, 0x52, 0xb0, 0xbd, 0xac, 0x84, 0x79, 0xbc,
    0xb6, 0xc8, 0x2e, 0x3d, 0x37, 0x13, 0xf7, 0x3c, 0x00, 0x6d, 0x05, 0x3d,
    0x99, 0x4e, 0x52, 0xbd, 0x08, 0x3e, 0xd4, 0xbc, 0xfe, 0xf6, 0x1a, 0xbb,
    0xdb, 0x7c, 0x5d, 0xbd, 0x2a, 0x0c, 0x84, 0xbd, 0x14, 0x6d, 0x99, 0x3d,
    0x0b, 0x60, 0x5e, 0xbd, 0xa2, 0xf8, 0xb8, 0xbd, 0x5d, 0xdd, 0x1d, 0xbb,
    0x0b, 0xb6, 0x1f, 0xbd, 0xf2, 0x3a, 0xa7, 0xbb, 0xae, 0x0a, 0x42, 0xbb,
    0x09, 0xd0, 0x34, 0x3d, 0xac, 0x4f, 0x9e, 0x3c, 0x28, 0x3f, 0x2a, 0x3b,
    0xbc, 0x71, 0x62, 0x3d, 0x90, 0x9b, 0x9c, 0xbd, 0xb4, 0x30, 0x3a, 0xbc,
    0x10, 0x4b, 0x44, 0x3d, 0x76, 0x1a, 0x9c, 0xbd, 0x9d, 0xed, 0x37, 0x39,
    0x75, 0x6c, 0x1a, 0xbd, 0x99, 0x9a, 0x39, 0xbd, 0x66, 0xd4, 0x5e, 0xbd,
    0x6c, 0x1c, 0x05, 0xbd, 0x32, 0xb6, 0xf0, 0x3c, 0x46, 0xe0, 0x00, 0xbb,
    0x03, 0x39, 0x18, 0xbd, 0x27, 0x52, 0x67, 0xbd, 0x34, 0xf3, 0xbb, 0xbd,
    0xef, 0x7b, 0x9f, 0xbd, 0xa9, 0x5c, 0x10, 0xbe, 0xe6, 0x69, 0x9b, 0x3c,
    0x50, 0x96, 0xbe, 0x3d, 0xd5, 0x3f, 0x4f, 0xbd, 0xd2, 0xb4, 0xd7, 0x3c,
    0x4e, 0x59, 0x25, 0xbd, 0x98, 0x2d, 0x83, 0xbc, 0x99, 0xac, 0x88, 0xbd,
    0x8e, 0x50, 0x5c, 0xbd, 0x27, 0xc4, 0x13, 0xbd, 0x89, 0xd4, 0x47, 0x3c,
    0x53, 0xfa, 0x18, 0x3d, 0x33, 0x11, 0x55, 0x3d, 0x01, 0xec, 0xee, 0x3c,
    0x6f, 0x7c, 0xcb, 0xba, 0x72, 0x03, 0x28, 0x3d, 0x42, 0xc2, 0x5c, 0xbd,
    0xba, 0xba, 0x1a, 0xbd, 0x69, 0x0a, 0x03, 0x3c, 0x9f, 0xe0, 0x44, 0xbd,
    0x0a, 0xd0, 0x69, 0xbc, 0x48, 0x44, 0xb1, 0x3c, 0x0a, 0xd0, 0x22, 0x3b,
    0x71, 0x61, 0x8e, 0xbd, 0x34, 0x3e, 0x9a, 0xbd, 0x8f, 0xf0, 0x46, 0xbd,
    0xc4, 0x66, 0xc3, 0x3d, 0x20, 0x53, 0x91, 0xbc, 0x75, 0x24, 0x48, 0xbd,
    0xf8, 0x3e, 0x78, 0xbd, 0xad, 0xc5, 0x54, 0xbd, 0x7a, 0x73, 0x8e, 0x3d,
    0xf1, 0xe8, 0x8d, 0x3d, 0xf5, 0x0d, 0x28, 0x3d, 0x91, 0x2a, 0x59, 0xbb,
    0x50, 0x2f, 0x40, 0xbb, 0xb1, 0xc5, 0xe0, 0xbc, 0xf5, 0x85, 0xa4, 0xbc,
    0x2a, 0x73, 0xfd, 0xba, 0x33, 0xab, 0x55, 0xbd, 0xaa, 0x9c, 0x3f, 0x3c,
    0x18, 0x36, 0x32, 0xbd, 0x4f, 0x27, 0x84, 0x3d, 0xe6, 0x42, 0xf8, 0x3c,
    0x50, 0x59, 0x68, 0xb9, 0x05, 0xed, 0xc1, 0xbd, 0x4c, 0x27, 0xbf, 0x3d,
    0x57, 0x41, 0xaa, 0xbb, 0x0e, 0x80, 0x8b, 0xbd, 0xe6, 0x3d, 0xa1, 0xbc,
    0x5d, 0x71, 0xe0, 0xbb, 0x8b, 0xce, 0x4c, 0x3c, 0x6d, 0xf1, 0x5b, 0x3b,
    0x0e, 0x87, 0xca, 0xba, 0x80, 0xf0, 0x1c, 0xbd, 0x4e, 0xdd, 0x15, 0xbc,
    0x48, 0x82, 0x89, 0xbd, 0xf4, 0xb6, 0x89, 0xbb, 0xf6, 0xee, 0x54, 0xbb,
    0x14, 0xf1, 0x14, 0xbd, 0x5d, 0x82, 0xfc, 0xbc, 0x30, 0xab, 0x99, 0xbb,
    0xb5, 0xe1, 0xf8, 0xbc, 0x62, 0x24, 0x42, 0xbd, 0x6d, 0x22, 0x71, 0xbc,
    0x22, 0xbf, 0x65, 0xbd, 0xea, 0x0c, 0x18, 0xbd, 0x62, 0x60, 0x42, 0xbc,
    0x0b, 0x82, 0xd4, 0xbd,
};

/**
 * Copy a chain plan into a mutable buffer, force the head-stage line-buffered
 * flag on or off, run it through exec_chain_tiled with the float reference
 * kernels, and return a malloc'd copy of the model-output bytes (caller frees).
 * On return, *out_rows holds the total kernel output rows computed (0 unless
 * the row counter is compiled in). Returns NULL on failure.
 */
static uint8_t *run_chain_plan_with_flag(
    const uint8_t *plan_bytes, size_t plan_len, int flag_on,
    uint32_t *out_len, unsigned long *out_rows, tigris_kernel_fn kernel)
{
    *out_len = 0;
    *out_rows = 0;

    uint32_t buf_len = (uint32_t)plan_len;
    uint8_t *buf = (uint8_t *)malloc(plan_len);
    if (!buf) {
        tests_run++; tests_failed++;
        fprintf(stderr, "  FAIL: could not allocate plan copy\n");
        return NULL;
    }
    memcpy(buf, plan_bytes, plan_len);

    tigris_plan_t plan;
    tigris_error_t lerr = tigris_plan_load(buf, buf_len, &plan);
    TEST_ASSERT_EQ(lerr, TIGRIS_OK, "run_chain_plan: load plan");
    if (lerr != TIGRIS_OK) { free(buf); return NULL; }

    /* Loader is zero-copy: plan.stages aliases buf, so flip the flag byte in
     * place, then the loaded plan reflects it without reloading. */
    size_t reserved1_off =
        (size_t)((const uint8_t *)&plan.stages[0]._reserved1 - buf);
    if (reserved1_off + sizeof(uint16_t) > buf_len) {
        tests_run++; tests_failed++;
        fprintf(stderr, "  FAIL: reserved1 offset out of bounds\n");
        free(buf); return NULL;
    }
    if (flag_on)
        buf[reserved1_off] = (uint8_t)(buf[reserved1_off] |
            (uint8_t)(TIGRIS_STAGE_FLAG_LINE_BUFFERED & 0xFFu));
    else
        buf[reserved1_off] = (uint8_t)(buf[reserved1_off] &
            ~(uint8_t)(TIGRIS_STAGE_FLAG_LINE_BUFFERED & 0xFFu));

    int have_flag =
        (plan.stages[0]._reserved1 & TIGRIS_STAGE_FLAG_LINE_BUFFERED) != 0;
    TEST_ASSERT_EQ(have_flag, flag_on != 0, "run_chain_plan: flag state set");

#ifdef TIGRIS_COUNT_KERNEL_ROWS
    g_tigris_kernel_rows = 0;
#endif
    uint8_t *out = run_plan_capture_output(&plan, out_len, kernel);
#ifdef TIGRIS_COUNT_KERNEL_ROWS
    *out_rows = g_tigris_kernel_rows;
#endif

    free(buf);
    return out;
}

/**
 * Runs the compiler-emitted AvgPool -> MaxPool stride-2 chain with the head
 * stage's line-buffered flag as compiled (set) and cleared, and asserts
 * byte-identical model output.
 */
static void test_exec_chain_tiled_line_buffered_rolls_pool(void)
{
    printf("  test_exec_chain_tiled_line_buffered_rolls_pool...\n");

    const uint8_t *plan_bytes = k_line_buffered_chain_plan;
    const size_t plan_len = sizeof(k_line_buffered_chain_plan);

    uint8_t *buf = (uint8_t *)malloc(plan_len);
    memcpy(buf, plan_bytes, plan_len);
    tigris_plan_t plan;
    tigris_error_t lerr = tigris_plan_load(buf, (uint32_t)plan_len, &plan);
    TEST_ASSERT_EQ(lerr, TIGRIS_OK, "load compiled plan");
    if (lerr != TIGRIS_OK) { free(buf); return; }

    TEST_ASSERT(plan.header->num_stages >= 2, "chain fixture has >=2 stages");
    TEST_ASSERT_EQ(plan.stages[0].chain_len, 2, "chain length is 2");
    TEST_ASSERT_EQ(plan.stages[0].chain_id, 0, "stage 0 is the chain head");
    TEST_ASSERT((plan.stages[0]._reserved1 & TIGRIS_STAGE_FLAG_LINE_BUFFERED) != 0,
                "fixture head stage carries the line-buffered flag as compiled");

    size_t reserved1_off =
        (size_t)((const uint8_t *)&plan.stages[0]._reserved1 - buf);
    buf[reserved1_off] = (uint8_t)(buf[reserved1_off] &
        ~(uint8_t)(TIGRIS_STAGE_FLAG_LINE_BUFFERED & 0xFFu));
    int diffs = 0;
    for (size_t i = 0; i < plan_len; i++)
        if (buf[i] != plan_bytes[i]) diffs++;
    TEST_ASSERT_EQ(diffs, 1, "clearing the flag changes exactly one plan byte");
    free(buf);

    uint32_t len_on = 0, len_off = 0;
    unsigned long rows_on = 0, rows_off = 0;
    uint8_t *out_on = run_chain_plan_with_flag(
        plan_bytes, plan_len, 1, &len_on, &rows_on, tigris_dispatch_kernel);
    uint8_t *out_off = run_chain_plan_with_flag(
        plan_bytes, plan_len, 0, &len_off, &rows_off, tigris_dispatch_kernel);

    TEST_ASSERT(out_on != NULL && out_off != NULL,
                "both flagged and cleared runs produced output");
    if (out_on && out_off) {
        TEST_ASSERT_EQ(len_on, len_off, "output length matches");
        TEST_ASSERT(len_on == len_off &&
                    memcmp(out_on, out_off, len_on) == 0,
                    "output bytes are identical with the flag set vs cleared");
    }
    free(out_on);
    free(out_off);
}

/**
 * The line-buffered roll must be BIT-EXACT with the recompute path and must
 * compute materially fewer kernel output rows. Runs a real 3-stage Conv chain
 * twice (flag set vs cleared), asserts byte-identical model output, and (when
 * the row counter is compiled in) asserts the line-buffered run computes fewer
 * rows, approaching the unique output-row count.
 *
 * linebuf_conv_chain: three padded 3x3-stride-1 Conv stages (composed halo 2
 * per stage), output H=64. Uses a 28K execution budget; the runtime re-derives a
 * small tile height against that budget (chain_tile_h=3 -> 22 tiles with a
 * partial last tile of 1 row), so a single run exercises tile 0, interior
 * tiles, and a partial last tile.
 */
static void test_exec_chain_tiled_line_buffered_rolls(void)
{
    printf("  test_exec_chain_tiled_line_buffered_rolls...\n");

    const uint8_t *plan_bytes = k_linebuf_conv_chain_plan;
    const size_t plan_len = sizeof(k_linebuf_conv_chain_plan);

    /* Model output height, for the recompute/roll row-count bounds. */
    uint8_t *pbuf = (uint8_t *)malloc(plan_len);
    memcpy(pbuf, plan_bytes, plan_len);
    tigris_plan_t p0;
    if (tigris_plan_load(pbuf, (uint32_t)plan_len, &p0) != TIGRIS_OK) {
        tests_run++; tests_failed++; free(pbuf); return;
    }
    uint16_t out_tidx = p0.model_outputs[0];
    int32_t out_h = tigris_tensor_shape(&p0, &p0.tensors[out_tidx])[1];
    (void)out_h;  /* only referenced by the row-count assertions below */
    free(pbuf);

    uint32_t len_on = 0, len_off = 0;
    unsigned long rows_on = 0, rows_off = 0;
    uint8_t *out_on = run_chain_plan_with_flag(
        plan_bytes, plan_len, 1, &len_on, &rows_on, tigris_dispatch_kernel);
#ifdef TIGRIS_COUNT_KERNEL_ROWS
    /* Effective tiling comes from the runtime's own budget-constrained tile
     * height, which is smaller than the compiler's stored value. */
    int32_t eff_tile_h = g_tigris_chain_tile_h;
    int32_t eff_tiles = g_tigris_chain_num_tiles;
    int32_t last_tile_h = out_h - (eff_tiles - 1) * eff_tile_h;
    printf("    tile_h=%d out_h=%d tiles=%d last_tile_h=%d interior_clamps=%d\n",
           eff_tile_h, out_h, eff_tiles, last_tile_h, g_tigris_interior_clamps);
    TEST_ASSERT(eff_tiles >= 3, "run has tile 0, interior tile(s), and a last tile");
    TEST_ASSERT(last_tile_h > 0 && last_tile_h < eff_tile_h,
                "the last tile is partial (exercises the partial-tile path)");
    /* This chain's composed halo makes the deepest stage bottom-clamp on
     * interior tiles (not just the last one), so some stages full-compute
     * while their chain siblings roll. The full-output byte-identity check
     * below validates that mixed fallback; assert it actually happened so a
     * future geometry change cannot silently drop the coverage. */
    TEST_ASSERT(g_tigris_interior_clamps >= 1,
                "an interior tile exercised the per-stage clamp fallback");
#endif
    uint8_t *out_off = run_chain_plan_with_flag(
        plan_bytes, plan_len, 0, &len_off, &rows_off, tigris_dispatch_kernel);

    TEST_ASSERT(out_on != NULL && out_off != NULL,
                "both flagged and cleared runs produced output");
    if (out_on && out_off) {
        TEST_ASSERT_EQ(len_on, len_off, "output length matches");
        TEST_ASSERT(len_on == len_off &&
                    memcmp(out_on, out_off, len_on) == 0,
                    "line-buffered output is byte-identical to recompute");
    }
#ifdef TIGRIS_COUNT_KERNEL_ROWS
    printf("    rows: line_buffered=%lu recompute=%lu (unique=%d)\n",
           rows_on, rows_off, 3 * out_h);
    TEST_ASSERT(rows_off > 0 && rows_on > 0, "row counter recorded work");
    TEST_ASSERT(rows_on < rows_off,
                "line-buffered computes materially fewer rows than recompute");
    /* Recompute must drop by a wide margin (interior tiles carry the halo). */
    TEST_ASSERT(rows_off - rows_on >= (unsigned long)(2 * out_h) / 3,
                "recompute reduction is material, not marginal");
    /* The three stages together emit 3*out_h unique output rows. The roll must
     * land near that (tile 0 and the last tile still re-establish boundary
     * halo), well below the recompute total. */
    unsigned long unique_rows = (unsigned long)(3 * out_h);
    TEST_ASSERT(rows_on < unique_rows + (unsigned long)unique_rows / 3,
                "line-buffered total approaches unique output rows (~1x)");
#endif
    free(out_on);
    free(out_off);
}

static void test_exec_chain_buffer_bound(void)
{
    uint8_t bytes[sizeof(k_linebuf_conv_chain_plan)];
    memcpy(bytes, k_linebuf_conv_chain_plan, sizeof(bytes));
    /* The 28K run keeps partial-band coverage; 32K must fit four rows. */
    bytes[24] = 0x00;
    bytes[25] = 0x80;
    uint32_t length = 0;
    unsigned long rows = 0;
    uint8_t *output = run_chain_plan_with_flag(
        bytes, sizeof(bytes), 1, &length, &rows, tigris_dispatch_kernel);
    TEST_ASSERT(output != NULL, "padded chain fits the 32K arena");
#ifdef TIGRIS_COUNT_KERNEL_ROWS
    TEST_ASSERT_EQ(g_tigris_chain_tile_h, 4,
                   "backward halo already supplies padded boundary rows");
    TEST_ASSERT_EQ(g_tigris_chain_num_tiles, 16,
                   "four-row bands cover the 64-row output");
#endif
    free(output);
}

/*
 * A rollable chain with a HEIGHT-PRESERVING op between two spatial ops:
 * float32 Conv -> Sigmoid -> Conv, input [1,3,64,64] -> [1,8,64,64], every
 * Conv padded 3x3 stride 1 (composed halo 2). The compiler keeps the Sigmoid
 * as its own chain stage, so on interior tiles it rolls just like the Convs,
 * but unlike a Conv it does not reconstruct the global input row inside the
 * kernel: it computes Y[i] = f(X[i]) over the literal offsets. With the input
 * offset wrongly pinned to 0 while the output offset is the overlap, the
 * Sigmoid reads the carried rows instead of the new rows and silently shifts
 * its result, so the line-buffered output diverges from the recompute path.
 * This fixture drives that divergence. Regenerate (from ../tigris, same
 * branch) with a Conv,Sigmoid,Conv graph compiled at a 32K budget; see
 * test/gen note in the task history. The head stage's compiled line-buffered
 * bit is 0; the test sets it itself, exactly like the all-Conv fixture above.
 */
static const uint8_t k_linebuf_conv_sig_chain_plan[] = {
    0x54, 0x47, 0x52, 0x53, 0x05, 0x00, 0x00, 0x00, 0xa0, 0x08, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x04, 0x00, 0x03, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0xc0, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0xa0, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0xa0, 0x01, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x10, 0x02, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x58, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x04, 0x01, 0x02, 0xff, 0xff, 0x00,
    0x0e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x04, 0x00, 0x04, 0x01,
    0x04, 0xff, 0xff, 0x00, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x08, 0x00, 0x04, 0x01, 0x00, 0xff, 0xff, 0x00, 0x1a, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x0c, 0x00, 0x04, 0x01, 0x00, 0xff, 0xff, 0x00,
    0x20, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
    0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x80,
    0x7f, 0x00, 0x27, 0x00, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x01, 0x04, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x80, 0x7f, 0x00, 0x31, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x02,
    0x06, 0x00, 0x07, 0x00, 0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x01, 0x00,
    0x08, 0x00, 0x01, 0x00, 0x09, 0x00, 0x01, 0x00, 0x0a, 0x00, 0x01, 0x00,
    0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x06, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x0b, 0x00, 0x01, 0x00, 0x0c, 0x00, 0x01, 0x00,
    0x0d, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x0e, 0x00, 0x01, 0x00,
    0x0f, 0x00, 0x01, 0x00, 0x10, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x03, 0x00, 0x03, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
    0x02, 0x00, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x6d, 0x00, 0x77, 0x30, 0x00, 0x77, 0x31, 0x00, 0x69, 0x6e, 0x70, 0x75,
    0x74, 0x00, 0x6f, 0x75, 0x74, 0x70, 0x75, 0x74, 0x00, 0x6d, 0x69, 0x64,
    0x30, 0x00, 0x6d, 0x69, 0x64, 0x30, 0x73, 0x00, 0x43, 0x6f, 0x6e, 0x76,
    0x5f, 0x30, 0x00, 0x53, 0x69, 0x67, 0x6d, 0x6f, 0x69, 0x64, 0x5f, 0x31,
    0x00, 0x43, 0x6f, 0x6e, 0x76, 0x5f, 0x32, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xb0, 0x01, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0xb0, 0x01, 0x00, 0x00, 0x80, 0x04, 0x00, 0x00,
    0xbf, 0xd2, 0x21, 0xbd, 0xe0, 0xd9, 0x0c, 0x3d, 0xf0, 0x50, 0x8b, 0xbc,
    0x7c, 0x58, 0xd0, 0xbd, 0xce, 0xdb, 0x30, 0xbd, 0x32, 0x51, 0x77, 0xbd,
    0xc6, 0x1c, 0xf7, 0x3c, 0x3e, 0x6e, 0x45, 0x3d, 0xb3, 0x2e, 0x95, 0xbb,
    0x78, 0x6e, 0x18, 0x3d, 0x77, 0xcd, 0xa8, 0xbd, 0x3a, 0xe2, 0x2e, 0x3d,
    0x07, 0xb2, 0x7d, 0xbc, 0x5a, 0x06, 0x88, 0xbc, 0xc7, 0x48, 0x1e, 0x3c,
    0x70, 0x74, 0x96, 0x3c, 0x95, 0x1d, 0xb3, 0xbc, 0xa4, 0xc2, 0x0b, 0xb9,
    0xf6, 0x24, 0xaf, 0x3d, 0x15, 0x00, 0xb1, 0xbd, 0xea, 0x4d, 0x90, 0xbd,
    0x5c, 0x40, 0x59, 0x3d, 0x7c, 0xc7, 0xb4, 0xbb, 0x4f, 0x37, 0xcd, 0x3c,
    0xaa, 0xec, 0x10, 0x3d, 0x30, 0x4a, 0xa8, 0x3d, 0x99, 0xf4, 0xc6, 0x3c,
    0x7d, 0x58, 0x89, 0x3d, 0x28, 0xc4, 0x47, 0x3c, 0x0c, 0x2f, 0xbd, 0xbd,
    0xa3, 0x7a, 0x98, 0x3d, 0xa2, 0x68, 0x95, 0x3c, 0x86, 0x47, 0x9a, 0xbd,
    0x94, 0x05, 0x0d, 0x3d, 0x3d, 0xb4, 0x19, 0x3d, 0xd0, 0xbf, 0x57, 0xbd,
    0xf9, 0x2e, 0xa8, 0xbd, 0x94, 0x5d, 0x8b, 0x3c, 0x83, 0xa9, 0x34, 0x3d,
    0xfb, 0xfb, 0x92, 0xbd, 0x2b, 0x71, 0x90, 0xbd, 0xab, 0x62, 0x38, 0x3d,
    0xb1, 0xdd, 0x60, 0xbd, 0xda, 0x13, 0xfb, 0x3d, 0xe5, 0x56, 0x95, 0x3d,
    0x3f, 0x9a, 0x71, 0x3c, 0x60, 0xcf, 0x95, 0x3d, 0x0a, 0x63, 0xdb, 0x3d,
    0x5e, 0x3a, 0x21, 0xbd, 0xe7, 0xf7, 0x9b, 0x3d, 0x1f, 0x5d, 0xd5, 0x3c,
    0xbe, 0x18, 0x86, 0x3d, 0x9e, 0x15, 0x19, 0xbd, 0x81, 0x3a, 0x91, 0x3c,
    0x8e, 0xaf, 0x94, 0xbc, 0xca, 0x86, 0x85, 0x3b, 0x47, 0xfb, 0x41, 0xbd,
    0xac, 0xd0, 0x89, 0xbc, 0xaf, 0x76, 0x68, 0x3c, 0x5d, 0x47, 0x8f, 0x3d,
    0x36, 0x1d, 0x6d, 0xbd, 0x6b, 0x87, 0xe0, 0xbc, 0xde, 0x11, 0xa5, 0xbc,
    0x46, 0x39, 0xd1, 0x3c, 0xa6, 0x97, 0x4b, 0xbc, 0x0c, 0x5c, 0x96, 0xbc,
    0xa7, 0x52, 0x82, 0x3c, 0xaa, 0xa3, 0x81, 0xbc, 0x76, 0xd2, 0xdc, 0xbd,
    0x1f, 0xf8, 0xa5, 0xbc, 0x53, 0x89, 0x69, 0xbc, 0x88, 0xf5, 0xf7, 0xbd,
    0x07, 0x02, 0x26, 0xbd, 0xa7, 0xa1, 0xf4, 0xbc, 0x8b, 0xa1, 0x16, 0x3d,
    0xd5, 0x2a, 0xbb, 0x3c, 0xcf, 0x5b, 0xa2, 0x3c, 0x32, 0x74, 0x5f, 0xbd,
    0x34, 0xc0, 0x85, 0x3d, 0xa0, 0x17, 0x85, 0x3d, 0x59, 0xed, 0x24, 0x3d,
    0x10, 0xe4, 0x25, 0x3b, 0x73, 0xcf, 0x0f, 0xbd, 0x8a, 0xa6, 0x7e, 0xbd,
    0x07, 0x30, 0x4d, 0x3c, 0x17, 0x90, 0x8e, 0xbd, 0xbc, 0xe1, 0x73, 0xbd,
    0xc9, 0x87, 0x88, 0x3d, 0xe7, 0xa9, 0xdf, 0x3c, 0x0b, 0x5c, 0xab, 0xbc,
    0xd7, 0x17, 0x6d, 0xbb, 0x87, 0x1a, 0xb8, 0xbd, 0x7d, 0x74, 0x55, 0x3b,
    0x8d, 0x39, 0x27, 0xbe, 0x61, 0x24, 0x7f, 0xbd, 0x54, 0x59, 0x8a, 0xbc,
    0x05, 0x09, 0xb2, 0xbd, 0x72, 0xb6, 0xde, 0x3b, 0x43, 0x0d, 0xcc, 0x3d,
    0xee, 0x31, 0x47, 0x3d, 0x5e, 0x02, 0xa7, 0x3b, 0xe0, 0x58, 0xf7, 0xbc,
    0xc7, 0x75, 0xcc, 0x3d, 0x4b, 0x05, 0x54, 0xbc, 0x58, 0x1e, 0x02, 0x3d,
    0xcc, 0x34, 0x9d, 0xbb, 0x1d, 0xc8, 0x59, 0x3d, 0x58, 0x30, 0xf0, 0xbc,
    0x3e, 0x26, 0x00, 0x3d, 0xef, 0x5c, 0xd8, 0x3d, 0xff, 0x09, 0x1b, 0x3d,
    0xc6, 0xe5, 0xcc, 0xbd, 0x7e, 0xa0, 0xdd, 0x3d, 0xb0, 0x05, 0xc1, 0x3d,
    0x51, 0xff, 0x8f, 0x3d, 0x13, 0xad, 0x46, 0xbc, 0xd8, 0xb1, 0x43, 0x3d,
    0xad, 0x4b, 0x94, 0xbd, 0x67, 0xfc, 0x9e, 0xbc, 0x23, 0x14, 0xcf, 0xbd,
    0x4a, 0x3b, 0x5d, 0xbd, 0x07, 0x75, 0x72, 0xbc, 0x28, 0x93, 0x93, 0x3c,
    0xd5, 0x83, 0x33, 0x3d, 0x59, 0x2b, 0xf3, 0xbc, 0xca, 0x3d, 0xf7, 0xbc,
    0xa4, 0x44, 0x8e, 0xbd, 0x6a, 0x85, 0xc3, 0x3d, 0xae, 0x60, 0x30, 0x3d,
    0xd3, 0x23, 0x97, 0xbc, 0xca, 0x0b, 0x5d, 0x3d, 0x6d, 0xba, 0x9a, 0x3d,
    0xde, 0xf6, 0x0f, 0xbb, 0x95, 0xf2, 0x4b, 0x3d, 0x0f, 0xce, 0xf4, 0x3d,
    0x73, 0xc4, 0x4d, 0x3c, 0xa2, 0x38, 0x74, 0x3d, 0xec, 0x35, 0xc7, 0xbc,
    0xe5, 0x92, 0x0c, 0x3d, 0xb0, 0x01, 0xf0, 0x3c, 0x78, 0xe2, 0xc6, 0xbd,
    0x79, 0x13, 0x36, 0xbd, 0xa4, 0x7a, 0x63, 0x3a, 0xb3, 0x61, 0xfc, 0xbc,
    0x6e, 0x5f, 0x80, 0x3c, 0x73, 0x41, 0xe0, 0xbd, 0xc5, 0x1e, 0x87, 0xbd,
    0x1b, 0x46, 0x67, 0xba, 0x7a, 0x07, 0x80, 0x3c, 0x0c, 0x99, 0x43, 0x3d,
    0xeb, 0x84, 0x0a, 0xbd, 0x08, 0x9f, 0x6e, 0xbd, 0xe7, 0x11, 0x46, 0x3b,
    0x60, 0x9e, 0xd4, 0xbc, 0xd6, 0x30, 0x74, 0xbd, 0x5c, 0x5b, 0x22, 0x3d,
    0x1a, 0x3c, 0x09, 0xbe, 0xb3, 0x5b, 0x76, 0xbd, 0xb7, 0x57, 0x95, 0xbd,
    0xf1, 0x60, 0xbe, 0x3c, 0x4b, 0x50, 0x88, 0x3c, 0xd1, 0x7e, 0xd7, 0x3b,
    0x27, 0x6b, 0x56, 0x3d, 0x65, 0xe5, 0x55, 0x3d, 0x76, 0x9d, 0xd5, 0x3c,
    0x7a, 0x42, 0x2f, 0xbd, 0xf8, 0xbd, 0x8c, 0xba, 0x3a, 0xde, 0x00, 0xbc,
    0x6a, 0x4b, 0x15, 0xbd, 0x2a, 0x30, 0xdd, 0xbc, 0x74, 0x2d, 0xa1, 0x3c,
    0x95, 0x9d, 0xa6, 0xbc, 0x41, 0x9f, 0xc6, 0x3c, 0xd0, 0x07, 0x62, 0xbd,
    0x0a, 0xcc, 0xb2, 0x3d, 0x03, 0x2b, 0xe0, 0xbd, 0x76, 0x8c, 0x32, 0x3d,
    0xc0, 0xd0, 0x1b, 0xbd, 0xe2, 0x18, 0x06, 0x3d, 0xf0, 0x43, 0xdf, 0x3c,
    0x45, 0xc3, 0xa6, 0xbd, 0x92, 0x37, 0x69, 0x3d, 0x08, 0xe8, 0x55, 0xbd,
    0x1d, 0x87, 0xff, 0xbb, 0xd0, 0x0b, 0xe2, 0xbc, 0xba, 0x00, 0xa5, 0xbd,
    0xc3, 0x59, 0x10, 0x3b, 0xb8, 0x4a, 0x7a, 0x3c, 0x27, 0xcb, 0xbd, 0x3c,
    0x47, 0xeb, 0x3b, 0x3d, 0x9f, 0x4e, 0x51, 0x3d, 0x38, 0xb1, 0x2f, 0xbc,
    0x15, 0x60, 0x84, 0x3a, 0xba, 0xb0, 0x9f, 0x3c, 0x0b, 0x7f, 0x00, 0xbc,
    0x02, 0xb9, 0x2c, 0xbd, 0xcc, 0x4a, 0xf9, 0xbb, 0x5f, 0xac, 0x5d, 0xbd,
    0x17, 0x9a, 0xde, 0xbc, 0x40, 0x95, 0xbe, 0xbc, 0x3f, 0x72, 0xa6, 0x3c,
    0xa1, 0xa5, 0x96, 0xbd, 0x81, 0xc1, 0xa9, 0x3c, 0x5d, 0x16, 0x1f, 0x3d,
    0xbe, 0xe5, 0xc1, 0xbd, 0x56, 0xb8, 0x31, 0xbc, 0xd9, 0xd9, 0xe3, 0xbd,
    0x16, 0x4c, 0x96, 0xbd, 0xb6, 0xba, 0xd7, 0xb9, 0x1d, 0x7d, 0x8c, 0x3d,
    0x3d, 0x1c, 0x9f, 0x3c, 0xe5, 0x8c, 0x4b, 0xbd, 0xa4, 0xc6, 0x7e, 0x3d,
    0xb2, 0xbc, 0xb1, 0x3c, 0x6d, 0x8e, 0x97, 0xbd, 0x9b, 0x85, 0x57, 0x3c,
    0x71, 0xac, 0x1b, 0x3d, 0xe5, 0xc5, 0xe2, 0xbc, 0xfa, 0xff, 0xc1, 0x3c,
    0xaf, 0x1a, 0xa1, 0x3d, 0x57, 0x72, 0x85, 0xbb, 0xaa, 0xe6, 0x8a, 0xbc,
    0xda, 0x73, 0xcc, 0xba, 0x41, 0x0a, 0xf3, 0x3c, 0xe5, 0x87, 0xfb, 0xbc,
    0xf1, 0xc4, 0x89, 0xbd, 0xe7, 0x72, 0x0f, 0xbd, 0x61, 0x9e, 0x8e, 0xbd,
    0xb3, 0xcb, 0x07, 0x3d, 0xe5, 0xfe, 0xf5, 0xbc, 0xcd, 0x07, 0xaf, 0xbc,
    0x0d, 0x39, 0x44, 0xbc, 0x72, 0x81, 0xbf, 0xbc, 0xca, 0x9b, 0x3e, 0x3d,
    0xca, 0x40, 0x38, 0x3c, 0x46, 0xa8, 0xbe, 0x3d, 0x39, 0xfe, 0xd2, 0x3d,
    0x69, 0x73, 0x61, 0xbd, 0x03, 0xdf, 0x05, 0xbd, 0x82, 0x88, 0xbc, 0x3d,
    0x2c, 0xd8, 0x86, 0x3d, 0xfb, 0xb4, 0x91, 0xbc, 0xb9, 0xa7, 0xa2, 0x38,
    0x9b, 0xb3, 0x7f, 0xbd, 0x12, 0xe5, 0xc1, 0x3d, 0x23, 0xb8, 0x99, 0x3d,
    0xd7, 0x3f, 0xd2, 0xbc, 0x2c, 0x54, 0xaa, 0x3c, 0x52, 0x98, 0x56, 0xbd,
    0xe9, 0xfc, 0x5c, 0x3c, 0x05, 0xfd, 0xde, 0xbb, 0xe9, 0xd4, 0xd3, 0xba,
    0x5a, 0x7c, 0x07, 0xbe, 0xf5, 0x7b, 0x9c, 0xbd, 0xe3, 0xb2, 0xc2, 0xbd,
    0x66, 0xc0, 0xc0, 0x3c, 0xe9, 0xcb, 0x5b, 0x3c, 0xb0, 0x21, 0xc3, 0x3c,
    0x4b, 0x0b, 0xdb, 0xbb, 0x61, 0xd7, 0xa3, 0x3d, 0xa6, 0x7b, 0xcf, 0x3d,
    0x0a, 0x90, 0x8f, 0xbd, 0xc3, 0x7c, 0x28, 0x3c, 0xf2, 0x15, 0x63, 0xbd,
    0x4c, 0x6e, 0x1f, 0xbd, 0x2a, 0x06, 0x7d, 0x3a, 0xd1, 0x64, 0xda, 0x3c,
    0x8b, 0x22, 0x9f, 0xb8, 0x74, 0x9b, 0x8f, 0xbc, 0x4a, 0x36, 0x26, 0x3d,
    0xa1, 0x45, 0xce, 0x3d, 0xe9, 0x69, 0xff, 0xbd, 0xb5, 0x99, 0x42, 0x3d,
    0xf5, 0xb1, 0xab, 0x3d, 0xb5, 0x97, 0x8f, 0x3b, 0x86, 0xa9, 0xb3, 0xbd,
    0x7e, 0xe1, 0xcc, 0xbc, 0xba, 0xa8, 0x2b, 0xbd, 0xea, 0x48, 0x8d, 0xbb,
    0x80, 0xc5, 0xd0, 0x3b, 0xe7, 0x75, 0xcc, 0xbc, 0x09, 0xef, 0x29, 0x3c,
    0x2e, 0x8a, 0xb7, 0xbb, 0x3c, 0x18, 0xe3, 0xbd, 0x39, 0x65, 0x4f, 0x3c,
    0xfe, 0xd2, 0x34, 0x3c, 0x82, 0xd2, 0x0c, 0xbb, 0x62, 0xb0, 0x78, 0x3c,
    0x5a, 0x25, 0x84, 0x3d, 0x8c, 0x3f, 0xc5, 0xbb, 0xfe, 0x30, 0x0e, 0x3d,
    0x28, 0xb1, 0xfc, 0x3b, 0xa7, 0xe1, 0x3d, 0xbd, 0x6a, 0x82, 0xf2, 0xbd,
    0xd4, 0xd2, 0x42, 0xbc, 0x19, 0xfd, 0xc5, 0xbd, 0x31, 0x51, 0x20, 0xbd,
    0x02, 0x44, 0x1f, 0xbd, 0x3f, 0x87, 0x73, 0xbd, 0x9d, 0x0f, 0x07, 0xbe,
    0x00, 0x57, 0xfd, 0xba, 0xd8, 0xa4, 0x11, 0xba, 0x5b, 0x87, 0xa3, 0xbb,
    0xc6, 0x65, 0xb0, 0xbd, 0x47, 0xbb, 0xee, 0xbc, 0xbc, 0x91, 0x08, 0x3d,
    0x84, 0x20, 0x84, 0x3d, 0xbc, 0xac, 0xa5, 0x3d, 0x27, 0x73, 0xae, 0xbb,
    0xf8, 0x5a, 0x15, 0xbd, 0xb5, 0xc6, 0x8f, 0x3c, 0x23, 0xa0, 0x01, 0x3d,
    0x28, 0x7b, 0x1e, 0xbd, 0x74, 0x0f, 0xe8, 0x3c, 0x35, 0x58, 0xc6, 0xba,
    0xec, 0xc2, 0xaa, 0xbd, 0x2e, 0x19, 0x2c, 0x3d, 0xb2, 0x49, 0x27, 0x3d,
    0x2b, 0x03, 0x25, 0x3d, 0x85, 0x6b, 0x11, 0x3d, 0x22, 0x60, 0x59, 0x3c,
    0x2c, 0x00, 0x09, 0xbd, 0x5d, 0x3e, 0x0b, 0x3d, 0x8b, 0x92, 0x9c, 0xbd,
    0xd8, 0x4f, 0x93, 0x3b, 0x33, 0x8b, 0x9d, 0xbd, 0xe1, 0x2e, 0xe3, 0x3b,
    0x38, 0x65, 0x49, 0xbd, 0x99, 0xde, 0x2a, 0x3d, 0x04, 0xd5, 0x86, 0x3d,
    0x43, 0xaf, 0x9b, 0xbc, 0xd2, 0x27, 0x9d, 0xbb, 0x37, 0x50, 0x3f, 0xbc,
    0x61, 0x03, 0x98, 0x3b, 0x32, 0x74, 0xe7, 0xbb, 0x41, 0x96, 0x06, 0xbd,
    0x6f, 0xb0, 0x0f, 0x3d, 0xee, 0x7f, 0x1b, 0xbd, 0xb3, 0x3d, 0x8b, 0xbb,
    0xfb, 0x36, 0x9b, 0xbd, 0xfc, 0x5e, 0x1d, 0x3d, 0x91, 0x6e, 0x5d, 0xbd,
    0x75, 0xc4, 0x61, 0xbd, 0xcc, 0xd2, 0x68, 0xbd, 0x72, 0xd3, 0xbc, 0xbd,
    0x44, 0xdf, 0x3a, 0xbc, 0x8d, 0x92, 0xa2, 0xbd, 0x74, 0xfb, 0x0c, 0xbd,
    0xab, 0xef, 0x34, 0xbc, 0x30, 0x54, 0x50, 0x3d, 0x8c, 0x96, 0xe4, 0x3c,
    0xf8, 0x27, 0xae, 0x3c, 0xdc, 0x30, 0x8e, 0x3c, 0x2b, 0xcc, 0x08, 0xbd,
    0x57, 0x33, 0x86, 0x3d, 0x8f, 0x0b, 0x80, 0xbd, 0xeb, 0x6b, 0x09, 0xbd,
    0xcd, 0xf2, 0x8a, 0x3c, 0xf2, 0xb0, 0xb6, 0x3c, 0x3d, 0xb7, 0x51, 0x3d,
    0x98, 0x9e, 0x83, 0xbb, 0xaa, 0x74, 0xe7, 0x3c, 0x21, 0x0c, 0x05, 0xbd,
    0xfb, 0x85, 0x63, 0xbd, 0xe0, 0x2c, 0x5f, 0x3d, 0x8b, 0x0b, 0x9b, 0x3d,
    0xfe, 0x08, 0x3f, 0xbc, 0x43, 0x33, 0x98, 0xbd, 0xc9, 0x8b, 0x35, 0x3d,
    0x64, 0x4c, 0x36, 0x3d, 0xb7, 0x5c, 0xf2, 0x3c, 0x09, 0xb2, 0xd9, 0x3d,
    0xc9, 0x9d, 0x99, 0x3b, 0x83, 0xa8, 0xaa, 0xbc, 0x3a, 0x37, 0xaa, 0x3b,
    0x25, 0x08, 0xb2, 0xbd, 0x7e, 0xed, 0x99, 0x3a, 0x82, 0xc4, 0xb6, 0x3c,
    0x12, 0x4d, 0x3c, 0xbd, 0xfe, 0x91, 0x07, 0xbd, 0x59, 0x9b, 0x36, 0x3c,
    0xf7, 0x81, 0xf1, 0x3c, 0xf1, 0x78, 0x89, 0xbd, 0xef, 0xe8, 0xad, 0x3c,
    0xbe, 0x26, 0x30, 0x3c, 0x59, 0x21, 0x28, 0x3d, 0xaf, 0x40, 0xee, 0xbc,
    0x62, 0xa5, 0x38, 0xbb, 0x74, 0xf3, 0x01, 0x3d, 0xbb, 0xda, 0xb1, 0xbc,
    0xba, 0x44, 0x1c, 0xbd, 0xdb, 0xed, 0x43, 0x3c, 0xad, 0x53, 0xb4, 0x3d,
    0x9b, 0x6e, 0x52, 0x3d, 0x9c, 0x6d, 0xd3, 0x3d, 0xb5, 0xa9, 0x96, 0x3d,
};

/*
 * The int8 analogue of the pointwise-roll chain: QDQ Conv -> Sigmoid -> Conv,
 * input [1,3,64,64] -> [1,8,64,64], padded 3x3 stride 1 (composed halo 2).
 * QDQ folding fuses the Sigmoid into the first Conv's stage, so here the
 * height-preserving op is a post-spatial pointwise op WITHIN a stage rather
 * than a standalone stage, exercising the same in_row_start path through the
 * s8 kernels (sigmoid_s8 honors the row offsets). Model input and output are
 * int8 (dtype 3); dispatch with tigris_dispatch_kernel_s8. Regenerate (from
 * ../tigris, same branch) from the QDQ Conv,Sigmoid,Conv graph at a 32K
 * budget. The head stage's compiled line-buffered bit is 0; the test sets it.
 */
static const uint8_t k_linebuf_s8_conv_sig_chain_plan[] = {
    0x54, 0x47, 0x52, 0x53, 0x05, 0x00, 0x00, 0x00, 0x64, 0x04, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x04, 0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x80, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x02, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0xc0, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x80, 0x01, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0xa0, 0x01, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0xe0, 0x01, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x28, 0x02, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0xd0, 0x03, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x30, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x02, 0x02, 0x00, 0x00,
    0x0e, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x04, 0x00, 0x04, 0x03,
    0x00, 0x03, 0x00, 0x00, 0x15, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00,
    0x08, 0x00, 0x04, 0x03, 0x00, 0x04, 0x00, 0x00, 0x1d, 0x00, 0x00, 0x00,
    0x00, 0x80, 0x00, 0x00, 0x0c, 0x00, 0x04, 0x03, 0x04, 0x05, 0x00, 0x00,
    0x24, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
    0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x80,
    0x7f, 0x00, 0x2b, 0x00, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x04, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x80, 0x7f, 0x00, 0x35, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01,
    0x06, 0x00, 0x07, 0x00, 0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00,
    0x08, 0x00, 0x02, 0x00, 0x0a, 0x00, 0x01, 0x00, 0x0b, 0x00, 0x01, 0x00,
    0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x1a, 0x00, 0x00, 0x00,
    0x00, 0xc0, 0x00, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x0d, 0x00, 0x01, 0x00,
    0x0e, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x02, 0x00,
    0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x02, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x6d, 0x00, 0x77, 0x30, 0x00, 0x77, 0x31, 0x00, 0x69, 0x6e, 0x70, 0x75,
    0x74, 0x00, 0x63, 0x30, 0x5f, 0x72, 0x61, 0x77, 0x00, 0x73, 0x69, 0x67,
    0x5f, 0x72, 0x61, 0x77, 0x00, 0x63, 0x31, 0x5f, 0x72, 0x61, 0x77, 0x00,
    0x43, 0x6f, 0x6e, 0x76, 0x5f, 0x34, 0x00, 0x53, 0x69, 0x67, 0x6d, 0x6f,
    0x69, 0x64, 0x5f, 0x37, 0x00, 0x43, 0x6f, 0x6e, 0x76, 0x5f, 0x31, 0x32,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6c, 0x00, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x20, 0x01, 0x00, 0x00,
    0x0a, 0x05, 0xf8, 0xfd, 0x01, 0xfd, 0xf6, 0x07, 0x06, 0xfc, 0xfd, 0x01,
    0x09, 0x00, 0xfc, 0x01, 0xfd, 0x00, 0xff, 0x00, 0xf9, 0x01, 0x0a, 0xfa,
    0x02, 0xf8, 0xfc, 0x03, 0xf5, 0x09, 0xfe, 0x01, 0x01, 0x00, 0xff, 0xfe,
    0x07, 0x04, 0xfa, 0xfe, 0x04, 0xfd, 0x07, 0xf8, 0xf8, 0xfb, 0x00, 0x08,
    0x0b, 0x0d, 0x00, 0xf9, 0xfe, 0xfc, 0x05, 0x07, 0x04, 0xfb, 0x02, 0x05,
    0x03, 0x06, 0xff, 0x04, 0xf4, 0xfe, 0x06, 0x04, 0x01, 0x02, 0x04, 0xfb,
    0x07, 0x00, 0x00, 0x00, 0x06, 0x05, 0x04, 0x0b, 0xff, 0xff, 0x06, 0xfa,
    0xfc, 0xfe, 0xfb, 0x06, 0x03, 0xff, 0x01, 0x0e, 0xf8, 0x01, 0xfa, 0x0a,
    0x03, 0x02, 0xfb, 0x06, 0x04, 0x06, 0xfc, 0x08, 0x03, 0xfe, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x09, 0xfd, 0x02, 0xfd, 0xfc, 0xf9, 0x02, 0x00,
    0xfb, 0x02, 0x05, 0x02, 0xfe, 0x02, 0x03, 0xfe, 0xfa, 0xfc, 0x07, 0x03,
    0x08, 0x03, 0xfc, 0x07, 0x04, 0x07, 0xfe, 0xf7, 0x03, 0xfd, 0x04, 0xf5,
    0x07, 0x01, 0xfe, 0x04, 0xfc, 0x02, 0x04, 0x01, 0x07, 0xf6, 0x05, 0xff,
    0x0e, 0x02, 0x01, 0xfe, 0xff, 0x01, 0x08, 0x03, 0xfe, 0x07, 0x06, 0xfd,
    0x00, 0x01, 0xfd, 0xf5, 0x01, 0x02, 0xf4, 0xfe, 0x00, 0xfb, 0xfb, 0x05,
    0xfb, 0x01, 0x00, 0xfc, 0x03, 0x07, 0xfc, 0xf3, 0x03, 0xf9, 0x00, 0xfe,
    0x00, 0x08, 0xf7, 0x06, 0x02, 0x00, 0xff, 0xfd, 0xfb, 0x03, 0xf7, 0x03,
    0x00, 0x02, 0x00, 0xfd, 0x08, 0x00, 0x04, 0x08, 0x00, 0x05, 0x03, 0xf6,
    0xfa, 0x00, 0xff, 0xfd, 0xfe, 0xfa, 0x05, 0x04, 0x03, 0x02, 0x04, 0xfe,
    0x00, 0x05, 0x00, 0xfc, 0x01, 0x04, 0xf7, 0xfe, 0xf5, 0x01, 0x03, 0xfb,
    0x0a, 0x00, 0x03, 0x09, 0x01, 0xfb, 0xfb, 0x09, 0xfd, 0x02, 0xfe, 0xf6,
    0x07, 0xfa, 0x01, 0xfe, 0x08, 0x01, 0x01, 0x04, 0x07, 0xf7, 0xff, 0xfe,
    0x0a, 0x04, 0x01, 0x0b, 0x06, 0x02, 0x01, 0xfb, 0x02, 0xff, 0xf9, 0xfd,
    0x02, 0x01, 0xfa, 0xf6, 0x07, 0xf7, 0x06, 0x04, 0x02, 0xfe, 0xfc, 0xfe,
    0xf8, 0xfd, 0xff, 0x03, 0x03, 0xfb, 0xfe, 0xfc, 0x0c, 0x06, 0x05, 0x01,
    0x03, 0xfb, 0x00, 0x01, 0xfe, 0xfe, 0x02, 0x04, 0xfe, 0x04, 0x07, 0x06,
    0x04, 0xf8, 0x00, 0x05, 0xf7, 0x01, 0x07, 0x03, 0xfe, 0xfa, 0x04, 0xfd,
    0xf8, 0x01, 0x05, 0xfe, 0x03, 0xfd, 0x07, 0x07, 0xfa, 0x05, 0x01, 0x06,
    0xfe, 0xff, 0x00, 0x04, 0x00, 0x02, 0x0f, 0xfc, 0x02, 0x0d, 0x01, 0xfe,
    0x03, 0xff, 0x01, 0x0e, 0xfa, 0xff, 0x01, 0xfa, 0x03, 0xf6, 0xfb, 0xf9,
    0xf7, 0x02, 0x04, 0x00, 0xf9, 0xf3, 0xfc, 0xfa, 0xfa, 0xfc, 0x05, 0xfe,
    0xf9, 0xf7, 0xfd, 0x02, 0xfa, 0x01, 0x04, 0x03, 0xff, 0x03, 0xf3, 0x00,
    0x04, 0xfd, 0xfe, 0xf8, 0x01, 0xff, 0x02, 0xfa, 0x04, 0x03, 0xfa, 0x02,
    0xfe, 0x06, 0xf3, 0x04, 0x06, 0x00, 0x01, 0x00, 0x0a, 0xd7, 0xa3, 0x3c,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x0a, 0xd7, 0xa3, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x02, 0x00,
    0x03, 0x00, 0x00, 0x00, 0xcd, 0xcc, 0x4c, 0x3d, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x04, 0x00, 0x05, 0x00, 0x00, 0x00, 0x0a, 0xd7, 0xa3, 0x3d,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x06, 0x00, 0x07, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x80, 0x3b, 0x80, 0xff, 0xff, 0xff, 0x01, 0x00, 0x08, 0x00,
    0x09, 0x00, 0x00, 0x00, 0x0a, 0xd7, 0xa3, 0x3d, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x0a, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x00, 0x85, 0xeb, 0x51,
    0xfb, 0xff, 0xff, 0xff, 0x00, 0x85, 0xeb, 0x51, 0xfb, 0xff, 0xff, 0xff,
    0x80, 0x66, 0x66, 0x66, 0xfc, 0xff, 0xff, 0xff, 0x80, 0x66, 0x66, 0x66,
    0xfa, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x40, 0xf9, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x40, 0xf7, 0xff, 0xff, 0xff,
};


static int reject_empty_band(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t index,
    tigris_mem_t *mem, void *ctx)
{
    if (mem->tile.active && mem->tile.out_h == 0)
        return -1;
    return tigris_dispatch_kernel(plan, op, index, mem, ctx);
}

static void test_exec_chain_fully_carried_band(void)
{
    printf("  test_exec_chain_fully_carried_band...\n");
    uint8_t bytes[sizeof(k_linebuf_conv_sig_chain_plan)];
    memcpy(bytes, k_linebuf_conv_sig_chain_plan, sizeof(bytes));
    /* Small bands carry the complete boundary halo into the final tile. */
    bytes[24] = 0;
    bytes[25] = 0x64;
    uint32_t length_on = 0, length_off = 0;
    unsigned long rows_on = 0, rows_off = 0;
    uint8_t *on = run_chain_plan_with_flag(
        bytes, sizeof(bytes), 1, &length_on, &rows_on, reject_empty_band);
#ifdef TIGRIS_COUNT_KERNEL_ROWS
    TEST_ASSERT_EQ(g_tigris_chain_tile_h, 3,
                   "the partial last band reuses the complete upstream halo");
#endif
    uint8_t *off = run_chain_plan_with_flag(
        bytes, sizeof(bytes), 0, &length_off, &rows_off, reject_empty_band);
    TEST_ASSERT(on != NULL && off != NULL,
                "carried rows need no empty kernel dispatch");
    if (on && off) {
        TEST_ASSERT_EQ(length_on, length_off, "carried output length matches");
        TEST_ASSERT(length_on == length_off && memcmp(on, off, length_on) == 0,
                    "carried boundary rows match recomputation");
    }
    free(on);
    free(off);
}

/*
 * A chain member that opens with a 1x1 stride-2 Conv ahead of two 3x3 Convs:
 * QDQ Conv 3x3 -> Conv 1x1 s2 -> Conv 3x3 -> Conv 3x3, 4 channels, input
 * [1,4,32,32] -> [1,4,16,16], float model input and output. The compiler
 * forms the chain [Conv] + [Conv 1x1 s2, Conv, Conv] at tile height 5 with
 * the line-buffered flag set. A kernel shorter than its stride reads r input
 * rows into (r - kernel) / stride + 1 output rows, so each band after the
 * strided Conv must hold that many rows. Regenerate by compiling the
 * strided-pointwise contract chain case of the compiler at its 6K budget.
 */
static const uint8_t k_strided_pointwise_chain_plan[] = {
    0x54, 0x47, 0x52, 0x53, 0x0c, 0x00, 0x00, 0x00, 0xc4, 0x04, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x05, 0x00, 0x04, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x18, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x04, 0x00, 0x05, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x90, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0xe0, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0xc0, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0xc0, 0x01, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0xf0, 0x01, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x40, 0x02, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x50, 0x02, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x40, 0x04, 0x00, 0x00,
    0x0e, 0x00, 0x00, 0x00, 0xc0, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03,
    0x02, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00,
    0x04, 0x00, 0x04, 0x03, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x04, 0x00, 0x00, 0x08, 0x00, 0x04, 0x03, 0x00, 0x02, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x0c, 0x00, 0x04, 0x03,
    0x00, 0x03, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00,
    0x10, 0x00, 0x04, 0x03, 0x04, 0x04, 0x00, 0x01, 0x02, 0x00, 0x00, 0x00,
    0x01, 0x01, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x03, 0x03, 0x01, 0x01,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x04, 0x00, 0x05, 0x00, 0x01, 0x01,
    0x02, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x80, 0x7f, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x06, 0x00, 0x07, 0x00,
    0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x02, 0x00, 0xff, 0xff, 0x00, 0x80,
    0x7f, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x08, 0x00,
    0x09, 0x00, 0x03, 0x03, 0x01, 0x01, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x03, 0x00, 0xff, 0xff,
    0x00, 0x80, 0x7f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x20, 0x00, 0x00, 0x0a, 0x00, 0x01, 0x00, 0x0b, 0x00, 0x01, 0x00,
    0x0c, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00,
    0x05, 0x00, 0x01, 0x00, 0x00, 0x14, 0x00, 0x00, 0x0d, 0x00, 0x03, 0x00,
    0x10, 0x00, 0x01, 0x00, 0x11, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x01, 0x00, 0x02, 0x00, 0x02, 0x00, 0x03, 0x00, 0x03, 0x00, 0x04, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00,
    0x01, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00,
    0x20, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x20, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x6d, 0x00, 0x00, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x00, 0x6f, 0x75, 0x74,
    0x70, 0x75, 0x74, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x90, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x90, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0xa0, 0x00, 0x00, 0x00,
    0x90, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x30, 0x01, 0x00, 0x00,
    0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
    0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0xff, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xff, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0xff, 0x01, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00,
    0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0xff, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0x01, 0x00, 0xff, 0x00, 0x00, 0x00,
    0xff, 0x00, 0x01, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x01,
    0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0xff, 0x01, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x05, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x04, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x06, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x08, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x40, 0x17, 0x00, 0x00,
};

/*
 * Runs the strided-pointwise chain line-buffered and with the flag cleared in
 * a 64K arena and asserts byte-identical output, so every rolled band holds
 * all rows its op writes.
 */
static void test_exec_chain_bands_after_strided_pointwise(void)
{
    printf("  test_exec_chain_bands_after_strided_pointwise...\n");
    uint8_t bytes[sizeof(k_strided_pointwise_chain_plan)];
    memcpy(bytes, k_strided_pointwise_chain_plan, sizeof(bytes));
    tigris_plan_t plan;
    TEST_ASSERT_EQ(tigris_plan_load(bytes, (uint32_t)sizeof(bytes), &plan), TIGRIS_OK,
                   "load strided-pointwise chain plan");
    TEST_ASSERT_EQ(plan.stages[0].chain_len, 2, "chain length is 2");
    TEST_ASSERT_EQ(plan.stages[0].chain_tile_h, 5, "chain tile height is 5");
    TEST_ASSERT((plan.stages[0]._reserved1 & TIGRIS_STAGE_FLAG_LINE_BUFFERED) != 0,
                "head stage carries the line-buffered flag as compiled");
    /* A 64K fast budget holds the chain on both the line-buffered and the recompute path. */
    bytes[24] = 0x00;
    bytes[25] = 0x00;
    bytes[26] = 0x01;
    bytes[27] = 0x00;

    uint32_t len_on = 0, len_off = 0;
    unsigned long rows_on = 0, rows_off = 0;
    uint8_t *on = run_chain_plan_with_flag(
        bytes, sizeof(bytes), 1, &len_on, &rows_on, tigris_dispatch_kernel_s8);
#ifdef TIGRIS_COUNT_KERNEL_ROWS
    TEST_ASSERT_EQ(g_tigris_chain_tile_h, 5, "the arena keeps the plan's tile height");
    TEST_ASSERT_EQ(g_tigris_chain_num_tiles, 4,
                   "first, two interior and a partial last tile");
#endif
    uint8_t *off = run_chain_plan_with_flag(
        bytes, sizeof(bytes), 0, &len_off, &rows_off, tigris_dispatch_kernel_s8);
    TEST_ASSERT(on != NULL && off != NULL,
                "both flagged and cleared runs produced output");
    if (on && off) {
        TEST_ASSERT_EQ(len_on, len_off, "output length matches");
        TEST_ASSERT(len_on == len_off && memcmp(on, off, len_on) == 0,
                    "line-buffered strided-pointwise chain is byte-identical to recompute");
    }
    free(on);
    free(off);
}

/* Largest asymmetric-pad workspace each Conv call asks for, by op index. */
static uint32_t g_conv_pad_bytes[8];

static int record_conv_pad_bytes(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t index,
    tigris_mem_t *mem, void *ctx)
{
    if (op->op_type == TIGRIS_OP_CONV && index < 8) {
        const int32_t *x_shape = tigris_tensor_shape(
            plan, &plan->tensors[tigris_op_inputs(plan, op)[0]]);
        const int32_t *y_shape = tigris_tensor_shape(
            plan, &plan->tensors[tigris_op_outputs(plan, op)[0]]);
        tigris_accel_tile_view_t v;
        tigris_accel_tile_view(op, mem, x_shape, y_shape, &v);
        uint32_t needed = 0;
        if ((v.pad_top != v.pad_bottom || v.pad_left != v.pad_right) &&
            tigris_accel_esp_pad_workspace_fits(
                v.in_h, v.in_w, x_shape[3], v.pad_top, v.pad_bottom,
                v.pad_left, v.pad_right, UINT32_MAX, &needed) &&
            needed > g_conv_pad_bytes[index])
            g_conv_pad_bytes[index] = needed;
    }
    return tigris_dispatch_kernel_s8(plan, op, index, mem, ctx);
}

/*
 * The ESP-NN asymmetric-pad workspace of a chain Conv, sized from the tile
 * input rect, holds every edge-tile call of the strided-pointwise chain, in
 * which a 1x1 stride-2 Conv and two 3x3 Convs follow the padded 3x3 Conv.
 */
static void test_esp_pad_workspace_covers_chain_edge_tiles(void)
{
    printf("  test_esp_pad_workspace_covers_chain_edge_tiles...\n");
    uint8_t bytes[sizeof(k_strided_pointwise_chain_plan)];
    memcpy(bytes, k_strided_pointwise_chain_plan, sizeof(bytes));
    /* A 64K fast budget so both flag settings load. */
    bytes[24] = 0x00;
    bytes[25] = 0x00;
    bytes[26] = 0x01;
    bytes[27] = 0x00;
    for (int flag = 0; flag <= 1; flag++) {
        memset(g_conv_pad_bytes, 0, sizeof(g_conv_pad_bytes));
        uint32_t length = 0;
        unsigned long rows = 0;
        uint8_t *output = run_chain_plan_with_flag(
            bytes, sizeof(bytes), flag, &length, &rows, record_conv_pad_bytes);
        TEST_ASSERT(output != NULL, "strided-pointwise chain ran");
        free(output);
        TEST_ASSERT(g_conv_pad_bytes[0] > 0, "the head Conv ran an asymmetric edge tile");

        tigris_plan_t plan;
        TEST_ASSERT_EQ(tigris_plan_load(bytes, (uint32_t)sizeof(bytes), &plan), TIGRIS_OK,
                       "load strided-pointwise chain plan");
        for (uint16_t i = 0; i < plan.header->num_ops && i < 8; i++) {
            const tigris_op_t *op = &plan.ops[i];
            if (op->op_type != TIGRIS_OP_CONV)
                continue;
            const int32_t *x_shape = tigris_tensor_shape(
                &plan, &plan.tensors[tigris_op_inputs(&plan, op)[0]]);
            int32_t tile_h = 0, tile_w = 0;
            uint32_t reserved = 0;
            TEST_ASSERT(tigris_accel_esp_conv_tile_input_dims(
                            &plan, i, 0u, x_shape[1], x_shape[2], op->spatial.stride_h,
                            op->spatial.stride_w, op->spatial.kernel_h,
                            op->spatial.kernel_w, &tile_h, &tile_w),
                        "a chain Conv has a tile input rect");
            (void)tigris_accel_esp_pad_workspace_fits(
                tile_h, tile_w, x_shape[3], op->spatial.pad_top, op->spatial.pad_bottom,
                op->spatial.pad_left, op->spatial.pad_right, UINT32_MAX, &reserved);
            TEST_ASSERT(reserved >= g_conv_pad_bytes[i],
                        "the pad workspace holds every edge tile of the chain Conv");
        }
    }
}

/*
 * Runs the float and int8 Conv,Sigmoid,Conv chains with the line-buffered flag
 * set and cleared and asserts byte-identical model output. The rolled Sigmoid
 * must read the new input rows, not the carried overlap rows. The row counter
 * confirms a stage rolled, so the identity is not a single-tile equality.
 */
static void test_exec_chain_tiled_line_buffered_rolls_pointwise(void)
{
    static const struct {
        const char *label;
        const uint8_t *plan_bytes;
        size_t plan_len;
        tigris_kernel_fn kernel;
    } cases[] = {
        { "f32", k_linebuf_conv_sig_chain_plan,
          sizeof(k_linebuf_conv_sig_chain_plan), tigris_dispatch_kernel },
        { "s8", k_linebuf_s8_conv_sig_chain_plan,
          sizeof(k_linebuf_s8_conv_sig_chain_plan), tigris_dispatch_kernel_s8 },
    };

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        printf("  test_exec_chain_tiled_line_buffered_rolls_pointwise[%s]...\n",
               cases[c].label);

        uint32_t len_on = 0, len_off = 0;
        unsigned long rows_on = 0, rows_off = 0;
        uint8_t *out_on = run_chain_plan_with_flag(
            cases[c].plan_bytes, cases[c].plan_len, 1, &len_on, &rows_on,
            cases[c].kernel);
        uint8_t *out_off = run_chain_plan_with_flag(
            cases[c].plan_bytes, cases[c].plan_len, 0, &len_off, &rows_off,
            cases[c].kernel);

        TEST_ASSERT(out_on != NULL && out_off != NULL,
                    "both flagged and cleared runs produced output");
        if (out_on && out_off) {
            TEST_ASSERT_EQ(len_on, len_off, "output length matches");
            TEST_ASSERT(len_on == len_off &&
                        memcmp(out_on, out_off, len_on) == 0,
                        "line-buffered pointwise chain is byte-identical to recompute");
        }
#ifdef TIGRIS_COUNT_KERNEL_ROWS
        printf("    tile_h=%d tiles=%d rows: line_buffered=%lu recompute=%lu\n",
               g_tigris_chain_tile_h, g_tigris_chain_num_tiles, rows_on, rows_off);
        TEST_ASSERT(g_tigris_chain_num_tiles >= 3,
                    "run has tile 0, interior tile(s), and a last tile (rolling active)");
        TEST_ASSERT(rows_off > 0 && rows_on > 0, "row counter recorded work");
        TEST_ASSERT(rows_on < rows_off,
                    "line-buffered computes fewer rows, so a stage actually rolled");
#endif
        free(out_on);
        free(out_off);
    }
}

static void test_exec_error_strings(void)
{
    printf("  test_exec_error_strings...\n");
    TEST_ASSERT(strlen(tigris_exec_error_str(TIGRIS_EXEC_OK)) > 0, "OK string");
    TEST_ASSERT(strlen(tigris_exec_error_str(TIGRIS_EXEC_ERR_KERNEL)) > 0, "kernel string");
    TEST_ASSERT(strlen(tigris_exec_error_str(TIGRIS_EXEC_ERR_NO_STAGES)) > 0, "no_stages string");
    TEST_ASSERT(strlen(tigris_exec_error_str((tigris_exec_error_t)999)) > 0, "unknown string");
}

typedef struct {
    int calls;
    int tiled_calls;
} tile_probe_ctx_t;

static int tile_probe_kernel(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem, void *user_ctx)
{
    (void)plan;
    (void)op;
    (void)op_index;
    tile_probe_ctx_t *ctx = (tile_probe_ctx_t *)user_ctx;
    ctx->calls++;
    if (mem->tile.active)
        ctx->tiled_calls++;
    return 0;
}

static void test_exec_padding_range(void)
{
    printf("  test_exec_padding_range...\n");
    /* A three-tap dilated kernel spans 131071 rows. Removing its top
     * padding makes the effective bottom pad exceed the tile field. */
    for (int chained = 0; chained <= 1; chained++) {
        for (int invalid = 0; invalid <= 1; invalid++) {
            tigris_file_header_t header = {0};
            tigris_tensor_t tensors[3] = {0};
            tigris_op_t ops[2] = {0};
            tigris_stage_t stages[2] = {0};
            tigris_tile_plan_t tile_plan = {0};
            const uint16_t indices[] = {0, 1, 1, 2, 0, 1, 0, 1, 1, 2};
            const int32_t shapes[] = {1, 128, 1, 1};
            const uint16_t model_input = 0;
            const uint16_t model_output = chained ? 2 : 1;
            tigris_plan_t plan = {0};
            void *ptrs[3];
            TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t fast[1048576];
            TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[1024];
            uint8_t workspace[
                TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 2, 1, 0)];
            tigris_mem_t mem;
            tile_probe_ctx_t ctx = {0};

            header.version = TIGRIS_SCHEMA_VERSION_V9;
            header.num_tensors = chained ? 3 : 2;
            header.num_ops = chained ? 2 : 1;
            header.num_stages = chained ? 2 : 1;
            header.num_tile_plans = 1;
            header.num_model_inputs = 1;
            header.num_model_outputs = 1;
            for (uint16_t i = 0; i < header.num_tensors; i++) {
                tensors[i].ndim = 4;
                tensors[i].dtype = 3;
                tensors[i].size_bytes = 128;
            }
            for (uint16_t i = 0; i < header.num_ops; i++) {
                ops[i].op_type = i == 0 ? TIGRIS_OP_CONV : TIGRIS_OP_RELU;
                ops[i].num_inputs = 1;
                ops[i].num_outputs = 1;
                ops[i].inputs_off = 2u * i;
                ops[i].outputs_off = 2u * i + 1u;
                ops[i].weight_idx = TIGRIS_NO_WEIGHT;
                ops[i].bias_idx = TIGRIS_NO_WEIGHT;
                stages[i].ops_off = 4u + i;
                stages[i].ops_count = 1;
                stages[i].inputs_off = 6u + 2u * i;
                stages[i].inputs_count = 1;
                stages[i].outputs_off = 7u + 2u * i;
                stages[i].outputs_count = 1;
                stages[i].chain_id = chained ? 0 : TIGRIS_NO_CHAIN;
                stages[i].chain_len = chained ? 2 : 0;
            }
            ops[0].spatial.kernel_h = 3;
            ops[0].spatial.kernel_w = 1;
            ops[0].spatial.stride_h = 1;
            ops[0].spatial.stride_w = 1;
            ops[0].spatial.dilation_h = UINT16_MAX;
            ops[0].spatial.dilation_w = 1;
            ops[0].spatial.pad_top = invalid ? 0 : UINT16_MAX;
            ops[0].spatial.pad_bottom = UINT16_MAX;
            stages[0].chain_tile_h = 64;
            tile_plan.tileable = 1;
            tile_plan.axis = TIGRIS_TILE_AXIS_HEIGHT_OR_LENGTH;
            tile_plan.tile_height = 64;
            tile_plan.num_tiles = 2;
            tile_plan.original_height = 128;
            plan.header = &header;
            plan.tensors = tensors;
            plan.ops = ops;
            plan.stages = stages;
            plan.tile_plans = &tile_plan;
            plan.index_pool = indices;
            plan.shape_pool = shapes;
            plan.model_inputs = &model_input;
            plan.model_outputs = &model_output;

            TEST_ASSERT_EQ(tigris_mem_init(
                &mem, ptrs, header.num_tensors, fast,
                chained ? (uint32_t)sizeof(fast) : 192u, slow, sizeof(slow)),
                TIGRIS_MEM_OK, "padding-range memory init");
            TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
                           TIGRIS_MEM_OK, "padding-range input allocation");
            memset(ptrs[0], 0, tensors[0].size_bytes);
            tigris_exec_error_t result = tigris_run_with_workspace_buffer(
                &plan, &mem, tile_probe_kernel, &ctx, NULL,
                workspace, sizeof(workspace));
            TEST_ASSERT_EQ(result, invalid ? TIGRIS_EXEC_ERR_TILE : TIGRIS_EXEC_OK,
                           "padding must fit uint16 without wrapping");
            TEST_ASSERT(invalid ? ctx.calls == 0 : ctx.tiled_calls > 0,
                        "oversized padding rejected before kernel dispatch");
        }
    }
}

/* A 300-row pad and dilation 100 run in normal, tiled and chain mode against a
 * scalar reference. */
#define INPUT_H             512
#define OUTPUT_H            712
#define HIGH_PADDING        300u
#define DILATION_H          100u
#define KERNEL_H            5
#define NORMAL_FAST_SIZE    8192u
#define TILED_FAST_SIZE     4096u
#define SLOW_SIZE           8192u

typedef struct {
    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t ops[2];
    tigris_stage_t stages[2];
    int32_t shapes[12];
    uint16_t indices[PLAN_FIXTURE_POOL(2)];
    tigris_weight_entry_t weight_entries[2];
    TEST_ALIGNED(__alignof__(float)) uint8_t weight_blob[6 * sizeof(float)];
    char strings[1];
    tigris_plan_t plan;
} padding_fixture_t;

typedef enum {
    RUN_NORMAL,
    RUN_TILED,
    RUN_CHAIN
} padding_mode_t;

typedef struct {
    uint32_t max_pad_top;
    uint32_t max_pad_bottom;
    uint32_t dilated_calls;
    uint32_t tiled_dilated_calls;
} padding_observe_ctx_t;

static const float first_weights[KERNEL_H] = {
    0.5f, -1.0f, 1.5f, 2.0f, -0.75f
};
static const float second_weight = 1.25f;

static void build_padding_plan(padding_fixture_t *fx)
{
    memset(fx, 0, sizeof(*fx));
    plan_fixture_chain(&fx->plan, &fx->header, fx->tensors, fx->ops, fx->stages,
                       fx->indices, fx->shapes, 2, 0);

    fx->header.num_weights = 2;

    const int32_t heights[3] = {INPUT_H, OUTPUT_H, OUTPUT_H};
    for (uint16_t i = 0; i < 3; i++) {
        fx->tensors[i].size_bytes = (uint32_t)heights[i] * sizeof(float);
        fx->tensors[i].shape_off = (uint16_t)(i * 4);
        fx->tensors[i].ndim = 4;
        fx->tensors[i].dtype = 1; /* ONNX FLOAT */
        fx->tensors[i].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
        fx->shapes[i * 4] = 1;
        fx->shapes[i * 4 + 1] = heights[i];
        fx->shapes[i * 4 + 2] = 1;
        fx->shapes[i * 4 + 3] = 1;
    }
    fx->tensors[0].flags = TIGRIS_TENSOR_MODEL_INPUT;
    fx->tensors[2].flags = TIGRIS_TENSOR_MODEL_OUTPUT;

    for (uint16_t i = 0; i < 2; i++) {
        fx->ops[i].op_type = TIGRIS_OP_CONV;
        fx->ops[i].stage = (uint8_t)i;
        fx->ops[i].weight_idx = i;
        fx->ops[i].bias_idx = TIGRIS_NO_WEIGHT;
        fx->ops[i].spatial.kernel_w = 1;
        fx->ops[i].spatial.stride_h = 1;
        fx->ops[i].spatial.stride_w = 1;
        fx->ops[i].spatial.dilation_h = 1;
        fx->ops[i].spatial.dilation_w = 1;
        fx->ops[i].spatial.group = 1;
    }
    fx->ops[0].spatial.kernel_h = KERNEL_H;
    fx->ops[0].spatial.pad_top = HIGH_PADDING;
    fx->ops[0].spatial.pad_bottom = HIGH_PADDING;
    fx->ops[0].spatial.dilation_h = DILATION_H;
    fx->ops[1].spatial.kernel_h = 1;

    fx->weight_entries[0].offset = 0;
    fx->weight_entries[0].size_bytes = sizeof(first_weights);
    fx->weight_entries[1].offset = sizeof(first_weights);
    fx->weight_entries[1].size_bytes = sizeof(second_weight);
    memcpy(fx->weight_blob, first_weights, sizeof(first_weights));
    memcpy(fx->weight_blob + sizeof(first_weights),
           &second_weight, sizeof(second_weight));

    fx->plan.strings = fx->strings;
    fx->plan.weight_entries = fx->weight_entries;
    fx->plan.weight_blob = fx->weight_blob;
}

static void configure_padding_mode(padding_fixture_t *fx, padding_mode_t mode)
{
    for (uint16_t i = 0; i < 2; i++) {
        fx->stages[i].chain_id = TIGRIS_NO_CHAIN;
        fx->stages[i].chain_len = 0;
        fx->stages[i].chain_tile_h = 0;
    }
    if (mode == RUN_CHAIN) {
        for (uint16_t i = 0; i < 2; i++) {
            fx->stages[i].chain_id = 0;
            fx->stages[i].chain_len = 2;
        }
        fx->stages[0].chain_tile_h = 64;
    }
}

static int padding_observing_kernel(
    const tigris_plan_t *plan, const tigris_op_t *op,
    uint16_t op_index, tigris_mem_t *mem, void *user_ctx)
{
    padding_observe_ctx_t *ctx = (padding_observe_ctx_t *)user_ctx;
    if (op_index == 0) {
        ctx->dilated_calls++;
        if (mem->tile.active) {
            uint32_t pad_top = mem->tile.pad_top;
            uint32_t pad_bottom = mem->tile.pad_bottom;
            ctx->tiled_dilated_calls++;
            if (pad_top > ctx->max_pad_top)
                ctx->max_pad_top = pad_top;
            if (pad_bottom > ctx->max_pad_bottom)
                ctx->max_pad_bottom = pad_bottom;
        }
    }
    return tigris_dispatch_kernel(plan, op, op_index, mem, NULL);
}

static tigris_exec_error_t run_padding_plan(
    padding_fixture_t *fx, padding_mode_t mode, const float *input,
    float *output, padding_observe_ctx_t *observe, tigris_exec_stats_t *stats)
{
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[NORMAL_FAST_SIZE];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[SLOW_SIZE];
    tigris_mem_t mem;
    uint32_t fast_size = mode == RUN_NORMAL
        ? NORMAL_FAST_SIZE : TILED_FAST_SIZE;

    configure_padding_mode(fx, mode);
    memset(observe, 0, sizeof(*observe));
    memset(stats, 0, sizeof(*stats));

    tigris_mem_error_t merr = tigris_mem_init(
        &mem, ptrs, 3, fast, fast_size, slow, sizeof(slow));
    if (merr != TIGRIS_MEM_OK)
        return TIGRIS_EXEC_ERR_MEM;
    merr = tigris_mem_alloc_slow(&mem, 0, INPUT_H * sizeof(float));
    if (merr != TIGRIS_MEM_OK)
        return TIGRIS_EXEC_ERR_MEM;
    memcpy(ptrs[0], input, INPUT_H * sizeof(float));

    tigris_exec_error_t err = tigris_run(
        &fx->plan, &mem, padding_observing_kernel, observe, stats);
    if (err == TIGRIS_EXEC_OK && ptrs[2])
        memcpy(output, ptrs[2], OUTPUT_H * sizeof(float));
    return err;
}

static void compute_padding_expected(const float *input, float *expected)
{
    for (int oh = 0; oh < OUTPUT_H; oh++) {
        float acc = 0.0f;
        for (int kh = 0; kh < KERNEL_H; kh++) {
            int ih = oh - (int)HIGH_PADDING + kh * (int)DILATION_H;
            if (ih >= 0 && ih < INPUT_H)
                acc += input[ih] * first_weights[kh];
        }
        expected[oh] = acc * second_weight;
    }
}

static int padding_rows_close(const float *actual, const float *expected)
{
    for (int i = 0; i < OUTPUT_H; i++) {
        if (fabsf(actual[i] - expected[i]) > 1.0e-6f) {
            fprintf(stderr,
                    "  mismatch at row %d: got %.9g, expected %.9g\n",
                    i, (double)actual[i], (double)expected[i]);
            return 0;
        }
    }
    return 1;
}

static void test_exec_large_padding_and_dilation_modes(void)
{
    printf("  test_exec_large_padding_and_dilation_modes...\n");

    padding_fixture_t fx;
    float input[INPUT_H];
    float expected[OUTPUT_H];
    float normal[OUTPUT_H];
    float tiled[OUTPUT_H];
    float chain[OUTPUT_H];
    padding_observe_ctx_t normal_observe, tiled_observe, chain_observe;
    tigris_exec_stats_t normal_stats, tiled_stats, chain_stats;

    build_padding_plan(&fx);
    for (int i = 0; i < INPUT_H; i++)
        input[i] = (float)((i % 23) - 11) * 0.125f;
    compute_padding_expected(input, expected);

    TEST_ASSERT_EQ(sizeof(((tigris_tile_ctx_t *)0)->pad_top), sizeof(uint16_t),
                   "tile top padding stores schema-v2 width");
    TEST_ASSERT_EQ(sizeof(((tigris_tile_ctx_t *)0)->pad_bottom), sizeof(uint16_t),
                   "tile bottom padding stores schema-v2 width");

    TEST_ASSERT_EQ(run_padding_plan(&fx, RUN_NORMAL, input, normal,
                            &normal_observe, &normal_stats),
                   TIGRIS_EXEC_OK, "normal dilated plan succeeds");
    TEST_ASSERT_EQ(normal_stats.stages_normal, 2,
                   "normal mode executes both stages normally");
    TEST_ASSERT_EQ(normal_observe.dilated_calls, 1,
                   "normal mode executes dilated reference kernel");
    TEST_ASSERT_EQ(normal_observe.tiled_dilated_calls, 0,
                   "normal reference kernel has no tile override");
    TEST_ASSERT(padding_rows_close(normal, expected),
                "normal output matches scalar reference");

    TEST_ASSERT_EQ(run_padding_plan(&fx, RUN_TILED, input, tiled,
                            &tiled_observe, &tiled_stats),
                   TIGRIS_EXEC_OK, "standalone tiled dilated plan succeeds");
    TEST_ASSERT_EQ(tiled_stats.stages_tiled, 2,
                   "standalone mode tiles both stages");
    TEST_ASSERT(tiled_observe.tiled_dilated_calls > 1,
                "standalone dilated convolution spans tiles");
    TEST_ASSERT_EQ(tiled_observe.max_pad_top, HIGH_PADDING,
                   "standalone tile retains 300-row top padding");
    TEST_ASSERT_EQ(tiled_observe.max_pad_bottom, HIGH_PADDING,
                   "standalone tile retains 300-row bottom padding");
    TEST_ASSERT(padding_rows_close(tiled, expected),
                "standalone tiled output matches scalar reference");

    TEST_ASSERT_EQ(run_padding_plan(&fx, RUN_CHAIN, input, chain,
                            &chain_observe, &chain_stats),
                   TIGRIS_EXEC_OK, "chained dilated plan succeeds");
    TEST_ASSERT_EQ(chain_stats.stages_chain, 2,
                   "chain mode streams both stages");
    TEST_ASSERT(chain_observe.tiled_dilated_calls > 1,
                "chained dilated convolution spans tiles");
    TEST_ASSERT_EQ(chain_observe.max_pad_top, HIGH_PADDING,
                   "chain tile retains 300-row top padding");
    TEST_ASSERT_EQ(chain_observe.max_pad_bottom, HIGH_PADDING,
                   "chain tile retains 300-row bottom padding");
    TEST_ASSERT(padding_rows_close(chain, expected),
                "chained output matches scalar reference");
    TEST_ASSERT(padding_rows_close(tiled, normal),
                "standalone tiled and normal outputs agree");
    TEST_ASSERT(padding_rows_close(chain, normal),
                "chained and normal outputs agree");
}

static void run_height_tiling_contract_case(
    uint8_t rank, uint8_t op_type, const int32_t output_shape[4],
    uint32_t fast_size, tigris_exec_error_t expected)
{
    tigris_file_header_t header;
    tigris_tensor_t tensors[2];
    tigris_op_t op;
    tigris_stage_t stage;
    tigris_tile_plan_t tile_plan;
    uint16_t indices[PLAN_FIXTURE_POOL(1)];
    int32_t shapes[] = {
        1, 8, 8, rank == 3 ? 0 : 4,
        output_shape[0], output_shape[1], output_shape[2], output_shape[3],
    };
    const tigris_weight_entry_t weight = {0, 0, sizeof(float)};     /* one value, for the Add */
    const float one = 1.0f;
    tigris_plan_t plan;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[128];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[2048];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(2, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    tile_probe_ctx_t ctx = {0};

    plan_fixture_chain(&plan, &header, tensors, &op, &stage, indices, shapes, 1, 0);
    memset(&tile_plan, 0, sizeof(tile_plan));

    header.version = TIGRIS_SCHEMA_VERSION_V9;
    header.num_tile_plans = 1;
    header.num_weights = 1;

    tensors[0].size_bytes = rank == 3 ? 1u * 8u * 8u : 1u * 8u * 8u * 4u;
    tensors[0].shape_off = 0;
    tensors[0].ndim = rank;
    tensors[1].size_bytes = rank == 3
        ? (uint32_t)output_shape[0] * (uint32_t)output_shape[1] *
          (uint32_t)output_shape[2]
        : (uint32_t)output_shape[0] * (uint32_t)output_shape[1] *
          (uint32_t)output_shape[2] * (uint32_t)output_shape[3];
    tensors[1].shape_off = 4;
    tensors[1].ndim = rank;

    op.op_type = op_type;
    op.spatial.kernel_h = 1;
    op.spatial.stride_h = 1;
    op.spatial.dilation_h = 1;

    stage.tile_plan_idx = 0;

    tile_plan.tileable = 1;
    tile_plan.axis = TIGRIS_TILE_AXIS_HEIGHT_OR_LENGTH;
    tile_plan.tile_height = 1;
    tile_plan.num_tiles = 8;
    tile_plan.original_height = 8;

    plan.tile_plans = &tile_plan;
    plan.weight_entries = &weight;
    plan.weight_blob = (const uint8_t *)&one;

    TEST_ASSERT_EQ(
        tigris_mem_init(
            &mem, ptrs, 2, fast, fast_size, slow, sizeof(slow)),
        TIGRIS_MEM_OK, "tiling-contract memory init");
    TEST_ASSERT_EQ(
        tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
        TIGRIS_MEM_OK, "tiling-contract input allocation");
    memset(mem.tensor_ptrs[0], 0x11, tensors[0].size_bytes);

    TEST_ASSERT_EQ(
        tigris_run_with_workspace_buffer(
            &plan, &mem, tile_probe_kernel, &ctx, &stats,
            workspace, sizeof(workspace)),
        expected, "height-tiling contract result");

    if (expected == TIGRIS_EXEC_OK) {
        TEST_ASSERT(ctx.calls > 1, "safe stage executes multiple stripes");
        TEST_ASSERT_EQ(ctx.tiled_calls, ctx.calls,
                       "safe stage kernel always receives tile context");
        TEST_ASSERT_EQ(stats.stages_tiled, 1, "safe stage counted as tiled");
    } else {
        TEST_ASSERT_EQ(ctx.calls, 0,
                       "unsafe stage rejected before kernel execution");
    }
}

/* One height-tiled stage run through the executor with the float kernels,
 * once with room for a single band and once with room for a few rows. */
typedef struct {
    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t op;
    tigris_stage_t stage;
    tigris_tile_plan_t tile_plan;
    uint16_t indices[12];
    int32_t shapes[12];
    tigris_plan_t plan;
} band_fixture_t;

static tigris_exec_error_t run_band_fixture(
    band_fixture_t *fx, const float *const *inputs, float *output,
    uint32_t fast_size, tigris_exec_stats_t *stats)
{
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t fast[4096];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t slow[8192];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 2, 1, 0, 0, 0)];
    tigris_mem_t mem;
    uint16_t n_in = fx->stage.inputs_count;
    uint16_t out_idx = fx->indices[fx->stage.outputs_off];

    memset(stats, 0, sizeof(*stats));
    if (tigris_mem_init(&mem, ptrs, fx->header.num_tensors, fast, fast_size,
                        slow, sizeof(slow)) != TIGRIS_MEM_OK)
        return TIGRIS_EXEC_ERR_MEM;
    for (uint16_t i = 0; i < n_in; i++) {
        uint16_t t = fx->indices[fx->stage.inputs_off + i];
        if (tigris_mem_alloc_slow(&mem, t, fx->tensors[t].size_bytes) != TIGRIS_MEM_OK)
            return TIGRIS_EXEC_ERR_MEM;
        memcpy(mem.tensor_ptrs[t], inputs[i], fx->tensors[t].size_bytes);
    }
    tigris_exec_error_t err = tigris_run_with_workspace_buffer(
        &fx->plan, &mem, tigris_dispatch_kernel, NULL, stats,
        workspace, sizeof(workspace));
    if (err == TIGRIS_EXEC_OK)
        memcpy(output, mem.tensor_ptrs[out_idx], fx->tensors[out_idx].size_bytes);
    return err;
}

static void wire_band_fixture(band_fixture_t *fx, uint16_t n_inputs)
{
    fx->header.version = TIGRIS_SCHEMA_VERSION_V9;
    fx->header.num_ops = 1;
    fx->header.num_stages = 1;
    fx->header.num_tile_plans = 1;
    fx->header.num_model_inputs = (uint8_t)n_inputs;
    fx->header.num_model_outputs = 1;
    fx->stage.ops_count = 1;
    fx->stage.outputs_count = 1;
    fx->stage.tile_plan_idx = 0;
    fx->stage.chain_id = TIGRIS_NO_CHAIN;
    fx->tile_plan.tileable = 1;
    fx->tile_plan.axis = TIGRIS_TILE_AXIS_HEIGHT_OR_LENGTH;
    fx->tile_plan.tile_height = 1;
    fx->plan.header = &fx->header;
    fx->plan.tensors = fx->tensors;
    fx->plan.ops = &fx->op;
    fx->plan.stages = &fx->stage;
    fx->plan.tile_plans = &fx->tile_plan;
    fx->plan.index_pool = fx->indices;
    fx->plan.shape_pool = fx->shapes;
}

static void test_exec_half_pixel_bilinear_bands_match_one_band(void)
{
    /* Half-pixel output row o reads from (o + 0.5) / 2 - 0.5, a row ahead of
     * o / 2 whenever that is whole: every band after the first must reach it. */
    printf("  test_exec_half_pixel_bilinear_bands_match_one_band...\n");
    band_fixture_t fx;
    memset(&fx, 0, sizeof(fx));
    const uint16_t idx[] = {0, 1, 0, 0, 1, 0, 1};  /* op in, op out, stage op, stage in, stage out, model in, model out */
    memcpy(fx.indices, idx, sizeof(idx));
    const int32_t shp[] = {1, 4, 4, 2, 1, 8, 8, 2};
    memcpy(fx.shapes, shp, sizeof(shp));
    fx.header.num_tensors = 2;
    fx.tensors[0].shape_off = 0; fx.tensors[0].ndim = 4; fx.tensors[0].dtype = 1;
    fx.tensors[0].size_bytes = 4 * 4 * 2 * sizeof(float);
    fx.tensors[1].shape_off = 4; fx.tensors[1].ndim = 4; fx.tensors[1].dtype = 1;
    fx.tensors[1].size_bytes = 8 * 8 * 2 * sizeof(float);
    fx.op.op_type = TIGRIS_OP_RESIZE_LINEAR;
    fx.op.num_inputs = 1; fx.op.num_outputs = 1;
    fx.op.inputs_off = 0; fx.op.outputs_off = 1;
    fx.op.spatial.stride_h = 2; fx.op.spatial.stride_w = 2;
    fx.op.spatial.kernel_h = 0;  /* half-pixel */
    fx.op.weight_idx = TIGRIS_NO_WEIGHT; fx.op.bias_idx = TIGRIS_NO_WEIGHT;
    fx.stage.ops_off = 2; fx.stage.inputs_off = 3; fx.stage.inputs_count = 1;
    fx.stage.outputs_off = 4;
    fx.tile_plan.num_tiles = 4; fx.tile_plan.original_height = 4;
    wire_band_fixture(&fx, 1);
    fx.plan.model_inputs = &fx.indices[5];
    fx.plan.model_outputs = &fx.indices[6];

    float input[32];
    for (int i = 0; i < 32; i++)
        input[i] = (float)((i * 7) % 13) - 6.0f;
    const float *inputs[1] = {input};
    float whole[128], banded[128];
    tigris_exec_stats_t stats;

    TEST_ASSERT_EQ(run_band_fixture(&fx, inputs, whole, 4096, &stats),
                   TIGRIS_EXEC_OK, "one band runs");
    TEST_ASSERT_EQ(run_band_fixture(&fx, inputs, banded, 320, &stats),
                   TIGRIS_EXEC_OK, "a few rows at a time runs");
    TEST_ASSERT_EQ(stats.stages_tiled, 1, "the stage ran as a height band");
    TEST_ASSERT(memcmp(whole, banded, sizeof(whole)) == 0,
                "bands reproduce the one-band result exactly");
}

static void test_exec_per_channel_gate_bands_over_the_map(void)
{
    /* The gate is the stage's first input and one row high. The band runs over
     * the map, and every band takes the gate whole. */
    printf("  test_exec_per_channel_gate_bands_over_the_map...\n");
    band_fixture_t fx;
    memset(&fx, 0, sizeof(fx));
    /* op inputs (map, gate), op out, stage op, stage inputs (gate, map), stage out, model ins, model out */
    const uint16_t idx[] = {1, 0, 2, 0, 0, 1, 2, 0, 1, 2};
    memcpy(fx.indices, idx, sizeof(idx));
    const int32_t shp[] = {1, 1, 1, 3,  1, 6, 4, 3,  1, 6, 4, 3};
    memcpy(fx.shapes, shp, sizeof(shp));
    fx.header.num_tensors = 3;
    const uint16_t offs[3] = {0, 4, 8};
    const uint32_t sizes[3] = {3 * sizeof(float), 72 * sizeof(float), 72 * sizeof(float)};
    for (int i = 0; i < 3; i++) {
        fx.tensors[i].shape_off = offs[i]; fx.tensors[i].ndim = 4;
        fx.tensors[i].dtype = 1; fx.tensors[i].size_bytes = sizes[i];
    }
    fx.op.op_type = TIGRIS_OP_MUL;
    fx.op.num_inputs = 2; fx.op.num_outputs = 1;
    fx.op.inputs_off = 0; fx.op.outputs_off = 2;
    fx.op.weight_idx = TIGRIS_NO_WEIGHT; fx.op.bias_idx = TIGRIS_NO_WEIGHT;
    fx.stage.ops_off = 3; fx.stage.inputs_off = 4; fx.stage.inputs_count = 2;
    fx.stage.outputs_off = 6;
    fx.tile_plan.num_tiles = 6; fx.tile_plan.original_height = 6;
    wire_band_fixture(&fx, 2);
    fx.plan.model_inputs = &fx.indices[7];
    fx.plan.model_outputs = &fx.indices[9];

    float gate[3] = {2.0f, -1.0f, 0.5f};
    float map[72];
    float expected[72];
    for (int i = 0; i < 72; i++) {
        map[i] = (float)(i % 11) - 5.0f;
        expected[i] = map[i] * gate[i % 3];
    }
    const float *inputs[2] = {gate, map};
    float out[72];
    tigris_exec_stats_t stats;

    TEST_ASSERT_EQ(run_band_fixture(&fx, inputs, out, 256, &stats),
                   TIGRIS_EXEC_OK, "the gated stage runs in bands");
    TEST_ASSERT_EQ(stats.stages_tiled, 1, "the stage ran as a height band");
    int same = 1;
    for (int i = 0; i < 72; i++)
        same &= out[i] == expected[i];
    TEST_ASSERT(same, "every band scales the map by the whole gate");
}

static void test_exec_height_tiling_contract(void)
{
    printf("  test_exec_height_tiling_contract...\n");
    const int32_t pointwise_shape[4] = {1, 8, 8, 4};
    const int32_t gap_shape[4] = {1, 1, 1, 4};
    const int32_t resize_shape[4] = {1, 16, 16, 4};
    const int32_t rank3_shape[4] = {1, 8, 8, 0};

    run_height_tiling_contract_case(
        4, TIGRIS_OP_RELU, pointwise_shape, 128, TIGRIS_EXEC_OK);
    /* A global reduction collapses the output height, so it takes the
     * input-driven path rather than the output-driven stripe loop. Every
     * call still carries a tile context, and the stage still counts as
     * tiled, which is what the assertions below check. */
    run_height_tiling_contract_case(
        4, TIGRIS_OP_GLOBAL_AVG, gap_shape, 128, TIGRIS_EXEC_OK);
    run_height_tiling_contract_case(
        4, TIGRIS_OP_RESIZE, resize_shape, 128, TIGRIS_EXEC_ERR_TILE);
    run_height_tiling_contract_case(
        3, TIGRIS_OP_CONV1D, rank3_shape, 64, TIGRIS_EXEC_OK);
    run_height_tiling_contract_case(
        3, TIGRIS_OP_TANH, rank3_shape, 64, TIGRIS_EXEC_OK);
    run_height_tiling_contract_case(
        3, TIGRIS_OP_ADD, rank3_shape, 64, TIGRIS_EXEC_OK);
    run_height_tiling_contract_case(
        3, TIGRIS_OP_CONCAT, rank3_shape, 64, TIGRIS_EXEC_ERR_TILE);
}

/* A stripe stage whose output does not fit the slow arena fails with
 * TIGRIS_EXEC_ERR_MEM before any band runs and leaves its input intact. */
static void test_exec_stripe_output_needs_slow_room(void)
{
    printf("  test_exec_stripe_output_needs_slow_room...\n");
    tigris_file_header_t header;
    tigris_tensor_t tensors[2];
    tigris_op_t op;
    tigris_stage_t stage;
    tigris_tile_plan_t tile_plan;
    uint16_t indices[PLAN_FIXTURE_POOL(1)];
    const int32_t shapes[] = {1, 8, 8, 4, 1, 8, 8, 4};
    tigris_plan_t plan;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[128];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(2, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    tile_probe_ctx_t ctx = {0};

    plan_fixture_chain(&plan, &header, tensors, &op, &stage, indices, shapes, 1, 0);
    memset(&tile_plan, 0, sizeof(tile_plan));
    header.version = TIGRIS_SCHEMA_VERSION_V9;
    header.num_tile_plans = 1;
    for (int t = 0; t < 2; t++) {
        tensors[t].size_bytes = sizeof(slow);
        tensors[t].shape_off = (uint16_t)(4 * t);
        tensors[t].ndim = 4;
    }
    op.op_type = TIGRIS_OP_RELU;
    stage.tile_plan_idx = 0;
    tile_plan.tileable = 1;
    tile_plan.axis = TIGRIS_TILE_AXIS_HEIGHT_OR_LENGTH;
    tile_plan.tile_height = 1;
    tile_plan.num_tiles = 8;
    tile_plan.original_height = 8;
    plan.tile_plans = &tile_plan;

    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 2, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "memory init");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
                   TIGRIS_MEM_OK, "the input fills the slow arena");
    memset(mem.tensor_ptrs[0], 0x11, tensors[0].size_bytes);

    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(
                       &plan, &mem, tile_probe_kernel, &ctx, &stats,
                       workspace, sizeof(workspace)),
                   TIGRIS_EXEC_ERR_MEM, "no slow room for the output is reported");
    TEST_ASSERT_EQ(ctx.calls, 0, "no band runs");
    int intact = 1;
    for (size_t i = 0; i < sizeof(slow); i++)
        intact &= slow[i] == 0x11;
    TEST_ASSERT(intact, "the input is left as it was");
}

/* Build a single stride-2 ConvTranspose stage (8x8x4 in -> 16x16x4 out) with a
 * serialized tile plan and run it through the executor. `axis` selects a 2D
 * (HW) plan or a 1D (HEIGHT_OR_LENGTH) plan. total_io (256 + 1024) exceeds the
 * fast budget, so the stage needs tiling: the HW plan must route to
 * exec_stage_tiled_2d and succeed; the 1D plan must fail closed, because
 * ConvTranspose expands its output and the 1D shrink back-computation is
 * invalid for it. The probe kernel just records tile context, so no weights
 * are needed - this covers ROUTING + FAIL-CLOSED, not numeric correctness
 * (that is the cross-repo contract gate's job). */
static void run_convtranspose_tiling_case(
    uint8_t axis, tigris_exec_error_t expected)
{
    tigris_file_header_t header;
    tigris_tensor_t tensors[2];
    tigris_op_t op;
    tigris_stage_t stage;
    tigris_tile_plan_t tile_plan;
    uint16_t indices[PLAN_FIXTURE_POOL(1)];
    int32_t shapes[] = {
        1, 8, 8, 4,    /* input:  1x8x8x4 */
        1, 16, 16, 4,  /* output: 1x16x16x4 (stride 2, kernel 2, pad 0) */
    };
    tigris_plan_t plan;
    void *ptrs[2];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[2048];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(2, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    tile_probe_ctx_t ctx = {0};

    plan_fixture_chain(&plan, &header, tensors, &op, &stage, indices, shapes, 1, 0);
    memset(&tile_plan, 0, sizeof(tile_plan));

    header.version = TIGRIS_SCHEMA_VERSION_V9;
    header.num_tile_plans = 1;

    tensors[0].size_bytes = 1u * 8u * 8u * 4u;    /* 256 */
    tensors[0].shape_off = 0;
    tensors[0].ndim = 4;
    tensors[1].size_bytes = 1u * 16u * 16u * 4u;  /* 1024 */
    tensors[1].shape_off = 4;
    tensors[1].ndim = 4;

    op.op_type = TIGRIS_OP_CONV_TRANSPOSE;
    op.spatial.kernel_h = 2;
    op.spatial.kernel_w = 2;
    op.spatial.stride_h = 2;
    op.spatial.stride_w = 2;
    op.spatial.dilation_h = 1;
    op.spatial.dilation_w = 1;

    stage.tile_plan_idx = 0;

    tile_plan.tileable = 1;
    tile_plan.axis = axis;
    tile_plan.tile_height = 8;
    tile_plan.num_tiles = 4;
    tile_plan.original_height = 16;
    tile_plan.tile_width = 8;

    plan.tile_plans = &tile_plan;

    TEST_ASSERT_EQ(
        tigris_mem_init(
            &mem, ptrs, 2, fast, 768u, slow, sizeof(slow)),
        TIGRIS_MEM_OK, "convtranspose-tiling memory init");
    TEST_ASSERT_EQ(
        tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
        TIGRIS_MEM_OK, "convtranspose-tiling input allocation");
    memset(mem.tensor_ptrs[0], 0x11, tensors[0].size_bytes);

    TEST_ASSERT_EQ(
        tigris_run_with_workspace_buffer(
            &plan, &mem, tile_probe_kernel, &ctx, &stats,
            workspace, sizeof(workspace)),
        expected, "convtranspose-tiling contract result");

    if (expected == TIGRIS_EXEC_OK) {
        TEST_ASSERT(ctx.calls > 1, "2D ConvTranspose executes multiple tiles");
        TEST_ASSERT_EQ(ctx.tiled_calls, ctx.calls,
                       "2D ConvTranspose kernel always receives tile context");
        TEST_ASSERT_EQ(stats.stages_tiled, 1,
                       "2D ConvTranspose stage counted as tiled");
    } else {
        TEST_ASSERT_EQ(ctx.calls, 0,
                       "1D ConvTranspose rejected before kernel execution");
    }
}

static void test_exec_convtranspose_2d_routing(void)
{
    printf("  test_exec_convtranspose_2d_routing...\n");
    /* HW (2D) tile plan: accepted, routed to exec_stage_tiled_2d, runs OK. */
    run_convtranspose_tiling_case(TIGRIS_TILE_AXIS_HW, TIGRIS_EXEC_OK);
    /* HEIGHT_OR_LENGTH (1D) tile plan: fail-closed on the shrink-only path. */
    run_convtranspose_tiling_case(
        TIGRIS_TILE_AXIS_HEIGHT_OR_LENGTH, TIGRIS_EXEC_ERR_TILE);
}

/* A stage that contains a ConvTranspose is HW-tileable only when the
 * ConvTranspose is its only spatial op. A mixed [Conv, ConvTranspose] stage
 * carries TIGRIS_NO_TILE_PLAN, and its total_io (256 + 1024) exceeds the fast
 * budget (needs_tiling=1), but it is not axis1_tileable (spatial_count==2), so
 * it runs on exec_stage_normal: both ops execute and nothing is tiled. */
static void test_exec_mixed_conv_convtranspose_not_tiled(void)
{
    printf("  test_exec_mixed_conv_convtranspose_not_tiled...\n");

    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t ops[2];
    tigris_stage_t stage;
    const uint16_t indices[] = {
        0, /* 0: op0 input  (t0) */
        1, /* 1: op0 output (t1) */
        1, /* 2: op1 input  (t1) */
        2, /* 3: op1 output (t2) */
        0, /* 4: stage op0 */
        1, /* 5: stage op1 */
        0, /* 6: stage input  (t0) */
        2, /* 7: stage output (t2) */
        0, /* 8: model input  (t0) */
        2, /* 9: model output (t2) */
    };
    int32_t shapes[] = {
        1, 8, 8, 4,     /* t0: 1x8x8x4   (stage input)         */
        1, 2, 2, 4,     /* t1: 1x2x2x4   (Conv output)         */
        1, 16, 16, 4,   /* t2: 1x16x16x4 (ConvTranspose output) */
    };
    tigris_plan_t plan;
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[2048];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[4096];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    tile_probe_ctx_t ctx = {0};

    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(ops, 0, sizeof(ops));
    memset(&stage, 0, sizeof(stage));
    memset(&plan, 0, sizeof(plan));

    /* A scheduled peak of 0 understates the stage, so the run reaches its in-run checks. */
    header.version = TIGRIS_SCHEMA_VERSION;
    header.num_tensors = 3;
    header.num_ops = 2;
    header.num_stages = 1;
    header.num_tile_plans = 0;
    header.num_model_inputs = 1;
    header.num_model_outputs = 1;

    tensors[0].size_bytes = 1u * 8u * 8u * 4u;    /* 256  */
    tensors[0].shape_off = 0;
    tensors[0].ndim = 4;
    tensors[1].size_bytes = 1u * 2u * 2u * 4u;    /* 64   */
    tensors[1].shape_off = 4;
    tensors[1].ndim = 4;
    tensors[2].size_bytes = 1u * 16u * 16u * 4u;  /* 1024 */
    tensors[2].shape_off = 8;
    tensors[2].ndim = 4;

    ops[0].op_type = TIGRIS_OP_CONV;
    ops[0].num_inputs = 1;
    ops[0].num_outputs = 1;
    ops[0].inputs_off = 0;
    ops[0].outputs_off = 1;
    ops[0].spatial.kernel_h = 1;
    ops[0].spatial.kernel_w = 1;
    ops[0].spatial.stride_h = 4;
    ops[0].spatial.stride_w = 4;
    ops[0].spatial.dilation_h = 1;
    ops[0].spatial.dilation_w = 1;

    ops[1].op_type = TIGRIS_OP_CONV_TRANSPOSE;
    ops[1].num_inputs = 1;
    ops[1].num_outputs = 1;
    ops[1].inputs_off = 2;
    ops[1].outputs_off = 3;
    ops[1].spatial.kernel_h = 8;
    ops[1].spatial.kernel_w = 8;
    ops[1].spatial.stride_h = 8;
    ops[1].spatial.stride_w = 8;
    ops[1].spatial.dilation_h = 1;
    ops[1].spatial.dilation_w = 1;

    stage.ops_off = 4;
    stage.ops_count = 2;
    stage.inputs_off = 6;
    stage.inputs_count = 1;
    stage.outputs_off = 7;
    stage.outputs_count = 1;
    stage.tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    stage.chain_id = TIGRIS_NO_CHAIN;

    plan.header = &header;
    plan.tensors = tensors;
    plan.ops = ops;
    plan.stages = &stage;
    plan.tile_plans = NULL;
    plan.index_pool = indices;
    plan.shape_pool = shapes;
    plan.model_inputs = &indices[8];
    plan.model_outputs = &indices[9];

    /* fast holds the whole stage working set after compaction (peak ~1088 B)
     * but is smaller than total_io (1280 B), so needs_tiling is true - the
     * routing decision is genuinely exercised, yet the stage must NOT tile. */
    TEST_ASSERT_EQ(
        tigris_mem_init(
            &mem, ptrs, 3, fast, 1216u, slow, sizeof(slow)),
        TIGRIS_MEM_OK, "mixed-stage memory init");
    TEST_ASSERT_EQ(
        tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
        TIGRIS_MEM_OK, "mixed-stage input allocation");
    memset(mem.tensor_ptrs[0], 0x11, tensors[0].size_bytes);

    TEST_ASSERT_EQ(
        tigris_run_with_workspace_buffer(
            &plan, &mem, tile_probe_kernel, &ctx, &stats,
            workspace, sizeof(workspace)),
        TIGRIS_EXEC_OK, "mixed Conv+ConvTranspose runs on the normal path");
    TEST_ASSERT_EQ(ctx.calls, 2, "both ops execute (Conv then ConvTranspose)");
    TEST_ASSERT_EQ(ctx.tiled_calls, 0, "mixed stage is not tiled");
    TEST_ASSERT_EQ(stats.stages_tiled, 0, "mixed stage not counted as tiled");
}

typedef struct {
    tigris_kernel_fn dispatch;
    unsigned tiled_calls;
} residual_kernel_ctx_t;

static int residual_kernel(const tigris_plan_t *plan, const tigris_op_t *op,
                           uint16_t op_index, tigris_mem_t *mem, void *user_ctx)
{
    residual_kernel_ctx_t *ctx = user_ctx;
    if (mem->tile.active) ctx->tiled_calls++;
    return ctx->dispatch(plan, op, op_index, mem, NULL);
}

static void run_chain_residual_rows(uint8_t binary_op, int s8,
                                    int swap_inputs, int input_residual)
{
    printf("  chain residual op=%u s8=%d swap=%d input=%d...\n",
           binary_op, s8, swap_inputs, input_residual);
    enum { H = 17, W = 4, C = 3, NT = 9, NO = 8, NS = 4, ELEMENTS = H * W * C };
    tigris_file_header_t header = {0};
    tigris_tensor_t tensors[NT] = {{0}};
    tigris_op_t ops[NO] = {{0}};
    tigris_stage_t stages[NS] = {{0}};
    tigris_quant_param_t quant = {0};
    quant.scale = 0.125f;
    quant.num_channels = 1;
    uint16_t indices[64];
    int32_t shapes[NT * 4];
    uint16_t model_input = 0, model_output = NT - 1;
    unsigned used = 0;
    header.num_tensors = NT;
    header.num_ops = NO;
    header.num_stages = NS;
    header.num_quant_params = s8 ? 1 : 0;
    header.num_model_inputs = header.num_model_outputs = 1;
    for (unsigned t = 0; t < NT; t++) {
        tensors[t].ndim = 4;
        tensors[t].dtype = s8 ? 3 : 1;
        tensors[t].size_bytes = ELEMENTS * (s8 ? 1 : sizeof(float));
        tensors[t].quant_param_idx = s8 ? 0 : TIGRIS_NO_QUANT_PARAM;
        tensors[t].shape_off = (uint16_t)(t * 4);
        shapes[t * 4] = 1; shapes[t * 4 + 1] = H;
        shapes[t * 4 + 2] = W; shapes[t * 4 + 3] = C;
    }
    tensors[0].flags = TIGRIS_TENSOR_MODEL_INPUT;
    tensors[NT - 1].flags = TIGRIS_TENSOR_MODEL_OUTPUT;
    for (unsigned i = 0; i < NO; i++) {
        unsigned local = i % 4;
        ops[i].op_type = local == 2 ? TIGRIS_OP_MAX_POOL :
            local == 3 ? binary_op : TIGRIS_OP_RELU;
        ops[i].num_inputs = local == 3 ? 2 : 1;
        ops[i].num_outputs = 1;
        ops[i].weight_idx = ops[i].bias_idx = TIGRIS_NO_WEIGHT;
        ops[i].inputs_off = (uint16_t)used;
        uint16_t residual = (uint16_t)(input_residual ? (i / 4) * 4 : i - 1);
        indices[used++] = local == 3 && swap_inputs ? residual : (uint16_t)i;
        if (local == 3) indices[used++] = swap_inputs ? (uint16_t)i : residual;
        ops[i].outputs_off = (uint16_t)used;
        indices[used++] = (uint16_t)(i + 1);
        if (local == 2) {
            ops[i].spatial.kernel_h = 3;
            ops[i].spatial.kernel_w = 1;
            ops[i].spatial.stride_h = ops[i].spatial.stride_w = 1;
            ops[i].spatial.dilation_h = ops[i].spatial.dilation_w = 1;
            ops[i].spatial.pad_top = ops[i].spatial.pad_bottom = 1;
        }
    }
    for (unsigned s = 0; s < NS; s++) {
        unsigned start = (s / 2) * 4 + s % 2;
        stages[s].ops_off = (uint16_t)used;
        stages[s].ops_count = s % 2 ? 3 : 1;
        for (unsigned j = 0; j < stages[s].ops_count; j++) {
            indices[used++] = (uint16_t)(start + j);
            ops[start + j].stage = (uint8_t)s;
        }
        stages[s].inputs_off = (uint16_t)used;
        stages[s].inputs_count = 1;
        indices[used++] = (uint16_t)start;
        if (input_residual && s % 2) {
            stages[s].inputs_count++;
            indices[used++] = (uint16_t)(start - 1);
        }
        stages[s].outputs_off = (uint16_t)used;
        stages[s].outputs_count = 1;
        indices[used++] = (uint16_t)(start + stages[s].ops_count);
        stages[s].chain_id = (uint16_t)(s - s % 2);
        stages[s].chain_len = 2;
        stages[s].chain_tile_h = s % 2 ? 0 : 3;
    }
    tigris_plan_t plan = {0};
    plan.header = &header; plan.tensors = tensors; plan.ops = ops;
    plan.stages = stages; plan.index_pool = indices; plan.shape_pool = shapes;
    plan.model_inputs = &model_input; plan.model_outputs = &model_output;
    plan.quant_params = &quant;
    plan.num_quant_params = header.num_quant_params;
    tigris_stage_t full_stage = {0};
    full_stage.ops_off = (uint16_t)used;
    full_stage.ops_count = NO;
    for (unsigned i = 0; i < NO; i++) indices[used++] = (uint16_t)i;
    full_stage.inputs_off = (uint16_t)used;
    full_stage.inputs_count = 1;
    indices[used++] = model_input;
    full_stage.outputs_off = (uint16_t)used;
    full_stage.outputs_count = 1;
    indices[used++] = model_output;
    uint8_t expected[ELEMENTS * sizeof(float)];
    tigris_kernel_fn dispatch = s8 ? tigris_dispatch_kernel_s8 : tigris_dispatch_kernel;
    for (unsigned mode = 0; mode < 3; mode++) {
        void *ptrs[NT];
        TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[16384], slow[8192];
        tigris_mem_t mem;
        header.num_stages = mode == 0 ? 1 : NS;
        plan.stages = mode == 0 ? &full_stage : stages;
        void *workspace = malloc(tigris_executor_workspace_required(&plan));
        TEST_ASSERT(workspace != NULL, "workspace allocates");
        if (!workspace) return;
        for (unsigned s = 0; s < NS; s += 2)
            stages[s]._reserved1 = mode == 2 ? TIGRIS_STAGE_FLAG_LINE_BUFFERED : 0;
        TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, NT, fast, mode == 0 ? sizeof(fast) : 2048,
            slow, sizeof(slow)), TIGRIS_MEM_OK, "residual arenas initialize");
        TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
            TIGRIS_MEM_OK, "residual input allocates");
        for (unsigned i = 0; i < ELEMENTS; i++) {
            if (s8) ((int8_t *)ptrs[0])[i] = (int8_t)(2 + (i * 7) % 19);
            else ((float *)ptrs[0])[i] = (float)(2 + (i * 7) % 19) / 16.0f;
        }
        tigris_exec_stats_t stats;
        residual_kernel_ctx_t ctx = { dispatch, 0 };
        tigris_exec_error_t result = tigris_run_with_workspace_buffer(&plan,
            &mem, residual_kernel, &ctx, &stats, workspace,
            tigris_executor_workspace_required(&plan));
        TEST_ASSERT_EQ(result, TIGRIS_EXEC_OK, "residual graph executes");
        if (result == TIGRIS_EXEC_OK) {
            TEST_ASSERT_EQ(stats.stages_chain, mode == 0 ? 0 : NS,
                           "execution uses the requested schedule");
            if (mode != 0) TEST_ASSERT(ctx.tiled_calls > NO, "kernels execute multiple tiles");
            else TEST_ASSERT_EQ(ctx.tiled_calls, 0, "baseline kernels execute whole tensors");
            if (mode == 0) memcpy(expected, ptrs[model_output], tensors[model_output].size_bytes);
            else TEST_ASSERT(memcmp(ptrs[model_output], expected, tensors[model_output].size_bytes) == 0,
                             "haloed residuals match untiled execution across chains");
        }
        free(workspace);
        if (result != TIGRIS_EXEC_OK) return;
    }
}

static void test_exec_chain_residual_rows(void)
{
    const uint8_t binary_ops[] = { TIGRIS_OP_ADD, TIGRIS_OP_MUL, TIGRIS_OP_SUB };
    for (unsigned op = 0; op < sizeof(binary_ops); op++) {
        for (int s8 = 0; s8 < 2; s8++) {
            for (int swap = 0; swap < 2; swap++) {
                for (int input = 0; input < 2; input++)
                    run_chain_residual_rows(binary_ops[op], s8, swap, input);
            }
        }
    }
}

/* A forged or malformed plan can place a ConvTranspose inside a tiled chain.
 * exec_chain_tiled's composer models only pointwise and shrinking spatial ops
 * (tigris_height_op), so it would run the ConvTranspose with pointwise
 * geometry and give wrong output or an out-of-bounds write. Its pre-execution
 * pass over every op of every chained stage returns TIGRIS_EXEC_ERR_TILE
 * instead. Here the ConvTranspose sits in the second chained stage, so the
 * pass has to cover more than the head stage's first op. */
static void test_exec_chained_convtranspose_fails_closed(void)
{
    printf("  test_exec_chained_convtranspose_fails_closed...\n");

    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t ops[2];
    tigris_stage_t stages[2];
    const uint16_t indices[] = {
        0, /* 0:  op0 input  (t0) */
        1, /* 1:  op0 output (t1) */
        1, /* 2:  op1 input  (t1) */
        2, /* 3:  op1 output (t2) */
        0, /* 4:  stage0 op (op0) */
        1, /* 5:  stage1 op (op1) */
        0, /* 6:  stage0 input  (t0) */
        1, /* 7:  stage0 output (t1) */
        1, /* 8:  stage1 input  (t1) */
        2, /* 9:  stage1 output (t2) */
        0, /* 10: model input  (t0) */
        2, /* 11: model output (t2) */
    };
    int32_t shapes[] = {
        1, 8, 8, 4,   /* t0 */
        1, 8, 8, 4,   /* t1 */
        1, 8, 8, 4,   /* t2 */
    };
    tigris_plan_t plan;
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[2048];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(5, 2, 3, 2, 2, 0)];
    tigris_exec_stats_t stats;
    tile_probe_ctx_t ctx = {0};

    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(ops, 0, sizeof(ops));
    memset(stages, 0, sizeof(stages));
    memset(&plan, 0, sizeof(plan));

    /* A scheduled peak of 0 understates the stage, so the run reaches its in-run checks. */
    header.version = TIGRIS_SCHEMA_VERSION;
    header.num_tensors = 3;
    header.num_ops = 2;
    header.num_stages = 2;
    header.num_tile_plans = 0;
    header.num_model_inputs = 1;
    header.num_model_outputs = 1;

    tensors[0].size_bytes = 1u * 8u * 8u * 4u;
    tensors[0].shape_off = 0;
    tensors[0].ndim = 4;
    tensors[1].size_bytes = 1u * 8u * 8u * 4u;
    tensors[1].shape_off = 4;
    tensors[1].ndim = 4;
    tensors[2].size_bytes = 1u * 8u * 8u * 4u;
    tensors[2].shape_off = 8;
    tensors[2].ndim = 4;

    /* Stage 0: a benign pointwise op so the chain composer passes it. */
    ops[0].op_type = TIGRIS_OP_RELU;
    ops[0].num_inputs = 1;
    ops[0].num_outputs = 1;
    ops[0].inputs_off = 0;
    ops[0].outputs_off = 1;

    /* Stage 1: the ConvTranspose that must be rejected fail-closed. */
    ops[1].op_type = TIGRIS_OP_CONV_TRANSPOSE;
    ops[1].num_inputs = 1;
    ops[1].num_outputs = 1;
    ops[1].inputs_off = 2;
    ops[1].outputs_off = 3;
    ops[1].spatial.kernel_h = 2;
    ops[1].spatial.kernel_w = 2;
    ops[1].spatial.stride_h = 2;
    ops[1].spatial.stride_w = 2;
    ops[1].spatial.dilation_h = 1;
    ops[1].spatial.dilation_w = 1;

    stages[0].ops_off = 4;
    stages[0].ops_count = 1;
    stages[0].inputs_off = 6;
    stages[0].inputs_count = 1;
    stages[0].outputs_off = 7;
    stages[0].outputs_count = 1;
    stages[0].chain_id = 0;
    stages[0].chain_len = 2;
    stages[0].chain_tile_h = 4;

    stages[1].ops_off = 5;
    stages[1].ops_count = 1;
    stages[1].inputs_off = 8;
    stages[1].inputs_count = 1;
    stages[1].outputs_off = 9;
    stages[1].outputs_count = 1;
    stages[1].chain_id = 0;
    stages[1].chain_len = 2;

    plan.header = &header;
    plan.tensors = tensors;
    plan.ops = ops;
    plan.stages = stages;
    plan.tile_plans = NULL;
    plan.index_pool = indices;
    plan.shape_pool = shapes;
    plan.model_inputs = &indices[10];
    plan.model_outputs = &indices[11];

    TEST_ASSERT_EQ(
        tigris_mem_init(
            &mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
        TIGRIS_MEM_OK, "chained-convtranspose memory init");
    TEST_ASSERT_EQ(
        tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
        TIGRIS_MEM_OK, "chained-convtranspose input allocation");
    memset(mem.tensor_ptrs[0], 0x11, tensors[0].size_bytes);

    TEST_ASSERT_EQ(
        tigris_run_with_workspace_buffer(
            &plan, &mem, tile_probe_kernel, &ctx, &stats,
            workspace, sizeof(workspace)),
        TIGRIS_EXEC_ERR_TILE,
        "chained ConvTranspose is rejected fail-closed");
    TEST_ASSERT_EQ(ctx.calls, 0,
                   "chained ConvTranspose rejected before any kernel executes");
}

typedef struct {
    int preserved;
} compaction_ctx_t;

static int compaction_kernel(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem, void *user_ctx)
{
    compaction_ctx_t *ctx = (compaction_ctx_t *)user_ctx;
    const uint16_t *inputs = tigris_op_inputs(plan, op);
    const uint16_t *outputs = tigris_op_outputs(plan, op);
    uint8_t *output = (uint8_t *)mem->tensor_ptrs[outputs[0]];

    if (op_index == 0) {
        memset(output, 0x5a, plan->tensors[outputs[0]].size_bytes);
    } else {
        const uint8_t *input = (const uint8_t *)mem->tensor_ptrs[inputs[0]];
        ctx->preserved = input && input[0] == 0x5a && input[31] == 0x5a;
        memset(output, 0x6b, plan->tensors[outputs[0]].size_bytes);
    }
    return 0;
}

/* Op 0 writes t0 -> t1 and op 1 writes t1 -> t2 in one stage; t0 is the model input,
 * t2 the model output. */
typedef struct {
    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t ops[2];
    tigris_stage_t stage;
    tigris_plan_t plan;
} compaction_plan_t;

static void build_compaction_plan(compaction_plan_t *p)
{
    static const uint16_t indices[] = {0, 1, 1, 2, 0, 1, 0, 2};

    memset(p, 0, sizeof(*p));
    p->header.num_tensors = 3;
    p->header.num_ops = 2;
    p->header.num_stages = 1;
    p->header.num_model_inputs = 1;
    p->header.num_model_outputs = 1;
    p->tensors[0].size_bytes = 32;
    p->tensors[1].size_bytes = 32;
    p->tensors[2].size_bytes = 48;
    for (size_t i = 0; i < 3; i++)
        p->tensors[i].ndim = 1;

    p->ops[0].num_inputs = 1;
    p->ops[0].num_outputs = 1;
    p->ops[0].inputs_off = 0;
    p->ops[0].outputs_off = 1;
    p->ops[1].num_inputs = 1;
    p->ops[1].num_outputs = 1;
    p->ops[1].inputs_off = 2;
    p->ops[1].outputs_off = 3;

    p->stage.ops_off = 4;
    p->stage.ops_count = 2;
    p->stage.inputs_off = 6;
    p->stage.inputs_count = 1;
    p->stage.outputs_off = 7;
    p->stage.outputs_count = 1;
    p->stage.tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    p->stage.chain_id = TIGRIS_NO_CHAIN;

    p->plan.header = &p->header;
    p->plan.tensors = p->tensors;
    p->plan.ops = p->ops;
    p->plan.stages = &p->stage;
    p->plan.index_pool = indices;
    p->plan.model_inputs = &indices[6];
    p->plan.model_outputs = &indices[7];
}

/* The fast arena holds the stage at fixed offsets, and the output lies beside
 * the input in slow memory, so nothing moves in either. */
static void test_exec_compaction_preserves_data(void)
{
    printf("  test_exec_compaction_preserves_data...\n");
    compaction_plan_t cp;
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[96];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[128];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    compaction_ctx_t ctx = {0};

    build_compaction_plan(&cp);

    size_t workspace_required = tigris_executor_workspace_required(&cp.plan);
    TEST_ASSERT_EQ(workspace_required, sizeof(workspace),
                   "simple plan gets exact compile-time workspace size");
    TEST_ASSERT(workspace_required < tigris_executor_workspace_size(),
                "simple plan avoids generic workspace reservation");

    TEST_ASSERT_EQ(tigris_mem_init(
                       &mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "compaction memory init");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, cp.tensors[0].size_bytes),
                   TIGRIS_MEM_OK, "compaction input allocation");
    memset(mem.tensor_ptrs[0], 0x11, cp.tensors[0].size_bytes);

    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(
                       &cp.plan, &mem, compaction_kernel, &ctx, &stats,
                       workspace, workspace_required - 1),
                   TIGRIS_EXEC_ERR_WORKSPACE,
                   "one-byte-short workspace is rejected");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(
                       &cp.plan, &mem, compaction_kernel, &ctx, &stats,
                       workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "compaction execution");
    TEST_ASSERT_EQ(stats.compactions, 0, "nothing moves in either pool");
    TEST_ASSERT(ctx.preserved, "op 1 reads t1 as op 0 wrote it");
    TEST_ASSERT(mem.tensor_ptrs[2] != NULL, "output remains live after the run");
    TEST_ASSERT(((uint8_t *)mem.tensor_ptrs[2])[47] == 0x6b,
                "output holds what the kernel wrote");
    TEST_ASSERT_EQ(mem.fast_peak, 96u, "first run fast peak");
    /* Reuse the manager with a smaller arena; peaks must describe this run. */
    memset(slow, 0xa5, sizeof(slow));
    memset(ptrs, 0, sizeof(ptrs));
    mem.fast_size = 64u;
    mem.slow_size = 96u;
    mem.slow_used = 0u;
    mem.slow_next = 0u;
    mem.slow_end = 96u;
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, cp.tensors[0].size_bytes), TIGRIS_MEM_OK,
                   "output-overflow input");
    memset(ptrs[0], 0x11, cp.tensors[0].size_bytes);
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&cp.plan, &mem, compaction_kernel, &ctx,
                   &stats, workspace, sizeof(workspace)), TIGRIS_EXEC_OK,
                   "an output already in slow memory is not spilled again");
    TEST_ASSERT_EQ(stats.slow_overflow_count, 1u, "output takes the slow fallback");
    TEST_ASSERT_EQ(mem.fast_peak, 64u, "second run resets the fast peak");
    TEST_ASSERT_EQ(stats.slow_peak, ARENA_BYTES(cp.tensors[0].size_bytes) + ARENA_BYTES(cp.tensors[2].size_bytes),
                   "one slow output allocation");
    TEST_ASSERT_EQ(stats.spills_bytes, 0u, "no redundant slow-to-slow copy");
    TEST_ASSERT_EQ(((uint8_t *)ptrs[2])[47], 0x6b, "overflow output preserved");
    for (size_t i = 96u; i < sizeof(slow); i++)
        TEST_ASSERT_EQ(slow[i], 0xa5, "slow arena canary");
}

typedef enum {
    OVERWRITE_CHAIN, OVERWRITE_STRIPE, OVERWRITE_WHOLE, OVERWRITE_OPERATORS, OVERWRITE_CONSTANT,
    OVERWRITE_TRANSPOSED
} overwrite_unit_t;

enum {
    OVERWRITE_ROWS = 16,
    OVERWRITE_ROW = 32,                                   /* bytes of eight floats */
    OVERWRITE_SIZE = OVERWRITE_ROWS * OVERWRITE_ROW,
    OVERWRITE_KEPT = 64,                                  /* bytes of a tensor the run keeps */
};

/* Supplies t0 by rows, records what the run asks for, and fails at a call. */
typedef struct {
    int32_t next_row, calls, fail_at;
    int ordered;
} row_source_t;

static float banded_input(int32_t i)
{
    return (float)((i * 37) % 101) - 50.0f;
}

static int supply_rows(void *ctx, int32_t first_row, int32_t rows, void *dst)
{
    row_source_t *source = (row_source_t *)ctx;
    source->ordered &= first_row == source->next_row && rows > 0;
    source->next_row = first_row + rows;
    for (int32_t i = 0; i < rows * 8; i++)
        ((float *)dst)[i] = banded_input(first_row * 8 + i);
    return ++source->calls == source->fail_at;
}

/* Two 3x3 max pools, t0 -> t1 -> t2, as a chain or as two stages that run
 * whole, or a pool and a Relu in one stage, banded or whole, or a pool and an
 * Add of one value per row or a transposed convolution in one stage that runs
 * whole. Tensors 3 and 4 are model inputs and outputs, which the run keeps in
 * slow memory. They and t0 lie at offsets `at` in a pool of slow_size bytes, or
 * t0 in `outside` where that is given, or nowhere with
 * TIGRIS_FLAG_STREAM_INPUT, which takes its rows from `source`. */
static tigris_exec_error_t run_banded(
    overwrite_unit_t unit, uint32_t flags, uint32_t fast_size, uint32_t slow_size,
    const uint32_t at[3], float *outside, row_source_t *source, float *output,
    tigris_exec_stats_t *stats)
{
    static const int32_t shapes[] = {1, OVERWRITE_ROWS, 8, 1, OVERWRITE_KEPT / 4};
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t fast[4096];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t slow[4096];
    static uint8_t workspace[8192];
    tigris_file_header_t header;
    tigris_tensor_t tensors[5];
    tigris_op_t ops[2];
    tigris_stage_t stages[2];
    tigris_tile_plan_v11_t tile;
    uint16_t pool[PLAN_FIXTURE_POOL(2) + 6u];
    tigris_plan_t plan;
    tigris_mem_t mem;
    void *ptrs[5];
    const int one_stage = unit == OVERWRITE_STRIPE || unit >= OVERWRITE_OPERATORS;

    plan_fixture_chain(&plan, &header, tensors, ops, stages, pool, shapes, 2, one_stage);
    header.version = TIGRIS_SCHEMA_VERSION;
    header.flags = flags;
    header.num_tensors = 5;
    header.num_model_inputs = 3;
    header.num_model_outputs = 3;
    memset(&tensors[3], 0, 2u * sizeof(tensors[0]));
    for (uint16_t i = 0; i < 5u; i++) {
        tensors[i].dtype = 1;
        tensors[i].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
        tensors[i].ndim = i < 3u ? 4u : 1u;
        tensors[i].shape_off = i < 3u ? 0u : 4u;
        tensors[i].size_bytes = i < 3u ? OVERWRITE_SIZE : OVERWRITE_KEPT;
    }
    uint16_t *io = &pool[PLAN_FIXTURE_POOL(2)];
    io[0] = 0; io[1] = 3; io[2] = 4; io[3] = 2; io[4] = 3; io[5] = 4;
    plan.model_inputs = io;
    plan.model_outputs = &io[3];
    for (uint16_t i = 0; i < 2u; i++) {
        ops[i].op_type = one_stage && i == 1u ? TIGRIS_OP_RELU : TIGRIS_OP_MAX_POOL;
        ops[i].stage = one_stage ? 0u : i;
        ops[i].weight_idx = TIGRIS_NO_WEIGHT;
        ops[i].bias_idx = TIGRIS_NO_WEIGHT;
        if (ops[i].op_type == TIGRIS_OP_MAX_POOL)
            ops[i].spatial = (tigris_spatial_attrs_t){
                .kernel_h = 3, .kernel_w = 3, .stride_h = 1, .stride_w = 1, .pad_top = 1,
                .pad_bottom = 1, .pad_left = 1, .pad_right = 1, .dilation_h = 1, .dilation_w = 1,
                .group = 1};
    }
    const int32_t per_row[4] = {1, OVERWRITE_ROWS, 1, 1};
    float constant[OVERWRITE_ROWS];
    const tigris_weight_entry_t weight = {0, 0, sizeof(constant)};
    const tigris_op_attribute_t attribute = {1, TIGRIS_OP_ATTR_CONSTANT_OPERAND, 20, 0};
    uint8_t operand[20] = {1, 0, 0xFFu, 0xFFu};
    if (unit == OVERWRITE_CONSTANT) {
        for (int i = 0; i < OVERWRITE_ROWS; i++)
            constant[i] = (float)i;
        memcpy(operand + 4, per_row, sizeof(per_row));
        ops[1].op_type = TIGRIS_OP_ADD;
        ops[1].weight_idx = 0;
        header.num_weights = 1;
        plan.weight_entries = &weight;
        plan.weight_blob = (const uint8_t *)constant;
        plan.num_op_attributes = 1;
        plan.op_attributes = &attribute;
        plan.op_attribute_data = operand;
    }
    if (unit == OVERWRITE_TRANSPOSED) {
        for (int i = 0; i < 9; i++)
            constant[i] = (float)(i + 1);
        ops[1].op_type = TIGRIS_OP_CONV_TRANSPOSE;
        ops[1].spatial = ops[0].spatial;
        ops[1].weight_idx = 0;
        header.num_weights = 1;
        plan.weight_entries = &weight;
        plan.weight_blob = (const uint8_t *)constant;
    }
    if (unit == OVERWRITE_CHAIN) {
        for (uint16_t i = 0; i < 2u; i++) {
            stages[i].chain_id = 0;
            stages[i].chain_len = 2;
        }
        stages[0].chain_tile_h = 3;
    } else if (unit == OVERWRITE_STRIPE) {
        memset(&tile, 0, sizeof(tile));
        tile.choices.tileable = 1;
        tile.choices.axis = TIGRIS_TILE_AXIS_HEIGHT_OR_LENGTH;
        tile.choices.output_band_extent = 3;
        tile.facts = (tigris_tile_facts_t){
            .tile_extent = 3, .num_tiles = 6, .original_extent = OVERWRITE_ROWS, .halo = 2,
            .band_axis = 1, .band = TIGRIS_BAND_KIND_STRIPE};
        header.num_tile_plans = 1;
        plan.tile_plans_v11 = &tile;
        stages[0].tile_plan_idx = 0;
    }

    memset(stats, 0, sizeof(*stats));
    memset(slow, 0xa5, sizeof(slow));
    if (tigris_mem_init(&mem, ptrs, 5, fast, fast_size, slow, slow_size) != TIGRIS_MEM_OK)
        return TIGRIS_EXEC_ERR_MEM;
    static const uint16_t placed[3] = {3, 0, 4};
    for (uint16_t i = 0; i < 3u; i++) {
        const uint16_t t = placed[i];
        if (t == 0u && (flags & TIGRIS_FLAG_STREAM_INPUT) != 0u)
            continue;
        const int held = t != 0u || outside == NULL;
        ptrs[t] = held ? (void *)(slow + at[i]) : (void *)outside;
        if (held) {
            mem.slow_used += tensors[t].size_bytes;
            mem.slow_next = at[i] + tensors[t].size_bytes;
        }
        if (t != 0u)
            memset(ptrs[t], 0x30 + t, OVERWRITE_KEPT);
    }
    for (int32_t i = 0; ptrs[0] != NULL && i < OVERWRITE_SIZE / 4; i++)
        ((float *)ptrs[0])[i] = banded_input(i);
    if (source != NULL)
        tigris_input_stream(&mem, supply_rows, source);

    tigris_exec_error_t err = tigris_run_with_workspace_buffer(
        &plan, &mem, tigris_dispatch_kernel, NULL, stats, workspace, sizeof(workspace));
    for (size_t i = slow_size; i < sizeof(slow); i++)
        TEST_ASSERT_EQ(slow[i], 0xa5, "no write past the slow pool");
    if (err != TIGRIS_EXEC_OK)
        return err;
    memcpy(output, ptrs[2], OVERWRITE_SIZE);
    for (uint16_t t = 3; t < 5u; t++) {
        for (size_t i = 0; i < OVERWRITE_KEPT; i++)
            TEST_ASSERT_EQ(((const uint8_t *)ptrs[t])[i], 0x30 + t, "a kept tensor survives the run");
    }
    return err;
}

static tigris_exec_error_t run_overwrite(
    overwrite_unit_t unit, uint32_t flags, uint32_t fast_size, uint32_t slow_size,
    const uint32_t at[3], float *outside, float *output, tigris_exec_stats_t *stats)
{
    return run_banded(unit, flags, fast_size, slow_size, at, outside, NULL, output, stats);
}

/* A chain and a stripe take their input from a source, each row once and in
 * order, and the slow pool holds the output and the kept tensors alone. */
static void test_exec_streams_its_input(void)
{
    printf("  test_exec_streams_its_input...\n");
    static const uint32_t roomy[3] = {0u, 256u, 1024u};
    static const uint32_t at[3] = {0u, 0u, OVERWRITE_KEPT};
    const uint32_t slow = OVERWRITE_SIZE + 2u * OVERWRITE_KEPT;
    for (int unit = OVERWRITE_CHAIN; unit <= OVERWRITE_STRIPE; unit++) {
        float expected[OVERWRITE_SIZE / 4], out[OVERWRITE_SIZE / 4];
        tigris_exec_stats_t stats;
        TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, 0u, 512u, 4096u, roomy, NULL, expected, &stats),
                       TIGRIS_EXEC_OK, "the unit runs on a placed input");
        for (int overwrite = 0; overwrite < 2; overwrite++) {
            const uint32_t flags = TIGRIS_FLAG_STREAM_INPUT | (overwrite ? TIGRIS_FLAG_OVERWRITE_INPUTS : 0u);
            row_source_t source = {0, 0, 0, 1};
            memset(out, 0, sizeof(out));
            TEST_ASSERT_EQ(run_banded((overwrite_unit_t)unit, flags, 512u, slow, at, NULL, &source, out, &stats),
                           TIGRIS_EXEC_OK, "the unit runs on a streamed input");
            TEST_ASSERT(memcmp(out, expected, sizeof(out)) == 0, "the output is the same");
            TEST_ASSERT(source.ordered && source.calls > 1, "rows come in order, in several calls");
            TEST_ASSERT_EQ(source.next_row, OVERWRITE_ROWS, "every row is taken");
            TEST_ASSERT(stats.slow_peak <= slow, "the input takes no slow memory");
        }
        row_source_t failing = {0, 0, 2, 1};
        TEST_ASSERT_EQ(run_banded((overwrite_unit_t)unit, TIGRIS_FLAG_STREAM_INPUT, 512u, slow, at, NULL,
                                  &failing, out, &stats),
                       TIGRIS_EXEC_ERR_INPUT, "a source that fails ends the run");
        TEST_ASSERT_EQ(failing.calls, 2, "it is not asked again");
        TEST_ASSERT_EQ(run_banded((overwrite_unit_t)unit, TIGRIS_FLAG_STREAM_INPUT, 512u, slow, at, NULL,
                                  NULL, out, &stats),
                       TIGRIS_EXEC_ERR_INPUT, "a run without a source is refused");
    }
}

/* With TIGRIS_FLAG_OVERWRITE_INPUTS a unit runs in its input, the tensors the
 * run keeps, and the rows its output runs ahead of the bands still to read:
 * two rows for a chain of two 3x3 pools, one for one pool. The free bytes may
 * lie anywhere between the tensors. */
static void test_exec_overwrites_a_consumed_input(void)
{
    printf("  test_exec_overwrites_a_consumed_input...\n");
    static const uint32_t ahead[3] = {2u * OVERWRITE_ROW, OVERWRITE_ROW, 0u};
    static const uint32_t roomy[3] = {0u, 256u, 1024u};
    for (int unit = OVERWRITE_CHAIN; unit <= OVERWRITE_WHOLE; unit++) {
        float expected[OVERWRITE_SIZE / 4], out[OVERWRITE_SIZE / 4];
        tigris_exec_stats_t stats;
        const uint32_t fast = unit == OVERWRITE_WHOLE ? 4096u : 512u;
        TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, 0u, fast, 4096u, roomy, NULL, expected, &stats),
                       TIGRIS_EXEC_OK, "the unit runs beside its input");
        TEST_ASSERT_EQ(stats.total_tiles > 0u, unit != OVERWRITE_WHOLE, "the unit runs as built");

        const uint32_t free_bytes = ALIGN_UP(ahead[unit]);
        const uint32_t size = OVERWRITE_SIZE + 2u * OVERWRITE_KEPT + free_bytes;
        for (int gap = 0; gap < 4; gap++) {
            const uint32_t at[3] = {
                gap == 0 ? free_bytes : 0u,
                OVERWRITE_KEPT + (gap <= 1 ? free_bytes : 0u),
                OVERWRITE_KEPT + OVERWRITE_SIZE + (gap <= 2 ? free_bytes : 0u)};
            memset(out, 0, sizeof(out));
            TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, TIGRIS_FLAG_OVERWRITE_INPUTS, fast,
                                         size, at, NULL, out, &stats),
                           TIGRIS_EXEC_OK, "the output takes the input's bytes");
            TEST_ASSERT(memcmp(out, expected, sizeof(out)) == 0, "the output is the same");
            TEST_ASSERT(stats.slow_peak <= size, "the peak is the pool");
            TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, 0u, fast, size, at, NULL, out, &stats),
                           TIGRIS_EXEC_ERR_MEM, "a plan without the flag keeps its input");
        }
        if (free_bytes != 0u) {
            const uint32_t packed[3] = {0u, OVERWRITE_KEPT, OVERWRITE_KEPT + OVERWRITE_SIZE};
            TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, TIGRIS_FLAG_OVERWRITE_INPUTS, fast,
                                         size - free_bytes, packed, NULL, out, &stats),
                           TIGRIS_EXEC_ERR_MEM, "the rows ahead need room");
        }

        /* An input the caller holds elsewhere is read there and kept. */
        float outside[OVERWRITE_SIZE / 4];
        const uint32_t ends[3] = {0u, 0u, OVERWRITE_KEPT};
        TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, TIGRIS_FLAG_OVERWRITE_INPUTS, fast,
                                     OVERWRITE_SIZE + 2u * OVERWRITE_KEPT, ends, outside, out, &stats),
                       TIGRIS_EXEC_OK, "an input outside the pool");
        TEST_ASSERT(memcmp(out, expected, sizeof(out)) == 0, "the output is the same");
        int kept = 1;
        for (int32_t i = 0; i < OVERWRITE_SIZE / 4; i++)
            kept &= outside[i] == banded_input(i);
        TEST_ASSERT(kept, "an input outside the pool keeps its bytes");
    }
}

/* In a stage that runs whole an operator writes over the input that ends at
 * it: a 3x3 pool one padded row and one output row behind it, a Relu one row.
 * More memory makes the bands taller, down to one call. */
static void test_exec_operator_overwrites_its_input(void)
{
    printf("  test_exec_operator_overwrites_its_input...\n");
    static const uint32_t at[3] = {0u, OVERWRITE_KEPT, OVERWRITE_KEPT + OVERWRITE_SIZE};
    const uint32_t slow = OVERWRITE_SIZE + 2u * OVERWRITE_KEPT;
    const uint32_t least = OVERWRITE_SIZE + ALIGN_UP(2u * OVERWRITE_ROW);
    float expected[OVERWRITE_SIZE / 4], out[OVERWRITE_SIZE / 4];
    tigris_exec_stats_t stats;
    TEST_ASSERT_EQ(run_overwrite(OVERWRITE_OPERATORS, 0u, 4096u, 4096u, at, NULL, expected, &stats),
                   TIGRIS_EXEC_OK, "the operators run beside their inputs");
    for (uint32_t fast = least; fast <= 2u * OVERWRITE_SIZE; fast += TIGRIS_TENSOR_ALIGN) {
        memset(out, 0, sizeof(out));
        TEST_ASSERT_EQ(run_overwrite(OVERWRITE_OPERATORS, TIGRIS_FLAG_OVERWRITE_INPUTS, fast, slow,
                                     at, NULL, out, &stats),
                       TIGRIS_EXEC_OK, "the output takes the input's bytes");
        TEST_ASSERT(memcmp(out, expected, sizeof(out)) == 0, "the output is the same");
    }
    TEST_ASSERT_EQ(run_overwrite(OVERWRITE_OPERATORS, TIGRIS_FLAG_OVERWRITE_INPUTS,
                                 least - TIGRIS_TENSOR_ALIGN, slow, at, NULL, out, &stats),
                   TIGRIS_EXEC_ERR_MEM, "the rows ahead need room");
    TEST_ASSERT_EQ(run_overwrite(OVERWRITE_OPERATORS, 0u, least, slow, at, NULL, out, &stats),
                   TIGRIS_EXEC_ERR_MEM, "a plan without the flag keeps its input");
}

/* An operator whose constant varies by row runs in one call: over its input
 * in bands it would read the constant's first rows in each of them. So does a
 * transposed convolution, whose output rows are not a stripe of its input's.
 * Where the output has no fast room of its own it goes to slow memory. */
static void test_exec_operator_without_row_bands_runs_whole(void)
{
    printf("  test_exec_operator_without_row_bands_runs_whole...\n");
    static const uint32_t at[3] = {0u, OVERWRITE_KEPT, OVERWRITE_KEPT + OVERWRITE_SIZE};
    const uint32_t slow = OVERWRITE_SIZE + 2u * OVERWRITE_KEPT;
    float expected[OVERWRITE_SIZE / 4], out[OVERWRITE_SIZE / 4];
    tigris_exec_stats_t stats;
    for (int unit = OVERWRITE_CONSTANT; unit <= OVERWRITE_TRANSPOSED; unit++) {
        TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, 0u, 4096u, 4096u, at, NULL, expected, &stats),
                       TIGRIS_EXEC_OK, "the operators run beside their inputs");
        for (uint32_t fast = OVERWRITE_SIZE + ALIGN_UP(2u * OVERWRITE_ROW); fast <= 2u * OVERWRITE_SIZE;
             fast += TIGRIS_TENSOR_ALIGN) {
            memset(out, 0, sizeof(out));
            TEST_ASSERT_EQ(run_overwrite((overwrite_unit_t)unit, TIGRIS_FLAG_OVERWRITE_INPUTS, fast, slow,
                                         at, NULL, out, &stats),
                           TIGRIS_EXEC_OK, "the operator runs whole");
            TEST_ASSERT(memcmp(out, expected, sizeof(out)) == 0, "the output is the same");
            TEST_ASSERT_EQ(stats.slow_overflow_count, fast < 2u * OVERWRITE_SIZE ? 1u : 0u,
                           "its output takes slow memory where fast has no room");
        }
    }
}

/* The last stage of a chain stores the output of a padded pool and that of the
 * unpadded pool behind it, which is two rows shorter. The tiles cover the
 * shorter one. */
static void test_exec_chain_stores_an_output_ahead_of_a_window(void)
{
    printf("  test_exec_chain_stores_an_output_ahead_of_a_window...\n");
    enum { LONG = 16 * 8, SHORT = 14 * 6 };
    static const int32_t shapes[] = {1, 16, 8, 1, 1, 14, 6, 1};
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t fast[4096];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t slow[4096];
    static uint8_t workspace[8192];
    float outputs[2][LONG + SHORT];
    for (int32_t tile_h = 0; tile_h <= 14; tile_h++) {
        tigris_file_header_t header;
        tigris_tensor_t tensors[4];
        tigris_op_t ops[3];
        tigris_stage_t stages[3];
        uint16_t pool[PLAN_FIXTURE_POOL(3) + 4u];
        uint16_t *more = &pool[PLAN_FIXTURE_POOL(3)];
        tigris_plan_t plan;
        tigris_mem_t mem;
        tigris_exec_stats_t stats;
        void *ptrs[4];

        plan_fixture_chain(&plan, &header, tensors, ops, stages, pool, shapes, 3, 0);
        header.version = TIGRIS_SCHEMA_VERSION;
        header.num_model_outputs = 2;
        more[0] = 1; more[1] = 2; more[2] = 2; more[3] = 3;
        plan.model_outputs = &more[2];
        for (uint16_t i = 0; i < 4u; i++) {
            tensors[i].dtype = 1;
            tensors[i].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
            tensors[i].ndim = 4;
            tensors[i].shape_off = i < 3u ? 0u : 4u;
            tensors[i].size_bytes = 4u * (i < 3u ? LONG : SHORT);
        }
        for (uint16_t i = 0; i < 3u; i++) {
            const uint8_t pad = i == 1u;
            ops[i].op_type = i == 0u ? TIGRIS_OP_RELU : TIGRIS_OP_MAX_POOL;
            ops[i].stage = i;
            ops[i].weight_idx = TIGRIS_NO_WEIGHT;
            ops[i].bias_idx = TIGRIS_NO_WEIGHT;
            if (i > 0u)
                ops[i].spatial = (tigris_spatial_attrs_t){
                    .kernel_h = 3, .kernel_w = 3, .stride_h = 1, .stride_w = 1, .pad_top = pad,
                    .pad_bottom = pad, .pad_left = pad, .pad_right = pad, .dilation_h = 1,
                    .dilation_w = 1, .group = 1};
        }
        if (tile_h > 0) {
            header.num_stages = 2;
            ops[2].stage = 1;
            stages[1].ops_off = PLAN_FIXTURE_POOL(3);
            stages[1].ops_count = 2;
            stages[1].outputs_off = PLAN_FIXTURE_POOL(3) + 2u;
            stages[1].outputs_count = 2;
            for (uint16_t i = 0; i < 2u; i++) {
                stages[i].chain_id = 0;
                stages[i].chain_len = 2;
            }
            stages[0].chain_tile_h = (uint16_t)tile_h;
        }
        TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 4, fast, sizeof(fast), slow, sizeof(slow)),
                       TIGRIS_MEM_OK, "arenas");
        TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes), TIGRIS_MEM_OK, "input");
        for (int32_t i = 0; i < LONG; i++)
            ((float *)ptrs[0])[i] = (float)((i * 37) % 101) - 50.0f;
        TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&plan, &mem, tigris_dispatch_kernel, NULL,
                                                        &stats, workspace, sizeof(workspace)),
                       TIGRIS_EXEC_OK, "the chain runs");
        float *out = outputs[tile_h > 0];
        memcpy(out, ptrs[2], 4u * LONG);
        memcpy(out + LONG, ptrs[3], 4u * SHORT);
        TEST_ASSERT(tile_h == 0 || memcmp(outputs[0], outputs[1], sizeof(outputs[0])) == 0,
                    "both outputs match the stages run whole");
    }
}

/* tigris_mem_init starts an unaligned slow buffer at its first aligned address, and a slow
 * compaction keeps that start. The input lies between two gaps that only together take what
 * the stage may place there. */
static void test_exec_compact_slow_align(void)
{
    printf("  test_exec_compact_slow_align...\n");
    compaction_plan_t cp;
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[96];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow_storage[4u + 3u * TIGRIS_TENSOR_ALIGN + 128u];
    uint8_t *slow = slow_storage + 4;
    const uint32_t slow_size = ALIGN_UP(4u) - 4u + 2u * ALIGN_UP(32u) + ALIGN_UP(48u);
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    compaction_ctx_t ctx = {0};

    build_compaction_plan(&cp);
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, slow_size),
                   TIGRIS_MEM_OK, "unaligned slow buffer init");
    /* One at each end of the pool, then the input between them. */
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 2, cp.tensors[2].size_bytes), TIGRIS_MEM_OK, "one end");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 1, cp.tensors[1].size_bytes), TIGRIS_MEM_OK, "other end");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, cp.tensors[0].size_bytes),
                   TIGRIS_MEM_OK, "slow input allocation");
    ptrs[1] = NULL;
    ptrs[2] = NULL;
    mem.slow_used -= ALIGN_UP(32u) + ALIGN_UP(48u);
    memset(ptrs[0], 0x11, cp.tensors[0].size_bytes);
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(
                       &cp.plan, &mem, compaction_kernel, &ctx, &stats,
                       workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "run with an unaligned slow buffer");
    TEST_ASSERT_EQ(stats.compactions, 1, "no gap takes the stage's tensors, so the input moves");
    TEST_ASSERT((uintptr_t)ptrs[2] < (uintptr_t)slow + slow_size, "output inside the pool");
    TEST_ASSERT(ctx.preserved, "op 1 reads t1 as op 0 wrote it");
    for (size_t i = 0; i < 3; i++) {
        uint8_t *q = (uint8_t *)ptrs[i];
        if (q >= slow && q < slow + slow_size)
            TEST_ASSERT_EQ((uintptr_t)q % TIGRIS_TENSOR_ALIGN, 0u,
                           "slow tensor aligned after compaction");
    }
    TEST_ASSERT((uint8_t *)ptrs[2] >= slow && (uint8_t *)ptrs[2] < slow + slow_size,
                "output stays in slow memory");
    TEST_ASSERT_EQ(((uint8_t *)ptrs[2])[47], 0x6b, "output survives slow-arena compaction");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 1, cp.tensors[1].size_bytes),
                   TIGRIS_MEM_OK, "slow allocation after compaction");
    TEST_ASSERT_EQ((uintptr_t)ptrs[1] % TIGRIS_TENSOR_ALIGN, 0u,
                   "slow allocation after compaction is aligned");
}

typedef struct {
    uint8_t  flags;
    uint8_t  ndim;
    uint32_t size_bytes;
    uint16_t quant_param_idx;
    int32_t  shape[4];
} alias_spec_t;

typedef struct {
    int calls;
    int aliased;
    int passthrough;
} alias_ctx_t;

static int alias_kernel(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem, void *user_ctx)
{
    alias_ctx_t *ctx = (alias_ctx_t *)user_ctx;
    const uint16_t *inputs = tigris_op_inputs(plan, op);
    const uint16_t *outputs = tigris_op_outputs(plan, op);
    (void)op_index;
    ctx->calls++;
    if (op->op_type == TIGRIS_OP_RELU) {
        /* The consumer is the only place the sharing is observable: a tensor
         * released after its last use has a null pointer by the time the run
         * returns. */
        const uint8_t *in = (const uint8_t *)mem->tensor_ptrs[inputs[0]];
        ctx->aliased = mem->tensor_ptrs[0] != NULL &&
                       mem->tensor_ptrs[inputs[0]] == mem->tensor_ptrs[0];
        ctx->passthrough = in != NULL && in[0] == 0x11u;
    }
    memset(mem->tensor_ptrs[outputs[0]], 0x5a,
           plan->tensors[outputs[0]].size_bytes);
    return 0;
}

/* Run [Reshape(t0 -> t1), Relu(t1 -> t2)] and report whether the reshape
 * handed its input's buffer through instead of allocating and copying. */
static int reshape_passes_buffer_through(
    const alias_spec_t *src, const alias_spec_t *dst, alias_ctx_t *out)
{
    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t ops[2];
    tigris_stage_t stage;
    tigris_quant_param_t quant[3];
    int32_t shape_pool[12];
    const uint16_t indices[] = {0, 1, 1, 2, 0, 1, 0, 2};
    tigris_plan_t plan;
    void *ptrs[3];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[512];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    tigris_mem_t mem;
    uint8_t workspace[
        TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];
    tigris_exec_stats_t stats;
    alias_ctx_t ctx = {0};

    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(ops, 0, sizeof(ops));
    memset(&stage, 0, sizeof(stage));
    memset(&plan, 0, sizeof(plan));
    memset(shape_pool, 0, sizeof(shape_pool));

    quant[0].scale = 0.5f;
    quant[0].zero_point = -3;
    quant[0].num_channels = 1;
    quant[0].multiplier_off = 0;
    quant[0].shift_off = 0;
    quant[0]._pad = 0;
    quant[1] = quant[0];
    quant[1].scale = 0.25f;
    quant[2] = quant[0];

    header.num_tensors = 3;
    header.num_ops = 2;
    header.num_stages = 1;
    header.num_model_inputs = 1;
    header.num_model_outputs = 1;

    tensors[0].size_bytes = src->size_bytes;
    tensors[0].flags = src->flags;
    tensors[0].ndim = src->ndim;
    tensors[0].quant_param_idx = src->quant_param_idx;
    tensors[0].shape_off = 0;
    tensors[1].size_bytes = dst->size_bytes;
    tensors[1].flags = dst->flags;
    tensors[1].ndim = dst->ndim;
    tensors[1].quant_param_idx = dst->quant_param_idx;
    tensors[1].shape_off = 4;
    tensors[2].size_bytes = dst->size_bytes;
    tensors[2].flags = dst->flags;
    tensors[2].ndim = dst->ndim;
    tensors[2].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
    tensors[2].shape_off = 8;
    for (size_t i = 0; i < 4; i++) {
        shape_pool[i] = src->shape[i];
        shape_pool[4 + i] = dst->shape[i];
        shape_pool[8 + i] = dst->shape[i];
    }

    ops[0].op_type = TIGRIS_OP_RESHAPE;
    ops[0].num_inputs = 1;
    ops[0].num_outputs = 1;
    ops[0].inputs_off = 0;
    ops[0].outputs_off = 1;
    ops[1].op_type = TIGRIS_OP_RELU;
    ops[1].num_inputs = 1;
    ops[1].num_outputs = 1;
    ops[1].inputs_off = 2;
    ops[1].outputs_off = 3;

    stage.ops_off = 4;
    stage.ops_count = 2;
    stage.inputs_off = 6;
    stage.inputs_count = 1;
    stage.outputs_off = 7;
    stage.outputs_count = 1;
    stage.tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    stage.chain_id = TIGRIS_NO_CHAIN;

    plan.header = &header;
    plan.tensors = tensors;
    plan.ops = ops;
    plan.stages = &stage;
    plan.index_pool = indices;
    plan.shape_pool = shape_pool;
    plan.quant_params = quant;
    plan.model_inputs = &indices[6];
    plan.model_outputs = &indices[7];

    TEST_ASSERT_EQ(
        tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
        TIGRIS_MEM_OK, "reshape-alias memory init");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, tensors[0].size_bytes),
                   TIGRIS_MEM_OK, "reshape-alias input allocation");
    memset(mem.tensor_ptrs[0], 0x11, tensors[0].size_bytes);

    TEST_ASSERT_EQ(
        tigris_run_with_workspace_buffer(
            &plan, &mem, alias_kernel, &ctx, &stats, workspace,
            sizeof(workspace)),
        TIGRIS_EXEC_OK, "reshape-alias execution");
    *out = ctx;
    return ctx.aliased;
}

static void test_exec_reshape_alias(void)
{
    printf("  test_exec_reshape_alias...\n");
    /* Two tensors that each state their own axis order: regrouping the shape
     * moves nothing, so the output is the input. */
    const alias_spec_t linear_src = {
        TIGRIS_TENSOR_LINEAR, 2u, 64u, TIGRIS_NO_QUANT_PARAM, {4, 16, 0, 0}};
    const alias_spec_t linear_dst = {
        TIGRIS_TENSOR_LINEAR, 3u, 64u, TIGRIS_NO_QUANT_PARAM, {4, 4, 4, 0}};
    /* Two spatial tensors where only the spatial axes regroup and the channel
     * axis stays last, which is what a vision transformer's unfold is. */
    const alias_spec_t spatial_src = {
        0u, 4u, 64u, TIGRIS_NO_QUANT_PARAM, {1, 4, 4, 4}};
    const alias_spec_t spatial_dst = {
        0u, 3u, 64u, TIGRIS_NO_QUANT_PARAM, {1, 16, 4, 0}};
    /* Same rank-4 bytes regrouped across the channel axis: the stored order
     * changes, so this one has to go through the kernel. */
    const alias_spec_t channel_dst = {
        0u, 3u, 64u, TIGRIS_NO_QUANT_PARAM, {1, 4, 16, 0}};
    alias_ctx_t r;

    TEST_ASSERT(reshape_passes_buffer_through(&linear_src, &linear_dst, &r),
                "a reshape between own-order tensors shares its input");
    TEST_ASSERT_EQ(r.calls, 1, "the shared reshape runs no kernel");
    TEST_ASSERT(r.passthrough, "the consumer reads the input's own bytes");

    TEST_ASSERT(
        reshape_passes_buffer_through(&spatial_src, &spatial_dst, &r),
        "a spatial reshape that keeps the channel axis last shares its input");
    TEST_ASSERT_EQ(r.calls, 1, "the shared spatial reshape runs no kernel");

    TEST_ASSERT(
        !reshape_passes_buffer_through(&spatial_src, &channel_dst, &r),
        "a reshape that moves channels does not share its input");
    TEST_ASSERT_EQ(r.calls, 2, "the copying reshape runs its kernel");

    /* One side states its own order and the other does not: the stored orders
     * disagree even when the extents would line up. */
    TEST_ASSERT(
        !reshape_passes_buffer_through(&spatial_src, &linear_dst, &r),
        "a reshape across the layout boundary does not share its input");
    TEST_ASSERT_EQ(r.calls, 2, "the layout-crossing reshape runs its kernel");

    /* Same stored bytes, different meaning: the reshape has to re-encode. */
    alias_spec_t quantized_src = linear_src;
    alias_spec_t quantized_dst = linear_dst;
    quantized_src.quant_param_idx = 0u;
    quantized_dst.quant_param_idx = 1u;
    TEST_ASSERT(
        !reshape_passes_buffer_through(&quantized_src, &quantized_dst, &r),
        "a reshape that rescales does not share its input");
    TEST_ASSERT_EQ(r.calls, 2, "the rescaling reshape runs its kernel");

    TEST_ASSERT(
        !reshape_passes_buffer_through(&quantized_src, &linear_dst, &r),
        "a reshape that drops quantization does not share its input");
    quantized_dst.quant_param_idx = 2u;
    TEST_ASSERT(
        reshape_passes_buffer_through(&quantized_src, &quantized_dst, &r),
        "a reshape whose two quantizations agree shares its input");

    /* Different byte counts are never the same bytes. */
    alias_spec_t shorter = linear_dst;
    shorter.size_bytes = 32u;
    TEST_ASSERT(!reshape_passes_buffer_through(&linear_src, &shorter, &r),
                "a reshape that changes size does not share its input");
}

#define GROUP_OPS 5u
#define GROUP_TENSORS 6u
#define GROUP_BYTES 64u
#define GROUP_NO_INPUT 0xFFFFu
#define GROUP_MAX_OUTPUTS 2u

typedef struct {
    uint8_t  op_type;
    uint16_t in0;
    uint16_t in1;
} group_op_t;

/* Op k writes t(k + 1); each tensor holds its tag, shared within a reshape group. */
typedef struct {
    const char *name;
    group_op_t ops[GROUP_OPS];
    uint8_t tag[GROUP_TENSORS];
    uint16_t outputs[GROUP_MAX_OUTPUTS];
    uint16_t outputs_count;
    uint16_t root;
    int root_is_output;
} group_case_t;

typedef struct {
    const uint8_t *tag;
    uint16_t root;
    int missing;
    int changed;
    int root_held[GROUP_OPS];
} group_ctx_t;

/* Fails on a missing or changed input, then fills the output with its tensor's tag. */
static int group_kernel(
    const tigris_plan_t *plan, const tigris_op_t *op, uint16_t op_index,
    tigris_mem_t *mem, void *user_ctx)
{
    group_ctx_t *ctx = (group_ctx_t *)user_ctx;
    const uint16_t *inputs = tigris_op_inputs(plan, op);
    const uint16_t *outputs = tigris_op_outputs(plan, op);
    ctx->root_held[op_index] = mem->tensor_ptrs[ctx->root] != NULL;
    for (uint8_t k = 0; k < op->num_inputs; k++) {
        const uint8_t *in = (const uint8_t *)mem->tensor_ptrs[inputs[k]];
        if (!in) {
            ctx->missing++;
            return -1;
        }
        for (uint32_t b = 0; b < GROUP_BYTES; b++) {
            if (in[b] != ctx->tag[inputs[k]]) {
                ctx->changed++;
                return -1;
            }
        }
    }
    memset(mem->tensor_ptrs[outputs[0]], ctx->tag[outputs[0]], GROUP_BYTES);
    return 0;
}

/* One stage; every tensor states its own order, so each reshape shares its input's buffer. */
static tigris_exec_error_t run_reshape_group(
    const group_case_t *gc, group_ctx_t *ctx)
{
    tigris_file_header_t header;
    tigris_tensor_t tensors[GROUP_TENSORS];
    tigris_op_t ops[GROUP_OPS];
    tigris_stage_t stage;
    int32_t shape_pool[2] = {4, 4};
    uint16_t indices[3u * GROUP_OPS + GROUP_OPS + 1u + GROUP_MAX_OUTPUTS];
    uint16_t at = 0;
    tigris_plan_t plan;
    void *ptrs[GROUP_TENSORS];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[512];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[512];
    tigris_mem_t mem;
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(
        GROUP_TENSORS, 1, GROUP_MAX_OUTPUTS, 0, 0, 0)];
    tigris_exec_stats_t stats;

    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(ops, 0, sizeof(ops));
    memset(&stage, 0, sizeof(stage));
    memset(&plan, 0, sizeof(plan));
    memset(ctx, 0, sizeof(*ctx));
    ctx->tag = gc->tag;
    ctx->root = gc->root;

    header.num_tensors = GROUP_TENSORS;
    header.num_ops = GROUP_OPS;
    header.num_stages = 1;
    header.num_model_inputs = 1;
    header.num_model_outputs = gc->outputs_count;
    for (uint16_t t = 0; t < GROUP_TENSORS; t++) {
        tensors[t].size_bytes = GROUP_BYTES;
        tensors[t].flags = TIGRIS_TENSOR_LINEAR;
        tensors[t].ndim = 2;
        tensors[t].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
    }
    for (uint16_t k = 0; k < GROUP_OPS; k++) {
        ops[k].op_type = gc->ops[k].op_type;
        ops[k].inputs_off = at;
        ops[k].num_inputs = 1;
        indices[at++] = gc->ops[k].in0;
        if (gc->ops[k].in1 != GROUP_NO_INPUT) {
            indices[at++] = gc->ops[k].in1;
            ops[k].num_inputs = 2;
        }
        ops[k].outputs_off = at;
        ops[k].num_outputs = 1;
        indices[at++] = (uint16_t)(k + 1u);
    }
    stage.ops_off = at;
    stage.ops_count = GROUP_OPS;
    for (uint16_t k = 0; k < GROUP_OPS; k++)
        indices[at++] = k;
    stage.inputs_off = at;
    stage.inputs_count = 1;
    indices[at++] = 0;
    stage.outputs_off = at;
    stage.outputs_count = gc->outputs_count;
    for (uint16_t k = 0; k < gc->outputs_count; k++)
        indices[at++] = gc->outputs[k];
    stage.tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    stage.chain_id = TIGRIS_NO_CHAIN;

    plan.header = &header;
    plan.tensors = tensors;
    plan.ops = ops;
    plan.stages = &stage;
    plan.index_pool = indices;
    plan.shape_pool = shape_pool;
    plan.model_inputs = &indices[stage.inputs_off];
    plan.model_outputs = &indices[stage.outputs_off];

    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, GROUP_TENSORS, fast,
                                   sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "reshape-group memory init");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, GROUP_BYTES),
                   TIGRIS_MEM_OK, "reshape-group input allocation");
    memset(mem.tensor_ptrs[0], gc->tag[0], GROUP_BYTES);

    tigris_exec_error_t err = tigris_run_with_workspace_buffer(
        &plan, &mem, group_kernel, ctx, &stats, workspace, sizeof(workspace));
    for (uint16_t k = 0; err == TIGRIS_EXEC_OK && k < gc->outputs_count; k++) {
        const uint8_t *out = (const uint8_t *)ptrs[gc->outputs[k]];
        int same = out != NULL;
        for (uint32_t b = 0; same && b < GROUP_BYTES; b++)
            same = out[b] == gc->tag[gc->outputs[k]];
        TEST_ASSERT(same, "a reshape-group stage output holds its bytes");
    }
    return err;
}

static void test_exec_reshape_group_lifetime(void)
{
    printf("  test_exec_reshape_group_lifetime...\n");
    static const group_case_t cases[] = {
        /* t1 and t2 both reshape t0; t2 is read last at op 2, t1 at op 3. */
        {"siblings",
         {{TIGRIS_OP_RESHAPE, 0, GROUP_NO_INPUT},
          {TIGRIS_OP_RESHAPE, 0, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 2, GROUP_NO_INPUT},
          {TIGRIS_OP_ADD, 1, 3},
          {TIGRIS_OP_RELU, 4, GROUP_NO_INPUT}},
         {0x11, 0x11, 0x11, 0x23, 0x24, 0x25}, {5, 0}, 1, 0, 0},
        /* t2 reshapes t1, which reshapes t0; t0 is read again after t2. */
        {"chain",
         {{TIGRIS_OP_RESHAPE, 0, GROUP_NO_INPUT},
          {TIGRIS_OP_RESHAPE, 1, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 2, GROUP_NO_INPUT},
          {TIGRIS_OP_ADD, 0, 3},
          {TIGRIS_OP_RELU, 4, GROUP_NO_INPUT}},
         {0x11, 0x11, 0x11, 0x23, 0x24, 0x25}, {5, 0}, 1, 0, 0},
        /* t2 reshapes t0 and nothing reads it; t1 is read at op 2. */
        {"unread sibling",
         {{TIGRIS_OP_RESHAPE, 0, GROUP_NO_INPUT},
          {TIGRIS_OP_RESHAPE, 0, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 1, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 3, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 4, GROUP_NO_INPUT}},
         {0x11, 0x11, 0x11, 0x23, 0x24, 0x25}, {5, 0}, 1, 0, 0},
        /* t2 and t3 both reshape t1; t2 is a stage output, t3 is read at op 3. */
        {"sibling kept as stage output",
         {{TIGRIS_OP_RELU, 0, GROUP_NO_INPUT},
          {TIGRIS_OP_RESHAPE, 1, GROUP_NO_INPUT},
          {TIGRIS_OP_RESHAPE, 1, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 3, GROUP_NO_INPUT},
          {TIGRIS_OP_RELU, 4, GROUP_NO_INPUT}},
         {0x10, 0x21, 0x21, 0x21, 0x24, 0x25}, {2, 5}, 2, 1, 1},
    };
    group_ctx_t ctx;

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        printf("    %s\n", cases[c].name);
        TEST_ASSERT_EQ(run_reshape_group(&cases[c], &ctx), TIGRIS_EXEC_OK,
                       "a reshape group runs to the end");
        TEST_ASSERT_EQ(ctx.missing, 0,
                       "every member of a reshape group outlives its last read");
        TEST_ASSERT_EQ(ctx.changed, 0,
                       "no op writes over a live reshape group");
        if (!cases[c].root_is_output)
            TEST_ASSERT(!ctx.root_held[GROUP_OPS - 1u],
                        "the group's buffer goes after the group's last read");
    }
}

/* A one-operator int8 Add of [1,5,5,4] and [1,1,1,4], compiled for a 256-byte
 * fast budget, with its TFLite Micro reference output. Its unpadded stage
 * tensors (100 + 4 + 100 bytes) fit the stage's tiled working set, but their
 * aligned allocations need not: run whole, the output overflowed to slow memory
 * the plan never scheduled. */
static const uint8_t broadcast_add_plan[] = {
    0x54, 0x47, 0x52, 0x53, 0x09, 0x00, 0x00, 0x00, 0x04, 0x02, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x03, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
    0x00, 0x01, 0x00, 0x00, 0x20, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x02, 0x01, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0xb0, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0xe0, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x20, 0x01, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x40, 0x01, 0x00, 0x00,
    0x07, 0x00, 0x00, 0x00, 0x70, 0x01, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00,
    0x90, 0x01, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0xe0, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00,
    0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x03, 0x02, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x00, 0x04, 0x03,
    0x02, 0x01, 0x00, 0x00, 0x12, 0x00, 0x00, 0x00, 0x64, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x04, 0x03, 0x04, 0x02, 0x00, 0x00, 0x1b, 0x00, 0x00, 0x00,
    0x07, 0x02, 0x01, 0x00, 0x03, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0xff, 0xff, 0xff, 0xff, 0x00, 0x80, 0x7f, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x01, 0x00, 0x00,
    0x06, 0x00, 0x01, 0x00, 0x07, 0x00, 0x02, 0x00, 0x09, 0x00, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x04, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x05, 0x00, 0xe6, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x02, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x05, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x61, 0x64, 0x64, 0x5f,
    0x62, 0x72, 0x6f, 0x61, 0x64, 0x63, 0x61, 0x73, 0x74, 0x00, 0x78, 0x00,
    0x79, 0x00, 0x49, 0x64, 0x65, 0x6e, 0x74, 0x69, 0x74, 0x79, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x01, 0x00, 0x35, 0xbd, 0xc0, 0x3c,
    0xff, 0xff, 0xff, 0xff, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x76, 0x6a, 0xc0, 0x3c, 0xff, 0xff, 0xff, 0xff, 0x01, 0x00, 0x02, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x7b, 0xcb, 0x3c, 0x3d, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x04, 0x00, 0x05, 0x00, 0x00, 0x00, 0x80, 0x9a, 0x5e, 0x60,
    0xfb, 0xff, 0xff, 0xff, 0x00, 0x3b, 0x35, 0x60, 0xfb, 0xff, 0xff, 0xff,
    0x80, 0xbd, 0x65, 0x5e, 0xfc, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x18, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x27, 0x0c, 0xc9, 0x7f,
    0xff, 0xff, 0xff, 0xff, 0x1f, 0x4a, 0x56, 0x41, 0xed, 0xff, 0xff, 0xff,
};
static const uint8_t broadcast_add_input[] = {
    0xf5, 0x43, 0x1e, 0x07, 0xa1, 0xf8, 0x1e, 0xfe, 0xb7, 0x7a, 0x18, 0x3a,
    0x03, 0xcd, 0x5c, 0xcc, 0x63, 0x0f, 0xef, 0xe5, 0x0f, 0xdb, 0x26, 0x46,
    0xe2, 0xe7, 0x40, 0x19, 0xdb, 0x58, 0x2e, 0x01, 0x3f, 0xa6, 0xe6, 0x93,
    0x52, 0xd1, 0x9c, 0x5f, 0x33, 0x62, 0x1f, 0x03, 0x0f, 0xac, 0x9a, 0xf2,
    0xb4, 0x83, 0x5d, 0x1b, 0x77, 0x6c, 0xb1, 0x96, 0x23, 0x79, 0x1c, 0xf1,
    0x3b, 0x47, 0xa6, 0x73, 0xe2, 0x3c, 0x18, 0xd9, 0x56, 0x5a, 0x29, 0x11,
    0xa0, 0x20, 0xd8, 0xc0, 0xe5, 0x45, 0x9e, 0xbe, 0x3f, 0x57, 0xd4, 0x3c,
    0x47, 0x95, 0x7a, 0xd3, 0xa5, 0xd9, 0xc7, 0xdc, 0x51, 0x9e, 0x40, 0x76,
    0xe0, 0x87, 0x11, 0x63, 0x8e, 0xae, 0xfd, 0x2a,
};
static const uint8_t broadcast_add_golden[] = {
    0xc1, 0xf9, 0x0f, 0x1a, 0x96, 0xd3, 0x0f, 0x15, 0xa2, 0x16, 0x0c, 0x34,
    0xc8, 0xbd, 0x2e, 0xfc, 0xf9, 0xdf, 0xf7, 0x09, 0xcf, 0xc4, 0x13, 0x3a,
    0xb8, 0xca, 0x20, 0x23, 0xb4, 0x04, 0x17, 0x17, 0xe7, 0xa9, 0xf2, 0xdf,
    0xf1, 0xbf, 0xcc, 0x47, 0xe1, 0x09, 0x0f, 0x18, 0xcf, 0xac, 0xcb, 0x0f,
    0xa0, 0x97, 0x2f, 0x24, 0x04, 0x0e, 0xd7, 0xe0, 0xd9, 0x15, 0x0e, 0x0f,
    0xe5, 0xfb, 0xd2, 0x51, 0xb8, 0xf6, 0x0c, 0x03, 0xf3, 0x05, 0x14, 0x1f,
    0x96, 0xe8, 0xeb, 0xf6, 0xb9, 0xfa, 0xcd, 0xf5, 0xe7, 0x04, 0xe9, 0x35,
    0xeb, 0xa1, 0x3e, 0xff, 0x98, 0xc3, 0xe2, 0x04, 0xf0, 0xa5, 0x20, 0x53,
    0xb7, 0x99, 0x08, 0x49,
};

static void test_exec_dispatch_counts_aligned_tensors(void)
{
    static TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[256];
    static TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[512];
    static TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t workspace[16384];
    uint8_t *buf = (uint8_t *)malloc(sizeof(broadcast_add_plan));
    TEST_ASSERT(buf != NULL, "allocate plan copy");
    if (!buf) return;
    memcpy(buf, broadcast_add_plan, sizeof(broadcast_add_plan));

    tigris_plan_t plan;
    tigris_error_t lerr = tigris_plan_load(buf, (uint32_t)sizeof(broadcast_add_plan), &plan);
    TEST_ASSERT_EQ(lerr, TIGRIS_OK, "load broadcast Add plan");
    if (lerr != TIGRIS_OK) { free(buf); return; }

    void *ptrs[3] = {NULL, NULL, NULL};
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, plan.header->num_tensors, fast,
                                   plan.header->budget, slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "init arena at the plan budget");
    uint32_t offset = 0;
    for (uint16_t i = 0; i < plan.header->num_model_inputs; i++) {
        uint16_t idx = plan.model_inputs[i];
        uint32_t n = plan.tensors[idx].size_bytes;
        TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, idx, n), TIGRIS_MEM_OK, "place input");
        memcpy(mem.tensor_ptrs[idx], broadcast_add_input + offset, n);
        offset += n;
    }
    TEST_ASSERT_EQ(offset, sizeof(broadcast_add_input), "inputs consumed");

    tigris_exec_error_t err = tigris_run_with_workspace_buffer(
        &plan, &mem, tigris_dispatch_kernel_s8, NULL, &stats,
        workspace, sizeof(workspace));
    TEST_ASSERT_EQ(err, TIGRIS_EXEC_OK, "broadcast Add runs");
    TEST_ASSERT_EQ(stats.slow_overflow_count, 0, "no allocation overflows to slow memory");
    TEST_ASSERT(mem.fast_peak <= plan.tile_plans[plan.stages[0].tile_plan_idx].tiled_peak_bytes,
                "fast peak stays within the scheduled tiled working set");
    uint16_t out = plan.model_outputs[0];
    TEST_ASSERT(err == TIGRIS_EXEC_OK &&
                memcmp(mem.tensor_ptrs[out], broadcast_add_golden,
                       sizeof(broadcast_add_golden)) == 0,
                "output matches the reference bit for bit");
    free(buf);
}

/* Main */

/* t0 (128 B) -> t1 (64 B) -> t2 (128 B): the 192 B peak fits only if the input is freed after op 0. */
typedef struct {
    tigris_file_header_t header;
    tigris_tensor_t tensors[3];
    tigris_op_t ops[2];
    tigris_stage_t stages[2];
    uint16_t indices[12];
    tigris_plan_t plan;
} io_plan_t;

#define IO_PEAK 192u

static void build_io_plan(io_plan_t *fx)
{
    static const uint16_t indices[12] = {0, 1, 1, 2, 0, 1, 0, 2, 0, 2, 2, 1};
    static const uint32_t sizes[3] = {128u, 64u, 128u};
    memset(fx, 0, sizeof(*fx));
    memcpy(fx->indices, indices, sizeof(indices));
    fx->header.version = TIGRIS_SCHEMA_VERSION;
    fx->plan.scheduled_peak = IO_PEAK;
    fx->header.num_tensors = 3;
    fx->header.num_ops = 2;
    fx->header.num_stages = 1;
    fx->header.num_model_inputs = 1;
    fx->header.num_model_outputs = 1;
    for (uint16_t i = 0; i < 3; i++) {
        fx->tensors[i].dtype = 3;
        fx->tensors[i].ndim = 1;
        fx->tensors[i].size_bytes = sizes[i];
        fx->tensors[i].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
    }
    fx->tensors[0].flags = TIGRIS_TENSOR_MODEL_INPUT;
    fx->tensors[2].flags = TIGRIS_TENSOR_MODEL_OUTPUT;
    for (uint16_t i = 0; i < 2; i++) {
        fx->ops[i].num_inputs = 1;
        fx->ops[i].num_outputs = 1;
        fx->ops[i].inputs_off = (uint16_t)(2 * i);
        fx->ops[i].outputs_off = (uint16_t)(2 * i + 1);
        fx->ops[i].weight_idx = TIGRIS_NO_WEIGHT;
        fx->ops[i].bias_idx = TIGRIS_NO_WEIGHT;
    }
    fx->stages[0].ops_off = 4;
    fx->stages[0].ops_count = 2;
    fx->stages[0].inputs_off = 6;
    fx->stages[0].inputs_count = 1;
    fx->stages[0].outputs_off = 7;
    fx->stages[0].outputs_count = 1;
    fx->stages[0].peak_bytes = IO_PEAK;
    fx->stages[0].tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    fx->stages[0].chain_id = TIGRIS_NO_CHAIN;
    fx->plan.header = &fx->header;
    fx->plan.tensors = fx->tensors;
    fx->plan.ops = fx->ops;
    fx->plan.stages = fx->stages;
    fx->plan.index_pool = fx->indices;
    fx->plan.model_inputs = &fx->indices[8];
    fx->plan.model_outputs = &fx->indices[9];
}

/* t2 reads t1 behind where it writes, so an output placed over t1 reads clobbered bytes. */
static int io_kernel(const tigris_plan_t *plan, const tigris_op_t *op,
                     uint16_t op_index, tigris_mem_t *mem, void *user_ctx)
{
    const uint8_t *in = (const uint8_t *)mem->tensor_ptrs[tigris_op_inputs(plan, op)[0]];
    uint8_t *out = (uint8_t *)mem->tensor_ptrs[tigris_op_outputs(plan, op)[0]];
    (void)user_ctx;
    if (!in || !out)
        return -1;
    for (uint32_t i = 0; i < plan->tensors[tigris_op_outputs(plan, op)[0]].size_bytes; i++)
        out[i] = op_index == 0u ? (uint8_t)(in[i] + in[i + 64u])
                                : (uint8_t)(3u * in[(i + 63u) % 64u] + i);
    return 0;
}

/* io_kernel, but op *user_ctx fails and an op without inputs writes t[i] = 7 * i. */
static int io_kernel_or_fail(const tigris_plan_t *plan, const tigris_op_t *op,
                             uint16_t op_index, tigris_mem_t *mem, void *user_ctx)
{
    uint8_t *out = (uint8_t *)mem->tensor_ptrs[tigris_op_outputs(plan, op)[0]];
    if (user_ctx && *(const uint16_t *)user_ctx == op_index)
        return -1;
    if (op->num_inputs == 0u) {
        for (uint32_t i = 0; out && i < plan->tensors[tigris_op_outputs(plan, op)[0]].size_bytes; i++)
            out[i] = (uint8_t)(7u * i);
        return out ? 0 : -1;
    }
    return io_kernel(plan, op, op_index, mem, NULL);
}

static int in_pool(const void *p, const uint8_t *base, uint32_t size)
{
    return p != NULL && (const uint8_t *)p >= base && (const uint8_t *)p < base + size;
}

/* Where tigris_input_write places an input: fast exactly when the plan reads its inputs in place. */
static int input_lands_in_fast(io_plan_t *fx)
{
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[512];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[512];
    uint8_t data[128];
    void *ptrs[3];
    tigris_mem_t mem;
    memset(data, 7, sizeof(data));
    if (tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)) != TIGRIS_MEM_OK ||
        tigris_input_write(&fx->plan, &mem, 0, data, sizeof(data)) != TIGRIS_OK ||
        memcmp(ptrs[0], data, sizeof(data)) != 0)
        return -1;
    return in_pool(ptrs[0], fast, sizeof(fast));
}

static void test_exec_io_in_fast_rule(void)
{
    printf("  test_exec_io_in_fast_rule...\n");
    io_plan_t fx;

    build_io_plan(&fx);
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 1, "reads its inputs in place: input in fast");

    build_io_plan(&fx);
    fx.header.num_stages = 2;
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "two stages: input in slow");

    build_io_plan(&fx);
    fx.stages[0].tile_plan_idx = 0;
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "a tile plan: input in slow");

    build_io_plan(&fx);
    fx.stages[0].chain_id = 0;
    fx.stages[0].chain_len = 2;
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "a chain: input in slow");

    build_io_plan(&fx);
    fx.plan.num_subgraphs = 1;
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "control flow: input in slow");

    build_io_plan(&fx);
    fx.plan.num_state = 1;
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "state: input in slow");

    build_io_plan(&fx);
    fx.header.version = TIGRIS_SCHEMA_VERSION_V4;
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "schema 4: input in slow");

    build_io_plan(&fx);
    fx.header.num_model_inputs = 2;
    fx.plan.model_inputs = &fx.indices[0];
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "an input the stage never reads: input in slow");

    build_io_plan(&fx);
    fx.plan.model_outputs = &fx.indices[1];
    TEST_ASSERT_EQ(input_lands_in_fast(&fx), 0, "an output the stage keeps internal: input in slow");
}

static void test_exec_input_write_out_of_memory(void)
{
    printf("  test_exec_input_write_out_of_memory...\n");
    io_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t small[64];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t roomy[512];
    uint8_t data[128];
    void *ptrs[3];
    tigris_mem_t mem;

    memset(data, 7, sizeof(data));
    build_io_plan(&fx);
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, small, sizeof(small), roomy, sizeof(roomy)),
                   TIGRIS_MEM_OK, "init with a small fast arena");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_ERR_MEM,
                   "reads its inputs in place: fast arena too small");
    TEST_ASSERT(ptrs[0] == NULL, "no buffer after a failed placement");
    TEST_ASSERT_EQ(mem.fast_used, 0u, "fast arena untouched");

    fx.header.num_stages = 2;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, roomy, sizeof(roomy), small, sizeof(small)),
                   TIGRIS_MEM_OK, "init with a small slow arena");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_ERR_MEM,
                   "two stages: slow arena too small");
    TEST_ASSERT(ptrs[0] == NULL, "no buffer after a failed slow placement");

    for (uint16_t stages = 1u; stages <= 2u; stages++) {
        fx.header.num_stages = stages;
        TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 0, roomy, sizeof(roomy), small, sizeof(small)),
                       TIGRIS_MEM_OK, "init with no tensor slot");
        TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)),
                       TIGRIS_ERR_TENSOR_SLOTS, "a manager without the input's slot");
        TEST_ASSERT_EQ(mem.fast_used, 0u, "no fast bytes without a slot");
        TEST_ASSERT_EQ(mem.slow_used, 0u, "no slow bytes without a slot");
        mem.tensor_ptrs = NULL;
        TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)),
                       TIGRIS_ERR_NULL, "a manager without a pointer table");
        TEST_ASSERT_EQ(mem.fast_used, 0u, "no fast bytes without a pointer table");
        TEST_ASSERT_EQ(mem.slow_used, 0u, "no slow bytes without a pointer table");
    }
}

static void test_exec_input_alloc(void)
{
    printf("  test_exec_input_alloc...\n");
    io_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[512];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[512];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t small[64];
    void *ptrs[3];
    tigris_mem_t mem;

    build_io_plan(&fx);
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "memory for input placement");
    TEST_ASSERT_EQ(tigris_input_alloc(NULL, &mem, 0), TIGRIS_ERR_NULL, "no plan");
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, NULL, 0), TIGRIS_ERR_NULL, "no memory manager");
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, &mem, 2), TIGRIS_ERR_BAD_TENSOR,
                   "a model output is not placed as an input");
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, &mem, 0), TIGRIS_OK, "input placed");
    TEST_ASSERT(in_pool(ptrs[0], fast, sizeof(fast)), "reads its inputs in place: input in fast");
    void *placed = ptrs[0];
    uint32_t used = mem.fast_used;
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, &mem, 0), TIGRIS_OK, "placed input again");
    TEST_ASSERT(ptrs[0] == placed && mem.fast_used == used, "a placed input keeps its buffer");

    fx.header.num_stages = 2;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "memory for a staged plan");
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, &mem, 0), TIGRIS_OK, "staged input placed");
    TEST_ASSERT(in_pool(ptrs[0], slow, sizeof(slow)), "two stages: input in slow");
    ptrs[0] = NULL;
    mem.slow_base = NULL;
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, &mem, 0), TIGRIS_ERR_NULL,
                   "a slow arena with a size but no buffer");

    fx.header.num_stages = 1;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, small, sizeof(small), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "memory with a small fast arena");
    TEST_ASSERT_EQ(tigris_input_alloc(&fx.plan, &mem, 0), TIGRIS_ERR_MEM,
                   "fast arena too small for the input");
    TEST_ASSERT(ptrs[0] == NULL && mem.fast_used == 0u, "a failed placement changes nothing");
}

static void test_exec_fast_requirement_checked_up_front(void)
{
    printf("  test_exec_fast_requirement_checked_up_front...\n");
    io_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[IO_PEAK];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[512];
    uint8_t data[128];
    void *ptrs[3];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];
    uint32_t short_arena = IO_PEAK - TIGRIS_TENSOR_ALIGN;

    memset(data, 3, sizeof(data));
    build_io_plan(&fx);
    TEST_ASSERT_EQ(tigris_fast_arena_required(&fx.plan), IO_PEAK, "requirement of the plan");

    /* Read in place, one alignment unit short: refused with the input still placed. */
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, short_arena, NULL, 0),
                   TIGRIS_MEM_OK, "short in-place memory");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "input written into the short arena");
    void *placed = ptrs[0];
    memset(&stats, 0xff, sizeof(stats));
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_ERR_MEM, "in place below the requirement: refused");
    TEST_ASSERT_EQ(stats.stages_normal + stats.stages_tiled + stats.stages_chain, 0u,
                   "the refused run reports no stage");
    TEST_ASSERT(ptrs[0] == placed && mem.fast_used == 128u,
                "the refused run leaves the input where it was");

    /* Inputs in slow, a fast arena one unit short: refused as well. */
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, short_arena, slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "short copy-path memory");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, 128), TIGRIS_MEM_OK, "input in slow");
    placed = ptrs[0];
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_ERR_MEM, "copy path below the requirement: refused");
    TEST_ASSERT(ptrs[0] == placed && mem.slow_used == 128u, "the refused run leaves slow as it was");

    /* At the requirement the same plan runs. */
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), NULL, 0),
                   TIGRIS_MEM_OK, "in-place memory at the requirement");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "input written at the requirement");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "a run at the requirement");

    /* A schema 10 plan states no requirement: the short arena fails inside the run. */
    build_io_plan(&fx);
    fx.header.version = TIGRIS_SCHEMA_VERSION_V10;
    fx.plan.scheduled_peak = 0u;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, short_arena, NULL, 0),
                   TIGRIS_MEM_OK, "short memory for a schema 10 plan");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "schema 10 input written");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_ERR_MEM, "schema 10 below its need fails in the run");
    TEST_ASSERT(ptrs[0] == NULL, "the failed schema 10 run released its input");
}

/* Add(x, y) -> z, Relu(z) -> w, all 1x4x4x4 float, no tile record: x and y die after the
 * Add, so the stage peaks at 768 bytes while its inputs and outputs sum to 1024. */
static tigris_exec_error_t run_recordless_stage(uint8_t version, tigris_exec_stats_t *stats,
                                                float *z_out, float *w_out)
{
    static const uint16_t indices[11] = {0, 1, 2, 2, 3, 0, 1, 0, 1, 2, 3};
    static const int32_t shape[4] = {1, 4, 4, 4};
    tigris_file_header_t header;
    tigris_tensor_t tensors[4];
    tigris_op_t ops[2];
    tigris_stage_t stage;
    tigris_plan_t plan;
    void *ptrs[4];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t fast[768];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) static uint8_t slow[2048];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(4, 2, 2, 0, 0, 0)];
    tigris_mem_t mem;

    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(ops, 0, sizeof(ops));
    memset(&stage, 0, sizeof(stage));
    memset(&plan, 0, sizeof(plan));
    header.version = version;
    header.num_tensors = 4;
    header.num_ops = 2;
    header.num_stages = 1;
    header.num_model_inputs = 2;
    header.num_model_outputs = 2;
    header.budget = sizeof(fast);
    for (uint16_t i = 0; i < 4; i++) {
        tensors[i].dtype = 1;
        tensors[i].ndim = 4;
        tensors[i].size_bytes = 64u * sizeof(float);
        tensors[i].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
        tensors[i].flags = i < 2 ? TIGRIS_TENSOR_MODEL_INPUT : TIGRIS_TENSOR_MODEL_OUTPUT;
    }
    ops[0].op_type = TIGRIS_OP_ADD;
    ops[0].num_inputs = 2;
    ops[0].outputs_off = 2;
    ops[1].op_type = TIGRIS_OP_RELU;
    ops[1].num_inputs = 1;
    ops[1].inputs_off = 3;
    ops[1].outputs_off = 4;
    for (uint16_t i = 0; i < 2; i++) {
        ops[i].num_outputs = 1;
        ops[i].weight_idx = TIGRIS_NO_WEIGHT;
        ops[i].bias_idx = TIGRIS_NO_WEIGHT;
    }
    stage.ops_off = 5;
    stage.ops_count = 2;
    stage.inputs_off = 7;
    stage.inputs_count = 2;
    stage.outputs_off = 9;
    stage.outputs_count = 2;
    stage.peak_bytes = sizeof(fast);
    stage.tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    stage.chain_id = TIGRIS_NO_CHAIN;
    plan.header = &header;
    plan.tensors = tensors;
    plan.ops = ops;
    plan.stages = &stage;
    plan.index_pool = indices;
    plan.shape_pool = shape;
    plan.model_inputs = &indices[7];
    plan.model_outputs = &indices[9];
    plan.scheduled_peak = version >= TIGRIS_SCHEMA_VERSION_SCHEDULED_PEAK ? sizeof(fast) : 0u;

    memset(stats, 0, sizeof(*stats));
    if (tigris_mem_init(&mem, ptrs, 4, fast, sizeof(fast), slow, sizeof(slow)) != TIGRIS_MEM_OK)
        return TIGRIS_EXEC_ERR_MEM;
    for (uint16_t t = 0; t < 2; t++) {
        if (tigris_mem_alloc_slow(&mem, t, tensors[t].size_bytes) != TIGRIS_MEM_OK)
            return TIGRIS_EXEC_ERR_MEM;
        float *values = (float *)mem.tensor_ptrs[t];
        for (int i = 0; i < 64; i++)
            values[i] = (float)((i * (t + 3)) % 13) - 6.0f;
    }
    tigris_exec_error_t err = tigris_run_with_workspace_buffer(
        &plan, &mem, tigris_dispatch_kernel, NULL, stats, workspace, sizeof(workspace));
    if (err == TIGRIS_EXEC_OK) {
        memcpy(z_out, mem.tensor_ptrs[2], 64u * sizeof(float));
        memcpy(w_out, mem.tensor_ptrs[3], 64u * sizeof(float));
    }
    return err;
}

static void test_exec_recordless_stage_runs_as_scheduled(void)
{
    printf("  test_exec_recordless_stage_runs_as_scheduled...\n");
    float z[64], w[64], z_expected[64], w_expected[64];
    tigris_exec_stats_t stats;
    for (int i = 0; i < 64; i++) {
        z_expected[i] = ((float)((i * 3) % 13) - 6.0f) + ((float)((i * 4) % 13) - 6.0f);
        w_expected[i] = z_expected[i] > 0.0f ? z_expected[i] : 0.0f;
    }

    /* From schema 11 the stage runs whole within its stated peak, as scheduled. */
    TEST_ASSERT_EQ(run_recordless_stage(TIGRIS_SCHEMA_VERSION_V11, &stats, z, w),
                   TIGRIS_EXEC_OK, "schema 11 stage without a tile record runs");
    TEST_ASSERT_EQ(stats.stages_normal, 1, "schema 11: the stage runs whole");
    TEST_ASSERT_EQ(stats.stages_tiled, 0, "schema 11: the stage is not banded");
    TEST_ASSERT_EQ(stats.slow_overflow_count, 0u, "schema 11: no allocation overflows to slow");
    TEST_ASSERT(memcmp(z, z_expected, sizeof(z)) == 0 && memcmp(w, w_expected, sizeof(w)) == 0,
                "schema 11: outputs match the reference");

    /* Schema 10 keeps the automatic height stripe for the same stage. */
    TEST_ASSERT_EQ(run_recordless_stage(TIGRIS_SCHEMA_VERSION_V10, &stats, z, w),
                   TIGRIS_EXEC_OK, "schema 10 stage without a tile record runs");
    TEST_ASSERT_EQ(stats.stages_tiled, 1, "schema 10: the stage takes the height stripe");
    TEST_ASSERT_EQ(stats.stages_normal, 0, "schema 10: the stage is not run whole");
    TEST_ASSERT(memcmp(z, z_expected, sizeof(z)) == 0 && memcmp(w, w_expected, sizeof(w)) == 0,
                "schema 10: outputs match the reference");
}

static void test_exec_io_in_fast_run(void)
{
    printf("  test_exec_io_in_fast_run...\n");
    io_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[IO_PEAK];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t roomy[512];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[512];
    uint8_t data[128];
    uint8_t copied[128];
    uint8_t in_place[128];
    void *ptrs[3];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];

    for (uint32_t i = 0; i < sizeof(data); i++)
        data[i] = (uint8_t)(5u * i + 1u);
    build_io_plan(&fx);

    /* Inputs placed in slow: loaded, and outputs spilled. */
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "copy-path memory");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, 128), TIGRIS_MEM_OK, "input in slow");
    memcpy(ptrs[0], data, sizeof(data));
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "copy path runs");
    TEST_ASSERT_EQ(stats.loads_bytes, 128u, "copy path loads the input");
    TEST_ASSERT_EQ(stats.spills_bytes, 128u, "copy path spills the output");
    TEST_ASSERT(in_pool(ptrs[2], slow, sizeof(slow)), "copy path output in slow");
    TEST_ASSERT(mem.fast_peak <= IO_PEAK, "copy path within the stage peak");
    memcpy(copied, ptrs[2], sizeof(copied));

    /* Inputs written with no buffer: placed in fast, read in place, outputs left there. */
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), NULL, 0),
                   TIGRIS_MEM_OK, "in-place memory without a slow buffer");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "input written into fast");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "in-place run fits the stage peak with no slow arena");
    TEST_ASSERT_EQ(stats.loads_bytes, 0u, "input read in place");
    TEST_ASSERT_EQ(stats.spills_bytes, 0u, "output left in fast");
    TEST_ASSERT_EQ(stats.slow_peak, 0u, "no slow bytes");
    TEST_ASSERT_EQ(stats.compactions, 0u, "the output takes the dead input's bytes in place");
    TEST_ASSERT(mem.fast_peak <= IO_PEAK, "in-place run within the stage peak");
    TEST_ASSERT(in_pool(ptrs[2], fast, sizeof(fast)), "output in fast");
    TEST_ASSERT(ptrs[0] == NULL, "input consumed");
    TEST_ASSERT_EQ(mem.fast_used, 0u, "arena back to the caller's offset below the input");
    TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 2, in_place, sizeof(in_place)), TIGRIS_OK,
                   "output read from fast");
    TEST_ASSERT(memcmp(in_place, copied, sizeof(copied)) == 0,
                "in-place output bit-identical to the copy path");

    /* The same manager runs again from fresh inputs. */
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "second input written into fast");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "second in-place run");
    TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 2, in_place, sizeof(in_place)), TIGRIS_OK,
                   "second output read");
    TEST_ASSERT(memcmp(in_place, copied, sizeof(copied)) == 0, "second run identical");

    /* A failed run leaves no stale pointer, so the next run is in place again. */
    {
        uint16_t failing_op = 1u;
        TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                       "input written before a failing run");
        TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel_or_fail,
                                                        &failing_op, &stats,
                                                        workspace, sizeof(workspace)),
                       TIGRIS_EXEC_ERR_KERNEL, "the second op fails");
        TEST_ASSERT(ptrs[0] == NULL && ptrs[1] == NULL && ptrs[2] == NULL,
                    "a failed run drops every pointer into the released arena");
        TEST_ASSERT_EQ(mem.fast_used, 0u, "a failed run releases the input");
    }
    memset(in_place, 0, sizeof(in_place));
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "input written after a failed run");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "run after a failed run");
    TEST_ASSERT_EQ(stats.loads_bytes, 0u, "input read in place after a failed run");
    TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 2, in_place, sizeof(in_place)), TIGRIS_OK,
                   "output read after a failed run");
    TEST_ASSERT(memcmp(in_place, copied, sizeof(copied)) == 0, "run after a failed run identical");

    /* A stage output that is not a model output does not outlive the run. */
    build_io_plan(&fx);
    fx.stages[0].outputs_off = 10;
    fx.stages[0].outputs_count = 2;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), NULL, 0),
                   TIGRIS_MEM_OK, "memory for a plan with an extra stage output");
    for (int run = 0; run < 2; run++) {
        uint8_t wide[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 2, 0, 0, 0)];
        memset(in_place, 0, sizeof(in_place));
        TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                       "input written for a plan with an extra stage output");
        TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                        wide, sizeof(wide)),
                       TIGRIS_EXEC_OK, "a plan with an extra stage output runs in place");
        TEST_ASSERT(ptrs[1] == NULL, "only model outputs keep their pointers");
        TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 2, in_place, sizeof(in_place)),
                       TIGRIS_OK, "output read with an extra stage output");
        TEST_ASSERT(memcmp(in_place, copied, sizeof(copied)) == 0,
                    "output identical with an extra stage output");
    }

    /* A plan with no model input keeps its outputs in fast as well. */
    build_io_plan(&fx);
    fx.header.num_model_inputs = 0;
    fx.tensors[0].flags = 0;
    fx.ops[0].num_inputs = 0;
    fx.stages[0].inputs_count = 0;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), NULL, 0),
                   TIGRIS_MEM_OK, "memory for a plan with no model input");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel_or_fail, NULL,
                                                    &stats, workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "a plan with no model input runs with no slow arena");
    TEST_ASSERT_EQ(stats.spills_bytes, 0u, "no output spilled without a model input");
    TEST_ASSERT(in_pool(ptrs[2], fast, sizeof(fast)), "output in fast without a model input");
    TEST_ASSERT_EQ(((const uint8_t *)ptrs[2])[0], (uint8_t)(3u * 7u * 63u),
                   "output computed without a model input");
    build_io_plan(&fx);

    /* Caller bytes above the input: both stay untouched and the input is copied. */
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, roomy, sizeof(roomy), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "copy-path memory");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, data, sizeof(data)), TIGRIS_OK,
                   "copy-path input in fast");
    memset(roomy + mem.fast_used, 0xa5, TIGRIS_TENSOR_ALIGN);
    mem.fast_used += TIGRIS_TENSOR_ALIGN;
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, io_kernel, NULL, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "copy-path run");
    TEST_ASSERT_EQ(stats.loads_bytes, 128u, "an input below caller bytes is loaded");
    TEST_ASSERT(in_pool(ptrs[2], slow, sizeof(slow)), "copy-path output in slow");
    TEST_ASSERT(memcmp(ptrs[2], copied, sizeof(copied)) == 0, "copy-path output identical");
    TEST_ASSERT_EQ(mem.fast_used, 128u + TIGRIS_TENSOR_ALIGN, "caller bytes kept");
    TEST_ASSERT_EQ(roomy[128], 0xa5, "caller bytes untouched");
}

/* One stage: op j reads the tensors reads[j] lists (count first) and writes t[j + 1].
 * t0 is the model input, the last tensor the model output. */
#define PLACE_MAX_TENSORS 6u
typedef struct {
    tigris_file_header_t header;
    tigris_tensor_t tensors[PLACE_MAX_TENSORS];
    tigris_op_t ops[PLACE_MAX_TENSORS - 1u];
    tigris_stage_t stage;
    uint16_t indices[32];
    tigris_plan_t plan;
} place_plan_t;

typedef struct {
    void *written[PLACE_MAX_TENSORS];
    int moved;
} place_ctx_t;

static void build_place_plan(place_plan_t *fx, const uint32_t *sizes, uint16_t num_ops,
                             const uint8_t (*reads)[3], uint32_t peak)
{
    uint16_t n = 0u;
    uint16_t num_t = (uint16_t)(num_ops + 1u);
    memset(fx, 0, sizeof(*fx));
    fx->header.version = TIGRIS_SCHEMA_VERSION;
    fx->header.num_tensors = num_t;
    fx->header.num_ops = num_ops;
    fx->header.num_stages = 1;
    fx->header.num_model_inputs = 1;
    fx->header.num_model_outputs = 1;
    fx->plan.scheduled_peak = peak;
    for (uint16_t i = 0; i < num_t; i++) {
        fx->tensors[i].dtype = 3;
        fx->tensors[i].ndim = 1;
        fx->tensors[i].size_bytes = sizes[i];
        fx->tensors[i].quant_param_idx = TIGRIS_NO_QUANT_PARAM;
    }
    fx->tensors[0].flags = TIGRIS_TENSOR_MODEL_INPUT;
    fx->tensors[num_ops].flags = TIGRIS_TENSOR_MODEL_OUTPUT;
    for (uint16_t j = 0; j < num_ops; j++) {
        fx->ops[j].num_inputs = reads[j][0];
        fx->ops[j].inputs_off = n;
        for (uint8_t k = 0; k < reads[j][0]; k++)
            fx->indices[n++] = reads[j][1u + k];
        fx->ops[j].num_outputs = 1;
        fx->ops[j].outputs_off = n;
        fx->indices[n++] = (uint16_t)(j + 1u);
        fx->ops[j].weight_idx = TIGRIS_NO_WEIGHT;
        fx->ops[j].bias_idx = TIGRIS_NO_WEIGHT;
    }
    fx->stage.ops_off = n;
    fx->stage.ops_count = num_ops;
    for (uint16_t j = 0; j < num_ops; j++)
        fx->indices[n++] = j;
    fx->stage.inputs_off = n;
    fx->stage.inputs_count = 1;
    fx->indices[n++] = 0;
    fx->stage.outputs_off = n;
    fx->stage.outputs_count = 1;
    fx->indices[n++] = num_ops;
    fx->stage.peak_bytes = peak;
    fx->stage.tile_plan_idx = TIGRIS_NO_TILE_PLAN;
    fx->stage.chain_id = TIGRIS_NO_CHAIN;
    fx->plan.header = &fx->header;
    fx->plan.tensors = fx->tensors;
    fx->plan.ops = fx->ops;
    fx->plan.stages = &fx->stage;
    fx->plan.index_pool = fx->indices;
    fx->plan.model_inputs = &fx->indices[fx->stage.inputs_off];
    fx->plan.model_outputs = &fx->indices[fx->stage.outputs_off];
}

static uint8_t place_value(uint16_t op_index, uint32_t i, const uint8_t *const *in,
                           const uint32_t *in_size, uint8_t count)
{
    uint32_t v = 7u * op_index + i;
    for (uint8_t k = 0; k < count; k++)
        v += (k + 1u) * in[k][i % in_size[k]];
    return (uint8_t)v;
}

/* Counts every input found away from where its producer wrote it. */
static int place_kernel(const tigris_plan_t *plan, const tigris_op_t *op,
                        uint16_t op_index, tigris_mem_t *mem, void *user_ctx)
{
    place_ctx_t *ctx = (place_ctx_t *)user_ctx;
    const uint16_t *ins = tigris_op_inputs(plan, op);
    uint16_t o = tigris_op_outputs(plan, op)[0];
    const uint8_t *in[2];
    uint32_t in_size[2];
    uint8_t *out = (uint8_t *)mem->tensor_ptrs[o];
    if (!out || op->num_inputs > 2u)
        return -1;
    for (uint8_t k = 0; k < op->num_inputs; k++) {
        in[k] = (const uint8_t *)mem->tensor_ptrs[ins[k]];
        in_size[k] = plan->tensors[ins[k]].size_bytes;
        if (!in[k])
            return -1;
        if (ctx->written[ins[k]] && ctx->written[ins[k]] != mem->tensor_ptrs[ins[k]])
            ctx->moved++;
    }
    for (uint32_t i = 0; i < plan->tensors[o].size_bytes; i++)
        out[i] = place_value(op_index, i, in, in_size, op->num_inputs);
    ctx->written[o] = out;
    return 0;
}

static void place_reference(const place_plan_t *fx, const uint8_t (*reads)[3],
                            const uint8_t *input, uint8_t *output)
{
    static uint8_t values[PLACE_MAX_TENSORS][256];
    uint16_t num_ops = fx->header.num_ops;
    memcpy(values[0], input, fx->tensors[0].size_bytes);
    for (uint16_t j = 0; j < num_ops; j++) {
        const uint8_t *in[2];
        uint32_t in_size[2];
        for (uint8_t k = 0; k < reads[j][0]; k++) {
            in[k] = values[reads[j][1u + k]];
            in_size[k] = fx->tensors[reads[j][1u + k]].size_bytes;
        }
        for (uint32_t i = 0; i < fx->tensors[j + 1u].size_bytes; i++)
            values[j + 1u][i] = place_value(j, i, in, in_size, reads[j][0]);
    }
    memcpy(output, values[num_ops], fx->tensors[num_ops].size_bytes);
}

static int increment_kernel(const tigris_plan_t *plan, const tigris_op_t *op,
                            uint16_t op_idx, tigris_mem_t *mem, void *user_ctx)
{
    (void)op_idx;
    (void)user_ctx;
    const uint8_t *in = mem->tensor_ptrs[tigris_op_inputs(plan, op)[0]];
    uint8_t *out = mem->tensor_ptrs[tigris_op_outputs(plan, op)[0]];
    for (uint32_t i = 0; i < plan->tensors[0].size_bytes; i++)
        out[i] = (uint8_t)(in[i] + 1u);
    return 0;
}

/* Operator 3 borrows 64 bytes. */
static uint32_t borrow_in_stage_3(const tigris_plan_t *plan, uint16_t op_index)
{
    (void)plan;
    return op_index == 3u ? 64u : 0u;
}

static uint32_t borrow_too_much(const tigris_plan_t *plan, uint16_t op_index)
{
    (void)plan;
    (void)op_index;
    return UINT32_MAX;
}

/* Overwrites what it was lent before it reads, and counts the loans in ctx. */
static int borrowing_kernel(const tigris_plan_t *plan, const tigris_op_t *op,
                            uint16_t op_idx, tigris_mem_t *mem, void *user_ctx)
{
    if ((mem->lent != NULL) != (op_idx == 3u) || (mem->lent && mem->lent_size < 64u) ||
        ((uintptr_t)mem->lent & 15u) != 0u)
        return -1;
    if (mem->lent) {
        ++*(int *)user_ctx;
        memset(mem->lent, 0xA5, mem->lent_size);
    }
    return increment_kernel(plan, op, op_idx, mem, NULL);
}

/* Runs a line of six stages over 64-byte tensors; every stage holds two of them
 * in slow memory. Returns the run's result and the last output byte. */
static tigris_exec_error_t run_line(tigris_kernel_fn kernel, void *ctx, tigris_borrow_fn borrow,
                                    uint32_t slow_size, tigris_exec_stats_t *stats, uint8_t *last)
{
    enum { STAGES = 6 };
    static const uint16_t indices[] = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5};
    tigris_file_header_t header;
    tigris_tensor_t tensors[STAGES + 1];
    tigris_op_t ops[STAGES];
    tigris_stage_t stages[STAGES];
    tigris_plan_t plan;
    memset(&header, 0, sizeof(header));
    memset(tensors, 0, sizeof(tensors));
    memset(ops, 0, sizeof(ops));
    memset(stages, 0, sizeof(stages));
    memset(&plan, 0, sizeof(plan));
    header.num_tensors = STAGES + 1;
    header.num_ops = STAGES;
    header.num_stages = STAGES;
    header.num_model_inputs = 1;
    header.num_model_outputs = 1;
    for (uint16_t i = 0; i <= STAGES; i++) {
        tensors[i].size_bytes = 64;
        tensors[i].ndim = 1;
    }
    for (uint16_t i = 0; i < STAGES; i++) {
        ops[i].num_inputs = 1;
        ops[i].num_outputs = 1;
        ops[i].inputs_off = i;
        ops[i].outputs_off = (uint16_t)(i + 1u);
        stages[i].ops_off = (uint16_t)(STAGES + 1u + i);
        stages[i].ops_count = 1;
        stages[i].inputs_off = i;
        stages[i].inputs_count = 1;
        stages[i].outputs_off = (uint16_t)(i + 1u);
        stages[i].outputs_count = 1;
        stages[i].tile_plan_idx = TIGRIS_NO_TILE_PLAN;
        stages[i].chain_id = TIGRIS_NO_CHAIN;
    }
    plan.header = &header;
    plan.tensors = tensors;
    plan.ops = ops;
    plan.stages = stages;
    plan.index_pool = indices;
    plan.model_inputs = &indices[0];
    plan.model_outputs = &indices[STAGES];

    void *ptrs[STAGES + 1];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[128];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(STAGES + 1, 1, 1, 0, 0, 0)];
    tigris_mem_t mem;
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, STAGES + 1, fast, sizeof(fast), slow, slow_size),
                   TIGRIS_MEM_OK, "memory");
    mem.borrow = borrow;
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, 64), TIGRIS_MEM_OK, "input");
    memset(ptrs[0], 0x10, 64);
    tigris_exec_error_t err = tigris_run_with_workspace_buffer(&plan, &mem, kernel, ctx, stats,
                                                               workspace, sizeof(workspace));
    TEST_ASSERT(mem.lent == NULL && mem.lent_size == 0u && mem.slow_size == slow_size,
                "the run leaves the slow arena whole");
    *last = ptrs[STAGES] != NULL ? ((uint8_t *)ptrs[STAGES])[63] : 0u;
    return err;
}

/* In a slow arena of two tensors each output takes the end its input's input
 * left, so no tensor ever moves. */
static void test_exec_slow_pool_moves_nothing(void)
{
    printf("  test_exec_slow_pool_moves_nothing...\n");
    tigris_exec_stats_t stats;
    uint8_t last;
    TEST_ASSERT_EQ(run_line(increment_kernel, NULL, NULL, 128, &stats, &last),
                   TIGRIS_EXEC_OK, "a slow arena of two tensors is enough");
    TEST_ASSERT_EQ(stats.compactions, 0u, "no slow tensor moves");
    TEST_ASSERT_EQ(stats.slow_peak, 128u, "the peak is what the tensors hold");
    TEST_ASSERT(last == 0x16, "every stage read what the one before wrote");
}

/* A kernel overwrites slow memory it was lent while its stage runs. */
static void test_exec_lends_slow_memory(void)
{
    printf("  test_exec_lends_slow_memory...\n");
    tigris_exec_stats_t stats;
    uint8_t last;
    int loans = 0;
    TEST_ASSERT_EQ(run_line(borrowing_kernel, &loans, borrow_in_stage_3, 192, &stats, &last),
                   TIGRIS_EXEC_OK, "two tensors and the loan fit");
    TEST_ASSERT(loans == 1 && last == 0x16, "the loan holds no tensor");
    TEST_ASSERT_EQ(stats.compactions, 1u, "the tensor at the end made room for the loan");
    TEST_ASSERT_EQ(stats.slow_peak, 128u, "the peak counts tensors, not the loan");
    TEST_ASSERT_EQ(run_line(borrowing_kernel, &loans, borrow_in_stage_3, 176, &stats, &last),
                   TIGRIS_EXEC_ERR_MEM, "16 bytes short");
    TEST_ASSERT_EQ(stats.stages_normal, 3u, "refused in the stage that borrows");
    TEST_ASSERT_EQ(run_line(borrowing_kernel, &loans, borrow_too_much, 192, &stats, &last),
                   TIGRIS_EXEC_ERR_MEM, "no loan past the arena");
    TEST_ASSERT_EQ(stats.stages_normal, 0u, "refused in the first stage");
}

/* Each op's input and output are live together and make the 256 B peak, as in
 * a depthwise-separable chain; the arena has room for more, the stage gets 256 B. */
static void test_exec_placement_tight_pair(void)
{
    printf("  test_exec_placement_tight_pair...\n");
    static const uint32_t sizes[6] = {32u, 128u, 128u, 128u, 128u, 32u};
    static const uint8_t reads[5][3] = {{1, 0, 0}, {1, 1, 0}, {1, 2, 0}, {1, 3, 0}, {1, 4, 0}};
    place_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(6, 1, 1, 0, 0, 0)];
    uint8_t input[32], expected[32], output[32];
    void *ptrs[6];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    place_ctx_t ctx;

    for (uint32_t i = 0; i < sizeof(input); i++)
        input[i] = (uint8_t)(11u * i + 3u);
    build_place_plan(&fx, sizes, 5, reads, 256u);
    place_reference(&fx, reads, input, expected);

    /* Input loaded from slow, output spilled there. */
    memset(&ctx, 0, sizeof(ctx));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 6, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "tight pair: memory");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, sizeof(input)), TIGRIS_MEM_OK,
                   "tight pair: input in slow");
    memcpy(ptrs[0], input, sizeof(input));
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, place_kernel, &ctx, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "tight pair: copy path runs");
    TEST_ASSERT_EQ(ctx.moved, 0, "tight pair: no tensor moves within the stage");
    TEST_ASSERT_EQ(stats.compactions, 0u, "tight pair: nothing moves in slow memory");
    TEST_ASSERT_EQ(stats.slow_overflow_count, 0u, "tight pair: nothing overflows to slow");
    TEST_ASSERT(mem.fast_peak <= 256u, "tight pair: copy path within the stage peak");
    TEST_ASSERT(memcmp(ptrs[5], expected, sizeof(expected)) == 0,
                "tight pair: copy path output matches the reference");

    /* Input read in place at the bottom of the stage window, output left in fast. */
    memset(&ctx, 0, sizeof(ctx));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 6, fast, sizeof(fast), NULL, 0),
                   TIGRIS_MEM_OK, "tight pair: in-place memory");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, input, sizeof(input)), TIGRIS_OK,
                   "tight pair: input written into fast");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, place_kernel, &ctx, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "tight pair: in-place run");
    TEST_ASSERT_EQ(ctx.moved, 0, "tight pair: in place, no tensor moves");
    TEST_ASSERT_EQ(stats.compactions, 0u, "tight pair: in place, no compaction");
    TEST_ASSERT(mem.fast_peak <= 256u, "tight pair: in place within the stage peak");
    TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 5, output, sizeof(output)), TIGRIS_OK,
                   "tight pair: output read");
    TEST_ASSERT(memcmp(output, expected, sizeof(expected)) == 0,
                "tight pair: in-place output matches the reference");
}

/* With t0 read in place at the bottom of its 160 B window, no fixed offsets
 * hold these lifetimes at the stated peak, though no step holds more than
 * 160 B: the stage compacts instead, and its output is unchanged. */
static void test_exec_placement_falls_back_to_compaction(void)
{
    printf("  test_exec_placement_falls_back_to_compaction...\n");
    static const uint32_t sizes[6] = {64u, 32u, 64u, 32u, 96u, 64u};
    static const uint8_t reads[5][3] = {{1, 0, 0}, {2, 0, 1}, {1, 2, 0}, {2, 1, 3}, {1, 4, 0}};
    place_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(6, 1, 1, 0, 0, 0)];
    uint8_t input[64], expected[64], output[64];
    void *ptrs[6];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    place_ctx_t ctx;

    for (uint32_t i = 0; i < sizeof(input); i++)
        input[i] = (uint8_t)(5u * i + 1u);
    build_place_plan(&fx, sizes, 5, reads, 160u);
    place_reference(&fx, reads, input, expected);

    memset(&ctx, 0, sizeof(ctx));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 6, fast, sizeof(fast), NULL, 0),
                   TIGRIS_MEM_OK, "fallback: memory without a slow buffer");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, input, sizeof(input)), TIGRIS_OK,
                   "fallback: input written into fast");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, place_kernel, &ctx, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "fallback: the stage runs");
    TEST_ASSERT_EQ(stats.compactions, 3u, "fallback: ops 2, 3 and 4 compact");
    TEST_ASSERT(ctx.moved > 0, "fallback: compaction moved live tensors");
    TEST_ASSERT_EQ(stats.slow_overflow_count, 0u, "fallback: nothing overflows to slow");
    TEST_ASSERT(mem.fast_peak <= 160u, "fallback: within the stage peak");
    TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 5, output, sizeof(output)), TIGRIS_OK,
                   "fallback: output read");
    TEST_ASSERT(memcmp(output, expected, sizeof(expected)) == 0,
                "fallback: output matches the reference");
}

/* Stage input t0 is listed twice and op 1 lists t2 twice among its outputs:
 * each tensor gets one offset, and the stage runs at its peak unmoved. */
static void test_exec_placement_duplicate_entries(void)
{
    printf("  test_exec_placement_duplicate_entries...\n");
    static const uint32_t sizes[4] = {32u, 128u, 128u, 32u};
    static const uint8_t reads[3][3] = {{1, 0, 0}, {1, 1, 0}, {1, 2, 0}};
    place_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(4, 2, 1, 0, 0, 0)];
    uint8_t input[32], expected[32];
    void *ptrs[4];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    place_ctx_t ctx;
    uint16_t n;

    for (uint32_t i = 0; i < sizeof(input); i++)
        input[i] = (uint8_t)(13u * i + 7u);
    build_place_plan(&fx, sizes, 3, reads, 256u);
    place_reference(&fx, reads, input, expected);
    n = (uint16_t)(fx.stage.outputs_off + 1u);
    fx.stage.inputs_off = n;
    fx.stage.inputs_count = 2;
    fx.indices[n++] = 0;
    fx.indices[n++] = 0;
    fx.ops[1].outputs_off = n;
    fx.ops[1].num_outputs = 2;
    fx.indices[n++] = 2;
    fx.indices[n++] = 2;

    memset(&ctx, 0, sizeof(ctx));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 4, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "duplicates: memory");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, sizeof(input)), TIGRIS_MEM_OK,
                   "duplicates: input in slow");
    memcpy(ptrs[0], input, sizeof(input));
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, place_kernel, &ctx, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "duplicates: the stage runs");
    TEST_ASSERT_EQ(ctx.moved, 0, "duplicates: no tensor moves within the stage");
    TEST_ASSERT(mem.fast_peak <= 256u, "duplicates: within the stage peak");
    TEST_ASSERT(ptrs[3] != NULL && memcmp(ptrs[3], expected, sizeof(expected)) == 0,
                "duplicates: output matches the reference");
}

/* t0 is read in place, but the stage states a 48 B peak and t0 alone takes
 * 64 B, so it runs past the stage's window: no offsets are planned, the
 * outputs fall back to compaction and the slow arena, and the result holds. */
static void test_exec_placement_resident_input_past_window(void)
{
    printf("  test_exec_placement_resident_input_past_window...\n");
    static const uint32_t sizes[3] = {64u, 32u, 32u};
    static const uint8_t reads[2][3] = {{1, 0, 0}, {1, 1, 0}};
    place_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[256];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(3, 1, 1, 0, 0, 0)];
    uint8_t input[64], expected[32], output[32];
    void *ptrs[3];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    place_ctx_t ctx;

    for (uint32_t i = 0; i < sizeof(input); i++)
        input[i] = (uint8_t)(3u * i + 9u);
    build_place_plan(&fx, sizes, 2, reads, 48u);
    place_reference(&fx, reads, input, expected);

    memset(&ctx, 0, sizeof(ctx));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 3, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "past window: memory");
    TEST_ASSERT_EQ(tigris_input_write(&fx.plan, &mem, 0, input, sizeof(input)), TIGRIS_OK,
                   "past window: input written into fast");
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, place_kernel, &ctx, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_OK, "past window: the stage runs");
    TEST_ASSERT(stats.compactions > 0u, "past window: the stage compacts");
    TEST_ASSERT(stats.slow_overflow_count > 0u, "past window: outputs overflow to slow");
    TEST_ASSERT_EQ(tigris_output_read(&fx.plan, &mem, 2, output, sizeof(output)), TIGRIS_OK,
                   "past window: output read");
    TEST_ASSERT(memcmp(output, expected, sizeof(expected)) == 0,
                "past window: output matches the reference");
}

/* Op 0 reads t2, which op 1 writes, so t2's last read comes before its
 * write, and the 224 B peak sends the search back over t2's offset. The
 * search ends, and op 0 finds no t2 to read. */
static void test_exec_placement_read_before_write(void)
{
    printf("  test_exec_placement_read_before_write...\n");
    static const uint32_t sizes[6] = {32u, 32u, 32u, 128u, 32u, 128u};
    static const uint8_t reads[5][3] = {{2, 0, 2}, {2, 1, 1}, {1, 1, 0}, {1, 3, 0}, {1, 3, 0}};
    place_plan_t fx;
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t fast[1024];
    TEST_ALIGNED(TIGRIS_TENSOR_ALIGN) uint8_t slow[1024];
    uint8_t workspace[TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS(6, 1, 1, 0, 0, 0)];
    void *ptrs[6];
    tigris_mem_t mem;
    tigris_exec_stats_t stats;
    place_ctx_t ctx;

    build_place_plan(&fx, sizes, 5, reads, 224u);
    memset(&ctx, 0, sizeof(ctx));
    TEST_ASSERT_EQ(tigris_mem_init(&mem, ptrs, 6, fast, sizeof(fast), slow, sizeof(slow)),
                   TIGRIS_MEM_OK, "read before write: memory");
    TEST_ASSERT_EQ(tigris_mem_alloc_slow(&mem, 0, sizes[0]), TIGRIS_MEM_OK,
                   "read before write: input in slow");
    memset(ptrs[0], 0x5a, sizes[0]);
    TEST_ASSERT_EQ(tigris_run_with_workspace_buffer(&fx.plan, &mem, place_kernel, &ctx, &stats,
                                                    workspace, sizeof(workspace)),
                   TIGRIS_EXEC_ERR_KERNEL, "read before write: op 0 reports the missing input");
}

int main(void)
{
    printf("TiGrIS Memory + Executor Tests\n\n");

    printf("Memory manager tests:\n");
    test_mem_init();
    test_mem_init_null();
    test_mem_init_unalignable_buffer();
    test_mem_alloc_null();
    test_mem_alloc_fast();
    test_mem_alloc_fast_oom();
    test_mem_alloc_slow();
    test_mem_alloc_slow_oom();
    test_mem_alloc_alignment_overflow();
    test_mem_bad_index();
    test_mem_reset();
    test_mem_load();
    test_mem_load_not_set();
    test_mem_spill();
    test_mem_alignment();
    test_mem_error_strings();

    printf("\nExecutor error tests:\n");
    test_exec_null_args();
    test_exec_workspace_contract();
    test_exec_workspace_chain_sizing();
    test_exec_chain_tiled_line_buffered_rolls_pool();
    test_exec_chain_tiled_line_buffered_rolls();
    test_exec_chain_buffer_bound();
    test_exec_chain_tiled_line_buffered_rolls_pointwise();
    test_exec_chain_fully_carried_band();
    test_exec_chain_bands_after_strided_pointwise();
    test_esp_pad_workspace_covers_chain_edge_tiles();
    test_exec_padding_range();
    test_exec_large_padding_and_dilation_modes();
    test_exec_height_tiling_contract();
    test_exec_stripe_output_needs_slow_room();
    test_exec_half_pixel_bilinear_bands_match_one_band();
    test_exec_per_channel_gate_bands_over_the_map();
    test_exec_convtranspose_2d_routing();
    test_exec_mixed_conv_convtranspose_not_tiled();
    test_exec_chain_residual_rows();
    test_exec_chained_convtranspose_fails_closed();
    test_exec_compaction_preserves_data();
    test_exec_compact_slow_align();
    test_exec_overwrites_a_consumed_input();
    test_exec_operator_overwrites_its_input();
    test_exec_operator_without_row_bands_runs_whole();
    test_exec_streams_its_input();
    test_exec_chain_stores_an_output_ahead_of_a_window();
    test_exec_slow_pool_moves_nothing();
    test_exec_lends_slow_memory();
    test_exec_reshape_alias();
    test_exec_reshape_group_lifetime();
    test_exec_dispatch_counts_aligned_tensors();
    test_exec_io_in_fast_rule();
    test_exec_input_write_out_of_memory();
    test_exec_io_in_fast_run();
    test_exec_placement_tight_pair();
    test_exec_placement_falls_back_to_compaction();
    test_exec_placement_duplicate_entries();
    test_exec_placement_resident_input_past_window();
    test_exec_placement_read_before_write();
    test_exec_input_alloc();
    test_exec_fast_requirement_checked_up_front();
    test_exec_recordless_stage_runs_as_scheduled();
    test_exec_error_strings();

#ifdef TIGRIS_TRACE
    TEST_ASSERT_EQ((trace_paths_seen & (1u << TIGRIS_TRACE_PATH_NORMAL)) != 0u,
                   1, "normal path checked against trace");
    TEST_ASSERT_EQ((trace_paths_seen & (1u << TIGRIS_TRACE_PATH_TILED)) != 0u,
                   1, "tiled path checked against trace");
    TEST_ASSERT_EQ((trace_paths_seen & (1u << TIGRIS_TRACE_PATH_TILED_2D)) != 0u,
                   1, "tiled_2d path checked against trace");
    TEST_ASSERT_EQ((trace_paths_seen & (1u << TIGRIS_TRACE_PATH_CHAIN)) != 0u,
                   1, "chain path checked against trace");
#endif

    return test_report();
}
