/* GPU-free tests of percentage rounding, admission and process-local CUDA hooks. */
#include "include/libcuda_hook.h"
#include "cuda/green_partition.h"
#include "cuda/green_lease.h"
#include <assert.h>
#include <sys/wait.h>

cuda_entry_t cuda_library_entry[CUDA_ENTRY_END];

static void wait_ok(pid_t child) {
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void test_percentages(void) {
    unsetenv("CUDA_DEVICE_SM_LIMIT");
    unsetenv("CUDA_DEVICE_SM_LIMIT_0");
    assert(green_partition_percentage() == 100);
    setenv("CUDA_DEVICE_SM_LIMIT", "50%", 1);
    assert(green_partition_percentage() == 50);
    setenv("CUDA_DEVICE_SM_LIMIT_0", "30.9%", 1);
    assert(green_partition_percentage() == 30);
    setenv("CUDA_DEVICE_SM_LIMIT_0", "0", 1);
    assert(green_partition_percentage() == 50);
    setenv("CUDA_DEVICE_SM_LIMIT_0", "101", 1);
    assert(green_partition_percentage() < 0);
    setenv("CUDA_DEVICE_SM_LIMIT_0", "bad", 1);
    assert(green_partition_percentage() < 0);
    setenv("CUDA_DEVICE_SM_LIMIT_0", "0.5", 1);
    assert(green_partition_percentage() < 0);
    unsetenv("CUDA_DEVICE_SM_LIMIT_0");
}

static void test_lease(const char *directory) {
    int fd = green_lease_open(directory, "test-ledger");
    assert(fd >= 0 && green_lease_begin(fd) == 0);
    uint32_t owned[] = {2, 9};
    assert(green_lease_try_claim(fd, owned, 2) == 1);
    assert(green_lease_end(fd) == 0);
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        int other = green_lease_open(directory, "test-ledger");
        assert(other >= 0 && green_lease_begin(other) == 0);
        uint32_t conflict[] = {1, 2};
        assert(green_lease_try_claim(other, conflict, 2) == 0);
        /* Another process can acquire the tentatively locked first byte:
         * the all-or-nothing rollback did not leave it stranded. */
        pid_t observer = fork();
        assert(observer >= 0);
        if (!observer) {
            assert(green_lease_byte(other, 2, F_WRLCK) == 0);
            _exit(0);
        }
        wait_ok(observer);
        uint32_t distinct[] = {1, 3};
        assert(green_lease_try_claim(other, distinct, 2) == 1);
        assert(green_lease_end(other) == 0);
        _exit(0); /* kernel releases child locks */
    }
    wait_ok(child);
    assert(green_lease_begin(fd) == 0);
    uint32_t reclaimed[] = {1, 3};
    assert(green_lease_try_claim(fd, reclaimed, 2) == 1);
    close(fd);
}

#if CUDA_VERSION >= 12040
static CUcontext primary = (CUcontext)(uintptr_t)1;
static CUgreenCtx green = (CUgreenCtx)(uintptr_t)2;
static CUstream green_stream = (CUstream)(uintptr_t)3;
static CUstream foreign_stream = (CUstream)(uintptr_t)4;
static CUstream probe_stream = (CUstream)(uintptr_t)5;
static int devices = 1, bad_group, split_calls, create_calls, stream_calls;
static int wrong_primary, wrong_resource, incomplete_sample;
static unsigned int actual_sms, candidate_start;
static CUdevResource *split_base;

static CUresult count(int *n) { *n = devices; return CUDA_SUCCESS; }
static CUresult device(CUdevice *dev) { *dev = 0; return CUDA_SUCCESS; }
static CUresult current(CUcontext *ctx) {
    *ctx = wrong_primary ? (CUcontext)(uintptr_t)9 : primary; return CUDA_SUCCESS;
}
static CUresult retain(CUcontext *ctx, CUdevice dev) {
    assert(dev == 0); *ctx = primary; return CUDA_SUCCESS;
}
static CUresult release(CUdevice dev) { assert(dev == 0); return CUDA_SUCCESS; }
static CUresult uuid(CUuuid *id, CUdevice dev) {
    assert(dev == 0); memset(id, 0, sizeof(*id)); return CUDA_SUCCESS;
}
static CUresult get_resource(CUdevice dev, CUdevResource *out, CUdevResourceType type) {
    assert(dev == 0 && type == CU_DEV_RESOURCE_TYPE_SM);
    out->type = type; out->sm.smCount = 132; return CUDA_SUCCESS;
}
static CUresult split(CUdevResource *out, unsigned int *groups, const CUdevResource *all,
                      CUdevResource *remaining, unsigned int flags, unsigned int sms) {
    assert(*groups == 132 && all->sm.smCount == 132 && flags == 0 && remaining && sms == 1);
    ++split_calls; split_base = out;
    *groups = 16;
    for (unsigned int i = 0; i < *groups; ++i) {
        out[i].type = CU_DEV_RESOURCE_TYPE_SM;
        out[i].sm.smCount = i == 1 && bad_group ? 4 : 8;
    }
    return CUDA_SUCCESS;
}
static CUresult desc(CUdevResourceDesc *out, CUdevResource *resource, unsigned int n) {
    assert(n > 0);
    candidate_start = split_base ? (unsigned int)(resource - split_base) : 0;
    actual_sms = n * resource->sm.smCount;
    *out = (CUdevResourceDesc)(uintptr_t)5;
    return CUDA_SUCCESS;
}
static CUresult create(CUgreenCtx *out, CUdevResourceDesc d, CUdevice dev, unsigned int flags) {
    assert(d && dev == 0 && flags == CU_GREEN_CTX_DEFAULT_STREAM);
    ++create_calls; *out = green; return CUDA_SUCCESS;
}
static CUresult destroy(CUgreenCtx ctx) { assert(ctx == green); return CUDA_SUCCESS; }
static CUresult actual(CUgreenCtx ctx, CUdevResource *out, CUdevResourceType type) {
    assert(ctx == green && type == CU_DEV_RESOURCE_TYPE_SM);
    out->type = type; out->sm.smCount = actual_sms + (wrong_resource ? 8 : 0);
    return CUDA_SUCCESS;
}
static CUresult stream(CUstream *out, CUgreenCtx ctx, unsigned int flags, int priority) {
    assert(ctx == green && flags == CU_STREAM_NON_BLOCKING);
    if (priority == 0) *out = probe_stream;
    else {
        assert(priority == -1); ++stream_calls; *out = green_stream;
    }
    return CUDA_SUCCESS;
}
static CUresult stream_ctx(CUstream s, CUgreenCtx *out) {
    *out = s == green_stream ? green : NULL; return CUDA_SUCCESS;
}
static CUresult module_load(CUmodule *out, const void *ptx) {
    assert(ptx); *out = (CUmodule)(uintptr_t)6; return CUDA_SUCCESS;
}
static CUresult module_func(CUfunction *out, CUmodule mod, const char *name) {
    assert(mod && name); *out = (CUfunction)(uintptr_t)7; return CUDA_SUCCESS;
}
static CUresult module_unload(CUmodule mod) { assert(mod); return CUDA_SUCCESS; }
static CUresult alloc(CUdeviceptr *out, size_t n) {
    assert(n == actual_sms * 32u * sizeof(uint32_t) || actual_sms == 0);
    *out = (CUdeviceptr)100; return CUDA_SUCCESS;
}
static CUresult dealloc(CUdeviceptr ptr) { assert(ptr == 100); return CUDA_SUCCESS; }
static CUresult launch(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                       unsigned int bx, unsigned int by, unsigned int bz,
                       unsigned int shared, CUstream s, void **params, void **extra) {
    assert(f && gx == actual_sms * 32u && gy == 1 && gz == 1 && bx == 256 &&
           by == 1 && bz == 1 && shared == 32768 && s == probe_stream && params && !extra);
    return CUDA_SUCCESS;
}
static CUresult stream_sync(CUstream s) { assert(s == probe_stream); return CUDA_SUCCESS; }
static CUresult stream_destroy(CUstream s) { assert(s == probe_stream); return CUDA_SUCCESS; }
static CUresult copy(void *dst, CUdeviceptr src, size_t size) {
    assert(src == 100);
    uint32_t *samples = dst;
    for (size_t i = 0; i < size / sizeof(*samples); ++i)
        samples[i] = candidate_start * 8 + (unsigned int)i % (actual_sms - !!incomplete_sample);
    return CUDA_SUCCESS;
}

#define MOCK(symbol, fn) cuda_library_entry[OVERRIDE_##symbol].fn_ptr = (void *)(fn)
static void mock_driver(void) {
    MOCK(cuDeviceGetCount, count); MOCK(cuCtxGetDevice, device);
    MOCK(cuCtxGetCurrent, current); MOCK(cuDevicePrimaryCtxRetain, retain);
    MOCK(cuDevicePrimaryCtxRelease_v2, release); MOCK(cuDeviceGetUuid_v2, uuid);
    MOCK(cuDeviceGetDevResource, get_resource); MOCK(cuDevSmResourceSplitByCount, split);
    MOCK(cuDevResourceGenerateDesc, desc); MOCK(cuGreenCtxCreate, create);
    MOCK(cuGreenCtxDestroy, destroy); MOCK(cuGreenCtxGetDevResource, actual);
    MOCK(cuGreenCtxStreamCreate, stream); MOCK(cuStreamGetGreenCtx, stream_ctx);
    MOCK(cuModuleLoadData, module_load); MOCK(cuModuleGetFunction, module_func);
    MOCK(cuModuleUnload, module_unload); MOCK(cuMemAlloc_v2, alloc);
    MOCK(cuMemFree_v2, dealloc); MOCK(cuLaunchKernel, launch);
    MOCK(cuStreamSynchronize, stream_sync); MOCK(cuStreamDestroy_v2, stream_destroy);
    MOCK(cuMemcpyDtoH_v2, copy);
}

static void run_case(int scenario) {
    mock_driver();
    CUstream out = NULL;
    unsetenv(HAMI_SM_BACKEND_ENV);
    unsetenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
    assert(green_partition_check_stream(NULL) == CUDA_SUCCESS);
    setenv(HAMI_SM_BACKEND_ENV, "green", 1);
    setenv("CUDA_DEVICE_SM_LIMIT", "50%", 1);
    unsetenv("CUDA_DEVICE_SM_LIMIT_0");
    if (scenario == 1) setenv("CUDA_DEVICE_SM_LIMIT", "1", 1);
    if (scenario == 2) bad_group = 1;
    if (scenario == 3) MOCK(cuGreenCtxCreate, NULL);
    if (scenario == 4) devices = 2;
    if (scenario == 5) wrong_primary = 1;
    if (scenario == 6) wrong_resource = 1;
    if (scenario == 7) setenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "50", 1);
    if (scenario == 9) incomplete_sample = 1;
    if (scenario == 10 || scenario == 12) setenv("CUDA_DEVICE_SM_LIMIT", "100", 1);
    if (scenario == 11) setenv("CUDA_DEVICE_SM_LIMIT", "30", 1);
    assert(green_partition_check_stream(NULL) == CUDA_ERROR_NOT_SUPPORTED);
    assert(green_partition_create_stream(&out, CU_STREAM_DEFAULT, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CUresult result = green_partition_create_stream(&out, CU_STREAM_NON_BLOCKING, -1);
    if (scenario != 0 && scenario != 8 && scenario != 10 && scenario != 11) {
        assert(result != CUDA_SUCCESS && out == NULL && stream_calls == 0);
        return;
    }
    assert(result == CUDA_SUCCESS && out == green_stream);
    assert(actual_sms == (scenario == 10 ? 132u : scenario == 11 ? 32u : 64u));
    assert(candidate_start == (scenario == 8 ? 8u : 0u));
    assert(green_partition_create_stream(&out, CU_STREAM_NON_BLOCKING, -1) == CUDA_SUCCESS);
    assert(split_calls == (scenario == 10 ? 0 : 1));
    assert(create_calls == (scenario == 8 ? 9 : 1) && stream_calls == 2);
    assert(green_partition_check_stream(green_stream) == CUDA_SUCCESS);
    assert(green_partition_check_stream(foreign_stream) == CUDA_ERROR_NOT_SUPPORTED);
    assert(green_partition_check_stream(CU_STREAM_LEGACY) == CUDA_ERROR_NOT_SUPPORTED);
    assert(green_partition_check_stream(CU_STREAM_PER_THREAD) == CUDA_ERROR_NOT_SUPPORTED);
    pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        assert(green_partition_check_stream(green_stream) == CUDA_ERROR_NOT_SUPPORTED);
        assert(green_partition_create_stream(&out, CU_STREAM_NON_BLOCKING, -1) == CUDA_ERROR_NOT_SUPPORTED);
        _exit(0);
    }
    wait_ok(child);
}
#endif

int main(void) {
    test_percentages();
    char directory[] = "/tmp/hami-green-test-XXXXXX";
    assert(mkdtemp(directory));
    setenv(HAMI_GREEN_LEDGER_ENV, directory, 1);
    test_lease(directory);
#if CUDA_VERSION >= 12040
    for (int scenario = 0; scenario <= 12; ++scenario) {
        int blocker = -1;
        if (scenario == 8 || scenario == 12) {
            blocker = green_lease_open(directory, "green-sm-00000000000000000000000000000000");
            uint32_t owned[64];
            for (int i = 0; i < 64; ++i) owned[i] = i;
            assert(blocker >= 0 && green_lease_begin(blocker) == 0);
            assert(green_lease_try_claim(blocker, owned, 64) == 1);
            assert(green_lease_end(blocker) == 0);
        }
        pid_t child = fork();
        assert(child >= 0);
        if (!child) { run_case(scenario); _exit(0); }
        wait_ok(child);
        if (blocker >= 0) close(blocker);
    }
#else
    unsetenv(HAMI_SM_BACKEND_ENV);
    assert(green_partition_check_stream(NULL) == CUDA_SUCCESS);
    setenv(HAMI_SM_BACKEND_ENV, "green", 1);
    assert(green_partition_check_stream(NULL) == CUDA_ERROR_NOT_SUPPORTED);
    assert(green_partition_create_stream(NULL, 0, 0) == CUDA_ERROR_NOT_SUPPORTED);
#endif
    /* All participants exited; only now remove test-only ledger inodes. */
    char path[512];
    snprintf(path, sizeof(path), "%s/test-ledger", directory); unlink(path);
    snprintf(path, sizeof(path), "%s/green-sm-00000000000000000000000000000000", directory); unlink(path);
    assert(rmdir(directory) == 0);
    puts("static Green Context tests passed");
    return 0;
}
