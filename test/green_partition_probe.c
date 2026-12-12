/* Run under LD_PRELOAD=libvgpu.so; report physical SM IDs, not just counts. */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char ptx[] =
    ".version 6.0\n"
    ".target sm_50\n"
    ".address_size 64\n"
    ".visible .entry probe(.param .u64 samples) {\n"
    " .reg .pred p;\n"
    " .reg .u32 tid, cta, sm, start, now, elapsed;\n"
    " .reg .u64 ptr, off;\n"
    " mov.u32 tid, %tid.x;\n"
    " setp.ne.u32 p, tid, 0;\n"
    " @p bra wait_cta;\n"
    " ld.param.u64 ptr, [samples];\n"
    " mov.u32 cta, %ctaid.x;\n"
    " mov.u32 sm, %smid;\n"
    " mul.wide.u32 off, cta, 4;\n"
    " add.u64 ptr, ptr, off;\n"
    " st.global.u32 [ptr], sm;\n"
    " mov.u32 start, %clock;\n"
    " delay: mov.u32 now, %clock;\n"
    " sub.u32 elapsed, now, start;\n"
    " setp.lt.u32 p, elapsed, 100000;\n"
    " @p bra delay;\n"
    " wait_cta: bar.sync 0;\n"
    " ret;\n"
    "}\n";

static void check(CUresult res, const char *what) {
    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "%s returned CUDA error %d\n", what, res);
        exit(1);
    }
}
#define CHECK(call) check((call), #call)

int main(void) {
    CUdevice dev;
    CUcontext ctx;
    CUstream stream;
    CUmodule module;
    CUfunction kernel;
    CUdeviceptr buffer;
    int sms;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    if (sms <= 0 || sms > 4096) return 1;
    CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK(cuCtxSetCurrent(ctx));
    CHECK(cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, 0));
    CHECK(cuModuleLoadData(&module, ptx));
    CHECK(cuModuleGetFunction(&kernel, module, "probe"));
    unsigned int blocks = (unsigned int)sms * 16;
    uint32_t *samples = calloc(blocks, sizeof(*samples));
    uint32_t *unique = calloc(blocks, sizeof(*unique));
    if (!samples || !unique) return 1;
    CHECK(cuMemAlloc(&buffer, blocks * sizeof(*samples)));
    void *args[] = {&buffer};

    /* The partition must not silently execute a default-stream launch. */
    const char *backend = getenv("HAMI_SM_BACKEND");
    if (backend && strcmp(backend, "green") == 0 &&
        cuLaunchKernel(kernel, 1, 1, 1, 256, 1, 1, 0, NULL, args, NULL)
            != CUDA_ERROR_NOT_SUPPORTED) {
        fprintf(stderr, "default-stream launch was not rejected\n");
        return 1;
    }
    puts("READY");
    fflush(stdout);
    if (getchar() == EOF) return 1;
    unsigned int n = 0;
    for (unsigned int i = 0; i < 24; ++i) {
        CHECK(cuLaunchKernel(kernel, blocks, 1, 1, 256, 1, 1, 32768,
                             stream, args, NULL));
        CHECK(cuStreamSynchronize(stream));
        CHECK(cuMemcpyDtoH(samples, buffer, blocks * sizeof(*samples)));
        for (unsigned int j = 0; j < blocks; ++j) {
            unsigned int k;
            for (k = 0; k < n && unique[k] != samples[j]; ++k) {}
            if (k == n) {
                if (n == blocks) return 1;
                unique[n++] = samples[j];
            }
        }
    }
    printf("SMIDS=");
    for (unsigned int i = 0; i < n; ++i)
        printf("%s%u", i ? "," : "", unique[i]);
    puts("");
    fflush(stdout);
    CHECK(cuMemFree(buffer));
    CHECK(cuModuleUnload(module));
    CHECK(cuStreamDestroy(stream));
    CHECK(cuCtxSetCurrent(NULL));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    free(samples);
    free(unique);
    return 0;
}
