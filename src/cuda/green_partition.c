#include "cuda/green_partition.h"
#include "cuda/green_lease.h"
#include "include/libcuda_hook.h"

#include <ctype.h>
#include <errno.h>
#include <stdatomic.h>

/* HAMi uses integer percentage quotas; accept its optional % suffix and
 * decimal text (truncated), but reject malformed/over-100 values in green mode. */
static int parse_percentage(const char *s) {
    if (!s || !*s) return 0;
    while (isspace((unsigned char)*s)) ++s;
    if (!isdigit((unsigned char)*s)) return -1;
    unsigned int value = 0;
    while (isdigit((unsigned char)*s)) {
        value = value * 10 + (unsigned int)(*s++ - '0');
        if (value > 100) return -1;
    }
    if (*s == '.') {
        ++s;
        if (!isdigit((unsigned char)*s)) return -1;
        while (isdigit((unsigned char)*s)) {
            if ((value == 100 || value == 0) && *s != '0') return -1;
            ++s;
        }
    }
    while (isspace((unsigned char)*s)) ++s;
    if (*s == '%') ++s;
    while (isspace((unsigned char)*s)) ++s;
    return *s == '\0' ? (int)value : -1;
}
int green_partition_percentage(void) {
    /* Single visible device: preserve HAMi's positive per-device override,
     * otherwise use the global percentage; 0/unset means 100% in this mode. */
    int local = parse_percentage(getenv("CUDA_DEVICE_SM_LIMIT_0"));
    if (local != 0) return local;
    int global = parse_percentage(getenv("CUDA_DEVICE_SM_LIMIT"));
    return global == 0 ? 100 : global;
}

#if CUDA_VERSION >= 12040
static pthread_mutex_t partition_mutex = PTHREAD_MUTEX_INITIALIZER;
static _Atomic pid_t partition_owner;
static CUgreenCtx partition_ctx;
/* Keep exactly one open fd for this inode for the partition's lifetime.
 * POSIX record locks are process-scoped; closing any fd to this inode
 * would release them. Never pass the fd to application code. */
static int partition_ledger_fd = -1;

#define PROBE_ROUNDS 8u
#define MAX_DEVICE_SMS 4096u

/* Small setup-only kernel. It reports actual SM IDs (which can be sparse),
 * independent of process-local opaque resource-descriptor representations. */
static const char probe_ptx[] =
    ".version 6.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry hami_green_smid(.param .u64 samples) {\n"
    " .reg .pred p; .reg .u32 tid, cta, sm, start, now, elapsed;\n"
    " .reg .u64 ptr, off;\n"
    " mov.u32 tid, %tid.x; setp.ne.u32 p, tid, 0; @p bra wait_cta;\n"
    " ld.param.u64 ptr, [samples]; mov.u32 cta, %ctaid.x; mov.u32 sm, %smid;\n"
    " mul.wide.u32 off, cta, 4; add.u64 ptr, ptr, off; st.global.u32 [ptr], sm;\n"
    " mov.u32 start, %clock;\n"
    " delay: mov.u32 now, %clock; sub.u32 elapsed, now, start;\n"
    " setp.lt.u32 p, elapsed, 50000; @p bra delay;\n"
    " wait_cta: bar.sync 0; ret;\n}\n";

static CUresult sample_sms(CUgreenCtx ctx, CUfunction kernel, CUdeviceptr buffer,
                           uint32_t *samples, uint32_t *ids, unsigned int expected,
                           unsigned int blocks) {
    CUstream stream = NULL;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxStreamCreate,
                                      &stream, ctx, CU_STREAM_NON_BLOCKING, 0);
    if (res != CUDA_SUCCESS) return res;
    unsigned int found = 0;
    void *args[] = {&buffer};
    for (unsigned int round = 0; res == CUDA_SUCCESS && round < PROBE_ROUNDS; ++round) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuLaunchKernel, kernel,
                                 blocks, 1u, 1u, 256u, 1u, 1u, 32768u, stream, args, NULL);
        if (res == CUDA_SUCCESS)
            res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamSynchronize, stream);
        if (res == CUDA_SUCCESS)
            res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemcpyDtoH_v2, samples,
                                     buffer, blocks * sizeof(*samples));
        for (unsigned int i = 0; res == CUDA_SUCCESS && i < blocks; ++i) {
            unsigned int j = 0;
            while (j < found && ids[j] != samples[i]) ++j;
            if (j == found) {
                if (found == expected) { res = CUDA_ERROR_NOT_SUPPORTED; break; }
                ids[found++] = samples[i];
            }
        }
    }
    CUresult destroyed = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamDestroy_v2, stream);
    if (res == CUDA_SUCCESS) res = destroyed;
    if (res == CUDA_SUCCESS && found != expected) {
        LOG_ERROR("Green SM sampling incomplete: expected=%u observed=%u", expected, found);
        res = CUDA_ERROR_NOT_SUPPORTED;
    }
    return res;
}

static CUresult open_ledger(CUdevice dev, int *fd) {
    CUuuid uuid;
    CUresult res;
    if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetUuid_v2))
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetUuid_v2, &uuid, dev);
    else if (CUDA_FIND_ENTRY(cuda_library_entry, cuDeviceGetUuid))
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetUuid, &uuid, dev);
    else return CUDA_ERROR_NOT_SUPPORTED;
    if (res != CUDA_SUCCESS) return res;
    char name[64] = "green-sm-";
    for (unsigned int i = 0; i < sizeof(uuid.bytes); ++i)
        snprintf(name + 9 + i * 2, sizeof(name) - 9 - i * 2, "%02x",
                 (unsigned int)(unsigned char)uuid.bytes[i]);
    *fd = green_lease_open(getenv(HAMI_GREEN_LEDGER_ENV), name);
    if (*fd < 0) {
        LOG_ERROR("Green SM ledger: set HAMI_GREEN_LEDGER_DIR to a common writable host mount: %s",
                  strerror(errno));
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (green_lease_begin(*fd) != 0) {
        LOG_ERROR("Green SM admission lock failed: %s", strerror(errno));
        close(*fd); *fd = -1; return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}

static CUresult create_partition(CUdevice dev) {
    int pct = green_partition_percentage();
    if (pct <= 0 || pct > 100) {
        LOG_ERROR("Green partition requires a valid CUDA_DEVICE_SM_LIMIT percentage");
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != NULL) {
        LOG_ERROR("Green partition is incompatible with CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
#define REQUIRED(sym) CUDA_FIND_ENTRY(cuda_library_entry, sym)
    if (!REQUIRED(cuDeviceGetDevResource) || !REQUIRED(cuDevSmResourceSplitByCount) ||
        !REQUIRED(cuDevResourceGenerateDesc) || !REQUIRED(cuGreenCtxCreate) ||
        !REQUIRED(cuGreenCtxDestroy) || !REQUIRED(cuGreenCtxGetDevResource) ||
        !REQUIRED(cuGreenCtxStreamCreate) || !REQUIRED(cuStreamGetGreenCtx) ||
        !REQUIRED(cuModuleLoadData) || !REQUIRED(cuModuleGetFunction) ||
        !REQUIRED(cuModuleUnload) || !REQUIRED(cuMemAlloc_v2) || !REQUIRED(cuMemFree_v2) ||
        !REQUIRED(cuLaunchKernel) || !REQUIRED(cuStreamSynchronize) ||
        !REQUIRED(cuStreamDestroy_v2) || !REQUIRED(cuMemcpyDtoH_v2)) {
        LOG_ERROR("Green partition requires driver Green Context and probe APIs");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
#undef REQUIRED
    CUdevResource all = {0}, remaining = {0};
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetDevResource,
                                      dev, &all, CU_DEV_RESOURCE_TYPE_SM);
    if (res != CUDA_SUCCESS) return res;
    unsigned int total = all.sm.smCount;
    if (all.type != CU_DEV_RESOURCE_TYPE_SM || !total || total > MAX_DEVICE_SMS)
        return CUDA_ERROR_NOT_SUPPORTED;

    unsigned int target = total * (unsigned int)pct / 100u;
    CUdevResource *parts = NULL;
    unsigned int groups = 1, units = 1, sms = total;
    if (pct != 100) {
        /* Query a common smallest legal grouping (driver rounds up minCount=1).
         * Every candidate combines adjacent groups from this SAME split call.
         * Never round above the requested percentage. Remainder is unused. */
        groups = total;
        parts = calloc(groups, sizeof(*parts));
        if (!parts) return CUDA_ERROR_OUT_OF_MEMORY;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevSmResourceSplitByCount,
                                 parts, &groups, &all, &remaining, 0u, 1u);
        if (res != CUDA_SUCCESS || groups == 0 || groups > total) {
            free(parts); return res == CUDA_SUCCESS ? CUDA_ERROR_INVALID_VALUE : res;
        }
        unsigned int grain = parts[0].sm.smCount;
        if (!grain || grain > total) { free(parts); return CUDA_ERROR_INVALID_VALUE; }
        for (unsigned int i = 0; i < groups; ++i) {
            if (parts[i].type != CU_DEV_RESOURCE_TYPE_SM || parts[i].sm.smCount != grain) {
                free(parts); return CUDA_ERROR_NOT_SUPPORTED;
            }
        }
        units = target / grain;
        if (!units || units > groups) {
            LOG_ERROR("Green quota %d%% (%u SMs) cannot fit legal groups of %u SMs", pct, target, grain);
            free(parts); return CUDA_ERROR_INVALID_VALUE;
        }
        sms = units * grain;
    }

    unsigned int blocks = sms * 32u;
    uint32_t *samples = calloc(blocks, sizeof(*samples));
    uint32_t *ids = calloc(sms, sizeof(*ids));
    CUmodule module = NULL;
    CUfunction kernel = NULL;
    CUdeviceptr buffer = 0;
    int fd = -1;
    CUgreenCtx chosen = NULL;
    if (!samples || !ids) { res = CUDA_ERROR_OUT_OF_MEMORY; goto cleanup; }
    res = open_ledger(dev, &fd);
    if (res != CUDA_SUCCESS) goto cleanup;
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleLoadData, &module, probe_ptx);
    if (res == CUDA_SUCCESS)
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleGetFunction, &kernel, module, "hami_green_smid");
    if (res == CUDA_SUCCESS)
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemAlloc_v2, &buffer,
                                 blocks * sizeof(*samples));
    if (res != CUDA_SUCCESS) goto cleanup;

    /* Other participants cannot commit while we choose a candidate. The
     * probe itself is not proof of driver-level exclusive reservation. */
    for (unsigned int start = 0; start <= groups - units; ++start) {
        CUdevResourceDesc desc = NULL;
        CUgreenCtx candidate = NULL;
        CUdevResource actual = {0};
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevResourceGenerateDesc,
                                 &desc, parts ? &parts[start] : &all, units);
        if (res != CUDA_SUCCESS) break;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxCreate,
                                 &candidate, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
        if (res != CUDA_SUCCESS) break;
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxGetDevResource,
                                 candidate, &actual, CU_DEV_RESOURCE_TYPE_SM);
        if (res == CUDA_SUCCESS &&
            (actual.type != CU_DEV_RESOURCE_TYPE_SM || actual.sm.smCount != sms))
            res = CUDA_ERROR_INVALID_VALUE;
        if (res == CUDA_SUCCESS)
            res = sample_sms(candidate, kernel, buffer, samples, ids, sms, blocks);
        int claimed = res == CUDA_SUCCESS ? green_lease_try_claim(fd, ids, sms) : -1;
        if (res == CUDA_SUCCESS && claimed == 1) {
            chosen = candidate;
            LOG_MSG("Green partition: quota=%d%% target=%u actual=%u total=%u", pct, target, sms, total);
            for (unsigned int i = 0; i < sms; ++i) LOG_INFO("Green lease SMID=%u", ids[i]);
            break;
        }
        CUresult destroyed = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxDestroy, candidate);
        if (res == CUDA_SUCCESS) res = destroyed;
        if (res != CUDA_SUCCESS || claimed < 0) {
            if (res == CUDA_SUCCESS) res = CUDA_ERROR_NOT_SUPPORTED;
            break;
        }
        /* Conflict: all candidate locks have been rolled back, try next. */
    }
    if (res == CUDA_SUCCESS && !chosen) {
        LOG_ERROR("No mutually exclusive Green SM candidate fits quota %d%%", pct);
        res = CUDA_ERROR_OUT_OF_MEMORY;
    }
cleanup:
    if (buffer) {
        CUresult r = CUDA_OVERRIDE_CALL(cuda_library_entry, cuMemFree_v2, buffer);
        if (res == CUDA_SUCCESS) res = r;
    }
    if (module) {
        CUresult r = CUDA_OVERRIDE_CALL(cuda_library_entry, cuModuleUnload, module);
        if (res == CUDA_SUCCESS) res = r;
    }
    if (res == CUDA_SUCCESS && green_lease_end(fd) != 0) res = CUDA_ERROR_NOT_SUPPORTED;
    if (res == CUDA_SUCCESS) {
        partition_ctx = chosen;
        partition_ledger_fd = fd;
    } else {
        if (chosen) (void)CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxDestroy, chosen);
        if (fd >= 0) close(fd);
    }
    free(parts); free(samples); free(ids);
    return res;
}
/* Green streams share their device's primary context, not unrelated legacy
 * contexts. Do not silently move a stream out of an application's context. */
static CUresult check_primary_device(CUdevice *dev) {
    int count = 0;
    CUcontext current = NULL, primary = NULL;
    CUresult res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDeviceGetCount, &count);
    if (res != CUDA_SUCCESS) return res;
    if (count != 1) {
        LOG_ERROR("Green partition prototype requires exactly one visible GPU");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetDevice, dev);
    if (res != CUDA_SUCCESS) return res;
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuCtxGetCurrent, &current);
    if (res != CUDA_SUCCESS) return res;
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxRetain, &primary, *dev);
    if (res != CUDA_SUCCESS) return res;
    CUresult released = CUDA_OVERRIDE_CALL(cuda_library_entry, cuDevicePrimaryCtxRelease_v2, *dev);
    if (released != CUDA_SUCCESS) return released;
    if (current != primary) return CUDA_ERROR_INVALID_CONTEXT;
    return CUDA_SUCCESS;
}

CUresult green_partition_create_stream(CUstream *stream, unsigned int flags, int priority) {
    if (!stream) return CUDA_ERROR_INVALID_VALUE;
    /* Green streams are nonblocking. Rewriting a blocking stream would break
     * its implicit ordering with the application's legacy default stream. */
    if (flags != CU_STREAM_NON_BLOCKING) {
        LOG_ERROR("Green partition requires explicit CU_STREAM_NON_BLOCKING streams");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    pid_t pid = getpid(), expected = 0;
    (void)atomic_compare_exchange_strong(&partition_owner, &expected, pid);
    if (atomic_load(&partition_owner) != pid) return CUDA_ERROR_NOT_SUPPORTED;
    pthread_mutex_lock(&partition_mutex);
    CUdevice dev;
    CUresult res = check_primary_device(&dev);
    if (res == CUDA_SUCCESS && partition_ctx == NULL)
        res = create_partition(dev);
    if (res == CUDA_SUCCESS)
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuGreenCtxStreamCreate,
                                stream, partition_ctx, flags, priority);
    pthread_mutex_unlock(&partition_mutex);
    return res;
}

CUresult green_partition_check_stream(CUstream stream) {
    if (!green_partition_requested()) return CUDA_SUCCESS;
    if (!stream || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD ||
        atomic_load(&partition_owner) != getpid()) {
        LOG_ERROR("Green partition requires a stream created by the static partition backend");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUgreenCtx actual = NULL;
    pthread_mutex_lock(&partition_mutex);
    CUresult res = CUDA_ERROR_NOT_SUPPORTED;
    if (partition_ctx != NULL && partition_ledger_fd >= 0) {
        res = CUDA_OVERRIDE_CALL(cuda_library_entry, cuStreamGetGreenCtx, stream, &actual);
        if (res == CUDA_SUCCESS && actual != partition_ctx) {
            LOG_ERROR("Kernel stream does not belong to the configured Green Context");
            res = CUDA_ERROR_NOT_SUPPORTED;
        }
    }
    pthread_mutex_unlock(&partition_mutex);
    return res;
}
#else
CUresult green_partition_create_stream(CUstream *stream, unsigned int flags, int priority) {
    (void)stream; (void)flags; (void)priority;
    return CUDA_ERROR_NOT_SUPPORTED;
}
CUresult green_partition_check_stream(CUstream stream) {
    (void)stream;
    return green_partition_requested() ? CUDA_ERROR_NOT_SUPPORTED : CUDA_SUCCESS;
}
#endif
