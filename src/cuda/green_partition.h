#ifndef HAMI_GREEN_PARTITION_H
#define HAMI_GREEN_PARTITION_H

#include <cuda.h>
#include <stdlib.h>
#include <string.h>

/* Set before process startup; immutable for the life of the process. */
#define HAMI_SM_BACKEND_ENV "HAMI_SM_BACKEND"
#define HAMI_GREEN_LEDGER_ENV "HAMI_GREEN_LEDGER_DIR"

static inline int green_partition_requested(void) {
    const char *backend = getenv(HAMI_SM_BACKEND_ENV);
    return backend != NULL && strcmp(backend, "green") == 0;
}

/* The existing HAMi quota, not a manually assigned group index. */
int green_partition_percentage(void);

CUresult green_partition_create_stream(CUstream *stream, unsigned int flags, int priority);
CUresult green_partition_check_stream(CUstream stream);

#endif
