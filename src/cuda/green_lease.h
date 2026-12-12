#ifndef HAMI_GREEN_LEASE_H
#define HAMI_GREEN_LEASE_H

/* Node-local decentralized allocation: the same host-mounted inode is the
 * live ledger. Byte zero serializes admission; byte (SMID + 1) is exclusive
 * ownership of the observed physical SM. POSIX process locks disappear on
 * exit and are not inherited across fork. Never unlink/truncate the ledger. */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static inline int green_lease_open(const char *directory, const char *name) {
    if (!directory || directory[0] != '/') { errno = EINVAL; return -1; }
    int dir = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dir < 0) return -1;
    int fd = openat(dir, name, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0660);
    int saved = errno;
    close(dir);
    if (fd < 0) { errno = saved; return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) {
        close(fd); errno = EINVAL; return -1;
    }
    return fd;
}

static inline int green_lease_byte(int fd, off_t offset, short kind) {
    struct flock lock = {
        .l_type = kind, .l_whence = SEEK_SET, .l_start = offset, .l_len = 1,
    };
    int res;
    do { res = fcntl(fd, F_SETLK, &lock); } while (res < 0 && errno == EINTR);
    return res;
}

/* Bounded admission wait (no node daemon and no timeout-based lease stealing). */
static inline int green_lease_begin(int fd) {
    struct timespec start, now, delay = {.tv_sec = 0, .tv_nsec = 10000000L};
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) return -1;
    while (green_lease_byte(fd, 0, F_WRLCK) != 0) {
        if (errno != EACCES && errno != EAGAIN) return -1;
        if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return -1;
        if (now.tv_sec - start.tv_sec >= 120) { errno = ETIMEDOUT; return -1; }
        nanosleep(&delay, NULL);
    }
    return 0;
}

/* Called under the admission lock with distinct SM IDs. Either all bytes
 * are acquired or every tentative byte is rolled back. */
static inline int green_lease_try_claim(int fd, const uint32_t *ids, unsigned int n) {
    unsigned int i = 0;
    for (; i < n; ++i) {
        if (green_lease_byte(fd, (off_t)ids[i] + 1, F_WRLCK) != 0) {
            int conflict = errno == EACCES || errno == EAGAIN;
            while (i > 0) {
                --i;
                if (green_lease_byte(fd, (off_t)ids[i] + 1, F_UNLCK) != 0)
                    return -1;
            }
            return conflict ? 0 : -1;
        }
    }
    return 1;
}

static inline int green_lease_end(int fd) {
    return green_lease_byte(fd, 0, F_UNLCK);
}

#endif
