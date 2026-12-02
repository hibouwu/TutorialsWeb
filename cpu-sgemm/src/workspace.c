#include "runtime.h"
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct buffer {
    float *data;
    size_t capacity;
};

struct workspace {
    struct buffer buffers[BUFFER_COUNT];
};

static pthread_key_t key;
static pthread_once_t once = PTHREAD_ONCE_INIT;

/* Release all persistent packing buffers belonging to an exiting thread. */
static void destroy(void *ptr) {
    struct workspace *ws = ptr;
    if (!ws) {
        return;
    }
    for (int i = 0; i < BUFFER_COUNT; ++i) {
        free(ws->buffers[i].data);
    }
    free(ws);
}

/* Destructor for the main/calling thread, which does not run pthread key destructors on exit. */
static void cleanup_caller(void) {
    destroy(pthread_getspecific(key));
    if (pthread_setspecific(key, NULL)) {
        abort();
    }
}

static void init_key(void) {
    if (pthread_key_create(&key, destroy) || atexit(cleanup_caller)) {
        abort();
    }
}

/*
 * Return a thread-local 64-byte aligned buffer of at least `floats` elements.
 *
 * Ownership contract:
 *   - TEAM_B is allocated by the calling thread before entering the OpenMP parallel
 *     region and lent read/write across the barriered team for one SGEMM call.
 *   - PRIVATE_A and PRIVATE_B remain strictly private to each worker thread
 *     (including the master thread acting as a worker).
 */
float *sgemm_workspace(enum buffer_kind kind, size_t floats) {
    pthread_once(&once, init_key);
    struct workspace *ws = pthread_getspecific(key);
    if (!ws) {
        ws = calloc(1, sizeof(*ws));
        if (!ws || pthread_setspecific(key, ws)) {
            abort();
        }
    }

    struct buffer *buf = &ws->buffers[kind];
    if (floats > buf->capacity) {
        if (floats > (SIZE_MAX - PREFETCH_PADDING - CACHE_LINE) / sizeof(float)) {
            abort();
        }
        size_t bytes = floats * sizeof(float);
        size_t rounded = (bytes + CACHE_LINE - 1) & ~(size_t)(CACHE_LINE - 1);

        /* Allocate rounded payload plus 256 B zeroed tail for unguarded microkernel prefetches. */
        float *data = aligned_alloc(CACHE_LINE, rounded + PREFETCH_PADDING);
        if (!data) {
            abort();
        }
        memset((char *)data + rounded, 0, PREFETCH_PADDING);
        free(buf->data);
        buf->data = data;
        buf->capacity = rounded / sizeof(float);
    }
    return buf->data;
}
