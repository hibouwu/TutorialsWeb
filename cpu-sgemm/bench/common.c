#include "common.h"
#include <errno.h>
#include <limits.h>
#include <malloc.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_OPENMP
#include <omp.h>
#endif

/* CPU masks are sized for this many logical CPUs (far above any desktop part). */
enum {
    MASK_CPUS = 4096
};

void die(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

void *allocate(size_t bytes) {
    /* A fixed mmap threshold (setting it turns off glibc's dynamic threshold), so that buffers
     * of 128 KiB or more are normally served by a fresh mmap and start 64 B into a page.
     * glibc does not promise this under every allocation history (a free heap chunk can still
     * serve a large request), so make_inputs() checks the offsets of A, B and C instead of
     * assuming them. With the dynamic threshold, freeing the N=2048 matrices raised it to
     * 16 MiB and the smaller sizes that followed came from the heap, with B and C 64 B apart
     * modulo 4 KiB: v1 and v2 ran up to 38% slower at N=512 and 1024 in processes that ran
     * the sizes in reverse order (METHODOLOGY §4.3). */
    static int threshold_fixed;
    if (!threshold_fixed) {
        if (!mallopt(M_MMAP_THRESHOLD, INPUT_MMAP_THRESHOLD)) {
            die("mallopt(M_MMAP_THRESHOLD) failed");
        }
        threshold_fixed = 1;
    }
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes)) {
        die("out of memory");
    }
    return p;
}

/* Deterministic 32-bit LCG mapped to float32 in [-1.0, 1.0). */
static float next_value(uint32_t *state) {
    *state = 1664525u * (*state) + 1013904223u;
    return (float)(*state >> 8) * 0x1p-23f - 1.0f;
}

void fill_inputs(float *a, float *b, size_t count) {
    uint32_t state = 42;
    for (size_t i = 0; i < count; ++i) {
        a[i] = next_value(&state);
        b[i] = next_value(&state);
    }
}

struct inputs make_inputs(int n) {
    size_t count = (size_t)n * (size_t)n;
    size_t bytes = count * sizeof(float);
    struct inputs m = {
        .a = allocate(bytes),
        .b = allocate(bytes),
        .c = allocate(bytes),
        .count = count,
        .layout_checked = bytes >= INPUT_MMAP_THRESHOLD
    };
    const float *p[3] = {m.a, m.b, m.c};
    for (int i = 0; i < 3; ++i) {
        m.page_offset[i] = (unsigned)((uintptr_t)p[i] % 4096u);
    }
    if (m.layout_checked && (m.page_offset[0] != INPUT_PAGE_OFFSET ||
                             m.page_offset[1] != INPUT_PAGE_OFFSET ||
                             m.page_offset[2] != INPUT_PAGE_OFFSET)) {
        char msg[256];
        snprintf(msg, sizeof(msg), "layout contract violated at N=%d: A/B/C mod 4096 = %u/%u/%u, "
                 "expected %d for every matrix of >= %d bytes (METHODOLOGY 4.3)", n,
                 m.page_offset[0], m.page_offset[1], m.page_offset[2], INPUT_PAGE_OFFSET,
                 INPUT_MMAP_THRESHOLD);
        die(msg);
    }
    fill_inputs(m.a, m.b, count);
    memset(m.c, 0, bytes);
    return m;
}

void free_inputs(struct inputs m) {
    free(m.a);
    free(m.b);
    free(m.c);
}

static int64_t clock_ns(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id, &t)) {
        die("clock_gettime failed");
    }
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

double now(void) {
    return (double)clock_ns(CLOCK_MONOTONIC) * 1e-9;
}

int64_t mono_ns(void) {
    return clock_ns(CLOCK_MONOTONIC);
}

int64_t proc_cpu_ns(void) {
    return clock_ns(CLOCK_PROCESS_CPUTIME_ID);
}

bool read_line(const char *path, char *buf, size_t size) {
    FILE *f = fopen(path, "r");
    if (!f) {
        return false;
    }
    bool ok = fgets(buf, (int)size, f) != NULL;
    fclose(f);
    if (ok) {
        buf[strcspn(buf, "\r\n")] = '\0';
    }
    return ok;
}

int parse_int(const char *s, int minimum, int maximum) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < minimum || v > maximum) {
        die("invalid integer or value outside supported range");
    }
    return (int)v;
}

static char *copy_list(const char *s) {
    size_t len = strlen(s);
    if (!len || *s == ',' || s[len - 1] == ',' || strstr(s, ",,")) {
        die("empty list item");
    }
    char *copy = strdup(s);
    if (!copy) {
        die("out of memory");
    }
    return copy;
}

int *parse_sizes(const char *s, size_t *count) {
    size_t capacity = 1;
    for (const char *p = s; *p; ++p) {
        capacity += (*p == ',');
    }

    int *sizes = allocate(capacity * sizeof(*sizes));
    char *copy = copy_list(s);
    *count = 0;

    for (char *p = strtok(copy, ","); p; p = strtok(NULL, ",")) {
        int n = parse_int(p, 1, INT_MAX);
        if (n > INT_MAX / n) {
            die("N*N exceeds kernel indexing range");
        }
        sizes[(*count)++] = n;
    }

    free(copy);
    return sizes;
}

void list_impls(void) {
    for (size_t i = 0; i < sgemm_count; ++i) {
        puts(sgemm_registry[i].name);
    }
}

size_t find_impl(const char *name) {
    for (size_t i = 0; i < sgemm_count; ++i) {
        if (!strcmp(name, sgemm_registry[i].name)) {
            return i;
        }
    }
    fprintf(stderr, "unknown implementation '%s' (see --list)\n", name);
    exit(EXIT_FAILURE);
}

bool *select_impls(const char *s) {
    bool *selected = calloc(sgemm_count, sizeof(*selected));
    if (!selected) {
        die("out of memory");
    }

    if (!strcmp(s, "all")) {
        for (size_t i = 0; i < sgemm_count; ++i) {
            selected[i] = true;
        }
        return selected;
    }

    char *copy = copy_list(s);
    for (char *p = strtok(copy, ","); p; p = strtok(NULL, ",")) {
        p[strcspn(p, ":")] = '\0';  /* bench accepts name:label */
        selected[find_impl(p)] = true;
    }

    free(copy);
    return selected;
}

/*
 * OpenBLAS (OpenMP build) sizes its thread limit from these variables once, during
 * library initialization; a later openblas_set_num_threads() still reports the
 * requested count while kernels run single-threaded. Refuse any contradiction.
 */
static void check_env_count(const char *name, int threads) {
    const char *value = getenv(name);
    if (!value || !*value) {
        return;
    }
    char *end = NULL;
    errno = 0;
    long v = strtol(value, &end, 10);  /* skips leading blanks, as libgomp does */
    end += strspn(end, " \t");
    if (errno || end == value || (*end && *end != ',') || v != threads) {
        fprintf(stderr, "%s=%s conflicts with --threads %d; set it to %d or unset it\n",
                name, value, threads, threads);
        exit(EXIT_FAILURE);
    }
}

static void check_thread_env(int threads) {
    check_env_count("OMP_NUM_THREADS", threads);
    check_env_count("OPENBLAS_NUM_THREADS", threads);
    check_env_count("GOTO_NUM_THREADS", threads);
    /*
     * OpenBLAS (OpenMP build) reads OMP_ADAPTIVE (no OPENBLAS_ prefix; see its Changelog
     * and the string in libopenblaso) and, when > 0, shrinks each region to the block count.
     */
    /*
     * OpenBLAS converts the value with its own int parser, so an out-of-range negative
     * such as -4294967295 can come out as 1. Accept only an empty value or an integer in
     * [INT_MIN, 0] (surrounding blanks allowed); reject everything else.
     */
    const char *adaptive = getenv("OMP_ADAPTIVE");
    if (adaptive && adaptive[strspn(adaptive, " \t")]) {
        char *end;
        errno = 0;
        long v = strtol(adaptive, &end, 10);
        end += strspn(end, " \t");
        if (errno || end == adaptive || *end || v > 0 || v < INT_MIN) {
            fprintf(stderr, "OMP_ADAPTIVE=%s may let OpenBLAS shrink its team; unset it\n",
                    adaptive);
            exit(EXIT_FAILURE);
        }
    }
    const char *dynamic = getenv("OMP_DYNAMIC");
    if (dynamic && dynamic[strspn(dynamic, " \t")]) {
        /* libgomp accepts surrounding blanks and only "true"/"false" (case-insensitive). */
        char word[16];
        const char *v = dynamic + strspn(dynamic, " \t");
        size_t len = strcspn(v, " \t");
        snprintf(word, sizeof(word), "%.*s", (int)(len < sizeof(word) ? len : sizeof(word) - 1), v);
        if (strcasecmp(word, "false") || v[len + strspn(v + len, " \t")]) {
            fprintf(stderr, "OMP_DYNAMIC=%s may shrink the team; set OMP_DYNAMIC=false\n",
                    dynamic);
            exit(EXIT_FAILURE);
        }
    }
}

/*
 * Apply requested thread count to both OpenMP and OpenBLAS, then read back the
 * actual active OpenMP team size and OpenBLAS thread setting. Reject runs where
 * the environment, OMP_THREAD_LIMIT or library configuration caps a requested run.
 */
void configure_threads(int threads, const bool *selected) {
    check_thread_env(threads);
    sgemm_set_num_threads(threads);
    int mode = sgemm_openblas_parallel_mode();
    int blas_threads = (mode < 0) ? 0 : sgemm_get_num_threads();

    bool need_omp = false;
    for (size_t i = 0; i < sgemm_count; ++i) {
        if (!selected[i]) {
            continue;
        }
        bool is_omp = !strncmp(sgemm_registry[i].name, "omp_", 4);
        bool is_omp_blas = (!strcmp(sgemm_registry[i].name, "openblas") && mode == 2);
        if (is_omp || is_omp_blas) {
            need_omp = true;
        }
    }

    /*
     * Only start the OpenMP pool when a selected candidate uses it: idle pool workers
     * spin and would be counted in the process-wide cycles and CPU time of serial runs.
     */
    int team = (need_omp && threads > 1) ? sgemm_omp_team_size() : 1;
    printf("requested_threads=%d omp_team=%d openblas_threads=%d openblas_parallel_mode=%d\n",
           threads, team, blas_threads, mode);

    if (need_omp && threads > 1 && team != threads) {
        fprintf(stderr, "requested %d OpenMP threads, actual team has %d\n", threads, team);
        exit(EXIT_FAILURE);
    }
    if (mode >= 0 && blas_threads != threads) {
        die("OpenBLAS thread count differs from the request");
    }
}

size_t cpu_mask_bytes(void) {
    return CPU_ALLOC_SIZE(MASK_CPUS);
}

char *format_cpus(const void *mask, size_t bytes) {
    const cpu_set_t *set = mask;
    int bits = (int)(bytes * 8);
    size_t capacity = (size_t)bits * 12 + 1;
    char *list = allocate(capacity);
    size_t used = 0;
    list[0] = '\0';

    for (int first = 0; first < bits; ++first) {
        if (!CPU_ISSET_S(first, bytes, set)) {
            continue;
        }
        int last = first;
        while (last + 1 < bits && CPU_ISSET_S(last + 1, bytes, set)) {
            ++last;
        }
        used += (size_t)snprintf(list + used, capacity - used, "%s%d", used ? "," : "", first);
        if (last > first) {
            used += (size_t)snprintf(list + used, capacity - used, "-%d", last);
        }
        first = last;
    }
    return list;
}

static int sysfs_int(const char *fmt, int cpu) {
    char path[160];
    char line[64];
    snprintf(path, sizeof(path), fmt, cpu);
    if (!read_line(path, line, sizeof(line))) {
        return -1;
    }
    return atoi(line);
}

/* Physical core key (package * 4096 + core_id) and L3 id of each logical CPU. */
static int core_of[MASK_CPUS];
static int ccd_of[MASK_CPUS];

static void load_topology(void) {
    static bool loaded = false;
    if (loaded) {
        return;
    }
    for (int cpu = 0; cpu < MASK_CPUS; ++cpu) {
        int core = sysfs_int("/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        int pkg = sysfs_int("/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        core_of[cpu] = (core < 0 || pkg < 0) ? -1 : pkg * 4096 + core;
        ccd_of[cpu] = sysfs_int("/sys/devices/system/cpu/cpu%d/cache/index3/id", cpu);
    }
    loaded = true;
}

/* Count distinct physical cores in `mask`; store the core in *only if exactly one. */
static int mask_cores(const cpu_set_t *mask, size_t bytes, int *only) {
    int seen[64];
    int count = 0;
    *only = -1;
    for (int cpu = 0; cpu < MASK_CPUS; ++cpu) {
        if (!CPU_ISSET_S(cpu, bytes, mask)) {
            continue;
        }
        int core = core_of[cpu];
        if (core < 0) {
            return INT_MAX;
        }
        bool known = false;
        for (int i = 0; i < count && i < 64; ++i) {
            known = known || seen[i] == core;
        }
        if (!known) {
            if (count < 64) {
                seen[count] = core;
            }
            ++count;
        }
    }
    if (count == 1) {
        *only = seen[0];
    }
    return count;
}

static void record_self(struct thread_place *t, cpu_set_t *mask, size_t bytes, int *err) {
    t->tid = (long)syscall(SYS_gettid);
    t->cpu = sched_getcpu();
    CPU_ZERO_S(bytes, mask);
    if (sched_getaffinity(0, bytes, mask)) {
        __atomic_store_n(err, 1, __ATOMIC_RELAXED);  /* several workers may fail at once */
    }
}

struct placement probe_placement(int team) {
    load_topology();
    if (team < 1) {
        team = 1;
    }
    size_t bytes = cpu_mask_bytes();
    struct placement p = {
        .count = team,
        .threads = calloc((size_t)team, sizeof(struct thread_place)),
        .kind = "floating"
    };
    cpu_set_t **masks = calloc((size_t)team, sizeof(*masks));
    if (!p.threads || !masks) {
        die("out of memory");
    }
    for (int i = 0; i < team; ++i) {
        masks[i] = CPU_ALLOC(MASK_CPUS);
        if (!masks[i]) {
            die("cannot allocate CPU mask");
        }
    }

    int err = 0;
    int actual = 1;
#ifdef USE_OPENMP
    if (team > 1) {
        #pragma omp parallel num_threads(team)
        {
            int id = omp_get_thread_num();
            #pragma omp single
            actual = omp_get_num_threads();
            if (id < team) {
                p.threads[id].omp_id = id;
                record_self(&p.threads[id], masks[id], bytes, &err);
            }
        }
    } else
#endif
    {
        p.threads[0].omp_id = 0;
        record_self(&p.threads[0], masks[0], bytes, &err);
    }
    if (err) {
        die("sched_getaffinity failed in worker");
    }
    if (team > 1 && actual != team) {
        die("placement probe team size differs from the request");
    }

    bool bound = true;
    bool distinct = true;
    bool single = true;
    cpu_set_t *all = CPU_ALLOC(MASK_CPUS);
    if (!all) {
        die("cannot allocate CPU mask");
    }
    CPU_ZERO_S(bytes, all);
    for (int i = 0; i < team; ++i) {
        struct thread_place *t = &p.threads[i];
        t->core = (t->cpu >= 0 && t->cpu < MASK_CPUS) ? core_of[t->cpu] : -1;
        t->ccd = (t->cpu >= 0 && t->cpu < MASK_CPUS) ? ccd_of[t->cpu] : -1;
        t->allowed_cpus = CPU_COUNT_S(bytes, masks[i]);
        t->allowed_cores = mask_cores(masks[i], bytes, &t->mask_core);
        t->allowed = format_cpus(masks[i], bytes);
        bound = bound && t->allowed_cores == 1;
        single = single && t->allowed_cpus == 1;
        for (int j = 0; j < i; ++j) {
            distinct = distinct && p.threads[j].mask_core != t->mask_core;
        }
        CPU_OR_S(bytes, all, all, masks[i]);
        CPU_FREE(masks[i]);
    }
    free(masks);

    p.allowed_union = format_cpus(all, bytes);
    p.union_cpus = allocate((size_t)CPU_COUNT_S(bytes, all) * sizeof(int) + sizeof(int));
    for (int cpu = 0; cpu < MASK_CPUS; ++cpu) {
        if (CPU_ISSET_S(cpu, bytes, all)) {
            p.union_cpus[p.union_count++] = cpu;
        }
    }
    CPU_FREE(all);

    if (!bound) {
        p.kind = "floating";
    } else if (!distinct) {
        p.kind = "smt_collision";
    } else {
        p.kind = single ? "pinned_1to1" : "pinned_core_smt";
    }
    return p;
}

void free_placement(struct placement p) {
    for (int i = 0; i < p.count; ++i) {
        free(p.threads[i].allowed);
    }
    free(p.threads);
    free(p.allowed_union);
    free(p.union_cpus);
}
