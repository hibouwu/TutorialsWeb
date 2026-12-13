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
#include <sys/mman.h>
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

static size_t matrix_mmap_len(size_t bytes) {
    if (bytes > SIZE_MAX - 4096u - (size_t)INPUT_PAGE_OFFSET) {
        die("out of memory");
    }
    return ((bytes + (size_t)INPUT_PAGE_OFFSET + 4095u) / 4096u) * 4096u;
}

static void *allocate_matrix(size_t bytes) {
    if (bytes < (size_t)INPUT_MMAP_THRESHOLD) {
        return allocate(bytes);
    }
    size_t map_len = matrix_mmap_len(bytes);
    void *base = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        die("out of memory");
    }
    return (char *)base + INPUT_PAGE_OFFSET;
}

static void free_matrix(void *p, size_t bytes) {
    if (!p) {
        return;
    }
    if (bytes < (size_t)INPUT_MMAP_THRESHOLD) {
        free(p);
        return;
    }
    if (munmap((char *)p - INPUT_PAGE_OFFSET, matrix_mmap_len(bytes)) != 0) {
        die("munmap failed");
    }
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
        .a = allocate_matrix(bytes),
        .b = allocate_matrix(bytes),
        .c = allocate_matrix(bytes),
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
    size_t bytes = m.count * sizeof(float);
    free_matrix(m.a, bytes);
    free_matrix(m.b, bytes);
    free_matrix(m.c, bytes);
}

void fill_rect_inputs(float *a, size_t a_count, float *b, size_t b_count,
                      float *bias, size_t bias_count) {
    if (a_count == b_count) {
        fill_inputs(a, b, a_count);
    } else {
        uint32_t state = 42;
        for (size_t i = 0; i < a_count; ++i) {
            a[i] = next_value(&state);
        }
        for (size_t i = 0; i < b_count; ++i) {
            b[i] = next_value(&state);
        }
    }
    if (bias) {
        uint32_t bstate = 1337u;
        for (size_t i = 0; i < bias_count; ++i) {
            bias[i] = 0.5f * next_value(&bstate);
        }
    }
}

struct rect_inputs make_rect_inputs(struct shape sh, bool with_bias) {
    size_t a_count = (size_t)sh.m * (size_t)sh.k;
    size_t b_count = (size_t)sh.k * (size_t)sh.n;
    size_t c_count = (size_t)sh.m * (size_t)sh.n;
    size_t a_bytes = a_count * sizeof(float);
    size_t b_bytes = b_count * sizeof(float);
    size_t c_bytes = c_count * sizeof(float);
    size_t bias_count = (size_t)(sh.m > sh.n ? sh.m : sh.n);

    struct rect_inputs m = {
        .a = allocate_matrix(a_bytes),
        .b = allocate_matrix(b_bytes),
        .c = allocate_matrix(c_bytes),
        .bias = with_bias ? allocate(bias_count * sizeof(float)) : NULL,
        .m = sh.m,
        .n = sh.n,
        .k = sh.k,
        .a_count = a_count,
        .b_count = b_count,
        .c_count = c_count
    };
    const float *p[3] = {m.a, m.b, m.c};
    const size_t bsz[3] = {a_bytes, b_bytes, c_bytes};
    bool bad = false;
    for (int i = 0; i < 3; ++i) {
        m.page_offset[i] = (unsigned)((uintptr_t)p[i] % 4096u);
        m.page_checked[i] = bsz[i] >= INPUT_MMAP_THRESHOLD;
        m.layout_checked = m.layout_checked || m.page_checked[i];
        if (m.page_checked[i] && m.page_offset[i] != INPUT_PAGE_OFFSET) {
            bad = true;
        }
    }
    if (bad) {
        char msg[256];
        snprintf(msg, sizeof(msg), "layout contract violated at shape=%s: A/B/C mod 4096 = "
                 "%u/%u/%u, expected %d for every matrix of >= %d bytes (METHODOLOGY 4.3)",
                 sh.text, m.page_offset[0], m.page_offset[1], m.page_offset[2],
                 INPUT_PAGE_OFFSET, INPUT_MMAP_THRESHOLD);
        die(msg);
    }
    fill_rect_inputs(m.a, a_count, m.b, b_count, m.bias, with_bias ? bias_count : 0);
    memset(m.c, 0, c_bytes);
    return m;
}

void free_rect_inputs(struct rect_inputs m) {
    free(m.bias);
    free_matrix(m.c, m.c_count * sizeof(float));
    free_matrix(m.b, m.b_count * sizeof(float));
    free_matrix(m.a, m.a_count * sizeof(float));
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

static struct shape parse_one_shape(const char *token) {
    struct shape sh;
    memset(&sh, 0, sizeof(sh));
    const char *x1 = strchr(token, 'x');
    if (!x1) {
        x1 = strchr(token, 'X');
    }
    if (!x1) {
        int n = parse_int(token, 1, SGEMM_MAX_N);
        sh.m = n;
        sh.n = n;
        sh.k = n;
        sh.is_square = true;
        snprintf(sh.text, sizeof(sh.text), "%d", n);
        return sh;
    }

    const char *x2 = strchr(x1 + 1, 'x');
    if (!x2) {
        x2 = strchr(x1 + 1, 'X');
    }
    if (!x2 || strchr(x2 + 1, 'x') || strchr(x2 + 1, 'X')) {
        die("rectangular shape must be MxNxK (e.g. 16x4096x8192)");
    }

    char buf_m[24], buf_n[24], buf_k[24];
    size_t len_m = (size_t)(x1 - token);
    size_t len_n = (size_t)(x2 - (x1 + 1));
    size_t len_k = strlen(x2 + 1);
    if (!len_m || !len_n || !len_k ||
        len_m >= sizeof(buf_m) || len_n >= sizeof(buf_n) || len_k >= sizeof(buf_k)) {
        die("invalid MxNxK shape token");
    }
    memcpy(buf_m, token, len_m);
    buf_m[len_m] = '\0';
    memcpy(buf_n, x1 + 1, len_n);
    buf_n[len_n] = '\0';
    memcpy(buf_k, x2 + 1, len_k);
    buf_k[len_k] = '\0';

    sh.m = parse_int(buf_m, 1, INT_MAX);
    sh.n = parse_int(buf_n, 1, INT_MAX);
    sh.k = parse_int(buf_k, 1, INT_MAX);

    /* Ensure each matrix fits within SIZE_MAX / sizeof(float) and 32-bit CBLAS row stride. */
    size_t max_elems = (size_t)INT_MAX;
    if ((size_t)sh.m > max_elems / (size_t)sh.k ||
        (size_t)sh.k > max_elems / (size_t)sh.n ||
        (size_t)sh.m > max_elems / (size_t)sh.n) {
        die("MxNxK matrix element count exceeds INT_MAX");
    }
    if (sh.m == sh.n && sh.n == sh.k && sh.n <= SGEMM_MAX_N) {
        sh.is_square = true;
        snprintf(sh.text, sizeof(sh.text), "%d", sh.n);
    } else {
        sh.is_square = false;
        snprintf(sh.text, sizeof(sh.text), "%dx%dx%d", sh.m, sh.n, sh.k);
    }
    return sh;
}

struct shape *parse_shapes(const char *s, size_t *count) {
    size_t capacity = 1;
    for (const char *p = s; *p; ++p) {
        capacity += (*p == ',');
    }

    struct shape *shapes = allocate(capacity * sizeof(*shapes));
    char *copy = copy_list(s);
    *count = 0;

    for (char *p = strtok(copy, ","); p; p = strtok(NULL, ",")) {
        shapes[(*count)++] = parse_one_shape(p);
    }

    free(copy);
    return shapes;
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
        char *colon = strchr(p, ':');
        if (colon) {
            *colon = '\0';
        }
        char *plus = strchr(p, '+');
        if (plus) {
            *plus = '\0';
            const char *mod = plus + 1;
            if (strcmp(mod, "prepack") != 0 && strcmp(mod, "nont") != 0) {
                fprintf(stderr, "unknown modifier '+%s' on '%s' (expected +prepack or +nont)\n",
                        mod, p);
                exit(EXIT_FAILURE);
            }
            if (strcmp(p, "omp_prepack_nt") != 0) {
                fprintf(stderr, "modifier '+%s' is only supported on 'omp_prepack_nt' (got '%s')\n",
                        mod, p);
                exit(EXIT_FAILURE);
            }
        }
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
