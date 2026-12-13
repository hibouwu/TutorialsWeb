#include "common.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

static const char default_sizes[] =
    "1,2,3,5,7,8,9,15,16,17,31,32,33,63,64,65,100,127,128,129,193,"
    "255,256,257,385,511,512,513,769";

enum pattern {
    RANDOM_INPUT,
    THREE_K
};

enum {
    GUARD = 16
};

/* Distinct finite sentinel written before and after C to catch out-of-bounds stores. */
static const float canary = 0x1.23456p+60f;

/* Accumulate reference C in double precision along increasing k (i-k-j for cache locality). */
static void reference(int n, const float *a, const float *b, double *ref) {
    memset(ref, 0, (size_t)n * (size_t)n * sizeof(*ref));

    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a_ik = (double)a[(size_t)i * (size_t)n + k];
            const float *b_row = b + (size_t)k * (size_t)n;
            double *ref_row = ref + (size_t)i * (size_t)n;

            for (int j = 0; j < n; ++j) {
                ref_row[j] += a_ik * (double)b_row[j];
            }
        }
    }
}

/*
 * Verify all selected implementations on dimension `n` with optional float `offset`
 * (e.g., +1 float = +4 B to test unaligned inputs/outputs).
 * Each implementation is invoked twice back-to-back: first with C pre-filled with NaN
 * (verifying first_k never loads C), then with -777.0f (verifying no residual accumulation
 * and safe reuse of persistent workspaces), while verifying guard canaries and read-only A/B.
 */
static bool check_case(int n, int offset, enum pattern pattern, const bool *selected) {
    size_t count = (size_t)n * (size_t)n;
    float *base_a = allocate((count + (size_t)offset) * sizeof(float));
    float *base_b = allocate((count + (size_t)offset) * sizeof(float));
    float *base_c = allocate((count + 2 * GUARD + (size_t)offset) * sizeof(float));

    float *a = base_a + offset;
    float *b = base_b + offset;
    float *c = base_c + GUARD + offset;

    double *ref = allocate(count * sizeof(*ref));
    double tol = 0.0;

    if (pattern == RANDOM_INPUT) {
        fill_inputs(a, b, count);
        reference(n, a, b, ref);

        double amax = 0.0;
        double bmax = 0.0;
        for (size_t i = 0; i < count; ++i) {
            amax = fmax(amax, fabs(a[i]));
            bmax = fmax(bmax, fabs(b[i]));
        }
        tol = 1e-5 * n * amax * bmax;
    } else {
        /*
         * Structured cross-K test: place exact integer contributions only at the
         * first (0), middle (n/2), and last (n-1) K coordinates with weights
         * 1, 100, and 10000 so any dropped or overwritten K-panel is caught at tol = 0.
         */
        int ks[] = {0, n / 2, n - 1};
        int weights[] = {1, 100, 10000};
        memset(a, 0, count * sizeof(*a));
        memset(b, 0, count * sizeof(*b));

        for (int panel = 0; panel < 3; ++panel) {
            int k = ks[panel];
            for (int i = 0; i < n; ++i) {
                a[(size_t)i * (size_t)n + k] = (float)((1 + i % 7) * weights[panel]);
            }
            for (int j = 0; j < n; ++j) {
                b[(size_t)k * (size_t)n + j] = (float)(1 + j % 11);
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                ref[(size_t)i * (size_t)n + j] = (double)(10101 * (1 + i % 7) * (1 + j % 11));
            }
        }
    }

    size_t bytes = count * sizeof(float);
    float *saved_a = allocate(bytes);
    float *saved_b = allocate(bytes);
    memcpy(saved_a, a, bytes);
    memcpy(saved_b, b, bytes);

    bool passed = true;
    const char *label = (pattern == THREE_K) ? "three-K" : "random";

    for (size_t impl = 0; impl < sgemm_count; ++impl) {
        if (!selected[impl]) {
            continue;
        }

        for (int run = 0; run < 2; ++run) {
            for (int g = 0; g < GUARD + offset; ++g) {
                base_c[g] = canary;
            }
            for (int g = 0; g < GUARD; ++g) {
                c[count + (size_t)g] = canary;
            }
            for (size_t i = 0; i < count; ++i) {
                c[i] = run ? -777.0f : NAN;
            }

            bool inputs_ok = !memcmp(a, saved_a, bytes) && !memcmp(b, saved_b, bytes);
            sgemm_registry[impl].fn(n, a, b, c);
            inputs_ok = inputs_ok && !memcmp(a, saved_a, bytes) && !memcmp(b, saved_b, bytes);
            if (!inputs_ok) {
                memcpy(a, saved_a, bytes);
                memcpy(b, saved_b, bytes);
            }

            double maximum = 0.0;
            for (size_t i = 0; i < count; ++i) {
                double error = fabs((double)c[i] - ref[i]);
                maximum = isfinite(error) ? fmax(maximum, error) : INFINITY;
            }

            bool guards = true;
            for (int g = 0; g < GUARD + offset; ++g) {
                guards = guards && (base_c[g] == canary);
            }
            for (int g = 0; g < GUARD; ++g) {
                guards = guards && (c[count + (size_t)g] == canary);
            }

            bool ok = (maximum <= tol) && guards && inputs_ok;
            printf("%-22s N=%4d %-7s +%dB %-5s %s max_error=%.6g tol=%.6g guard=%s inputs=%s\n",
                   sgemm_registry[impl].name, n, label, offset * (int)sizeof(float),
                   run ? "dirty" : "NaN", ok ? "PASS" : "FAIL", maximum, tol,
                   guards ? "ok" : "FAIL", inputs_ok ? "ok" : "FAIL");
            passed = passed && ok;
        }
    }

    free(saved_b);
    free(saved_a);
    free(ref);
    free(base_a);
    free(base_b);
    free(base_c);
    return passed;
}

/*
 * Spawn a clean child process to test invalid arguments.
 * A crash or an ordinary nonzero exit is not evidence of argument validation;
 * require both the exact stderr diagnostic and termination via SIGABRT.
 */
static bool rejects(const char *name, int n, int null_arg, const char *expected) {
    char dimension[16];
    char argument[8];
    snprintf(dimension, sizeof(dimension), "%d", n);
    snprintf(argument, sizeof(argument), "%d", null_arg);

    FILE *log = tmpfile();
    if (!log) {
        die("cannot create diagnostic capture");
    }

    int fd = fileno(log);
    pid_t pid = fork();
    if (pid < 0) {
        die("fork failed");
    }
    if (pid == 0) {
        if (dup2(fd, STDERR_FILENO) < 0) {
            _exit(2);
        }
        /* Re-exec instead of calling library code after fork in an OpenMP process. */
        execl("/proc/self/exe", "verify", "--probe-invalid", name, dimension, argument,
              (char *)NULL);
        _exit(2);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            die("waitpid failed");
        }
    }

    rewind(log);
    char line[128];
    bool ok = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT &&
              fgets(line, sizeof(line), log) && !strcmp(line, expected);
    fclose(log);
    return ok;
}

/* Verify N == 0 no-op contract (including NULL pointers) and invalid N/pointer abort behavior. */
static bool check_contract(struct sgemm_impl impl) {
    float a = 1.0f;
    float b = 2.0f;
    float c = 3.0f;

    impl.fn(0, &a, &b, &c);
    bool ok = (a == 1.0f) && (b == 2.0f) && (c == 3.0f);

    impl.fn(0, NULL, NULL, NULL);
    ok = ok && rejects(impl.name, -1, 0, "sgemm: invalid N=-1 (expected 0..46340)\n");
    ok = ok && rejects(impl.name, 46341, 0, "sgemm: invalid N=46341 (expected 0..46340)\n");
    ok = ok && rejects(impl.name, 1, 1, "sgemm: null matrix A for N=1\n");
    ok = ok && rejects(impl.name, 1, 2, "sgemm: null matrix B for N=1\n");
    ok = ok && rejects(impl.name, 1, 3, "sgemm: null matrix C for N=1\n");

    printf("%-22s N=0 and invalid arguments %s\n", impl.name, ok ? "PASS" : "FAIL");
    return ok;
}

static int probe_invalid(const char *name, int n, int null_arg) {
    bool valid_n_probe = (n == 1 && null_arg >= 1 && null_arg <= 3);
    bool valid_bound_probe = ((n == -1 || n == SGEMM_MAX_N + 1) && null_arg == 0);
    if (!valid_n_probe && !valid_bound_probe) {
        return 2;
    }

    if (prctl(PR_SET_DUMPABLE, 0)) {
        die("cannot disable probe core dump");
    }

    float a = 1.0f;
    float b = 2.0f;
    float c = 3.0f;
    for (size_t i = 0; i < sgemm_count; ++i) {
        if (strcmp(sgemm_registry[i].name, name)) {
            continue;
        }
        const float *pa = (null_arg == 1) ? NULL : &a;
        const float *pb = (null_arg == 2) ? NULL : &b;
        float *pc = (null_arg == 3) ? NULL : &c;
        sgemm_registry[i].fn(n, pa, pb, pc);
        return 0;
    }
    return 2;
}

struct caller {
    pthread_barrier_t *start;
    const bool *selected;
    int seed;
    bool passed;
};

/*
 * Two independent caller threads overlap calls to the same implementation.
 * Each caller squares its own rank-1 matrix (testing A == B aliasing and TLS isolation).
 */
static void *concurrent_caller(void *arg) {
    struct caller *job = arg;
    const int n = 193;
    size_t count = (size_t)n * (size_t)n;

    float *input = allocate(count * sizeof(*input));
    float *c = allocate(count * sizeof(*c));
    float *saved = allocate(count * sizeof(*saved));

    int factor = 0;
    for (int i = 0; i < n; ++i) {
        factor += (job->seed + i % 5) * (1 + i % 7);
        for (int j = 0; j < n; ++j) {
            saved[(size_t)i * (size_t)n + j] = (float)((job->seed + i % 5) * (1 + j % 7));
        }
    }

    job->passed = true;
    for (size_t impl = 0; impl < sgemm_count; ++impl) {
        if (!job->selected[impl]) {
            continue;
        }

        memcpy(input, saved, count * sizeof(*input));
        for (size_t j = 0; j < count; ++j) {
            c[j] = NAN;
        }

        int rc = pthread_barrier_wait(job->start);
        if (rc && rc != PTHREAD_BARRIER_SERIAL_THREAD) {
            die("caller barrier failed");
        }

        sgemm_registry[impl].fn(n, input, input, c);

        bool ok = !memcmp(input, saved, count * sizeof(*input));
        for (size_t j = 0; j < count; ++j) {
            ok = ok && (c[j] == (float)factor * saved[j]);
        }
        if (!ok) {
            fprintf(stderr, "%s concurrent caller %d failed\n",
                    sgemm_registry[impl].name, job->seed);
        }
        job->passed = job->passed && ok;
    }

    free(saved);
    free(c);
    free(input);
    return NULL;
}

static bool check_concurrent(const bool *selected) {
    pthread_barrier_t start;
    if (pthread_barrier_init(&start, NULL, 2)) {
        die("cannot create caller barrier");
    }

    struct caller jobs[] = {
        {&start, selected, 1, false},
        {&start, selected, 2, false}
    };

    pthread_t other;
    if (pthread_create(&other, NULL, concurrent_caller, &jobs[0])) {
        die("cannot create caller");
    }
    concurrent_caller(&jobs[1]);
    if (pthread_join(other, NULL)) {
        die("cannot join caller");
    }

    pthread_barrier_destroy(&start);
    bool ok = jobs[0].passed && jobs[1].passed;
    printf("concurrent callers N=193 shared read-only A=B %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* ---------- Extended rectangular, strided, epilogue & prepack verification ---------- */

static void reference_ex(int m, int n, int k,
                         const float *a, int lda,
                         const float *b, int ldb,
                         const float *c_init, int ldc,
                         const struct sgemm_epilogue *ep,
                         double *ref) {
    double alpha = ep ? (double)ep->alpha : 1.0;
    double beta = ep ? (double)ep->beta : 0.0;
    enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE;
    const float *bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = ep && (ep->act == SGEMM_ACT_RELU);

    for (int i = 0; i < m; ++i) {
        double rb = (bmode == SGEMM_BIAS_PER_ROW) ? (double)bias[i] : 0.0;
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            if (alpha != 0.0) {
                for (int p = 0; p < k; ++p) {
                    acc += (double)a[(size_t)i * (size_t)lda + p] *
                           (double)b[(size_t)p * (size_t)ldb + j];
                }
            }
            double v = alpha * acc;
            if (beta != 0.0) {
                v += beta * (double)c_init[(size_t)i * (size_t)ldc + j];
            }
            if (bmode == SGEMM_BIAS_PER_COL) {
                v += (double)bias[j];
            } else if (bmode == SGEMM_BIAS_PER_ROW) {
                v += rb;
            }
            if (relu && !(v > 0.0)) {
                v = 0.0;
            }
            ref[(size_t)i * (size_t)n + j] = v;
        }
    }
}

static bool check_rect_case(const char *impl_name, sgemm_ex_fn fn,
                            const struct sgemm_packed_b *prepacked_b,
                            int m, int n, int k, int pad_a, int pad_b, int pad_c,
                            int offset, const struct sgemm_epilogue *ep_tmpl,
                            const char *tag) {
    int lda = (k > 0 ? k : 1) + pad_a;
    int ldb = n + pad_b;
    int ldc = n + pad_c;

    size_t a_elems = (k > 0) ? ((size_t)m * (size_t)lda) : 1u;
    size_t b_elems = (k > 0) ? ((size_t)k * (size_t)ldb) : 1u;
    size_t c_elems = (size_t)m * (size_t)ldc;
    size_t bias_len = (size_t)(m > n ? m : n) + 4u;

    float *base_a = allocate((a_elems + (size_t)offset) * sizeof(float));
    float *base_b = allocate((b_elems + (size_t)offset) * sizeof(float));
    float *base_c = allocate((c_elems + 2u * GUARD + (size_t)offset) * sizeof(float));
    float *c_init = allocate(c_elems * sizeof(float));
    float *bias_vec = allocate(bias_len * sizeof(float));
    double *ref = allocate((size_t)m * (size_t)n * sizeof(*ref));

    float *a = base_a + offset;
    float *b = base_b + offset;
    float *c = base_c + GUARD + offset;

    fill_rect_inputs(a, a_elems, b, b_elems, bias_vec, bias_len);
    uint32_t c_seed = 777u;
    for (size_t i = 0; i < c_elems; ++i) {
        c_seed = 1664525u * c_seed + 1013904223u;
        c_init[i] = (float)(c_seed >> 8) * 0x1p-23f - 1.0f;
    }

    struct sgemm_epilogue ep_local;
    const struct sgemm_epilogue *ep = NULL;
    if (ep_tmpl) {
        ep_local = *ep_tmpl;
        if (ep_local.bias_mode != SGEMM_BIAS_NONE) {
            ep_local.bias = bias_vec;
        }
        ep = &ep_local;
    }

    reference_ex(m, n, k, a, lda, b, ldb, c_init, ldc, ep, ref);

    double tol = 1e-5 * (double)(k > 0 ? k : 1) + 1e-5;
    if (ep) {
        tol = 2e-5 * (double)(k > 0 ? k : 1) * (fabs((double)ep->alpha) + 1.0) + 2e-5;
    }

    bool beta_nonzero = ep && (ep->beta != 0.0f);
    for (int g = 0; g < GUARD + offset; ++g) {
        base_c[g] = canary;
    }
    for (int g = 0; g < GUARD; ++g) {
        c[c_elems + (size_t)g] = canary;
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            c[(size_t)i * (size_t)ldc + j] = beta_nonzero
                ? c_init[(size_t)i * (size_t)ldc + j]
                : NAN;
        }
        for (int j = n; j < ldc; ++j) {
            c[(size_t)i * (size_t)ldc + j] = canary;
        }
    }

    if (prepacked_b) {
        sgemm_compute_prepacked(m, n, k, a, lda, prepacked_b, c, ldc, ep);
    } else {
        fn(m, n, k, a, lda, b, ldb, c, ldc, ep);
    }

    double maximum = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double err = fabs((double)c[(size_t)i * (size_t)ldc + j] -
                              ref[(size_t)i * (size_t)n + j]);
            maximum = isfinite(err) ? fmax(maximum, err) : INFINITY;
        }
    }

    bool guards = true;
    for (int g = 0; g < GUARD + offset; ++g) {
        guards = guards && (base_c[g] == canary);
    }
    for (int g = 0; g < GUARD; ++g) {
        guards = guards && (c[c_elems + (size_t)g] == canary);
    }
    for (int i = 0; i < m; ++i) {
        for (int j = n; j < ldc; ++j) {
            guards = guards && (c[(size_t)i * (size_t)ldc + j] == canary);
        }
    }

    bool ok = (maximum <= tol) && guards;
    if (!ok) {
        printf("%-22s %dx%dx%d (%s) FAIL max_error=%.6g tol=%.6g guard=%s\n",
               impl_name, m, n, k, tag, maximum, tol, guards ? "ok" : "FAIL");
    }

    free(ref);
    free(bias_vec);
    free(c_init);
    free(base_c);
    free(base_b);
    free(base_a);
    return ok;
}

struct prepack_job {
    pthread_barrier_t *bar;
    const struct sgemm_packed_b *pb;
    const float *b_orig;
    int ldb;
    int n;
    int k;
    int m;
    bool ok;
};

static void *prepack_concurrent_worker(void *arg) {
    struct prepack_job *job = arg;
    int lda = job->k + 3;
    int ldc = job->n + 5;
    size_t a_cnt = (size_t)job->m * (size_t)lda;
    size_t c_cnt = (size_t)job->m * (size_t)ldc;
    float *a = allocate(a_cnt * sizeof(float));
    float *c = allocate(c_cnt * sizeof(float));
    float *bias = allocate((size_t)job->n * sizeof(float));
    double *ref = allocate((size_t)job->m * (size_t)job->n * sizeof(double));

    uint32_t st = (uint32_t)(1000 + job->m * 37);
    for (size_t i = 0; i < a_cnt; ++i) {
        st = 1664525u * st + 1013904223u;
        a[i] = (float)(st >> 8) * 0x1p-23f - 1.0f;
    }
    for (int j = 0; j < job->n; ++j) {
        st = 1664525u * st + 1013904223u;
        bias[j] = 0.25f * ((float)(st >> 8) * 0x1p-23f - 1.0f);
    }
    for (size_t i = 0; i < c_cnt; ++i) {
        c[i] = NAN;
    }

    struct sgemm_epilogue ep = {
        .alpha = 1.0f,
        .beta = 0.0f,
        .bias = bias,
        .bias_mode = SGEMM_BIAS_PER_COL,
        .act = SGEMM_ACT_RELU
    };
    reference_ex(job->m, job->n, job->k, a, lda, job->b_orig, job->ldb, c, ldc, &ep, ref);

    int rc = pthread_barrier_wait(job->bar);
    if (rc && rc != PTHREAD_BARRIER_SERIAL_THREAD) {
        die("prepack barrier failed");
    }
    sgemm_compute_prepacked(job->m, job->n, job->k, a, lda, job->pb, c, ldc, &ep);

    double tol = 2e-5 * (double)job->k + 2e-5;
    bool ok = true;
    for (int i = 0; i < job->m; ++i) {
        for (int j = 0; j < job->n; ++j) {
            double err = fabs((double)c[(size_t)i * (size_t)ldc + j] -
                              ref[(size_t)i * (size_t)job->n + j]);
            if (!isfinite(err) || err > tol) {
                ok = false;
            }
        }
    }
    job->ok = ok;
    free(ref);
    free(bias);
    free(c);
    free(a);
    return NULL;
}

static bool check_extended_suite(const bool *selected) {
    static const int shapes[][3] = {
        {1, 1, 1},       {3, 7, 15},      {6, 31, 65},     {7, 33, 129},
        {1, 257, 1029},  {4, 513, 2053},  {8, 1025, 1541}, {16, 513, 2049},
        {31, 257, 1025}, {17, 1025, 1029}, {31, 1025, 2051},
        {257, 1, 513},   {193, 15, 769},   {129, 31, 513},
        {65, 1025, 257}
    };
    static const float ab_pairs[][2] = {
        {1.0f, 0.0f},
        {-1.25f, 0.0f},
        {1.0f, 1.0f},
        {0.5f, -0.25f}
    };
    static const enum sgemm_bias_mode bmodes[] = {
        SGEMM_BIAS_NONE,
        SGEMM_BIAS_PER_COL,
        SGEMM_BIAS_PER_ROW
    };
    static const enum sgemm_act acts[] = {
        SGEMM_ACT_NONE,
        SGEMM_ACT_RELU
    };

    bool all_ok = true;

    for (size_t impl = 0; impl < sgemm_count; ++impl) {
        if (!selected[impl]) {
            continue;
        }
        const char *name = sgemm_registry[impl].name;
        sgemm_ex_fn ex_fn = sgemm_find_ex(name);
        if (!ex_fn) {
            continue;
        }

        bool impl_ok = true;

        /* 1. Zero-dimension & alpha=0 contract */
        ex_fn(0, 17, 33, NULL, 0, NULL, 0, NULL, 0, NULL);
        ex_fn(17, 0, 33, NULL, 0, NULL, 0, NULL, 0, NULL);
        {
            struct sgemm_epilogue ep0 = {1.0f, 0.0f, NULL, SGEMM_BIAS_PER_COL, SGEMM_ACT_RELU};
            impl_ok = impl_ok && check_rect_case(name, ex_fn, NULL, 9, 19, 0, 0, 0, 3, 0,
                                                 &ep0, "K=0_bias_relu");
            struct sgemm_epilogue ep_a0 = {0.0f, -0.5f, NULL, SGEMM_BIAS_PER_ROW, SGEMM_ACT_RELU};
            impl_ok = impl_ok && check_rect_case(name, ex_fn, NULL, 9, 19, 17, 2, 3, 4, 0,
                                                 &ep_a0, "alpha=0_beta_bias_relu");
        }

        /* 2. Rectangular & strided + unaligned battery */
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
            int m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
            impl_ok = impl_ok && check_rect_case(name, ex_fn, NULL, m, n, k, 0, 0, 0, 0,
                                                 NULL, "compact");
            impl_ok = impl_ok && check_rect_case(name, ex_fn, NULL, m, n, k, 7, 13, 5, 1,
                                                 NULL, "strided+4B");
        }

        /* 3. Epilogue fusion combinatorial matrix (single-pc K=129 & multi-pc K=1541) */
        for (size_t p = 0; p < sizeof(ab_pairs) / sizeof(ab_pairs[0]); ++p) {
            for (size_t bm = 0; bm < sizeof(bmodes) / sizeof(bmodes[0]); ++bm) {
                for (size_t ac = 0; ac < sizeof(acts) / sizeof(acts[0]); ++ac) {
                    struct sgemm_epilogue ep = {
                        .alpha = ab_pairs[p][0],
                        .beta = ab_pairs[p][1],
                        .bias = NULL,
                        .bias_mode = bmodes[bm],
                        .act = acts[ac]
                    };
                    impl_ok = impl_ok && check_rect_case(name, ex_fn, NULL, 33, 65, 129,
                                                         7, 13, 5, 0, &ep, "epi_single_pc");
                    impl_ok = impl_ok && check_rect_case(name, ex_fn, NULL, 37, 67, 1541,
                                                         5, 11, 3, 1, &ep, "epi_multi_pc");
                }
            }
        }

        /* 3b. Multi-KC extreme finite cancellation (+/-2^127) with alpha != 1 across beta=0 and beta=1 */
        if (strcmp(name, "openblas") != 0 && strcmp(name, "openblas_avx2") != 0) {
            const int ck = 2049;
            float *ca = allocate((size_t)ck * sizeof(float));
            float *cb = allocate((size_t)ck * sizeof(float));
            memset(ca, 0, (size_t)ck * sizeof(float));
            for (int i = 0; i < ck; ++i) { cb[i] = 1.0f; }
            ca[0] = ldexpf(1.0f, 127);
            ca[ck - 1] = -ldexpf(1.0f, 127);
            float cc = NAN;
            struct sgemm_epilogue cep = {2.0f, 0.0f, NULL, SGEMM_BIAS_NONE, SGEMM_ACT_NONE};
            ex_fn(1, 1, ck, ca, ck, cb, 1, &cc, 1, &cep);
            if (isnan(cc) || cc != 0.0f) {
                printf("%-22s multi-KC +/-2^127 beta=0 cancellation FAIL got=%g\n", name, (double)cc);
                impl_ok = false;
            }
            free(cb);
            free(ca);

            /* Cross-K-chunk cancellation with alpha=2.0f, beta=1.0f (and ReLU):
             *   2 * (2^127 - 2^127) + 1 * 1 = 1.0f across v14 wide-N (kc_eff=256),
             *   v14 general (jc,pc,ic), and v15..v18 multi-core 2D paths (kc=512). */
            static const struct { int m, n, k, q; } beta_cases[] = {
                {16, 261, 513, 255},
                {16, 261, 513, 256},
                {16, 261, 513, 512},
                {65, 161, 513, 512},
                {195, 65, 513, 512}
            };
            for (size_t ci = 0; ci < sizeof(beta_cases) / sizeof(beta_cases[0]); ++ci) {
                int bm = beta_cases[ci].m, bn = beta_cases[ci].n;
                int bk = beta_cases[ci].k, bq = beta_cases[ci].q;
                int blda = bk + 3, bldb = bn + 5, bldc = bn + 7;
                float *ba = allocate((size_t)bm * (size_t)blda * sizeof(float));
                float *bb = allocate((size_t)bk * (size_t)bldb * sizeof(float));
                float *bc = allocate((size_t)bm * (size_t)bldc * sizeof(float));
                memset(ba, 0, (size_t)bm * (size_t)blda * sizeof(float));
                for (int r = 0; r < bm; ++r) {
                    ba[(size_t)r * (size_t)blda + 0]  = ldexpf(1.0f, 127);
                    ba[(size_t)r * (size_t)blda + bq] = -ldexpf(1.0f, 127);
                }
                for (size_t idx = 0; idx < (size_t)bk * (size_t)bldb; ++idx) { bb[idx] = 1.0f; }
                for (int act_i = 0; act_i < 2; ++act_i) {
                    for (size_t idx = 0; idx < (size_t)bm * (size_t)bldc; ++idx) { bc[idx] = 1.0f; }
                    struct sgemm_epilogue bep = {
                        2.0f, 1.0f, NULL, SGEMM_BIAS_NONE,
                        act_i ? SGEMM_ACT_RELU : SGEMM_ACT_NONE
                    };
                    ex_fn(bm, bn, bk, ba, blda, bb, bldb, bc, bldc, &bep);
                    for (int r = 0; r < bm; ++r) {
                        for (int col = 0; col < bn; ++col) {
                            float got = bc[(size_t)r * (size_t)bldc + col];
                            if (!isfinite(got) || got != 1.0f) {
                                printf("%-22s multi-KC +/-2^127 beta=1 (%dx%dx%d q=%d act=%d) FAIL got=%g\n",
                                       name, bm, bn, bk, bq, act_i, (double)got);
                                impl_ok = false;
                                r = bm;
                                break;
                            }
                        }
                    }
                }
                free(bc);
                free(bb);
                free(ba);
            }
        }

        printf("%-22s sgemm_ex rectangular + strided + epilogue suite %s\n",
               name, impl_ok ? "PASS" : "FAIL");
        all_ok = all_ok && impl_ok;

        /* 4. Pre-packed B & +nont verification for omp_prepack_nt */
        if (!strcmp(name, "omp_prepack_nt")) {
            bool pp_ok = true;
            const int pk = 1029, pn = 547, pldb = pn + 11;
            float *pb_src = allocate((size_t)pk * (size_t)pldb * sizeof(float));
            fill_rect_inputs(pb_src, (size_t)pk * (size_t)pldb, pb_src, 0, NULL, 0);

            struct sgemm_packed_b *pb = sgemm_prepack_b(pk, pn, pb_src, pldb, sgemm_get_num_threads());
            if (!pb) {
                printf("%-22s sgemm_prepack_b returned NULL FAIL\n", name);
                pp_ok = false;
            } else {
                static const int p_ms[] = {1, 7, 33, 129};
                for (size_t mi = 0; mi < sizeof(p_ms) / sizeof(p_ms[0]); ++mi) {
                    int pm = p_ms[mi];
                    size_t a_cnt = (size_t)pm * (size_t)(pk + 5);
                    size_t c_cnt = (size_t)pm * (size_t)(pn + 7);
                    float *pa = allocate(a_cnt * sizeof(float));
                    float *pc = allocate(c_cnt * sizeof(float));
                    float *pbias = allocate((size_t)pn * sizeof(float));
                    double *pref = allocate((size_t)pm * (size_t)pn * sizeof(double));
                    fill_rect_inputs(pa, a_cnt, pa, 0, pbias, (size_t)pn);
                    for (size_t ci = 0; ci < c_cnt; ++ci) {
                        pc[ci] = NAN;
                    }
                    struct sgemm_epilogue pep = {1.0f, 0.0f, pbias, SGEMM_BIAS_PER_COL, SGEMM_ACT_RELU};
                    reference_ex(pm, pn, pk, pa, pk + 5, pb_src, pldb, pc, pn + 7, &pep, pref);
                    sgemm_compute_prepacked(pm, pn, pk, pa, pk + 5, pb, pc, pn + 7, &pep);
                    double tol = 2e-5 * (double)pk + 2e-5;
                    for (int r = 0; r < pm; ++r) {
                        for (int col = 0; col < pn; ++col) {
                            double err = fabs((double)pc[(size_t)r * (size_t)(pn + 7) + col] -
                                              pref[(size_t)r * (size_t)pn + col]);
                            if (!isfinite(err) || err > tol) {
                                pp_ok = false;
                            }
                        }
                    }
                    free(pref);
                    free(pbias);
                    free(pc);
                    free(pa);
                }

                pthread_barrier_t pbar;
                if (pthread_barrier_init(&pbar, NULL, 2)) {
                    die("cannot init prepack barrier");
                }
                struct prepack_job jobs[2] = {
                    {&pbar, pb, pb_src, pldb, pn, pk, 17, false},
                    {&pbar, pb, pb_src, pldb, pn, pk, 65, false}
                };
                pthread_t th;
                if (pthread_create(&th, NULL, prepack_concurrent_worker, &jobs[0])) {
                    die("cannot spawn prepack thread");
                }
                prepack_concurrent_worker(&jobs[1]);
                if (pthread_join(th, NULL)) {
                    die("cannot join prepack thread");
                }
                pthread_barrier_destroy(&pbar);
                pp_ok = pp_ok && jobs[0].ok && jobs[1].ok;

                sgemm_free_packed_b(pb);
            }
            free(pb_src);

            /* 4b. Wide-N deep-K prepacked skinny-M L2-chunked path (`kb_step < num_pc`) */
            {
                const int pk2 = 3075, pn2 = 1029, pldb2 = pn2 + 7;
                float *pb2_src = allocate((size_t)pk2 * (size_t)pldb2 * sizeof(float));
                fill_rect_inputs(pb2_src, (size_t)pk2 * (size_t)pldb2, pb2_src, 0, NULL, 0);
                struct sgemm_packed_b *pb2 = sgemm_prepack_b(pk2, pn2, pb2_src, pldb2,
                                                             sgemm_get_num_threads());
                if (!pb2) {
                    pp_ok = false;
                } else {
                    static const int skinny_ms[] = {8, 17, 31};
                    for (size_t mi = 0; mi < sizeof(skinny_ms) / sizeof(skinny_ms[0]); ++mi) {
                        int pm = skinny_ms[mi];
                        int plda2 = pk2 + 5, pldc2 = pn2 + 9;
                        size_t a_cnt = (size_t)pm * (size_t)plda2;
                        size_t c_cnt = (size_t)pm * (size_t)pldc2;
                        float *pa = allocate(a_cnt * sizeof(float));
                        float *pc = allocate(c_cnt * sizeof(float));
                        float *pc_init = allocate(c_cnt * sizeof(float));
                        float *pbias = allocate((size_t)(pm > pn2 ? pm : pn2) * sizeof(float));
                        double *pref = allocate((size_t)pm * (size_t)pn2 * sizeof(double));
                        fill_rect_inputs(pa, a_cnt, pc_init, c_cnt, pbias,
                                         (size_t)(pm > pn2 ? pm : pn2));
                        struct sgemm_epilogue eps[2] = {
                            {1.0f, 0.0f, pbias, SGEMM_BIAS_PER_COL, SGEMM_ACT_RELU},
                            {0.75f, -0.5f, pbias, SGEMM_BIAS_PER_ROW, SGEMM_ACT_RELU}
                        };
                        for (int ei = 0; ei < 2; ++ei) {
                            for (size_t ci = 0; ci < c_cnt; ++ci) {
                                pc[ci] = (eps[ei].beta != 0.0f) ? pc_init[ci] : NAN;
                            }
                            reference_ex(pm, pn2, pk2, pa, plda2, pb2_src, pldb2,
                                         pc_init, pldc2, &eps[ei], pref);
                            sgemm_compute_prepacked(pm, pn2, pk2, pa, plda2, pb2,
                                                    pc, pldc2, &eps[ei]);
                            double tol = 2e-5 * (double)pk2 + 2e-5;
                            for (int r = 0; r < pm; ++r) {
                                for (int col = 0; col < pn2; ++col) {
                                    double err = fabs((double)pc[(size_t)r * (size_t)pldc2 + col] -
                                                      pref[(size_t)r * (size_t)pn2 + col]);
                                    if (!isfinite(err) || err > tol) {
                                        pp_ok = false;
                                    }
                                }
                            }
                        }
                        free(pref);
                        free(pbias);
                        free(pc_init);
                        free(pc);
                        free(pa);
                    }
                    sgemm_free_packed_b(pb2);
                }
                free(pb2_src);
            }

            /* 4c. Pre-packed +/-2^127 cross-batch cancellation with alpha=2.0f, beta=1.0f
             *     across both skinny-M (M=16, q=2559/2560) and general multi-batch (M=65, K=9217). */
            {
                static const struct { int m, n, k, q; } pp_cancel[] = {
                    {16, 1024, 3072, 2559},
                    {16, 1024, 3072, 2560},
                    {65, 515,  9217, 9216}
                };
                for (size_t ci = 0; ci < sizeof(pp_cancel) / sizeof(pp_cancel[0]); ++ci) {
                    int pm = pp_cancel[ci].m, pn3 = pp_cancel[ci].n;
                    int pk3 = pp_cancel[ci].k, pq = pp_cancel[ci].q;
                    float *pb3_src = allocate((size_t)pk3 * (size_t)pn3 * sizeof(float));
                    for (size_t idx = 0; idx < (size_t)pk3 * (size_t)pn3; ++idx) { pb3_src[idx] = 1.0f; }
                    struct sgemm_packed_b *pb3 = sgemm_prepack_b(pk3, pn3, pb3_src, pn3,
                                                                 sgemm_get_num_threads());
                    if (!pb3) {
                        pp_ok = false;
                    } else {
                        float *pa3 = allocate((size_t)pm * (size_t)pk3 * sizeof(float));
                        float *pc3 = allocate((size_t)pm * (size_t)pn3 * sizeof(float));
                        memset(pa3, 0, (size_t)pm * (size_t)pk3 * sizeof(float));
                        for (int r = 0; r < pm; ++r) {
                            pa3[(size_t)r * (size_t)pk3 + 0]  = ldexpf(1.0f, 127);
                            pa3[(size_t)r * (size_t)pk3 + pq] = -ldexpf(1.0f, 127);
                        }
                        for (int act_i = 0; act_i < 2; ++act_i) {
                            for (size_t idx = 0; idx < (size_t)pm * (size_t)pn3; ++idx) { pc3[idx] = 1.0f; }
                            struct sgemm_epilogue ep3 = {
                                2.0f, 1.0f, NULL, SGEMM_BIAS_NONE,
                                act_i ? SGEMM_ACT_RELU : SGEMM_ACT_NONE
                            };
                            sgemm_compute_prepacked(pm, pn3, pk3, pa3, pk3, pb3, pc3, pn3, &ep3);
                            for (size_t idx = 0; idx < (size_t)pm * (size_t)pn3; ++idx) {
                                if (!isfinite(pc3[idx]) || pc3[idx] != 1.0f) {
                                    printf("%-22s prepack +/-2^127 beta=1 (%dx%dx%d q=%d act=%d) FAIL got=%g\n",
                                           name, pm, pn3, pk3, pq, act_i, (double)pc3[idx]);
                                    pp_ok = false;
                                    break;
                                }
                            }
                        }
                        free(pc3);
                        free(pa3);
                        sgemm_free_packed_b(pb3);
                    }
                    free(pb3_src);
                }
            }

            sgemm_ex_fn nont_fn = sgemm_find_ex("omp_prepack_nt+nont");
            if (nont_fn) {
                pp_ok = pp_ok && check_rect_case("omp_prepack_nt+nont", nont_fn, NULL,
                                                 65, 129, 513, 3, 5, 7, 0, NULL, "nont");
            }
            printf("%-22s prepack_b reuse + concurrent + nont suite %s\n",
                   name, pp_ok ? "PASS" : "FAIL");
            all_ok = all_ok && pp_ok;
        }
    }

    return all_ok;
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "--probe-invalid")) {
        int probe_n = parse_int(argv[3], INT_MIN, INT_MAX);
        int probe_arg = parse_int(argv[4], 0, 3);
        return probe_invalid(argv[2], probe_n, probe_arg);
    }

    const char *names = "all";
    const char *dimensions = default_sizes;
    int threads = 1;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--impl") && i + 1 < argc) {
            names = argv[++i];
        } else if (!strcmp(argv[i], "--sizes") && i + 1 < argc) {
            dimensions = argv[++i];
        } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
            threads = parse_int(argv[++i], 1, INT_MAX);
        } else {
            die("usage: verify [--impl all|name,...] [--sizes N,...] [--threads T]");
        }
    }

    bool *selected = select_impls(names);
    configure_threads(threads, selected);

    size_t count = 0;
    int *sizes = parse_sizes(dimensions, &count);
    bool passed = true;

    for (size_t i = 0; i < sgemm_count; ++i) {
        if (selected[i]) {
            passed = passed && check_contract(sgemm_registry[i]);
        }
    }

    for (size_t s = 0; s < count; ++s) {
        int n = sizes[s];
        passed = passed && check_case(n, 0, RANDOM_INPUT, selected);

        bool run_unaligned = (n == 1 || n == 7 || n == 31 || n == 65 || n == 193 || n == 385);
        if (run_unaligned) {
            passed = passed && check_case(n, 1, RANDOM_INPUT, selected);
        }
        if (n == 193) {
            passed = passed && check_concurrent(selected);
        }
        if (n == 513 || n == 769) {
            passed = passed && check_case(n, 0, THREE_K, selected);
            if (n == 513) {
                passed = passed && check_case(n, 1, THREE_K, selected);
            }
        }
    }

    free(sizes);
    passed = passed && check_extended_suite(selected);
    free(selected);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
