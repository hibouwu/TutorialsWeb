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
    free(selected);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
