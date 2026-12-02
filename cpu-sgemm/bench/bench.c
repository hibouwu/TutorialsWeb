#define _GNU_SOURCE
#include "common.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

struct stats {
    double mean;
    double deviation;
    double median;
    int kept_reps;
};

static int compare_times(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Trim the fastest and slowest floor(reps / 10) samples, then compute summary statistics. */
static struct stats summarize(double *times, int reps) {
    qsort(times, (size_t)reps, sizeof(*times), compare_times);
    int trim = reps / 10;
    int count = reps - 2 * trim;
    double *kept = times + trim;

    struct stats s = {.kept_reps = count};
    for (int i = 0; i < count; ++i) {
        s.mean += kept[i];
    }
    s.mean /= count;

    for (int i = 0; i < count; ++i) {
        double diff = kept[i] - s.mean;
        s.deviation += diff * diff;
    }
    s.deviation = sqrt(s.deviation / count);
    s.median = (kept[count / 2] + kept[(count - 1) / 2]) / 2.0;
    return s;
}

static volatile double checksum_sink;

/* Accumulate C outside timed intervals to prevent dead-code elimination. */
static void checksum(struct inputs m) {
    double sum = 0.0;
    for (size_t j = 0; j < m.count; ++j) {
        sum += m.c[j];
    }
    checksum_sink += sum;
}

static int measure(struct sgemm_impl impl, int n, int warmup, int reps,
                   double limit, double *times) {
    struct inputs m = make_inputs(n);

    for (int i = 0; i < warmup; ++i) {
        impl.fn(n, m.a, m.b, m.c);
        checksum(m);
    }

    double elapsed = 0.0;
    int count = 0;
    while (count < reps && elapsed < limit) {
        double start = now();
        impl.fn(n, m.a, m.b, m.c);
        times[count] = now() - start;
        elapsed += times[count++];
        checksum(m);
    }

    free_inputs(m);
    return count;
}

/* Open CSV in append mode and verify any existing header matches the current schema. */
static FILE *open_csv(const char *path) {
    FILE *f = fopen(path, "a+");
    if (!f || fseek(f, 0, SEEK_END)) {
        die("cannot open CSV for append");
    }

    long length = ftell(f);
    if (length < 0) {
        die("cannot determine CSV size");
    }

    const char *header =
        "impl,N,threads,affinity,params,warmup,reps,kept_reps,"
        "mean_s,std_s,median_s,gflops,timestamp,hostname,cpu_model\n";

    if (!length) {
        fputs(header, f);
    } else {
        char existing[256];
        rewind(f);
        if (!fgets(existing, sizeof(existing), f) || strcmp(existing, header)) {
            die("CSV schema differs; choose a fresh CSV path");
        }
        if (fseek(f, 0, SEEK_END)) {
            die("cannot append CSV");
        }
    }
    return f;
}

static void csv_field(FILE *f, const char *value) {
    fputc('"', f);
    for (; *value; ++value) {
        if (*value == '"') {
            fputc('"', f);
        }
        fputc(*value, f);
    }
    fputc('"', f);
}

/*
 * Query CPU affinity mask (either the calling process or the union of active
 * OpenMP workers) and format it as a compact range string such as "0-7".
 * Linux can expose more CPUs than fit in a fixed cpu_set_t, so grow dynamically.
 */
static char *current_affinity(int omp_workers) {
    int bits = CPU_SETSIZE;
    cpu_set_t *mask = NULL;
    size_t bytes = 0;

    for (;;) {
        bytes = CPU_ALLOC_SIZE(bits);
        mask = CPU_ALLOC(bits);
        if (!mask) {
            die("cannot allocate CPU mask");
        }
        CPU_ZERO_S(bytes, mask);

        int rc = omp_workers ? sgemm_omp_worker_affinity(mask, bytes)
                             : sched_getaffinity(0, bytes, mask);
        if (!rc) {
            break;
        }
        int err = errno;
        CPU_FREE(mask);
        if (omp_workers || err != EINVAL || bits > INT_MAX / 2) {
            die("sched_getaffinity failed");
        }
        bits *= 2;
    }

    size_t capacity = (size_t)bits * 12 + 1;
    char *list = allocate(capacity);
    size_t used = 0;

    for (int first = 0; first < bits; ++first) {
        if (!CPU_ISSET_S(first, bytes, mask)) {
            continue;
        }
        int last = first;
        while (last + 1 < bits && CPU_ISSET_S(last + 1, bytes, mask)) {
            ++last;
        }
        used += (size_t)snprintf(list + used, capacity - used, "%s%d", used ? "," : "", first);
        if (last > first) {
            used += (size_t)snprintf(list + used, capacity - used, "-%d", last);
        }
        first = last;
    }

    CPU_FREE(mask);
    if (!used) {
        die("empty CPU affinity mask");
    }
    return list;
}

static void cpu_model(char *model, size_t capacity) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) {
        return;
    }

    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "model name", 10)) {
            continue;
        }
        char *value = strchr(line, ':');
        if (!value) {
            continue;
        }
        ++value;
        value += strspn(value, " \t");
        value[strcspn(value, "\r\n")] = '\0';
        snprintf(model, capacity, "%s", value);
        break;
    }
    fclose(f);
}

int main(int argc, char **argv) {
    const char *names = "all";
    const char *dimensions = "64,128,256,512,1024,2048";
    const char *path = NULL;
    int warmup = 5;
    int reps = 20;
    int threads = 1;
    double limit = INFINITY;

    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--list")) {
            list_impls();
            return 0;
        }
        if (++i == argc) {
            die("missing option value");
        }
        const char *value = argv[i];
        if (!strcmp(key, "--impl")) {
            names = value;
        } else if (!strcmp(key, "--sizes")) {
            dimensions = value;
        } else if (!strcmp(key, "--csv")) {
            path = value;
        } else if (!strcmp(key, "--threads")) {
            threads = parse_int(value, 1, INT_MAX);
        } else if (!strcmp(key, "--warmup")) {
            warmup = parse_int(value, 0, INT_MAX);
        } else if (!strcmp(key, "--reps")) {
            reps = parse_int(value, 1, INT_MAX);
        } else if (!strcmp(key, "--max-seconds")) {
            char *end = NULL;
            limit = strtod(value, &end);
            if (*end || !isfinite(limit) || limit <= 0.0) {
                die("invalid time limit");
            }
        } else {
            die("unknown option");
        }
    }

    bool *selected = select_impls(names);
    configure_threads(threads, selected);

    char *proc_affinity = current_affinity(0);
    char *worker_affinity = (threads > 1) ? current_affinity(1) : proc_affinity;
    int blas_mode = sgemm_openblas_parallel_mode();

    size_t count = 0;
    int *sizes = parse_sizes(dimensions, &count);
    double *times = allocate((size_t)reps * sizeof(*times));
    FILE *csv = path ? open_csv(path) : NULL;

    char host[256] = "unknown";
    char model[512] = "unknown";
    if (gethostname(host, sizeof(host))) {
        strcpy(host, "unknown");
    }
    cpu_model(model, sizeof(model));

    printf("%-22s %7s %12s %-18s %6s %6s %6s %9s %12s %12s %12s %10s\n",
           "impl", "threads", "affinity", "params", "N", "warmup", "reps",
           "kept_reps", "mean_s", "std_s", "median_s", "GFLOPS");

    for (size_t i = 0; i < sgemm_count; ++i) {
        if (!selected[i]) {
            continue;
        }

        struct sgemm_impl impl = sgemm_registry[i];
        bool is_omp = !strncmp(impl.name, "omp_", 4);
        bool is_blas = !strcmp(impl.name, "openblas");

        int impl_threads = (is_omp || is_blas) ? threads : 1;
        bool uses_omp_workers = (is_omp || (is_blas && blas_mode == 2)) && (impl_threads > 1);
        const char *impl_affinity = uses_omp_workers ? worker_affinity : proc_affinity;
        const char *params = sgemm_impl_params(impl.name);

        for (size_t k = 0; k < count; ++k) {
            int n = sizes[k];
            int actual = measure(impl, n, warmup, reps, limit, times);
            struct stats s = summarize(times, actual);
            double flops = 2.0 * (double)n * (double)n * (double)n;
            double rate = flops / (s.mean * 1e9);

            printf("%-22s %7d %12s %-18s %6d %6d %6d %9d %12.6g %12.6g %12.6g %10.4f\n",
                   impl.name, impl_threads, impl_affinity, params, n, warmup, actual,
                   s.kept_reps, s.mean, s.deviation, s.median, rate);

            if (csv) {
                char stamp[32];
                time_t wall = time(NULL);
                struct tm utc;
                if (!gmtime_r(&wall, &utc) ||
                    !strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &utc)) {
                    die("cannot format timestamp");
                }
                csv_field(csv, impl.name);
                fprintf(csv, ",%d,%d,", n, impl_threads);
                csv_field(csv, impl_affinity);
                fputc(',', csv);
                csv_field(csv, params);
                fprintf(csv, ",%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%s,",
                        warmup, actual, s.kept_reps, s.mean, s.deviation, s.median, rate, stamp);
                csv_field(csv, host);
                fputc(',', csv);
                csv_field(csv, model);
                fputc('\n', csv);
                if (fflush(csv) || ferror(csv)) {
                    die("CSV write failed");
                }
            }
        }
    }

    if (csv && fclose(csv)) {
        die("CSV close failed");
    }
    if (worker_affinity != proc_affinity) {
        free(worker_affinity);
    }
    free(proc_affinity);
    free(times);
    free(sizes);
    free(selected);
    return 0;
}
