/*
 * SGEMM benchmark driver implementing docs/METHODOLOGY.md sections 3-6:
 *   - per-batch bracket (section 4.4): hardware counters -> task-clock -> process CPU
 *     clock -> t0 -> K calls -> t1 -> process CPU clock -> task-clock -> hardware
 *     counters, all counters inherited by every thread created after start-up;
 *   - candidates run in the order given (labels allow A/A: openblas:A1,openblas:A2);
 *   - designs: rounds (Tier 1, forward/reverse per N), abba (ABBA/BAAB blocks),
 *     williams (shuffled full cycles of the six orders of three candidates);
 *   - K: rounds picks one K per candidate, abba/williams one common K; --batch can
 *     freeze K for all sizes or per size (N:K list);
 *   - all candidates at one N share one warmed (A, B, C); C is read once per N;
 *   - every batch is written untrimmed to --raw; --csv gets per-candidate summaries.
 */
#include "common.h"
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/perf_event.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_OPENMP
#include <omp.h>
#endif

enum design {
    ROUNDS,
    ABBA,
    WILLIAMS
};

enum pmu_mode {
    PMU_AUTO,
    PMU_ON,
    PMU_OFF
};

enum epi_mode {
    EPI_NONE = 0,
    EPI_RELU,
    EPI_BIAS,
    EPI_BIAS_RELU,
    EPI_BETA_BIAS_RELU,
    EPI_BETA1
};

enum cand_mod {
    MOD_NONE = 0,
    MOD_PREPACK,
    MOD_NONT
};

enum {
    MAX_K = 1 << 24,
    MAX_SLOTS = 1 << 24,
    EXIT_GATE_INCOMPLETE = 2
};

struct options {
    const char *names;
    const char *dimensions;
    const char *raw_path;
    const char *csv_path;
    const char *meta_path;
    const char *session;
    const char *batch;   /* "auto", "K" or "shape:K,shape:K,..." */
    enum design design;
    enum pmu_mode pmu_mode;
    enum epi_mode epi_mode;
    int threads;
    int warmup;
    int reps;
    int blocks;
    double min_batch_ms;
    double limit;       /* per-slot budget in seconds */
    uint64_t seed;
    bool empty_window;
    bool coverage;
    bool allow_unpinned;
};

struct candidate {
    size_t impl;
    enum cand_mod mod;
    sgemm_ex_fn ex_fn;
    char *full_name;
    char *label;
    int threads;
    bool workers;       /* runs on the OpenMP worker pool */
    const char *params;
};

struct call_ctx {
    sgemm_fn sq_fn;
    sgemm_ex_fn ex_fn;
    const struct sgemm_packed_b *packed_b;
    const struct sgemm_epilogue *ep;
    struct shape sh;
    bool use_prepack;
    bool use_ex;
};

struct slot {
    int block;
    int index;
    int cand;
    char seq[8];
};

/* One bracketed batch of K calls. Fields < 0 mean "not measured". */
struct sample {
    int block;
    int slot;
    int rep;
    int64_t start;
    int64_t wall;
    int64_t proc;       /* CLOCK_PROCESS_CPUTIME_ID (tick-granular for other threads) */
    int64_t task;       /* inherited task-clock: exact on-CPU time of all threads */
    int64_t cycles;
    int64_t ref;
    int64_t enabled;
    int64_t running;
    int valid;
    int64_t empty_wall;
    int64_t empty_cycles;
    int64_t tid_cycles;
};

struct series {
    struct sample *v;
    size_t count;
    size_t capacity;
    double *tid_acc;    /* per-thread cycles summed over valid batches (coverage) */
};

/* ---------- performance counters ---------- */

struct pmu {
    bool on;
    int cycles_fd;
    int ref_fd;
    int task_fd;
    int tid_count;
    int *tid_fds;
    uint64_t *tid_start;  /* scratch: per-thread values at bracket start */
};

struct pmu_snap {
    uint64_t cycles[3];  /* value, time_enabled, time_running */
    uint64_t ref[3];
    uint64_t task[3];
    uint64_t tid_enabled;
    uint64_t tid_running;
};

static int open_event(uint32_t type, uint64_t config, int group, bool inherit, bool user_only) {
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.size = sizeof(attr);
    attr.type = type;
    attr.config = config;
    attr.exclude_kernel = user_only;
    attr.exclude_hv = user_only;
    attr.inherit = inherit;
    attr.inherit_thread = inherit;
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    return (int)syscall(SYS_perf_event_open, &attr, 0, -1, group, PERF_FLAG_FD_CLOEXEC);
}

static void read_counter(int fd, uint64_t out[3]) {
    if (read(fd, out, 3 * sizeof(uint64_t)) != (ssize_t)(3 * sizeof(uint64_t))) {
        die("cannot read performance counter");
    }
}

static int count_tasks(void) {
    DIR *d = opendir("/proc/self/task");
    if (!d) {
        return -1;
    }
    int n = 0;
    for (struct dirent *e; (e = readdir(d));) {
        n += e->d_name[0] != '.';
    }
    closedir(d);
    return n;
}

/*
 * Open the inherited {cycles:u, ref-cycles:u} group and an inherited task-clock. Must run
 * while the process has exactly one thread: inheritance only reaches threads created
 * after the open. task-clock replaces CLOCK_PROCESS_CPUTIME_ID for T_proc: the latter
 * refreshes other running threads only at scheduler ticks (1 ms at HZ=1000), while a
 * read of an inherited task-clock updates every running child exactly.
 */
static struct pmu open_pmu(enum pmu_mode mode, char *why, size_t why_size) {
    struct pmu p = {.on = false, .cycles_fd = -1, .ref_fd = -1, .task_fd = -1};
    snprintf(why, why_size, "disabled by --pmu off");
    if (mode == PMU_OFF) {
        return p;
    }
    if (count_tasks() != 1) {
        snprintf(why, why_size, "process already has several threads; inheritance would miss them");
    } else {
        p.cycles_fd = open_event(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, -1, true, true);
        if (p.cycles_fd >= 0) {
            p.ref_fd = open_event(PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES,
                                  p.cycles_fd, true, true);
        }
        if (p.ref_fd >= 0) {
            p.task_fd = open_event(PERF_TYPE_SOFTWARE, PERF_COUNT_SW_TASK_CLOCK, -1, true, true);
        }
        p.on = p.cycles_fd >= 0 && p.ref_fd >= 0 && p.task_fd >= 0;
        snprintf(why, why_size, "%s", p.on ? "ok" : strerror(errno));
    }
    if (!p.on) {
        int fds[3] = {p.task_fd, p.ref_fd, p.cycles_fd};
        for (int i = 0; i < 3; ++i) {
            if (fds[i] >= 0) {
                close(fds[i]);
            }
        }
        p.cycles_fd = p.ref_fd = p.task_fd = -1;
        if (mode == PMU_ON) {
            fprintf(stderr, "--pmu on: cannot open counters: %s\n", why);
            exit(EXIT_FAILURE);
        }
        fprintf(stderr, "warning: PMU disabled (%s); T_proc falls back to the "
                        "tick-granular process CPU clock\n", why);
    }
    return p;
}

static void close_pmu(struct pmu *p) {
    for (int i = 0; i < p->tid_count; ++i) {
        close(p->tid_fds[i]);
    }
    free(p->tid_fds);
    free(p->tid_start);
    int fds[3] = {p->task_fd, p->ref_fd, p->cycles_fd};
    for (int i = 0; i < 3; ++i) {
        if (fds[i] >= 0) {
            close(fds[i]);
        }
    }
    *p = (struct pmu){.on = false, .cycles_fd = -1, .ref_fd = -1, .task_fd = -1};
}

/* Link-check coverage probe: each worker opens a non-inherited cycles:u for itself. */
static void open_tid_counters(struct pmu *p, int team) {
    p->tid_count = team;
    p->tid_fds = allocate((size_t)team * sizeof(int));
    p->tid_start = allocate((size_t)team * sizeof(uint64_t));
    int err = 0;
#ifdef USE_OPENMP
    #pragma omp parallel num_threads(team)
    {
        int id = omp_get_thread_num();
        if (id < team) {
            p->tid_fds[id] = open_event(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, -1,
                                        false, true);
            if (p->tid_fds[id] < 0) {
                #pragma omp atomic write
                err = 1;
            }
        }
    }
#else
    p->tid_fds[0] = open_event(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, -1, false, true);
    err = p->tid_fds[0] < 0;
#endif
    if (err) {
        die("cannot open per-thread coverage counters");
    }
}

/* Per-thread counters lie outside the inherited reads on both sides of a bracket. */
static void read_tids(const struct pmu *p, uint64_t *values, struct pmu_snap *s) {
    s->tid_enabled = s->tid_running = 0;
    for (int i = 0; i < p->tid_count; ++i) {
        uint64_t v[3];
        read_counter(p->tid_fds[i], v);
        values[i] = v[0];
        s->tid_enabled += v[1];
        s->tid_running += v[2];
    }
}

/* ---------- design ---------- */

static uint64_t splitmix(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void shuffle(int *v, int n, uint64_t *rng) {
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(splitmix(rng) % (uint64_t)(i + 1));
        int t = v[i];
        v[i] = v[j];
        v[j] = t;
    }
}

static const char *const williams_orders[6] = {"ABC", "ACB", "BAC", "BCA", "CAB", "CBA"};

static int slots_per_block(enum design design, int cands) {
    return design == ROUNDS ? cands : (design == ABBA ? 4 : 18);
}

static struct slot *build_schedule(enum design design, int cands, int blocks,
                                   uint64_t *rng, int *count) {
    int per_block = slots_per_block(design, cands);
    struct slot *s = allocate((size_t)blocks * (size_t)per_block * sizeof(*s));
    int used = 0;

    int *codes = allocate((size_t)(blocks > 6 ? blocks : 6) * sizeof(int));
    if (design == ABBA) {
        /* Equal numbers of ABBA (0) and BAAB (1), random extra if odd, shuffled. */
        for (int b = 0; b < blocks; ++b) {
            codes[b] = b < blocks / 2 ? 0 : 1;
        }
        if (blocks % 2) {
            codes[blocks - 1] = (int)(splitmix(rng) & 1);
        }
        shuffle(codes, blocks, rng);
    }

    for (int b = 0; b < blocks; ++b) {
        int index = 0;
        if (design == ROUNDS) {
            bool reverse = b % 2;
            for (int i = 0; i < cands; ++i) {
                struct slot *t = &s[used++];
                *t = (struct slot){.block = b, .index = index++,
                                   .cand = reverse ? cands - 1 - i : i};
                strcpy(t->seq, reverse ? "rev" : "fwd");
            }
        } else if (design == ABBA) {
            const char *code = codes[b] ? "BAAB" : "ABBA";
            for (int i = 0; i < 4; ++i) {
                struct slot *t = &s[used++];
                *t = (struct slot){.block = b, .index = index++, .cand = code[i] - 'A'};
                strcpy(t->seq, code);
            }
        } else {
            int order[6] = {0, 1, 2, 3, 4, 5};
            shuffle(order, 6, rng);
            for (int o = 0; o < 6; ++o) {
                const char *code = williams_orders[order[o]];
                for (int i = 0; i < 3; ++i) {
                    struct slot *t = &s[used++];
                    *t = (struct slot){.block = b, .index = index++, .cand = code[i] - 'A'};
                    strcpy(t->seq, code);
                }
            }
        }
    }
    free(codes);
    *count = used;
    return s;
}

/* ---------- measurement ---------- */

static volatile double checksum_sink;

/* Read C once per size, after all slots, so the result stays observable. */
static void checksum(struct rect_inputs m) {
    double sum = 0.0;
    for (size_t j = 0; j < m.c_count; ++j) {
        sum += m.c[j];
    }
    checksum_sink += sum;
}

static struct call_ctx make_call_ctx(const struct options *o, const struct candidate *c,
                                     struct shape sh, const struct sgemm_epilogue *ep,
                                     const struct sgemm_packed_b *packed_b) {
    struct call_ctx ctx = {
        .sq_fn = sgemm_registry[c->impl].fn,
        .ex_fn = c->ex_fn,
        .packed_b = packed_b,
        .ep = ep,
        .sh = sh,
        .use_prepack = (c->mod == MOD_PREPACK),
        .use_ex = (!sh.is_square || o->epi_mode != EPI_NONE || c->mod == MOD_NONT)
    };
    if (ctx.use_prepack && !packed_b) {
        die("+prepack candidate failed to build pre-packed B handle");
    }
    if (!ctx.use_prepack && ctx.use_ex && !ctx.ex_fn) {
        fprintf(stderr, "implementation '%s' does not support rectangular shapes, "
                        "--epilogue, or +nont\n", c->full_name);
        exit(EXIT_FAILURE);
    }
    return ctx;
}

static void run_calls(const struct call_ctx *ctx, struct rect_inputs m, int k) {
    if (ctx->use_prepack) {
        for (int i = 0; i < k; ++i) {
            sgemm_compute_prepacked(ctx->sh.m, ctx->sh.n, ctx->sh.k,
                                    m.a, ctx->sh.k, ctx->packed_b, m.c, ctx->sh.n, ctx->ep);
        }
    } else if (ctx->use_ex) {
        for (int i = 0; i < k; ++i) {
            ctx->ex_fn(ctx->sh.m, ctx->sh.n, ctx->sh.k,
                       m.a, ctx->sh.k, m.b, ctx->sh.n, m.c, ctx->sh.n, ctx->ep);
        }
    } else {
        for (int i = 0; i < k; ++i) {
            ctx->sq_fn(ctx->sh.n, m.a, m.b, m.c);
        }
    }
}

/*
 * One batch. Read order (section 4.4): per-thread probes, cycles, ref-cycles, task-clock,
 * process clock, t0 | K calls | t1, process clock, task-clock, ref-cycles, cycles,
 * per-thread probes. Each window contains the next inner one.
 * `tid_acc`, if not NULL, receives each worker's cycles when the batch is valid.
 */
static void bracket(const struct pmu *p, const struct call_ctx *ctx, struct rect_inputs m, int k,
                    struct sample *out, double *tid_acc) {
    struct pmu_snap s0 = {0};
    struct pmu_snap s1 = {0};
    uint64_t tid_end[64];
    uint64_t *tid_end_v = p->tid_count <= 64 ? tid_end : allocate((size_t)p->tid_count * 8);

    if (p->on) {
        read_tids(p, p->tid_start, &s0);
        read_counter(p->cycles_fd, s0.cycles);
        read_counter(p->ref_fd, s0.ref);
        read_counter(p->task_fd, s0.task);
    }
    int64_t c0 = proc_cpu_ns();
    int64_t t0 = mono_ns();
    run_calls(ctx, m, k);
    int64_t t1 = mono_ns();
    int64_t c1 = proc_cpu_ns();
    if (p->on) {
        read_counter(p->task_fd, s1.task);
        read_counter(p->ref_fd, s1.ref);
        read_counter(p->cycles_fd, s1.cycles);
        read_tids(p, tid_end_v, &s1);
    }

    out->start = t0;
    out->wall = t1 - t0;
    out->proc = c1 - c0;
    out->task = out->cycles = out->ref = out->enabled = out->running = out->tid_cycles = -1;
    out->valid = 0;
    if (p->on) {
        out->task = (int64_t)(s1.task[0] - s0.task[0]);
        out->cycles = (int64_t)(s1.cycles[0] - s0.cycles[0]);
        out->ref = (int64_t)(s1.ref[0] - s0.ref[0]);
        out->enabled = (int64_t)(s1.cycles[1] - s0.cycles[1]);
        out->running = (int64_t)(s1.cycles[2] - s0.cycles[2]);
        int64_t ref_enabled = (int64_t)(s1.ref[1] - s0.ref[1]);
        int64_t ref_running = (int64_t)(s1.ref[2] - s0.ref[2]);
        /* task-clock is a software event and is never multiplexed; checked anyway. */
        int64_t task_enabled = (int64_t)(s1.task[1] - s0.task[1]);
        int64_t task_running = (int64_t)(s1.task[2] - s0.task[2]);
        out->valid = out->enabled > 0 && out->enabled == out->running &&
                     ref_enabled > 0 && ref_enabled == ref_running &&
                     task_enabled == task_running &&
                     out->cycles > 0 && out->ref > 0;
        if (p->tid_count && s1.tid_enabled - s0.tid_enabled == s1.tid_running - s0.tid_running) {
            int64_t sum = 0;
            for (int i = 0; i < p->tid_count; ++i) {
                int64_t d = (int64_t)(tid_end_v[i] - p->tid_start[i]);
                sum += d;
                if (tid_acc && out->valid) {
                    tid_acc[i] += (double)d;
                }
            }
            out->tid_cycles = sum;
        }
    }
    if (tid_end_v != tid_end) {
        free(tid_end_v);
    }
}

/* Warm per-call time: up to 6 calls or 50 ms; the first (cold) call is dropped if more ran. */
static double call_time(const struct call_ctx *ctx, struct rect_inputs m) {
    double fastest = INFINITY;
    double first = 0.0;
    int64_t spent = 0;
    for (int call = 0; call < 6 && spent < 50000000; ++call) {
        int64_t t0 = mono_ns();
        run_calls(ctx, m, 1);
        int64_t t = mono_ns() - t0;
        spent += t;
        if (call == 0) {
            first = (double)t;
        } else if ((double)t < fastest) {
            fastest = (double)t;
        }
    }
    return isfinite(fastest) ? fastest : first;
}

static int k_for(double call_ns, double target_ns) {
    if (!(call_ns > 0.0) || call_ns >= target_ns) {
        return 1;
    }
    double k = ceil(target_ns / call_ns);
    return k > (double)MAX_K ? MAX_K : (int)k;
}

/*
 * The per-call estimate can be optimistic: time one warm batch of K (after an untimed
 * one) and, if it is shorter than the target, scale K up once.
 */
static int confirm_k(const struct call_ctx *ctx, struct rect_inputs m, int k, double target_ns) {
    if (k <= 1) {
        return k;
    }
    run_calls(ctx, m, k);
    int64_t t0 = mono_ns();
    run_calls(ctx, m, k);
    double batch = (double)(mono_ns() - t0);
    if (batch > 0.0 && batch < target_ns) {
        double scaled = ceil((double)k * target_ns / batch);
        k = scaled > (double)MAX_K ? MAX_K : (int)scaled;
    }
    return k;
}

/* "auto" -> 0; "K" -> K for every size; "shape:K,..." -> K of shape sh (error if absent). */
static int frozen_k(const char *spec, struct shape sh) {
    if (!strcmp(spec, "auto")) {
        return 0;
    }
    if (!strchr(spec, ':')) {
        return parse_int(spec, 1, MAX_K);
    }
    char *copy = strdup(spec);
    if (!copy) {
        die("out of memory");
    }
    int found = 0;
    for (char *item = strtok(copy, ","); item; item = strtok(NULL, ",")) {
        char *colon = strchr(item, ':');
        if (!colon) {
            die("--batch table entries must be shape:K");
        }
        *colon = '\0';
        bool match = !strcmp(item, sh.text);
        if (!match && sh.is_square && !strchr(item, 'x') && !strchr(item, 'X')) {
            match = (parse_int(item, 1, SGEMM_MAX_N) == sh.n);
        }
        if (match) {
            if (found) {
                die("--batch table lists a size twice");
            }
            found = parse_int(colon + 1, 1, MAX_K);
        }
    }
    free(copy);
    if (!found) {
        fprintf(stderr, "--batch table has no entry for shape=%s\n", sh.text);
        exit(EXIT_FAILURE);
    }
    return found;
}

/* K per candidate for one size: frozen, common (fastest candidate) or per candidate. */
static void choose_batches(const struct options *o, const struct candidate *c,
                           const struct call_ctx *ctxs, int cands,
                           struct rect_inputs m, struct shape sh, int *k) {
    int frozen = frozen_k(o->batch, sh);
    if (frozen) {
        for (int i = 0; i < cands; ++i) {
            k[i] = frozen;
        }
        return;
    }
    double target = o->min_batch_ms * 1e6;
    double best = INFINITY;
    int fastest = 0;
    double *t = allocate((size_t)cands * sizeof(double));
    for (int i = 0; i < cands; ++i) {
        t[i] = -1.0;
        for (int j = 0; j < i; ++j) {
            if (c[j].impl == c[i].impl && c[j].mod == c[i].mod) {
                t[i] = t[j];  /* labels of one implementation+mode share a calibration */
            }
        }
        if (t[i] < 0.0) {
            t[i] = call_time(&ctxs[i], m);
        }
        if (t[i] < best) {
            best = t[i];
            fastest = i;
        }
    }
    if (o->design == ROUNDS) {
        /* Tier 1: one K per candidate (section 4.4); fine for medians, not for tails. */
        for (int i = 0; i < cands; ++i) {
            int shared = -1;
            for (int j = 0; j < i; ++j) {
                shared = (c[j].impl == c[i].impl && c[j].mod == c[i].mod) ? j : shared;
            }
            k[i] = shared >= 0 ? k[shared]
                               : confirm_k(&ctxs[i], m, k_for(t[i], target), target);
        }
    } else {
        int common = confirm_k(&ctxs[fastest], m, k_for(best, target), target);
        for (int i = 0; i < cands; ++i) {
            k[i] = common;
        }
    }
    free(t);
}

static void push(struct series *s, struct sample v) {
    if (s->count == s->capacity) {
        s->capacity = s->capacity ? 2 * s->capacity : 64;
        s->v = realloc(s->v, s->capacity * sizeof(*s->v));
        if (!s->v) {
            die("out of memory");
        }
    }
    s->v[s->count++] = v;
}

/* ---------- output ---------- */

static const char raw_header[] =
    "run_id,session_id,design,block_id,slot_idx,seq_code,label,impl,N,threads,K,"
    "cache_mode,rep_idx,start_mono_ns,wall_ns,proc_cpu_ns,task_clock_ns,user_cycles,"
    "user_ref_cycles,delta_enabled_ns,delta_running_ns,pmu_valid,empty_wall_ns,"
    "empty_user_cycles,tid_user_cycles\n";

static const char summary_header[] =
    "impl,label,N,threads,affinity,params,placement,K,samples,pmu_valid_samples,"
    "min_s,median_s,call_p95_s,call_p99_s,batch_mean_p95_s,batch_mean_p99_s,gflops,"
    "flop_per_cycle,cycles_per_cpu_s,occupancy,freq_ratio,cpu_time_source,"
    "run_id,session_id,design,timestamp,hostname,cpu_model\n";

/* Open CSV in append mode and verify any existing header matches `header`. */
static FILE *open_csv(const char *path, const char *header) {
    FILE *f = fopen(path, "a+");
    if (!f || fseek(f, 0, SEEK_END)) {
        die("cannot open CSV for append");
    }
    long length = ftell(f);
    if (length < 0) {
        die("cannot determine CSV size");
    }
    if (!length) {
        fputs(header, f);
        if (fflush(f)) {
            die("CSV write failed");
        }
    } else {
        char existing[1024];
        rewind(f);
        if (!fgets(existing, sizeof(existing), f) || strcmp(existing, header)) {
            fprintf(stderr, "%s: CSV schema differs; choose a fresh path\n", path);
            exit(EXIT_FAILURE);
        }
        if (fseek(f, 0, SEEK_END)) {
            die("cannot append CSV");
        }
    }
    return f;
}

/* Refuse --raw/--csv/--meta that name the same file (meta would truncate a CSV).
 * This startup check sees only paths that already exist; check_open_outputs() repeats
 * it once the CSVs have been created. */
static void check_distinct_outputs(const struct options *o) {
    const char *paths[3] = {o->raw_path, o->csv_path, o->meta_path};
    struct stat st[3];
    bool exists[3];
    for (int i = 0; i < 3; ++i) {
        exists[i] = paths[i] && !stat(paths[i], &st[i]);
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            bool same = paths[i] && paths[j] &&
                        (!strcmp(paths[i], paths[j]) ||
                         (exists[i] && exists[j] && st[i].st_dev == st[j].st_dev &&
                          st[i].st_ino == st[j].st_ino));
            if (same) {
                die("--raw, --csv and --meta must name different files");
            }
        }
    }
}

/* After open_csv(): the CSVs now exist, so aliases such as `--csv x --meta ./x`, or a
 * symlink to either CSV, resolve to the same inode. Nothing is created or truncated. */
static void check_open_outputs(FILE *raw, FILE *csv, const char *meta_path) {
    struct stat st[3];
    bool have[3] = {false, false, false};
    if (raw) {
        have[0] = !fstat(fileno(raw), &st[0]);
    }
    if (csv) {
        have[1] = !fstat(fileno(csv), &st[1]);
    }
    if (meta_path) {
        have[2] = !stat(meta_path, &st[2]);
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (have[i] && have[j] && st[i].st_dev == st[j].st_dev &&
                st[i].st_ino == st[j].st_ino) {
                die("--raw, --csv and --meta must name different files");
            }
        }
    }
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

static void opt_int(FILE *f, int64_t v) {
    if (v >= 0) {
        fprintf(f, ",%" PRId64, v);
    } else {
        fputs(",", f);
    }
}

static void flush_or_die(FILE *f) {
    if (fflush(f) || ferror(f)) {
        die("CSV write failed");
    }
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Linear-interpolated quantile of sorted v[0..n) (Hyndman-Fan type 7). */
static double quantile(const double *v, size_t n, double q) {
    if (!n) {
        return NAN;
    }
    double h = (double)(n - 1) * q;
    size_t lo = (size_t)h;
    if (lo + 1 >= n) {
        return v[n - 1];
    }
    return v[lo] + (h - (double)lo) * (v[lo + 1] - v[lo]);
}

static double median_of(double *v, size_t n) {
    qsort(v, n, sizeof(*v), compare_double);
    return quantile(v, n, 0.5);
}

struct summary {
    size_t samples;
    size_t valid;
    double min, median, p95, p99;  /* of per-call time: single calls if K == 1 */
    double gflops, flop_per_cycle, cycles_per_cpu_s, occupancy, freq_ratio;
    bool task_clock;
};

static struct summary summarize(const struct series *s, struct shape sh, int k) {
    struct summary r = {.samples = s->count, .task_clock = true};
    double *t = allocate((s->count + 1) * sizeof(double));
    double *f1 = allocate((s->count + 1) * sizeof(double));
    double *f2 = allocate((s->count + 1) * sizeof(double));
    double *f3 = allocate((s->count + 1) * sizeof(double));
    double *f4 = allocate((s->count + 1) * sizeof(double));
    double flops = 2.0 * (double)sh.m * (double)sh.n * (double)sh.k * (double)k;

    for (size_t i = 0; i < s->count; ++i) {
        r.task_clock = r.task_clock && s->v[i].task >= 0;
    }
    for (size_t i = 0; i < s->count; ++i) {
        const struct sample *x = &s->v[i];
        double cpu = (double)(r.task_clock ? x->task : x->proc);
        t[i] = (double)x->wall * 1e-9 / (double)k;
        f3[i] = cpu / (double)x->wall;
        if (x->valid) {
            f1[r.valid] = flops / (double)x->cycles;
            f2[r.valid] = cpu > 0 ? (double)x->cycles / (cpu * 1e-9) : NAN;
            f4[r.valid] = (double)x->cycles / (double)x->ref;
            ++r.valid;
        }
    }
    qsort(t, s->count, sizeof(*t), compare_double);
    r.min = s->count ? t[0] : NAN;
    r.median = quantile(t, s->count, 0.5);
    r.p95 = quantile(t, s->count, 0.95);
    r.p99 = quantile(t, s->count, 0.99);
    r.gflops = flops / (double)k / (r.median * 1e9);
    r.occupancy = median_of(f3, s->count);
    r.flop_per_cycle = r.valid ? median_of(f1, r.valid) : NAN;
    r.cycles_per_cpu_s = r.valid ? median_of(f2, r.valid) : NAN;
    r.freq_ratio = r.valid ? median_of(f4, r.valid) : NAN;
    free(t);
    free(f1);
    free(f2);
    free(f3);
    free(f4);
    return r;
}

static void opt_double(FILE *f, double v) {
    if (isfinite(v)) {
        fprintf(f, ",%.12g", v);
    } else {
        fputs(",", f);
    }
}

/* ---------- environment snapshot ---------- */

static void cpu_model(char *model, size_t capacity, char *microcode, size_t mc_capacity) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) {
        return;
    }
    char line[512];
    bool got_model = false;
    bool got_mc = false;
    while ((!got_model || !got_mc) && fgets(line, sizeof(line), f)) {
        char *value = strchr(line, ':');
        if (!value) {
            continue;
        }
        ++value;
        value += strspn(value, " \t");
        value[strcspn(value, "\r\n")] = '\0';
        if (!got_model && !strncmp(line, "model name", 10)) {
            snprintf(model, capacity, "%s", value);
            got_model = true;
        } else if (!got_mc && !strncmp(line, "microcode", 9)) {
            snprintf(microcode, mc_capacity, "%s", value);
            got_mc = true;
        }
    }
    fclose(f);
}

static void json_str(FILE *f, const char *s) {
    if (!s) {
        fputs("null", f);
        return;
    }
    fputc('"', f);
    for (; *s; ++s) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') {
            fprintf(f, "\\%c", ch);
        } else if (ch < 0x20) {
            fprintf(f, "\\u%04x", ch);
        } else {
            fputc(ch, f);
        }
    }
    fputc('"', f);
}

static void json_file(FILE *f, const char *path) {
    char line[512];
    json_str(f, read_line(path, line, sizeof(line)) ? line : NULL);
}

static void json_placement(FILE *f, const struct placement *p) {
    fprintf(f, "{\"kind\": ");
    json_str(f, p->kind);
    fprintf(f, ", \"allowed_union\": ");
    json_str(f, p->allowed_union);
    fprintf(f, ", \"threads\": [");
    for (int i = 0; i < p->count; ++i) {
        const struct thread_place *t = &p->threads[i];
        fprintf(f, "%s\n      {\"omp_id\": %d, \"tid\": %ld, \"cpu\": %d, \"core\": %d, "
                   "\"ccd\": %d, \"allowed_cpus\": %d, \"allowed_cores\": %d, \"allowed\": ",
                i ? "," : "", t->omp_id, t->tid, t->cpu, t->core, t->ccd, t->allowed_cpus,
                t->allowed_cores);
        json_str(f, t->allowed);
        fputc('}', f);
    }
    fprintf(f, "]}");
}

/* "Mains" supplies: true if any is online, false if all offline, null if none found. */
static void json_ac_online(FILE *f) {
    DIR *d = opendir("/sys/class/power_supply");
    int state = -1;
    if (d) {
        for (struct dirent *e; (e = readdir(d));) {
            char path[512];
            char line[64];
            if (e->d_name[0] == '.') {
                continue;
            }
            snprintf(path, sizeof(path), "/sys/class/power_supply/%s/type", e->d_name);
            if (!read_line(path, line, sizeof(line)) || strcmp(line, "Mains")) {
                continue;
            }
            snprintf(path, sizeof(path), "/sys/class/power_supply/%s/online", e->d_name);
            if (read_line(path, line, sizeof(line))) {
                state = (state == 1 || atoi(line) == 1) ? 1 : 0;
            }
        }
        closedir(d);
    }
    fputs(state < 0 ? "null" : (state ? "true" : "false"), f);
}

static void json_cgroup(FILE *f) {
    char line[1024];
    char path[1200];
    FILE *cg = fopen("/proc/self/cgroup", "r");
    line[0] = '\0';
    if (cg) {
        while (fgets(line, sizeof(line), cg) && strncmp(line, "0::", 3)) {
        }
        fclose(cg);
    }
    line[strcspn(line, "\r\n")] = '\0';
    const char *rel = strncmp(line, "0::", 3) ? NULL : line + 3;
    fprintf(f, "  \"cgroup\": ");
    json_str(f, rel);
    fprintf(f, ",\n  \"cgroup_effective_cpus\": ");
    /* cpuset may be enabled only higher up; the nearest ancestor that has it governs. */
    bool found = false;
    if (rel) {
        char dir[1100];
        snprintf(dir, sizeof(dir), "%s", rel);
        for (;;) {
            char value[512];
            snprintf(path, sizeof(path), "/sys/fs/cgroup%s/cpuset.cpus.effective",
                     strcmp(dir, "/") ? dir : "");
            if (read_line(path, value, sizeof(value))) {
                json_str(f, value);
                fprintf(f, ",\n  \"cgroup_cpuset_source\": ");
                json_str(f, path);
                found = true;
                break;
            }
            char *slash = strrchr(dir, '/');
            if (!slash || !strcmp(dir, "/")) {
                break;
            }
            if (slash == dir) {
                strcpy(dir, "/");
            } else {
                *slash = '\0';
            }
        }
    }
    if (!found) {
        fputs("null", f);
    }
    fprintf(f, ",\n");
}

static void json_cpufreq(FILE *f, const struct placement *p) {
    fprintf(f, "  \"cpufreq\": {\"boost\": ");
    json_file(f, "/sys/devices/system/cpu/cpufreq/boost");
    fprintf(f, ", \"cpus\": [");
    static const char *const keys[] = {
        "scaling_driver", "scaling_governor", "scaling_min_freq", "scaling_max_freq",
        "energy_performance_preference", "boost"
    };
    /* Every CPU any worker is allowed on: SMT siblings have their own policies. */
    for (int i = 0; i < p->union_count; ++i) {
        int cpu = p->union_cpus[i];
        fprintf(f, "%s\n    {\"cpu\": %d", i ? "," : "", cpu);
        for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); ++k) {
            char path[256];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/%s", cpu, keys[k]);
            fprintf(f, ", \"%s\": ", keys[k]);
            json_file(f, path);
        }
        fputc('}', f);
    }
    fprintf(f, "]},\n");
}

static const char *const env_keys[] = {
    "OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
    "GOMP_SPINCOUNT", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS",
    "OMP_ADAPTIVE", "OPENBLAS_CORETYPE", "OPENBLAS_VERBOSE"
};

static const char *design_name(enum design d) {
    return d == ROUNDS ? "rounds" : (d == ABBA ? "abba" : "williams");
}

static const char *epi_mode_name(enum epi_mode e) {
    switch (e) {
    case EPI_NONE:           return "none";
    case EPI_RELU:           return "relu";
    case EPI_BIAS:           return "bias";
    case EPI_BIAS_RELU:      return "bias_relu";
    case EPI_BETA_BIAS_RELU: return "beta_bias_relu";
    case EPI_BETA1:          return "beta1";
    }
    return "none";
}

/* ---------- command line ---------- */

static void usage(void) {
    puts("usage: bench [options]\n"
         "  --impl LIST          ordered candidates: name[+prepack|+nont][:label], or 'all'\n"
         "  --sizes LIST         distinct sizes N or MxNxK in run order (default 64,...,2048)\n"
         "  --epilogue MODE      none (default) | relu | bias | bias_relu | beta_bias_relu\n"
         "  --threads T          OpenMP/OpenBLAS threads (default 1)\n"
         "  --design D           rounds (Tier 1) | abba (2 candidates) | williams (3)\n"
         "  --blocks M           rounds, ABBA/BAAB blocks or 6-order cycles (4/8/2)\n"
         "  --warmup W           untimed batches (W*K calls) at the start of every slot (5)\n"
         "  --reps R             timed batches per slot (default 20)\n"
         "  --batch SPEC         auto (default) | K | N:K,N:K,... (frozen K per size)\n"
         "                       auto: rounds -> one K per candidate, abba/williams -> one\n"
         "                       common K from the fastest; --min-batch-ms is a target,\n"
         "                       not a guarantee (K cap, shared labels: see METHODOLOGY 4.4)\n"
         "  --min-batch-ms X     auto batch target, confirmed by one warm batch (default 2)\n"
         "  --max-seconds S      per-slot budget; warmup yields to the planned batches\n"
         "  --pmu auto|on|off    inherited cycles:u, ref-cycles:u, task-clock (on = required)\n"
         "  --empty-window       after each batch, also bracket an empty window (implies on)\n"
         "  --pmu-coverage       also count every worker with its own cycles:u (implies on)\n"
         "  --allow-unpinned     record instead of rejecting placements other than\n"
         "                       pinned_1to1 (and pthread OpenBLAS with --threads > 1)\n"
         "  --seed S             schedule randomization seed (default: random)\n"
         "  --session ID         session id written to every row (default: run id)\n"
         "  --raw PATH           append every batch (raw.csv schema)\n"
         "  --csv PATH           append per-candidate summaries (summary.csv schema)\n"
         "  --meta PATH          write the run's environment snapshot as JSON\n"
         "  --list               print implementation names\n"
         "exit status: 0 ok, 1 error, 2 a requested link-check probe got no valid batch");
}

static double parse_duration(const char *value, double maximum) {
    char *end = NULL;
    double v = strtod(value, &end);
    if (end == value || *end || !isfinite(v) || v <= 0.0 || v > maximum) {
        die("invalid duration or value outside supported range");
    }
    return v;
}

static uint64_t random_u64(void) {
    uint64_t v = 0;
    if (getrandom(&v, sizeof(v), 0) != (ssize_t)sizeof(v)) {
        v = (uint64_t)mono_ns() ^ ((uint64_t)getpid() << 32);
    }
    return v;
}

static struct options parse_options(int argc, char **argv) {
    struct options o = {
        .names = "all",
        .dimensions = "64,128,256,512,1024,2048",
        .batch = "auto",
        .design = ROUNDS,
        .pmu_mode = PMU_AUTO,
        .threads = 1,
        .warmup = 5,
        .reps = 20,
        .blocks = 0,
        .min_batch_ms = 2.0,
        .limit = INFINITY,
        .seed = random_u64()
    };
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--list")) {
            list_impls();
            exit(0);
        } else if (!strcmp(key, "--help") || !strcmp(key, "-h")) {
            usage();
            exit(0);
        } else if (!strcmp(key, "--empty-window")) {
            o.empty_window = true;
            continue;
        } else if (!strcmp(key, "--pmu-coverage")) {
            o.coverage = true;
            continue;
        } else if (!strcmp(key, "--allow-unpinned")) {
            o.allow_unpinned = true;
            continue;
        }
        if (++i == argc) {
            die("missing option value");
        }
        const char *value = argv[i];
        if (!strcmp(key, "--impl")) {
            o.names = value;
        } else if (!strcmp(key, "--sizes")) {
            o.dimensions = value;
        } else if (!strcmp(key, "--csv")) {
            o.csv_path = value;
        } else if (!strcmp(key, "--raw")) {
            o.raw_path = value;
        } else if (!strcmp(key, "--meta")) {
            o.meta_path = value;
        } else if (!strcmp(key, "--session")) {
            o.session = value;
        } else if (!strcmp(key, "--threads")) {
            o.threads = parse_int(value, 1, INT_MAX);
        } else if (!strcmp(key, "--warmup")) {
            o.warmup = parse_int(value, 0, INT_MAX);
        } else if (!strcmp(key, "--reps")) {
            o.reps = parse_int(value, 1, 1 << 24);
        } else if (!strcmp(key, "--blocks")) {
            o.blocks = parse_int(value, 1, 1 << 20);
        } else if (!strcmp(key, "--batch")) {
            o.batch = value;
        } else if (!strcmp(key, "--seed")) {
            char *end = NULL;
            errno = 0;
            o.seed = strtoull(value, &end, 0);
            if (errno || end == value || *end) {
                die("invalid seed");
            }
        } else if (!strcmp(key, "--design")) {
            if (!strcmp(value, "rounds")) {
                o.design = ROUNDS;
            } else if (!strcmp(value, "abba")) {
                o.design = ABBA;
            } else if (!strcmp(value, "williams")) {
                o.design = WILLIAMS;
            } else {
                die("--design must be rounds, abba or williams");
            }
        } else if (!strcmp(key, "--pmu")) {
            if (!strcmp(value, "auto")) {
                o.pmu_mode = PMU_AUTO;
            } else if (!strcmp(value, "on")) {
                o.pmu_mode = PMU_ON;
            } else if (!strcmp(value, "off")) {
                o.pmu_mode = PMU_OFF;
            } else {
                die("--pmu must be auto, on or off");
            }
        } else if (!strcmp(key, "--epilogue")) {
            if (!strcmp(value, "none")) {
                o.epi_mode = EPI_NONE;
            } else if (!strcmp(value, "relu")) {
                o.epi_mode = EPI_RELU;
            } else if (!strcmp(value, "bias")) {
                o.epi_mode = EPI_BIAS;
            } else if (!strcmp(value, "bias_relu")) {
                o.epi_mode = EPI_BIAS_RELU;
            } else if (!strcmp(value, "beta_bias_relu")) {
                o.epi_mode = EPI_BETA_BIAS_RELU;
            } else if (!strcmp(value, "beta1")) {
                o.epi_mode = EPI_BETA1;
            } else {
                die("--epilogue must be none, relu, bias, bias_relu, beta_bias_relu or beta1");
            }
        } else if (!strcmp(key, "--max-seconds")) {
            o.limit = parse_duration(value, 1e6);  /* keeps limit * 1e9 within int64 */
        } else if (!strcmp(key, "--min-batch-ms")) {
            o.min_batch_ms = parse_duration(value, 1e6);
        } else {
            fprintf(stderr, "unknown option %s (see --help)\n", key);
            exit(EXIT_FAILURE);
        }
    }
    if (!o.blocks) {
        o.blocks = o.design == ROUNDS ? 4 : (o.design == ABBA ? 8 : 2);
    }
    if (o.empty_window || o.coverage) {
        if (o.pmu_mode == PMU_OFF) {
            die("--empty-window and --pmu-coverage need the PMU");
        }
        o.pmu_mode = PMU_ON;  /* an explicit probe must not silently degrade */
    }
    if (strcmp(o.batch, "auto") && !strchr(o.batch, ':')) {
        parse_int(o.batch, 1, MAX_K);
    }
    return o;
}

static struct candidate *parse_candidates(const char *names, int threads, int *count) {
    size_t capacity = names[0] ? 1 : 0;
    for (const char *p = names; *p; ++p) {
        capacity += *p == ',';
    }
    if (!strcmp(names, "all")) {
        capacity = sgemm_count;
    }
    struct candidate *c = calloc(capacity, sizeof(*c));
    char *copy = strdup(names);
    if (!c || !copy) {
        die("out of memory");
    }
    int used = 0;
    int blas_mode = sgemm_openblas_parallel_mode();
    for (size_t i = 0; i < capacity; ++i) {
        char *label = NULL;
        char *full = NULL;
        if (!strcmp(names, "all")) {
            c[used].impl = i;
            c[used].mod = MOD_NONE;
            full = strdup(sgemm_registry[i].name);
            label = strdup(sgemm_registry[i].name);
            if (!full || !label) {
                die("out of memory");
            }
        } else {
            char *raw_tok = strtok(i ? NULL : copy, ",");
            char *work = strdup(raw_tok);
            if (!work) {
                die("out of memory");
            }
            char *colon = strchr(work, ':');
            if (colon) {
                *colon = '\0';
                if (!colon[1]) {
                    die("empty label after ':'");
                }
                label = strdup(colon + 1);
            }
            full = strdup(work);
            if (!full) {
                die("out of memory");
            }
            if (!label) {
                label = strdup(full);
            }
            if (!label) {
                die("out of memory");
            }
            char *plus = strchr(work, '+');
            if (plus) {
                *plus = '\0';
                if (!strcmp(plus + 1, "prepack")) {
                    c[used].mod = MOD_PREPACK;
                } else if (!strcmp(plus + 1, "nont")) {
                    c[used].mod = MOD_NONT;
                } else {
                    die("unknown candidate modifier (expected +prepack or +nont)");
                }
                if (strcmp(work, "omp_prepack_nt") != 0) {
                    die("+prepack and +nont modifiers are only supported on omp_prepack_nt");
                }
            } else {
                c[used].mod = MOD_NONE;
            }
            c[used].impl = find_impl(work);
            free(work);
        }
        c[used].full_name = full;
        c[used].label = label;
        for (int j = 0; j < used; ++j) {
            if (!strcmp(c[j].label, label)) {
                fprintf(stderr, "label '%s' used twice; write name:label\n", label);
                exit(EXIT_FAILURE);
            }
        }
        const char *name = sgemm_registry[c[used].impl].name;
        c[used].ex_fn = (c[used].mod == MOD_NONT) ? sgemm_find_ex(full) : sgemm_find_ex(name);
        bool omp = !strncmp(name, "omp_", 4);
        bool blas = !strcmp(name, "openblas");
        c[used].threads = (omp || blas) ? threads : 1;
        c[used].workers = (omp || (blas && blas_mode == 2)) && threads > 1;
        c[used].params = sgemm_impl_params(name);
        ++used;
    }
    free(copy);
    *count = used;
    return c;
}

static void free_candidates(struct candidate *c, int cands) {
    for (int i = 0; i < cands; ++i) {
        free(c[i].full_name);
        free(c[i].label);
    }
    free(c);
}

/* ---------- main ---------- */

int main(int argc, char **argv) {
    struct options o = parse_options(argc, argv);
    check_distinct_outputs(&o);

    /* Open counters before anything can start a thread (OpenMP pool, OpenBLAS). */
    char pmu_status[160];
    struct pmu pmu = open_pmu(o.pmu_mode, pmu_status, sizeof(pmu_status));

    /* select_impls() validates the list (empty items, unknown names) before parsing. */
    bool *selected = select_impls(o.names);
    int cands = 0;
    struct candidate *cand = parse_candidates(o.names, o.threads, &cands);
    if (o.design == ABBA && cands != 2) {
        die("--design abba needs exactly 2 candidates (e.g. openblas:A1,openblas:A2)");
    }
    if (o.design == WILLIAMS && cands != 3) {
        die("--design williams needs exactly 3 candidates");
    }
    if ((size_t)o.blocks * (size_t)slots_per_block(o.design, cands) > MAX_SLOTS) {
        die("--blocks times slots per block is too large");
    }

    size_t nsizes = 0;
    struct shape *shapes = parse_shapes(o.dimensions, &nsizes);
    for (size_t i = 0; i < nsizes; ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (shapes[i].m == shapes[j].m && shapes[i].n == shapes[j].n &&
                shapes[i].k == shapes[j].k && shapes[i].is_square == shapes[j].is_square) {
                die("--sizes lists a size twice; run it again in a separate process");
            }
        }
        frozen_k(o.batch, shapes[i]);  /* a frozen table must cover every size up front */
    }
    if (o.design != ROUNDS && !strcmp(o.batch, "auto")) {
        fprintf(stderr, "note: auto K suits Tier 2 pilots; formal sessions should freeze K "
                        "with --batch N:K,... (section 4.4)\n");
    }

    configure_threads(o.threads, selected);
    free(selected);

    int team = 1;
    bool any_serial = false;
    bool any_blas = false;
    for (int i = 0; i < cands; ++i) {
        team = cand[i].workers ? o.threads : team;
        any_serial = any_serial || !cand[i].workers;
        any_blas = any_blas || !strcmp(sgemm_registry[cand[i].impl].name, "openblas");
    }
    /* pthread OpenBLAS starts its own pool before main(): no inherited PMU, no probe. */
    if (any_blas && o.threads > 1 && sgemm_openblas_parallel_mode() == 1 && !o.allow_unpinned) {
        die("pthread OpenBLAS: its workers cannot be placement-checked or PMU-counted; "
            "link the OpenMP build (libopenblaso) or pass --allow-unpinned");
    }
    if (team > 1 && any_serial) {
        fprintf(stderr, "warning: single-thread and pool candidates share this process; "
                        "pool workers spin for a few ms after each parallel slot and are "
                        "counted in the next slot's cycles and CPU time (use enough "
                        "--warmup or separate runs)\n");
    }
    struct placement start_place = probe_placement(team);
    printf("placement=%s team=%d:", start_place.kind, team);
    for (int i = 0; i < start_place.count; ++i) {
        printf(" %d@cpu%d", start_place.threads[i].omp_id, start_place.threads[i].cpu);
    }
    putchar('\n');
    if (strcmp(start_place.kind, "pinned_1to1") && !o.allow_unpinned) {
        fprintf(stderr, "placement is %s, not pinned_1to1 (one logical CPU per thread, "
                        "distinct cores): pin 1T with taskset -c <cpu>; for teams use "
                        "OMP_PLACES=cores OMP_PROC_BIND=close under a taskset that excludes "
                        "SMT siblings (e.g. 0-7); or pass --allow-unpinned\n",
                start_place.kind);
        close_pmu(&pmu);
        free_placement(start_place);
        free_candidates(cand, cands);
        free(shapes);
        return EXIT_FAILURE;
    }
    if (o.coverage) {
        open_tid_counters(&pmu, team);
    }

    char run_id[96];
    {
        time_t wall = time(NULL);
        struct tm utc;
        char stamp[32] = "unknown";
        if (gmtime_r(&wall, &utc)) {
            strftime(stamp, sizeof(stamp), "%Y%m%dT%H%M%SZ", &utc);
        }
        /* Random suffix: second + PID alone collide across PID namespaces. */
        snprintf(run_id, sizeof(run_id), "%s-%d-%016" PRIx64, stamp, (int)getpid(),
                 random_u64());
    }
    const char *session = o.session ? o.session : run_id;

    char host[256] = "unknown";
    char model[512] = "unknown";
    char microcode[64] = "unknown";
    if (gethostname(host, sizeof(host))) {
        strcpy(host, "unknown");
    }
    cpu_model(model, sizeof(model), microcode, sizeof(microcode));

    char *affinity = NULL;
    {
        size_t bytes = cpu_mask_bytes();
        cpu_set_t *mask = CPU_ALLOC(bytes * 8);
        if (!mask || sched_getaffinity(0, bytes, mask)) {
            die("sched_getaffinity failed");
        }
        affinity = format_cpus(mask, bytes);
        CPU_FREE(mask);
    }

    int *batch_of = allocate(nsizes * (size_t)cands * sizeof(int));
    uint64_t *batch_nt_calls = calloc(nsizes * (size_t)cands, sizeof(uint64_t));
    uint64_t *cand_nt_calls = calloc((size_t)cands, sizeof(uint64_t));
    if (!batch_nt_calls || !cand_nt_calls) {
        die("out of memory");
    }
    struct rect_inputs *layout = allocate(nsizes * sizeof(*layout));  /* page offsets per shape */
    struct call_ctx *ctxs = allocate((size_t)cands * sizeof(*ctxs));
    bool need_bias = (o.epi_mode == EPI_BIAS || o.epi_mode == EPI_BIAS_RELU ||
                      o.epi_mode == EPI_BETA_BIAS_RELU);
    bool any_prepack = false;
    for (int i = 0; i < cands; ++i) {
        any_prepack = any_prepack || (cand[i].mod == MOD_PREPACK);
    }
    uint64_t rng = o.seed;
    FILE *raw = o.raw_path ? open_csv(o.raw_path, raw_header) : NULL;
    FILE *csv = o.csv_path ? open_csv(o.csv_path, summary_header) : NULL;
    check_open_outputs(raw, csv, o.meta_path);
    struct sample *slot_samples = allocate((size_t)o.reps * sizeof(struct sample));
    struct series *series = calloc((size_t)cands, sizeof(*series));
    if (!series) {
        die("out of memory");
    }
    for (int i = 0; i < cands; ++i) {
        series[i].tid_acc = calloc((size_t)(pmu.tid_count ? pmu.tid_count : 1), sizeof(double));
        if (!series[i].tid_acc) {
            die("out of memory");
        }
    }
    int64_t limit_ns = isfinite(o.limit) ? (int64_t)(o.limit * 1e9) : INT64_MAX;
    bool gate_incomplete = false;

    printf("run_id=%s design=%s blocks=%d seed=%" PRIu64 " pmu=%s\n",
           run_id, design_name(o.design), o.blocks, o.seed, pmu.on ? "on" : "off");
    printf("%-22s %-22s %7s %6s %8s %7s %12s %12s %12s %5s %10s %9s %9s %8s %8s\n",
           "label", "impl", "threads", "N", "K", "samples", "median_s", "p95_s", "p99_s",
           "tail", "GFLOPS", "FLOP/cyc", "Gcyc/cpus", "occup", "f_ratio");

    for (size_t si = 0; si < nsizes; ++si) {
        struct shape sh = shapes[si];
        struct rect_inputs m = make_rect_inputs(sh, need_bias);
        if (o.epi_mode == EPI_BETA_BIAS_RELU || o.epi_mode == EPI_BETA1) {
            for (size_t ci = 0; ci < m.c_count; ++ci) {
                m.c[ci] = 0.25f;
            }
        }
        layout[si] = m;
        printf("layout N=%s A%%4096=%u B%%4096=%u C%%4096=%u %s\n", sh.text, m.page_offset[0],
               m.page_offset[1], m.page_offset[2],
               m.layout_checked ? "(checked: +64 B)" : "(below 128 KiB: not checked)");

        struct sgemm_epilogue ep_cfg = {
            .alpha = (o.epi_mode == EPI_BETA_BIAS_RELU) ? 0.5f : 1.0f,
            .beta = (o.epi_mode == EPI_BETA_BIAS_RELU) ? 0.5f :
                    ((o.epi_mode == EPI_BETA1) ? 1.0f : 0.0f),
            .bias = need_bias ? m.bias : NULL,
            .bias_mode = need_bias ? SGEMM_BIAS_PER_COL : SGEMM_BIAS_NONE,
            .act = (o.epi_mode == EPI_RELU || o.epi_mode == EPI_BIAS_RELU ||
                    o.epi_mode == EPI_BETA_BIAS_RELU) ? SGEMM_ACT_RELU : SGEMM_ACT_NONE
        };
        const struct sgemm_epilogue *ep_ptr = (o.epi_mode == EPI_NONE) ? NULL : &ep_cfg;

        struct sgemm_packed_b *packed_b = any_prepack
            ? sgemm_prepack_b(sh.k, sh.n, m.b, sh.n, o.threads)
            : NULL;
        for (int i = 0; i < cands; ++i) {
            ctxs[i] = make_call_ctx(&o, &cand[i], sh, ep_ptr, packed_b);
        }

        int *k = &batch_of[si * (size_t)cands];
        choose_batches(&o, cand, ctxs, cands, m, sh, k);

        int nslots = 0;
        struct slot *slots = build_schedule(o.design, cands, o.blocks, &rng, &nslots);
        for (int i = 0; i < cands; ++i) {
            series[i].count = 0;
            for (int t = 0; t < pmu.tid_count; ++t) {
                series[i].tid_acc[t] = 0.0;
            }
        }

        for (int s = 0; s < nslots; ++s) {
            const struct slot *sl = &slots[s];
            const struct candidate *c = &cand[sl->cand];
            const struct call_ctx *ctx = &ctxs[sl->cand];
            int kc = k[sl->cand];

            if (o.epi_mode == EPI_BETA_BIAS_RELU || o.epi_mode == EPI_BETA1) {
                for (size_t ci = 0; ci < m.c_count; ++ci) {
                    m.c[ci] = 0.25f;
                }
            }

            /*
             * Warm up in whole batches (W * K calls): small sizes with large K are warmed
             * as long as a timed batch lasts, which also outlasts the few ms that pool
             * workers keep spinning after the previous parallel slot. Under a budget the
             * first warm batch sizes the plan: warmup gets what the R timed batches leave,
             * but at least one batch. At least one timed batch always runs.
             */
            int64_t slot_start = mono_ns();
            int warm_target = o.warmup;
            for (int w = 0; w < warm_target; ++w) {
                int64_t t0 = mono_ns();
                run_calls(ctx, m, kc);
                int64_t batch_ns = mono_ns() - t0;
                if (w == 0 && limit_ns != INT64_MAX && batch_ns > 0) {
                    int64_t affordable = limit_ns / batch_ns;
                    int64_t spare = affordable - o.reps;
                    warm_target = (int)(spare < 1 ? 1 : (spare < o.warmup ? spare : o.warmup));
                }
            }

            unsigned long long nt_before = sgemm_v18_nt_calls();
            int got = 0;
            while (got < o.reps && (got == 0 || mono_ns() - slot_start < limit_ns)) {
                struct sample *x = &slot_samples[got];
                bracket(&pmu, ctx, m, kc, x, series[sl->cand].tid_acc);
                x->block = sl->block;
                x->slot = sl->index;
                x->rep = got;
                x->empty_wall = x->empty_cycles = -1;
                if (o.empty_window) {
                    struct sample e;
                    bracket(&pmu, ctx, m, 0, &e, NULL);
                    x->empty_wall = e.wall;
                    x->empty_cycles = e.valid ? e.cycles : -1;
                }
                ++got;
            }
            unsigned long long dnt = sgemm_v18_nt_calls() - nt_before;
            batch_nt_calls[si * (size_t)cands + (size_t)sl->cand] += (uint64_t)dnt;
            cand_nt_calls[sl->cand] += (uint64_t)dnt;
            if (got < o.reps && o.design != ROUNDS) {
                fprintf(stderr, "warning: N=%s %s block %d slot %d stopped at %d/%d batches "
                                "(--max-seconds); paired analysis should use slot medians\n",
                        sh.text, c->label, sl->block, sl->index, got, o.reps);
            }

            for (int r = 0; r < got; ++r) {
                const struct sample *x = &slot_samples[r];
                push(&series[sl->cand], *x);
                if (!raw) {
                    continue;
                }
                fprintf(raw, "%s,", run_id);
                csv_field(raw, session);
                fprintf(raw, ",%s,%d,%d,%s,", design_name(o.design), x->block, x->slot, sl->seq);
                csv_field(raw, c->label);
                fputc(',', raw);
                csv_field(raw, c->full_name);
                fprintf(raw, ",%s,%d,%d,hot,%d,%" PRId64 ",%" PRId64 ",%" PRId64,
                        sh.text, c->threads, kc, x->rep, x->start, x->wall, x->proc);
                opt_int(raw, x->task);
                opt_int(raw, x->cycles);
                opt_int(raw, x->ref);
                opt_int(raw, x->enabled);
                opt_int(raw, x->running);
                fprintf(raw, ",%d", x->valid);
                opt_int(raw, x->empty_wall);
                opt_int(raw, x->empty_cycles);
                opt_int(raw, x->tid_cycles);
                fputc('\n', raw);
            }
            if (raw) {
                flush_or_die(raw);
            }
        }
        free(slots);
        if (packed_b) {
            sgemm_free_packed_b(packed_b);
        }
        checksum(m);
        free_rect_inputs(m);

        char stamp[32] = "unknown";
        time_t wall = time(NULL);
        struct tm utc;
        if (gmtime_r(&wall, &utc)) {
            strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &utc);
        }
        for (int i = 0; i < cands; ++i) {
            const struct candidate *c = &cand[i];
            const char *name = c->full_name;
            struct summary r = summarize(&series[i], sh, k[i]);
            printf("%-22s %-22s %7d %6s %8d %7zu %12.6g %12.6g %12.6g %5s %10.4f %9.4g %9.4g "
                   "%8.4g %8.4g\n",
                   c->label, name, c->threads, sh.text, k[i], r.samples, r.median, r.p95, r.p99,
                   k[i] == 1 ? "call" : "batch", r.gflops, r.flop_per_cycle,
                   r.cycles_per_cpu_s * 1e-9, r.occupancy, r.freq_ratio);
            /* Compare with this candidate's own threads: a serial candidate next to an
             * OpenMP pool picks up spinning workers (occupancy ~team) and must be flagged. */
            if (r.occupancy > 1.02 * (double)c->threads) {
                fprintf(stderr, "warning: %s N=%s median occupancy %.3f exceeds its %d "
                                "thread(s)%s\n", c->label, sh.text, r.occupancy, c->threads,
                        r.task_clock ? "" : " (process CPU clock: tick-granular)");
            }
            if (o.coverage || o.empty_window) {
                /* Only batches whose counters (and probes) were never multiplexed. */
                double cov_inh = 0.0, tid = 0.0, emp_inh = 0.0, empty = 0.0;
                size_t cov_n = 0, emp_n = 0;
                for (size_t j = 0; j < series[i].count; ++j) {
                    const struct sample *x = &series[i].v[j];
                    if (x->valid && x->tid_cycles >= 0) {
                        cov_inh += (double)x->cycles;
                        tid += (double)x->tid_cycles;
                        ++cov_n;
                    }
                    if (x->valid && x->empty_cycles >= 0) {
                        emp_inh += (double)x->cycles;
                        empty += (double)x->empty_cycles;
                        ++emp_n;
                    }
                }
                printf("  gate1: ");
                if (o.coverage) {
                    gate_incomplete = gate_incomplete || !cov_n;
                    printf("coverage(inherited/per-thread - 1)=%+.4f%% (%zu/%zu batches)\n",
                           tid > 0 ? (cov_inh / tid - 1.0) * 100.0 : NAN, cov_n,
                           series[i].count);
                    /* Coverage only means something where every worker really computes. */
                    double mean = tid / (double)pmu.tid_count;
                    double lo = INFINITY, hi = 0.0;
                    int idle = 0;
                    for (int t = 0; t < pmu.tid_count; ++t) {
                        double v = series[i].tid_acc[t];
                        lo = v < lo ? v : lo;
                        hi = v > hi ? v : hi;
                        idle += mean > 0 && v < 0.01 * mean;
                    }
                    printf("         per-thread cycles: min/mean=%.3f max/mean=%.3f "
                           "idle(<1%% of mean)=%d/%d\n",
                           mean > 0 ? lo / mean : NAN, mean > 0 ? hi / mean : NAN, idle,
                           pmu.tid_count);
                }
                if (o.empty_window) {
                    gate_incomplete = gate_incomplete || !emp_n;
                    printf("%sempty_window_cycles/batch_cycles=%.4f%% (%zu/%zu batches)\n",
                           o.coverage ? "         " : "",
                           emp_inh > 0 ? empty / emp_inh * 100.0 : NAN, emp_n,
                           series[i].count);
                }
            }
            if (!csv) {
                continue;
            }
            bool single = k[i] == 1;
            csv_field(csv, name);
            fputc(',', csv);
            csv_field(csv, c->label);
            fprintf(csv, ",%s,%d,", sh.text, c->threads);
            csv_field(csv, c->workers ? start_place.allowed_union : affinity);
            fputc(',', csv);
            csv_field(csv, c->params);
            fprintf(csv, ",%s,%d,%zu,%zu", start_place.kind, k[i], r.samples, r.valid);
            opt_double(csv, r.min);
            opt_double(csv, r.median);
            opt_double(csv, single ? r.p95 : NAN);
            opt_double(csv, single ? r.p99 : NAN);
            opt_double(csv, r.p95);
            opt_double(csv, r.p99);
            opt_double(csv, r.gflops);
            opt_double(csv, r.flop_per_cycle);
            opt_double(csv, r.cycles_per_cpu_s);
            opt_double(csv, r.occupancy);
            opt_double(csv, r.freq_ratio);
            fprintf(csv, ",%s,%s,", r.task_clock ? "task_clock" : "process_cputime", run_id);
            csv_field(csv, session);
            fprintf(csv, ",%s,%s,", design_name(o.design), stamp);
            csv_field(csv, host);
            fputc(',', csv);
            csv_field(csv, model);
            fputc('\n', csv);
            flush_or_die(csv);
        }
    }

    struct placement end_place = probe_placement(team);
    bool moved = strcmp(end_place.kind, start_place.kind) != 0;
    for (int i = 0; i < team && !moved; ++i) {
        moved = end_place.threads[i].core != start_place.threads[i].core ||
                end_place.threads[i].cpu != start_place.threads[i].cpu ||
                end_place.threads[i].tid != start_place.threads[i].tid;
    }
    if (moved) {
        fprintf(stderr, "warning: worker placement or identity changed during the run "
                        "(see --meta)\n");
    }

    if (o.meta_path) {
        FILE *f = fopen(o.meta_path, "w");
        if (!f) {
            die("cannot open --meta path");
        }
        struct utsname u;
        bool have_uname = !uname(&u);
        fprintf(f, "{\n  \"run_id\": ");
        json_str(f, run_id);
        fprintf(f, ",\n  \"session_id\": ");
        json_str(f, session);
        fprintf(f, ",\n  \"argv\": [");
        for (int i = 0; i < argc; ++i) {
            fputs(i ? ", " : "", f);
            json_str(f, argv[i]);
        }
        fprintf(f, "],\n  \"design\": \"%s\",\n  \"blocks\": %d,\n  \"seed\": %" PRIu64
                   ",\n  \"warmup\": %d,\n  \"reps\": %d,\n  \"min_batch_ms\": %.6g,"
                   "\n  \"max_seconds\": ",
                design_name(o.design), o.blocks, o.seed, o.warmup, o.reps, o.min_batch_ms);
        if (isfinite(o.limit)) {
            fprintf(f, "%.6g", o.limit);
        } else {
            fputs("null", f);
        }
        if (o.epi_mode != EPI_NONE) {
            double e_alpha = (o.epi_mode == EPI_BETA_BIAS_RELU) ? 0.5 : 1.0;
            double e_beta = (o.epi_mode == EPI_BETA_BIAS_RELU) ? 0.5 :
                            ((o.epi_mode == EPI_BETA1) ? 1.0 : 0.0);
            fprintf(f, ",\n  \"epilogue\": ");
            json_str(f, epi_mode_name(o.epi_mode));
            fprintf(f, ",\n  \"epilogue_alpha\": %.6g,\n  \"epilogue_beta\": %.6g", e_alpha, e_beta);
        }
        fprintf(f, ",\n  \"v18_nt_calls\": %llu", sgemm_v18_nt_calls());
        fprintf(f, ",\n  \"cache_mode\": \"hot\",\n  \"threads\": %d,\n  \"batch_spec\": ",
                o.threads);
        json_str(f, o.batch);
        fprintf(f, ",\n  \"batch\": [");
        for (size_t i = 0; i < nsizes; ++i) {
            for (int j = 0; j < cands; ++j) {
                fprintf(f, "%s\n    {\"N\": ", i || j ? "," : "");
                if (shapes[i].is_square) {
                    fprintf(f, "%d", shapes[i].n);
                } else {
                    json_str(f, shapes[i].text);
                }
                fprintf(f, ", \"label\": ");
                json_str(f, cand[j].label);
                fprintf(f, ", \"K\": %d, \"v18_nt_calls\": %llu}",
                        batch_of[i * (size_t)cands + (size_t)j],
                        (unsigned long long)batch_nt_calls[i * (size_t)cands + (size_t)j]);
            }
        }
        fprintf(f, "],\n  \"layout_contract\": {\"mmap_threshold\": %d, \"page_offset\": %d},"
                   "\n  \"layout\": [", INPUT_MMAP_THRESHOLD, INPUT_PAGE_OFFSET);
        for (size_t i = 0; i < nsizes; ++i) {
            fprintf(f, "%s\n    {\"N\": ", i ? "," : "");
            if (shapes[i].is_square) {
                fprintf(f, "%d", shapes[i].n);
            } else {
                json_str(f, shapes[i].text);
            }
            fprintf(f, ", \"a_mod4096\": %u, \"b_mod4096\": %u, "
                       "\"c_mod4096\": %u, \"checked\": %s}",
                    layout[i].page_offset[0], layout[i].page_offset[1], layout[i].page_offset[2],
                    layout[i].layout_checked ? "true" : "false");
        }
        fprintf(f, "],\n  \"candidates\": [");
        for (int i = 0; i < cands; ++i) {
            fprintf(f, "%s\n    {\"label\": ", i ? "," : "");
            json_str(f, cand[i].label);
            fprintf(f, ", \"impl\": ");
            json_str(f, cand[i].full_name);
            fprintf(f, ", \"threads\": %d, \"omp_workers\": %s, \"params\": ",
                    cand[i].threads, cand[i].workers ? "true" : "false");
            json_str(f, cand[i].params);
            fprintf(f, ", \"v18_nt_calls\": %llu}", (unsigned long long)cand_nt_calls[i]);
        }
        fprintf(f, "],\n  \"pmu\": {\"active\": %s, \"status\": ", pmu.on ? "true" : "false");
        json_str(f, pmu_status);
        fprintf(f, ", \"events\": [\"cycles:u\", \"ref-cycles:u\", \"task-clock\"], "
                   "\"inherit_thread\": true, \"empty_window\": %s, "
                   "\"per_thread_coverage\": %s},\n  \"cpu_time_source\": \"%s\",\n  \"env\": {",
                o.empty_window ? "true" : "false", o.coverage ? "true" : "false",
                pmu.on ? "task_clock" : "process_cputime");
        for (size_t i = 0; i < sizeof(env_keys) / sizeof(env_keys[0]); ++i) {
            fprintf(f, "%s\"%s\": ", i ? ", " : "", env_keys[i]);
            json_str(f, getenv(env_keys[i]));
        }
        fprintf(f, "},\n  \"openblas_config\": ");
        json_str(f, sgemm_openblas_config());
        fprintf(f, ",\n  \"openblas_avx2_config\": ");
        json_str(f, sgemm_openblas_avx2_config());
        fprintf(f, ",\n  \"openblas_parallel_mode\": %d,\n  \"compiler\": ",
                sgemm_openblas_parallel_mode());
        json_str(f, "GCC " __VERSION__);
        fprintf(f, ",\n  \"hostname\": ");
        json_str(f, host);
        fprintf(f, ",\n  \"cpu_model\": ");
        json_str(f, model);
        fprintf(f, ",\n  \"microcode\": ");
        json_str(f, microcode);
        fprintf(f, ",\n  \"kernel\": ");
        json_str(f, have_uname ? u.release : NULL);
        fprintf(f, ",\n  \"kernel_version\": ");
        json_str(f, have_uname ? u.version : NULL);
        fprintf(f, ",\n  \"ac_online\": ");
        json_ac_online(f);
        fprintf(f, ",\n  \"process_affinity\": ");
        json_str(f, affinity);
        fprintf(f, ",\n");
        json_cgroup(f);
        json_cpufreq(f, &start_place);
        fprintf(f, "  \"placement_start\": ");
        json_placement(f, &start_place);
        fprintf(f, ",\n  \"placement_end\": ");
        json_placement(f, &end_place);
        fprintf(f, ",\n  \"placement_changed\": %s,\n  \"gate1_incomplete\": %s,"
                   "\n  \"checksum\": ",
                moved ? "true" : "false", gate_incomplete ? "true" : "false");
        if (isfinite(checksum_sink)) {
            fprintf(f, "%.17g\n}\n", checksum_sink);
        } else {
            fputs("null\n}\n", f);
        }
        if (fclose(f)) {
            die("cannot write --meta");
        }
    }

    if (raw && fclose(raw)) {
        die("raw CSV close failed");
    }
    if (csv && fclose(csv)) {
        die("CSV close failed");
    }
    for (int i = 0; i < cands; ++i) {
        free(series[i].v);
        free(series[i].tid_acc);
    }
    free(series);
    free_candidates(cand, cands);
    free(slot_samples);
    free(ctxs);
    free(cand_nt_calls);
    free(batch_nt_calls);
    free(batch_of);
    free(layout);
    free(shapes);
    free(affinity);
    free_placement(start_place);
    free_placement(end_place);
    close_pmu(&pmu);
    if (gate_incomplete) {
        fprintf(stderr, "link-check probe incomplete: a requested probe got no valid batch\n");
        return EXIT_GATE_INCOMPLETE;
    }
    return 0;
}
