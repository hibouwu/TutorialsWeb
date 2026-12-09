# CPU 单精度矩阵乘法基准

给定两个行主序 FP32 方阵 A、B，计算 C = A × B。所有实现都覆盖写入整个 C。默认构建注册 14 个教程内核和 1 个 OpenBLAS 对照。对于 `1 ≤ N ≤ 46340`，三个矩阵各至少有 `(size_t)N * N` 个 float，C 必须与两个输入分离，A 和 B 可以共用存储。所有入口在 N=0 时直接返回，允许空指针。N 越界或正尺寸下出现空指针时，入口向 stderr 报错并调用 `abort()`。

## 版本

v8 后有两条路线。v9 保留 v8 的打包和分块，提供单核汇编对照；v10 从 v8 的 C 微内核出发，引入 OpenMP 并行。见 [14 步路线](docs/EVOLUTION.md)。

| 版本 | 注册名 | 实现特点 |
| --- | --- | --- |
| v0 | `naive` | `i-j-k` 三重循环 |
| v1 | `ikj` | 清零 C，按 `i-k-j` 顺序更新连续列 |
| v2 | `blocked` | 在三个维度分块，默认边长 64 |
| v3 | `avx2_8x8` | 在原矩阵上执行 AVX2/FMA 8×8 微内核，首个 K 块覆盖 C |
| v4 | `avx2_gotoblas_pack` | 五层循环，按微面板打包 A、B，尾块经临时缓冲写回 |
| v5 | `avx2_unroll` | 深度循环显式展开四次，单独处理余数 |
| v6 | `avx2_prefetch` | 预取打包面板与原矩阵的后续缓存行 |
| v7 | `avx2_params_tuned` | 6×16 微内核，12 个 YMM 累加器 |
| v8 | `avx512_params_tuned` | 12×32 微内核，24 个 ZMM 累加器，尾列分两半掩码写回 |
| v9 | `avx512_asm` | 完整 12×32 块调用手写 AVX-512 汇编，K 展开四次；边缘块走 v8 掩码路径 |
| v10 | `omp_ic` | 单个 OpenMP 并行区静态划分行块，每个活跃线程独立打包 B |
| v11 | `omp_shared_b` | 线程协同打包共享 B，打包和消费结束各有一道隐式栅栏 |
| v12 | `omp_ic_jr` | 在线程间分配行块内的连续列带，线程私有 A |
| v13 | `omp_ccd` | 按 CCD 分层共享 `B_c`，局部双相位原子屏障 + 二维 `(ic, jr)` 调度 |
| 对照 | `openblas` | 多线程 LP64 OpenBLAS，服从同一线程配置 |

带 `tuned` 的名称沿用路线图。每个版本使用自己的一组参数宏，前缀为 `SGEMM_V<k>_`（如 `SGEMM_V6_MR`、`SGEMM_V13_KC`），v2、v3 的块宽为 `SGEMM_V2_BS`、`SGEMM_V3_BS`。源码中的默认值是建模初值，按 `(MR, NR, MC, NC, KC)` 排列，v4–v6 为 `(8, 8, 64, 256, 256)`，v7 为 `(6, 16, 144, 480, 256)`，v8–v12 为 `(12, 32, 144, 480, 160)`，v13 为 `(12, 32, 72, 512, 160)`。正式参数由 `experiments/search.sh` 搜参后锁定在 `src/sgemm_tuned.h`（[实验方案](docs/EXPERIMENT_PLAN.md) §3），优先于源码默认值；C 编译宏又优先于锁定值，例如 `-DCMAKE_C_FLAGS="-DSGEMM_V13_MC=120 -DSGEMM_V13_MR=12"`。CSV 与 meta 的 `params` 列记录每个内核实际编进去的参数。AVX-512 支持 16 或 32 列。v9 的形状只要有效且不同于 12×32，就改用 C 微内核。

工作区按需扩容，微面板起点按 64 B 对齐，分配末尾保留 256 B 零填充。每个线程复用自己的 A、B 缓冲，调用线程另有一块可借给整个 OpenMP 团队的共享 B。v6 起的版本有预取参数：微内核预取距离 `SGEMM_V<k>_PREFETCH_A_LINES`、`SGEMM_V<k>_PREFETCH_B_LINES` 的单位为缓存行，范围 0–4，0 关闭该流（v9 的汇编内核读同一对宏）；原矩阵打包分别使用 `SGEMM_V<k>_PACK_A_LINES` 和 `SGEMM_V<k>_PACK_B_ROWS`；`SGEMM_V<k>_PREFETCH_C=1` 在计算前预取 C 的有效行，默认为 0。v7 起的 `SGEMM_V<k>_SCHEDULE_FENCE` 默认取 1，置 0 关闭双向量 C 微内核的编译器调度屏障。

## 构建和校验

以下命令从本目录执行。需要 CMake、支持 AVX2/FMA 与 AVX-512F 的 x86 CPU，以及支持相应 intrinsics 的 Linux C11 编译器。构建使用 `-O3 -march=native -Wall -Wextra`，保留默认浮点语义，不启用 `-ffast-math`。请在测量机器上构建。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bench --list
./build/verify --impl all --threads 1
./build/verify --impl all --threads 3
```

OpenMP 和 OpenBLAS 默认启用。`-DENABLE_OPENMP=OFF` 排除四个 `omp_*` 内核，`-DUSE_OPENBLAS=OFF` 排除库对照。启用 OpenBLAS 时依次检查 `openblaso`、`openblasp`、`openblas`，要求 LP64 和多线程后端。`bench` 与 `verify` 均接受 `--threads T`，默认 1。该参数控制 OpenMP 与 OpenBLAS 的线程配置，v0–v9 始终为单线程。两个程序都在计算前输出请求线程数、实际 OpenMP 团队大小、OpenBLAS 线程数及并行模式。选择 `omp_*` 且请求多线程时，实际团队大小必须与请求相等。OpenBLAS 模式 2 表示 OpenMP，1 表示 pthreads；未编入时显示模式 −1、线程数 0。

默认校验 29 个尺寸，从 1 到 769，包含 255/256/257 和 511/512/513。可用 `--sizes` 指定子集。每组随机输入使用固定种子 42，元素范围为 [-1, 1)。每个实现连续计算两次，分别预填 NaN 和 −777，每次均检查 C 两侧的保护区，并逐字节比对调用前后的 A、B。每个实现还要通过 N=0 的哨兵与空指针测试。负尺寸、超限尺寸和正尺寸的三个空指针用例分别在子进程中执行，同时核对诊断内容和 SIGABRT。在 1、7、31、65、193、385 上另测 A、B、C 同时偏移 4 B；在 513 的对齐和 +4 B 两种布局，以及 769 的对齐布局上，让首、中、末 K 坐标同时贡献权重 1、100、10000，要求结果逐元素精确相等。769 覆盖默认 KC=384 的 v13 的第三个面板。193 还会让两个调用线程同时对各自的矩阵求平方，检验工作区隔离和 A、B 共用存储。随机用例独立以 double 乘加。逐元素最大绝对误差须满足

```text
max|C - C_ref| ≤ 1e-5 × N × max|A| × max|B|
```

每个输出是 N 个乘积之和，右侧按项数及单项乘积的最大幅度缩放。系数取 1e-5，给本组随机输入的 FP32 舍入和不同内核的累加顺序留出余量。这是回归测试的经验容差。任一组合失败时程序返回非零。

## 测量与复现

测量规则以 [docs/METHODOLOGY.md](docs/METHODOLOGY.md) 为准（下文“§x.y”指其章节）。正式实验按 §4.1 锁定非睿频基准档，并满足其后台条件（电池不在充电、关闭 WiFi、不开 IDE 和编码代理）；实验脚本开头由 `scripts/preflight.sh` 检查，不满足即拒绝运行，`FORCE=1` 强制运行的结果不作正式结果；用 `scripts/measure.sh <脚本>` 运行可在测量期间自动关闭 WiFi、结束后恢复。`setup_env.sh` 的 `FREQ` 默认 4000MHz，正式测量须显式传 `FREQ=2401MHz`。

环境脚本需要 root 权限，CPU 列表优先读取 `CPUS`（如 `0-7`、`0-3,8-11`、`0-15`），未设时读取 `CORE`，默认逻辑核 2。setup 在修改前把涉及的 cpufreq policy 的 governor、最低/最高频率，以及 policy 和全局 Boost 的原值写入 `/run/cpu-sgemm-env.snapshot`。全局 Boost 从开切到关时可能影响其他 CPU，因此快照覆盖所有 policy；频率和 governor 设置仍只针对所选核。已有待恢复的快照时，重复 setup 会退出。随后脚本关闭 Boost，设置 performance 和目标频率，并清理页缓存。restore 按快照恢复并回读，成功后删除快照；没有快照时，按所选核回退到 powersave、800–5500 MHz 并启用 Boost。

```bash
sudo env CPUS=0-7 FREQ=2401MHz ./scripts/setup_env.sh
CPUS=0-7 ./scripts/run_all.sh --threads 8
sudo ./scripts/restore_env.sh
```

正式实验按[实验方案](docs/EXPERIMENT_PLAN.md)的循环使用 [experiments/](experiments/README.md) 下的脚本：搜参（`search.sh`）、瓶颈剖析（`profile.sh`）、曲线扫描（`curve_1t.sh`）和配对比较（`paired_1t.sh`）。`run_all.sh` 只做 Tier 1 总览：
- 逐核检查 governor；
- 构建后用 `verify` 校验；
- 在一个进程里测量全部实现，输出 `results/<主机名>/<时间戳>{.csv,-raw.csv,-meta.json}`。

短测可以直接运行：

```bash
taskset -c 2 ./build/bench --impl naive,openblas --sizes 64,128,256 --reps 10 \
    --raw build/smoke-raw.csv --csv build/smoke.csv --meta build/smoke-meta.json
```

### 预实验（§6.1）

正式实验之前先做一次预实验，确认机器、系统设置和测量程序可信，并定下后面要用的参数（是否拆流、公共 K 表、调度方式）。测量代码、构建方式、策略或隔离方式改动后要重做。脚本在 `scripts/prelim/`，结果写到 `results/prelim/<时间戳>-<模式>/`（不进 git）。

| 项目 | 怎么跑 | 看什么 |
| :--- | :--- | :--- |
| 链路核验 | 手动：bench 的 `--pmu-coverage`、`--empty-window`；PMU 开关偏移用 `scripts/prelim/pmu_offset.py` 分析 | 覆盖偏差 < 0.05%；空窗口与 PMU 偏移决定是否拆流 |
| 频率稳定性检验 | `ONLY=freq` | `freq-report.txt`：相邻批频率比超过 0.25% 的次数、C/R 趋势、核间离散 |
| 核隔离裁决 | 暂未执行，默认普通调度 | |
| A/A 零点检查 | `ONLY=aa` | `aa-1T-ci.txt`、`aa-8T-ci.txt`：每个尺寸都是 `equivalent`（θ = 0.5%）；冻结的 K 表在 `aa-ktable-*.txt` |

```bash
sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh
scripts/measure.sh bash scripts/prelim/run.sh             # 频率稳定性 + A/A，约 25 分钟
ONLY=freq scripts/measure.sh bash scripts/prelim/run.sh   # 只测频率稳定性，约 8 分钟
```

在纯终端里运行，不开 VS Code、IDE agent 和 Claude Code，运行期间不用桌面。`ONLY=aa` 只做 A/A（约 17 分钟）；`ONLY=aa-order` 是可选的 A/A 列表顺序测试（约 7 分钟）。

### bench 的测量方式

- **绑核是硬性要求。** 放置不是 `pinned_1to1`（每个线程只允许 1 个逻辑 CPU，且各线程分属不同物理核）时，bench 拒绝运行。
  - 单线程：用 `taskset -c 2` 绑定。
  - 多线程：设置 `OMP_DYNAMIC=false OMP_PLACES=cores OMP_PROC_BIND=close`，并用不含 SMT 兄弟核的 `taskset`，如 `0-7`。
  - 下列环境变量会让库静默缩减线程数，出现时直接报错退出：`OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`GOTO_NUM_THREADS` 与 `--threads` 不一致；`OMP_DYNAMIC` 不是 `false`；`OMP_ADAPTIVE>0`。
  - 只有用到线程池的候选才会建池。
- **调度设计**（`--design`，§5.1）：
  - `rounds`（默认，Tier 1）：每个规模内正序、逆序交替，默认 4 轮；
  - `abba`：2 个候选，ABBA/BAAB 块，默认 8 块；
  - `williams`：3 个候选，6 排列周期，默认 2 个周期。
  - 外层循环是规模 N。同一 N 的所有候选共用一组矩阵，`C` 只在该 N 全部测完后读一次。`--impl` 的顺序会被遵守，`name:label` 可以给同一实现挂两个标签做 A/A。
- **每个槽**：先预热 `--warmup` 批（默认 5），再计时 `--reps` 批（默认 20）。每批连续调用 K 次，用 `CLOCK_MONOTONIC` 计时。
  - K 的选择（`--batch`，§4.4）：
    - 默认自动选择，目标批长 2 ms（`--min-batch-ms`）；
    - `rounds` 下每个候选各自选 K，`abba`/`williams` 下所有候选共用最快候选的 K；
    - 正式 Tier 2 会话用 `--batch N:K,...` 冻结 K。
  - `--max-seconds` 是每个槽的预算（含预热），默认不限。正式 Tier 2 实验不要设置它，否则被截断的块无法进入配对推断。
- **硬件计数器**（`--pmu auto|on|off`）：用可继承的 `cycles:u`、`ref-cycles:u` 和 `task-clock` 分解 $W/T_\text{wall} = (W/C_u)(C_u/T_\text{proc})(T_\text{proc}/T_\text{wall})$（§3.2）。
  - 需要 `perf_event_paranoid ≤ 2`。
  - 打不开计数器时，`auto` 退回进程 CPU 时钟并告警，`on` 直接报错。
- **链路核验探针**（§6.1）：`--pmu-coverage` 和 `--empty-window`，两者分开运行。
- **退出码**：0 正常；1 出错；2 表示请求的链路核验探针在采集完成后没有任何有效批。
- **输出**（§6.2），所有统计量都不截尾：
  - `--raw`：每批一行，追加写入；
  - `--csv`：每个 `(候选, N)` 一行，追加写入。列含 `min_s`、`median_s`、`call_p95/p99_s`（仅 K=1）、`batch_mean_p95/p99_s`、以中位耗时计的 `gflops`、`flop_per_cycle`、`cycles_per_cpu_s`、`occupancy`、`freq_ratio`、`cpu_time_source`；
  - `--meta`：JSON 环境快照，含编译器、内核、微码、cpufreq、cgroup、环境变量、开始与结束时的放置探针、每个 `(N, label)` 的 K。
  - 向表头不同的旧 CSV 追加会报错；三个输出路径（含链接）必须互不相同。
- **Tier 2 统计**（§5.3）：`scripts/tier2_ci.py` 读取 raw 和每个进程的 meta。**推断单位是独立进程**，不是块。
  - 计算顺序：槽内中位数 → 块内配对对数差 → 进程内对块求均值 → 跨进程的 t 区间。
  - 剔除规则：结构不完整的块（不是完整的 ABBA/BAAB 或 Williams 周期、批数不足、块内 K 不一致）会被剔除并写明原因。
  - 配置不同的进程分开报告，不会合并；所以同一比较的所有进程须用同一 K 表（`experiments/lib.sh` 的 `paired_compare` 在 `BATCH=auto` 时由第一个进程标定后冻结）。
  - 输出：几何加速比、增益 g 的 95%/99% 置信区间和判定结论、各进程的效应、要达到指定功效所需的进程数（非中心 t），以及配对频率比检查（超过 0.25% 时向 stderr 告警）。
  - 多个比较须同时成立时加 `--comparisons M`（Bonferroni）。
  - `--plan-only`：盲态定容，只输出进程间标准差和所需进程数，不显示效应、区间和判定；最后一行是 `processes_needed_max=<n|none>`。
  - 退出码：0 正常；1 输入错误；2 表示有规模不足 2 个含完整块的进程。

```bash
python3 scripts/tier2_ci.py raw.csv --meta meta-*.json --base avx2_unroll --new avx2_prefetch \
    --threshold 0.01 --confidence 0.95 --csv ci.csv
```

## 画图

使用 Python 3 和 matplotlib，可在无图形界面的环境中执行。

```bash
python3 scripts/plot.py build/smoke.csv -o build/gflops.svg
```

横轴 N 使用以 2 为底的对数刻度，纵轴为 GFLOPS。每条线对应同一组 `(label, threads, affinity, params)`（label 默认等于实现名），不同 CPU 列表或分块参数分别绘线。旧 CSV 缺少 `threads` 时按 1 线程读取，缺少 `affinity` 时标为 unknown，缺少 `params` 时标为 `-`。同一条线在同一规模的多轮测量取 GFLOPS 算术平均值。

## 新增一个版本

1. 新建 `src/vN_xxx.c`（N 换成数字），定义与 `sgemm_fn` 签名一致的函数。它要接受任意受支持的正整数尺寸，包括非整块边长。
2. 在 `src/registry.c` 的 `TUTORIAL_KERNELS(X)` 或 `PARALLEL_KERNELS(X)` 中按版本顺序登记，如下所示。行尾反斜杠用于连接下一项。第三项是参数字符串：没有可调参数时写 `no_params`；有参数时，参数宏命名为 `SGEMM_VN_*`，源码中导出 `const char sgemm_vN_params[]`（用 `src/runtime.h` 的 `SGEMM_BLOCK_STR` 等宏拼接），并在 `registry.c` 中声明。

   ```c
   X("xxx", xxx_sgemm, no_params) \
   ```

3. 运行 `cmake --build build -j`。CMake 自动收集 `src/v[0-9]*.c`，注册表同时生成函数声明和条目。用 `taskset -c 2 ./build/verify --impl xxx` 校验，通过后即可用 `taskset -c 2 ./build/bench --impl xxx` 测量（bench 默认拒绝未绑核的放置，见上文）。
