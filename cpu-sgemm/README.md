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
| v13 | `omp_params_tuned` | 独立的多核五参数，默认 8×32 微内核 |
| 对照 | `openblas` | 多线程 LP64 OpenBLAS，服从同一线程配置 |

带 `tuned` 的名称沿用路线图。当前五参数为建模初值。按 `(MR, NR, MC, NC, KC)` 排列，v4–v6 为 `(8, 8, 64, 256, 256)`，v7 为 `(6, 16, 144, 480, 256)`，v8–v12 为 `(12, 32, 144, 480, 160)`，v13 为 `(8, 32, 96, 512, 384)`。通过 C 编译宏覆盖，例如 `-DCMAKE_C_FLAGS="-DSGEMM_V13_MC=120 -DSGEMM_V13_MR=12"`。对应前缀为 `SGEMM_PACK_`、`SGEMM_V7_`、`SGEMM_V8_`、`SGEMM_V13_`。AVX-512 支持 16 或 32 列。覆盖 v8 形状后，只要形状有效且不同于 12×32，v9 自动使用同一 C 微内核。v2–v3 的块宽由 `SGEMM_BS` 控制。

工作区按需扩容，微面板起点按 64 B 对齐，分配末尾保留 256 B 零填充。每个线程复用自己的 A、B 缓冲，调用线程另有一块可借给整个 OpenMP 团队的共享 B。微内核预取距离 `SGEMM_PREFETCH_A_LINES`、`SGEMM_PREFETCH_B_LINES` 的单位为缓存行，范围 0–4，0 关闭该流。原矩阵打包分别使用 `SGEMM_PACK_A_LINES` 和 `SGEMM_PACK_B_ROWS`。在启用预取的版本中，`SGEMM_PREFETCH_C=1` 在计算前预取 C 的有效行，默认为 0。`SGEMM_SCHEDULE_FENCE` 默认取 1，可单独置 0 关闭双向量 C 微内核的编译器调度屏障。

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

三个脚本使用相同的 CPU 列表，优先读取 `CPUS`（如 `0-7`、`0-3,8-11`、`0-15`），未设时读取 `CORE`，默认逻辑核 2。`run_all.sh` 会逐核检查 governor，用 taskset 将校验和测量绑定到该列表，并把请求的线程数传给两者。

环境脚本需要 root 权限。setup 在修改前将涉及的 cpufreq policy 的 governor、最低和最高频率，以及可读的 policy 和全局 Boost 原值写入 `/run/cpu-sgemm-env.snapshot`。全局 Boost 从开切到关时可能影响其他 CPU，因此快照覆盖所有 policy；频率和 governor 设置仍只针对所选核。有待恢复的快照时，重复 setup 会退出。随后脚本关闭 Boost，设置 performance 和目标频率，并清理页缓存。`FREQ` 可覆盖默认 4000MHz。restore 按快照记录恢复并回读，成功后删除快照。无快照时才按所选核回退至 powersave、800–5500 MHz 和启用 Boost。

```bash
sudo env CPUS=0-7 ./scripts/setup_env.sh
CPUS=0-7 ./scripts/run_all.sh --threads 8
sudo ./scripts/restore_env.sh
```

推荐使用分步独立实验脚本（一步一脚本，产物互不混杂），详见 [experiments/README.md](experiments/README.md)。若使用综合脚本 `run_all.sh`，其 CSV 路径为 `results/<主机名>/<年月日-时分秒>.csv`。如果只需短测，可直接运行

```bash
taskset -c 2 ./build/bench --impl naive,openblas --sizes 64,128,256 \
    --warmup 2 --reps 10 --csv build/smoke.csv
```

- 默认测试 N = 64、128、256、512、1024、2048。每个实现、每个规模都使用 64 字节对齐的矩阵，预热 5 次，再固定重复 20 次。
- 用 CLOCK_MONOTONIC 单独计时每次调用。分配、随机填充和预热均在计时区间外。每次调用后在计时区间外对 C 求和并累加到 volatile 变量。各次重复复用矩阵，保留连续运行产生的缓存状态。
- 耗时升序排列后，首尾各去掉 `floor(实际次数 / 10)` 个样本。少于 10 次时保留全部样本。对保留样本计算均值、总体标准差和中位数。
- 吞吐率 `GFLOPS = 2 × N³ / (均值秒 × 10⁹)`，每次乘加按两次浮点运算计。
- 大规模 naive 可运行 `./scripts/run_all.sh --max-seconds 30`。每个实现和规模独立累计正式调用耗时，达到预算后跳过剩余重复。已开始的一次会跑完，预热仍全数执行。终端和 CSV 中的 `reps` 是裁剪前的实际计时次数，`kept_reps` 是参与统计的次数。
- CSV 以追加模式写入，含该实现的实际线程数 `threads`（单核版本恒为 1）、工作线程或进程的有效 CPU 列表 `affinity`、编译期参数 `params`、UTC 时间戳、主机名和 CPU 型号。向不同表头的旧文件追加时会报错，请为新数据指定新的 CSV 路径。跨运行比较时应同时记录编译器和 OpenBLAS 版本、绑核编号、频率及 Boost 状态。

## 画图

使用 Python 3 和 matplotlib，可在无图形界面的环境中执行。

```bash
python3 scripts/plot.py build/smoke.csv -o build/gflops.svg
```

横轴 N 使用以 2 为底的对数刻度，纵轴为 GFLOPS。每条线对应同一组 `(impl, threads, affinity, params)`，不同 CPU 列表或分块参数分别绘线。旧 CSV 缺少 `threads` 时按 1 线程读取，缺少 `affinity` 时标为 unknown，缺少 `params` 时标为 `-`。同一条线在同一规模的多轮测量取 GFLOPS 算术平均值。

## 新增一个版本

1. 新建 `src/vN_xxx.c`（N 换成数字），定义与 `sgemm_fn` 签名一致的函数。它要接受任意受支持的正整数尺寸，包括非整块边长。
2. 在 `src/registry.c` 的 `TUTORIAL_KERNELS(X)` 或 `PARALLEL_KERNELS(X)` 中按版本顺序登记，如下所示。行尾反斜杠用于连接下一项。

   ```c
   X("xxx", xxx_sgemm) \
   ```

3. 运行 `cmake --build build -j`。CMake 自动收集 `src/v[0-9]*.c`，注册表同时生成函数声明和条目。用 `./build/verify --impl xxx` 校验，通过后即可用 `./build/bench --impl xxx` 测量。
