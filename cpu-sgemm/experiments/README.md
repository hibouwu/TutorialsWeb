# 实验脚本

本目录的脚本按[实验方案](../docs/EXPERIMENT_PLAN.md)组织正式实验。每个技术先搜参、锁定最优配置，再剖析瓶颈并据此写下预测，然后与下一个技术的最优配置正式比较，最后用下一个技术的剖析数据验证预测（方案 §1.1）。

## 运行前的测量环境

从 `cpu-sgemm/` 目录执行。正式测量的环境与预实验时一致（METHODOLOGY §4.1、§6.1）：

- 全部 32 个逻辑核锁在非睿频基准档（单核和多核实验都一样）；
- 接交流电，电池已充满（不在充电）；
- 关闭 WiFi：WiFi 驱动的内核工作线程会占用一个逻辑核的 35–65%，这个核还会被 `irqbalance` 换来换去；
- 不开 VS Code、IDE agent 和 Claude Code，在纯终端里运行，测量期间不用桌面。

每个脚本开头会用 `scripts/preflight.sh` 检查锁频、供电、WiFi 和这些进程，不满足就拒绝运行（是否在用桌面查不了）。`FORCE=1` 可以强制运行，但结果不算正式结果，输出目录名带 `-FORCED`，搜参也不会锁定参数。

通过 `scripts/measure.sh` 运行：它在运行期间关闭 WiFi，结束后（包括 Ctrl-C 中断）重新打开，并阻止系统挂起。锁频需要 root，单独做：

```bash
sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh   # 测量前锁一次
scripts/measure.sh ./experiments/search.sh v6
sudo ./scripts/restore_env.sh                               # 全部测完后恢复
```

建议先固定主机名（`sudo hostnamectl set-hostname <名字>`）：结果写在 `results/<主机名>/` 下，未固定时主机名会随网络变化（例如从 `fedora` 变成 `fedora.home`）。

## 单核阶段（v0–v9，默认 `CORE=2`）

| 脚本 | 作用（方案章节） | 主要设置 |
| :--- | :--- | :--- |
| `search.sh vK` | 搜参并锁定（§3，`v2`、`v2b`、`v3–v9`；`v2` 与 `v2b` 各搜自己的 `BS`，网格 16–2048）：形状粗筛、分批分块爬山（每批连同锚点一起重测）、预取与开关（同批重测出发点 c0 与全关点）、同一批的 c0 加前列共 3 名复测；只在同批内排名，缺轮的必需候选使搜索中止；最优配置写入 `src/sgemm_tuned.h`，并用它重新编译 `build/`；锁定后的校验失败时回滚头文件并重新编译 `build/` | `SIZES`（128–2048）、`ROUNDS=4`、`D_ROUNDS=8`（正式运行须为正偶数）、`SEED`、`LOCK` |
| `profile.sh vK` | 剖析锁定后的配置（§4，`v0–v9` 与 `v2b`）：8 组 PMU 事件、4 个尺寸，输出 `summary.md` | `SIZES`（512,1023,1024,2048）；也可 `profile.sh openblas` 或 `profile.sh openblas_avx2` |
| `curve_1t.sh` | v0–v4（含纯标量 `v0–v2`、自动向量化 `v2b`）与 OpenBLAS（AVX2 / AVX-512）的同进程 Tier 1 曲线（§5.1） | `PROCESSES=2`、`BLOCKS=4`、`MAX_SECONDS=10`、`IMPLS` |
| `paired_1t.sh` | 相邻技术的 Tier 2 配对比较（§5.2）：步骤 `05–09`、`ref_avx2`（`v7` vs `openblas_avx2`）、`ref`（`v9` vs `openblas` AVX-512）与 `ref_zen`（`v9` vs `openblas_avx2` Zen），只用留出尺寸；附同分块展开对照（05：`v4` 与 `v5` 共用 `v5` 分块）、预取分组消融（06：全关 / A 组 / B 组 / A+B / 全开）、栅栏对照（07）、同形状 YMM/ZMM 对照（08，`v7` 与 `v8` 编进同一个对照构建配对，`v7` 保留栅栏）和同参数 intrinsics/汇编对照（09，`v8` 与 `v9` 共用 `12×32` 分块、预取与统一栅栏编进同一个对照构建配对）；每个对照构建由 bench 回读参数核对 | `STEPS`（如 `STEPS=06`）、`R0=12`、`MAX_SESSIONS=40`、`CONFIDENCE`、`BATCH`、`COMPARISONS`（Bonferroni 的比较数）、`CONTROLS=1` |
| `run_wave2.sh` | 单核中篇（`v5–v9`）一键挂机连跑总控：依次执行 `search.sh v5..v9` → `paired_1t.sh` → `profile.sh v5..v9` → `curve_1t.sh`（`v4..v9` + 双 OpenBLAS 参照） | `SKIP_LOCKED=1`（中断后跳过已锁定版本续跑）、`VERSIONS`、`RUN_PAIRED`、`RUN_PROFILE`、`RUN_CURVE` |
| `lib.sh` | 共用函数：运行前检查、输出目录与来源记录、构建、锁定检查（节头实现名须匹配，取值由 `tuned_flags.py` 复核）、K 表冻结、两阶段配对比较 | — |

各脚本开头的注释列出全部设置。通用的三个：

- `QUICK=1`：几十秒的冒烟测试，只检查脚本本身，不是结果；
- `FORCE=1`：环境检查不通过也继续，结果不正式；
- `ALLOW_DEFAULTS=1`：曲线、配对与剖析脚本默认要求用到的版本已在 `sgemm_tuned.h` 中锁定参数，这个设置改用源码默认值，结果不正式。

### 一步怎么推进

以 v5 → v6 为例（方案 §1.1，记录写在 [`docs/STEP_LOG.md`](../docs/STEP_LOG.md)）：

```bash
scripts/measure.sh ./experiments/search.sh v5      # 锁定 v5（之后提交 sgemm_tuned.h）
scripts/measure.sh ./experiments/profile.sh v5     # 剖析 v5，据此写判断和预测并提交
scripts/measure.sh ./experiments/search.sh v6      # 锁定 v6
STEPS=06 scripts/measure.sh ./experiments/paired_1t.sh   # 正式比较 v5 vs v6
scripts/measure.sh ./experiments/profile.sh v6     # 剖析 v6，验证预测
```

v0–v4 的正式比较用 `curve_1t.sh` 一次给出。

## 输出

`results/<主机名>/<脚本>/<时间戳>/`（搜参与剖析多一层版本目录，如 `search/v6/<时间戳>/`），不进 git。每个目录都有：

- `run.log`：完整输出；
- `provenance.txt`：git 版本、未提交改动的统计（完整差异在 `uncommitted.patch`）、未跟踪文件的哈希、bench/verify 哈希、编译器与 CMake 设置、内核与微码、`sgemm_tuned.h` 的内容、本次运行的设置；
- `env-start.txt`、`env-end.txt`、`interrupts-*.txt`：开始和结束时的频率、供电、温度、进程与各 CPU 的中断计数；
- 脚本自身的副本。

## 多核阶段（v10–v13）

尚未改写：多核搜参与剖析、`curve_mt.sh`、`paired_mt.sh` 和 v13 的新实现（按 CCD 分层并行）放在方案 §8 的第 8 步。在此之前保留原来的 `exp10`–`exp13`；v10–v13 还没有锁定参数，用的是源码默认值：

| 脚本 | 对比内容 | 可选控制变量 |
| :--- | :--- | :--- |
| `exp10_omp_ic.sh` | `avx512_params_tuned`(1T) vs `omp_ic`（1T / 8T `0-7` / 16T `0-15`） | `CCD0_CPUS` / `ALL_CPUS` |
| `exp11_omp_shared_b.sh` | `omp_ic` vs `omp_shared_b`（8T / 16T 共享打包 B） | `RUN_PERF=1` 采集 `amd_l3` |
| `exp12_omp_ic_jr.sh` | `omp_shared_b` vs `omp_ic_jr`（加密中小尺寸并发对比） | `SIZES=...` |
| `exp13_omp_ccd_and_tuned.sh` | `omp_ic_jr` vs `omp_ccd` vs MT `openblas`（`8+0` / `4+4` / `8+8`） | `RUN_SEARCH=1` 多核五参数搜参 |
