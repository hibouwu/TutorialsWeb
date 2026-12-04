# 分步实验指南

本目录按 [EVOLUTION.md](../docs/EVOLUTION.md) 的 14 个演进步骤拆分为独立实验脚本，一步一实验，产物各自输出到 `../results/<主机名>/expXX_<name>/`，避免把单核、消融和 16 核曲线混在一个文件里。

## 运行前锁频与恢复

从 `cpu-sgemm/` 目录执行。单核实验锁在 2 号核，多核实验锁在物理核 `0-15`：

```bash
# 单核实验前（exp00 ~ exp09）
sudo env CORE=2 FREQ=2401MHz ./scripts/setup_env.sh
./experiments/exp00_naive_baseline.sh
sudo ./scripts/restore_env.sh

# 多核实验前（exp10 ~ exp13）
sudo env CPUS=0-15 FREQ=2401MHz ./scripts/setup_env.sh
./experiments/exp10_omp_ic.sh
sudo ./scripts/restore_env.sh
```

## 实验列表

### Phase 1：单核演进（`exp00`–`exp09`，默认 `CORE=2`）

| 脚本 | 对比内容 | 可选控制变量 |
| :--- | :--- | :--- |
| `exp00_naive_baseline.sh` | `naive` vs 1T `openblas` | `MAX_SECONDS=30` |
| `exp01_ikj_locality.sh` | `naive` vs `ikj` + 禁自动向量化标量 `ikj` 对照 | `RUN_PERF=1` 采集 L1d/L2/dTLB |
| `exp02_cache_blocking.sh` | `ikj` vs `blocked`（含 `511/512/513`、扫 `SGEMM_BS`） | `BS_LIST=32,64,128` |
| `exp03_avx2_register_tile.sh` | `blocked` vs `avx2_8x8`（寄存器驻留与 FMA） | `SIZES=...` |
| `exp04_gotoblas_packing.sh` | `avx2_8x8` vs `avx2_gotoblas_pack`（消组冲突/TLB） | `RUN_PERF=1` |
| `exp05_k_unroll.sh` | `avx2_gotoblas_pack` vs `avx2_unroll`（4x 展开） | `SIZES=...` |
| `exp06_software_prefetch.sh` | `avx2_unroll` vs `avx2_prefetch`（Tier 2 ABBA 配对 + `tier2_ci.py` 置信区间；单流消融只作轮廓） | 两阶段：`SESSIONS` 个起步进程（默认 95% 时 12、99% 时 16）→ `tier2_ci.py --plan-only` 盲态定容 → 一次性补齐到所需进程数（`MAX_SESSIONS=40` 封顶，超出则告警不补）；`PLAN_GAIN`（可选，按“稳定超越”规划）`BLOCKS=2`（每进程块数）`BATCH=N:K,...`（正式会话冻结；`auto` 时由第 1 个进程标定后冻结给其余进程）`CONFIDENCE=0.99` `DIAG=1`（K=1 分布诊断流） |
| `exp07_avx2_params_tuned.sh` | `avx2_prefetch` vs `avx2_params_tuned` vs `openblas` | `RUN_SEARCH=1` 搜参 |
| `exp08_avx512_params_tuned.sh` | `avx2_params_tuned` vs `avx512_params_tuned` vs `openblas` | `RUN_SEARCH=1`（含同形状 `6x16` 对照） |
| `exp09_avx512_asm.sh` | `avx512_params_tuned` vs `avx512_asm` vs `openblas` | `ROUNDS=4` 正反序交错配对 |

### Phase 2：多核演进（`exp10`–`exp13`，默认 `OMP_PLACES=cores OMP_PROC_BIND=close`）

| 脚本 | 对比内容 | 可选控制变量 |
| :--- | :--- | :--- |
| `exp10_omp_ic.sh` | `avx512_params_tuned`(1T) vs `omp_ic`（1T / 8T `0-7` / 16T `0-15`） | `CCD0_CPUS` / `ALL_CPUS` |
| `exp11_omp_shared_b.sh` | `omp_ic` vs `omp_shared_b`（8T / 16T 共享打包 B） | `RUN_PERF=1` 采集 `amd_l3` |
| `exp12_omp_ic_jr.sh` | `omp_shared_b` vs `omp_ic_jr`（加密中小尺寸并发对比） | `SIZES=...` |
| `exp13_omp_ccd_and_tuned.sh` | `omp_ic_jr` vs `omp_params_tuned` vs MT `openblas`（`8+0` / `4+4` / `8+8`） | `RUN_SEARCH=1` 多核五参数搜参 |
