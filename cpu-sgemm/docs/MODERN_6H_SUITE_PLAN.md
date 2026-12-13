# 现代自适应与运行时 JIT SGEMM 六小时实验套件计划（`run_modern_suite.sh`）

本文档定义了次日早晨 7:00 启动的 **约 6 小时（Codex CLI 独立实测与历史日志复算中心估计 `355 min ≈ 5h 55m` @ `2.401 GHz`，工程区间 `5h 10m – 7h 10m`）** 无人值守实验套件。套件同时覆盖三大支柱：
1. **历史静态冠军同日重验证 + 单核微架构机理消融**（`Phase 0` & `Phase 1`）；
2. **所有新增现代后端（`v14`–`v18`）的零重编译运行时参数扫描、21 幅 2D 热力图与解析求解器对标验证**（`Phase 2`）；
3. **跨全拓扑、多负载族与严格同 ISA OpenBLAS 后端的 Tier 2 配对置信区间确认、扩展曲线与 PMU 硬件计数器证据链**（`Phase 3` & `Phase 4`）。

---

## 1. 早晨 7:00 正式运行与断点续跑指令

在关闭图形界面干扰的纯文本 TTY（如 `Ctrl+Alt+F3`）下执行：

```bash
cd /home/jianyeshi/Note/Tutorials/cpu-sgemm

# 1. 锁定 0-31 逻辑核至基频 2401MHz、关闭 turbo boost、设置 perf_event_paranoid
sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh

# 2. 启动约 6 小时无人值守全链路实验（自带 systemd-inhibit 防休眠保护）
./scripts/measure.sh ./experiments/run_modern_suite.sh

# 3. 跑完后恢复系统电源与频率配置
sudo ./scripts/restore_env.sh
```

若中途因外部原因中断，可无缝按阶段与内部 `checkpoint.json` 续跑（零重复执行已完成阶段）：

```bash
RESUME_DIR=results/<host>/modern_suite/<stamp> ./scripts/measure.sh ./experiments/run_modern_suite.sh
```

快速全链路冒烟预演（不锁频、约 4–6 分钟走通全部 5 个阶段、64 组 `ci.csv` 与 21 幅热力图）：

```bash
QUICK=1 FORCE=1 ./experiments/run_modern_suite.sh
```

---

## 2. 防御性实验设计铁律

1. **严格的 OpenBLAS 多后端与同 ISA 公平对比（绝不混用 AVX2 与 AVX-512）**：
   - **单核 AVX-512 对照**：`v8`、`v9`、`v14 (SGEMM_JIT_ISA=avx512)` 与 `v14 (Auto-ISA)` 对标 `openblas`（显式注入 `OPENBLAS_CORETYPE=Cooperlake` AVX-512 内核）。
   - **单核 AVX2 对照**：`v7` 与 `v14 (SGEMM_JIT_ISA=avx2)` 对标 `openblas_avx2`（`dlmopen` 隔离加载的串行 `Zen` AVX2 内核）。
   - **多核三路公平对照**：由于 OpenBLAS 仅在进程动态加载初始化时读取一次 `OPENBLAS_CORETYPE`，套件对 `v13` 及 `v15`–`v18` 同时执行三路对照：
     1. **同为 AVX-512**：进程内 `ABBA` 对标 `OPENBLAS_CORETYPE=Cooperlake`；
     2. **Zen 4 最强 OpenBLAS 基线（Best-of-OpenBLAS）**：通过 `paired_compare_zen_mt`（12 组正反序 `AB/BA` 独立进程对 + 统一冻结 `K` 表 + `meta.json` 校验 `"Zen" in openblas_config` 且 `openblas_parallel_mode == 2`）对标 `OPENBLAS_CORETYPE=Zen`；
     3. **严格多核同 ISA（AVX2 vs AVX2）**：固定 `SGEMM_JIT_ISA=avx2` 的 `v15`–`v18` 通过 `paired_compare_zen_mt` 对标多核 `OPENBLAS_CORETYPE=Zen`。
2. **搜参集与留出确认集（Holdout）完全不相交**：
   - `modern_heatmap_sweep.py` 启动时强制执行四重 `assert_disjoint()`：
     - 单核搜参集 `{256, 512, 1024, 2048}` $\cap$ 单核留出集 `{384, 511, 513, 768, 1023, 1025, 1536}` $= \varnothing$；
     - 多核方阵搜参集 `{256, 512, 1024, 2048, 3072, 3584, 4352, 4864, 5632}` $\cap$ 多核留出集 `{384, 768, 1023, 1025, 1056, 1536, 2560, 3840}` $= \varnothing$；
     - `v17` 机制搜参形状（`SKINNY_SPLITK_SHAPES`、`WIDE_COLSUP_SHAPES`）$\cap$ `exp17` 留出瘦长形状 $= \varnothing$；
     - `v18` 超 L3 搜参尺寸 `{2048, 3072, 3584, 4352, 4864, 5632}` $\cap$ `exp18` 大方阵留出集 `{3840, 4096, 5120, 6144}` $= \varnothing$。
3. **零重编译运行时搜参与 `meta.json` 双重校验**：
   - `v14`–`v18` 通过 `SGEMM_JIT_PLAN`、`SGEMM_JIT_ISA`、`SGEMM_JIT_SUP_MAX`、`SGEMM_JIT_MT_SUP_MAX`、`SGEMM_SPLITK_FACTOR`、`SGEMM_COL_SUP_KC`、`SGEMM_V18_NC_NT`、`SGEMM_NT_THRESHOLD_BYTES` 驱动精确参数点；每次运行均校验 `meta.json` 中的 `pinned_1to1` 绑核、`threads`、非标量回退（拒绝 `fallback-scalar`）与实际生效的 `params` 前缀。
4. **静态历史代码零改动**：`src/v0_*.c` 至 `src/v13_*.c`、`src/v9_avx512_kernel.S` 与 `src/sgemm_tuned.h` 保持 `git diff` 为空。

---

## 3. 五阶段时间预算明细（基于 `tonight_7h.log` `2.401 GHz` 实测速率校准）

| 阶段 | 脚本 / 模块 | 核心实验内容与样本规模 | 校准耗时 |
| :--- | :--- | :--- | ---: |
| **Phase 0** | 内置构建 + `verify` + `A/A` | Release 构建；跨 ISA（AVX-512 / AVX2 / Scalar / 强制 `NT`）与 6 种拓扑（`2T..16T`）全量数值校验；`1T`、`8T_4p4`、`16T_8p8` 三组 12 进程 `ABBA` `A/A` 零偏置仪器检验（阈值 `0.5%`，正式环境若检出有偏立即阻断） | **~9 min** |
| **Phase 1** | `exp_reverify_static.sh` + `exp_s1..s3` | 9 组静态冠军同日重验证（`1T`: `v7 vs openblas_avx2`、`v8 vs v9`、`v8 vs Cooperlake`；`MT`: `v10->v11->v12->v13`、`4+4 v12->v13`、`v13 vs Cooperlake`、`v13 vs Zen MT`）+ 单核三项机理消融（`S1` ZMM 累加器调度器满、`S2` `4K vs 2M` THP 页表、`S3` SIMD 转置打包 vs `+64B` 面板间隔） | **~70 min** |
| **Phase 2** | `modern_heatmap_sweep.py` | 21 个结构化搜参阶段、共 **2222 个独立测量进程**（单阶段原子文件提交，含 `v14` AVX-512/AVX2 形状×`KC` 与 `MC×NC`、`1T SUP` 交叉点、`v15` `8+0/16T` 形状×`KC` 与 `8+0/4+4/16T` `7×6 MC×NC`、`v16` `8+0/8+2/16T` 与 `AVX2 16T` `MC×NC`、`16T 1T-SUP` 降维门控、`v17` `Split-K sk` 与 `Column-SUP kc_sup`、`v18` 同分块单变量 `NT × NC_nt`，以及 `1T`/`16T` 8 轮经验最优 vs `jit_solver` 自动求解对决） | **~45 min** |
| **Phase 3** | `exp14`–`exp18` | **52 组** 12 进程 Tier 2 配对确认：`exp14`（16 组：冷启动延迟、`SUP`、留出集、Auto-ISA 迟滞、瘦长矩阵、单核融合 Epilogue）、`exp15`（7 组编译期模型边界探针 + 8 组多核配对）、`exp16`（11 组同构 / `8+2` 异构 / `CPU 7` 干扰吸收 + `K=1` `p50/p95/p99` 尾延迟分位数）、`exp17`（7 组 LLM 瘦长矩阵 + `16T` 融合 Epilogue）、`exp18`（10 组预打包 `B` + 超 L3 蛇形分块 + `--epilogue beta1` `alpha=1,beta=1` 四重门控 `v18_nt_calls==0` 负向对照） | **~162 min** |
| **Phase 4** | `exp_modern_curves.sh` + `exp_modern_pmu.sh` + `plot_modern_heatmaps.py` | `1T`（`32..4096`）与多核拓扑（`4T, 8+0, 4+4, 8+2, 16T`，`32..6144`）全尺寸扩展曲线；`v7/v8` vs `v14(AVX2/AVX-512)` 5 组硬件 PMU 剖析（`G1..G4, G8`）；生成 **21 对 `.png + .svg` 热力图**、`MODERN_SEARCH_PARAMETERS.md` 与 `MODERN_OVERVIEW.md` 完整性门禁 | **~64 min** |
| **合计** | `run_modern_suite.sh` | **64 组 `ci.csv` + 21 幅双格式热力图 + 扩展曲线 + PMU 剖析** | **~350 min (5h 50m)** |

---

## 4. 21 幅现代后端热力图清单（`heatmaps/hm01..hm21`）

| 编号 | 文件名词干 | 覆盖后端与扫描维度 |
| :--- | :--- | :--- |
| `HM01` | `hm01_v14_512_shape_kc` | `v14` (`1T` AVX-512)：6 种微内核形状 `{3,4,5,6,8,12}×32` × 6 档 `KC` (`256..1024`) |
| `HM02` | `hm02_v14_512_mc_nc` | `v14` (`1T` AVX-512)：最优 `(MR,NR,KC)` 下的 `6×6` `MC × NC` 响应面与 `1%` 高原 |
| `HM03` | `hm03_v14_avx2_shape_kc` | `v14` (`1T` AVX2)：5 种微内核形状 `{4x16,5x16,6x16,4x8,8x8}` × 6 档 `KC` |
| `HM04` | `hm04_v14_avx2_mc_nc` | `v14` (`1T` AVX2)：最优 `(MR,NR,KC)` 下的 `6×6` `MC × NC` 响应面与 `1%` 高原 |
| `HM05` | `hm05_v14_sup_crossover` | `v14` (`1T` AVX-512 & AVX2)：`SUP` 免打包直算 vs 五层打包循环在 `N=32..256` 的交叉点 |
| `HM06` | `hm06_v14_lock_emp_vs_solver` | `v14` (`1T`, 8 轮锁定)：经验网格最优固定参数 vs `jit_solver` 解析+微校准自动参数 |
| `HM07` | `hm07_v15_shape_kc_8T_8p0` | `v15` (`8T_8p0` 单 CCD)：`{4,6,8,10,12}×32` × `KC in {128..512}` |
| `HM08` | `hm08_v15_shape_kc_16T_8p8` | `v15` (`16T_8p8` 双 CCD)：`{4,6,8,10,12}×32` × `KC in {128..512}`（补齐多核模型证伪边界） |
| `HM09` | `hm09_v15_mc_nc_8T_8p0` | `v15` (`8T_8p0`)：`7×6` `{1,2,3,4,6,8,16}*MR × NC` 线程感知网格 |
| `HM10` | `hm10_v15_mc_nc_8T_4p4` | `v15` (`8T_4p4` 跨双 CCD)：`7×6` `MC × NC` 网格 |
| `HM11` | `hm11_v15_mc_nc_16T_8p8` | `v15` (`16T_8p8`)：`7×6` `MC × NC` 网格 |
| `HM12` | `hm12_v16_mc_nc_8T_8p0` | `v16` 无屏障工作窃取 (`8T_8p0`)：`7×6` `MC × NC` 网格 |
| `HM13` | `hm13_v16_mc_nc_10T_8p2` | `v16` 无屏障工作窃取 (`10T_8p2` 非对称异构跨 CCD)：`7×6` `MC × NC` 网格 |
| `HM14` | `hm14_v16_mc_nc_16T_8p8` | `v16` 无屏障工作窃取 (`16T_8p8`)：`7×6` `MC × NC` 网格 |
| `HM15` | `hm15_v16_avx2_shape_kc_16T_8p8` | `v16` (`16T_8p8` AVX2)：`{4x16,5x16,6x16,8x8}` × `KC in {128..512}` |
| `HM16` | `hm16_v16_avx2_mc_nc_16T_8p8` | `v16` (`16T_8p8` AVX2)：`7×6` `MC × NC` 网格 |
| `HM17` | `hm17_mt_sup_gate_16T_8p8` | `v15..v18` (`16T_8p8`)：`1T-SUP` 自动降维门控 vs 16 核并行在 `N=32..256` 的交叉验证（验证 `mt_sup_max_n=64`） |
| `HM18` | `hm18_v17_splitk_factor` | `v17` (`16T` `Split-K`)：切分因子 `sk in {1,2,4,8,16}` 在 6 组 LLM 解码瘦长形状上的响应面 |
| `HM19` | `hm19_v17_col_sup_kc` | `v17` (`16T` `Column-SUP`)：免打包列面板深度 `kc_sup in {16,32,48,64,128,256}` 在宽 `N` 矮 `M` 形状上的响应面 |
| `HM20` | `hm20_v18_nt_nc_crossover` | `v18` (`16T` 超 L3 大矩阵)：普通写回 vs `vmovntps` 流式绕过写分配 × `NC_nt in {128..512}` 在 `N=2048..5120` 的交叉面 |
| `HM21` | `hm21_mt_lock_emp_vs_solver` | 多核 `16T`（8 轮锁定）：`v15`、`v16 (AVX-512)`、`v16 (AVX2)` 最佳单一固定 `MC` vs `jit_solver` 自适应 `auto(MR..4*MR)` 逐尺寸对决 |
