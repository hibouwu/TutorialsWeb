# `cpu-sgemm` 全链路（`v5`–`v13`）7 小时无人值守实验与参数热力图方案

- 制定时间：2026-12-08（已通过 Codex CLI 只读防御性审查并完成全部关键项修订）
- 目标主机：`AMD Ryzen 9 8940HX`（Zen 4，16 物理核 / 32 线程，双 CCD：CCD0 核 `0–7` 共享 32 MiB L3，CCD1 核 `8–15` 共享 32 MiB L3；每核 32 KiB 8 路 L1d [4 KiB/路]、1 MiB 8 路 L2、72 项 4K L1 DTLB；2×256-bit FMA 管线，AVX2 与双泵 AVX-512 理论峰值同为 `32 FLOP/cycle`；全核锁频 `2.401 GHz` 时单核理论峰值 `76.83 GFLOPS`，8 核 `614.6 GFLOPS`，16 核 `1229.3 GFLOPS`）
- 方法论依据：[METHODOLOGY.md](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/METHODOLOGY.md)、[EVOLUTION.md](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/EVOLUTION.md)、[EXPERIMENT_PLAN.md](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/EXPERIMENT_PLAN.md)，并深度对齐 `ppn-blas` 仓库的分阶段调优与热力图体系：[BlockedSizeCherche.md](file:///home/jianyeshi/Note/Tutorials/ppn-blas/Docs/report/BlockedSizeCherche.md)、[GotoBLASAVX512.md](file:///home/jianyeshi/Note/Tutorials/ppn-blas/Docs/report/GotoBLASAVX512.md)、[GEMMGotoBLAS.cpp](file:///home/jianyeshi/Note/Tutorials/ppn-blas/src/gemm/GEMMGotoBLAS.cpp) 与 [plot_avx512_stage2_heatmaps.py](file:///home/jianyeshi/Note/Tutorials/ppn-blas/scripts/ExperienceGEMM/GotoBLASBlockedAVX512/plot_avx512_stage2_heatmaps.py)
- 状态：已完成实验对比公平性审查与 7 小时预算规划；第 6 章列出的 6 项待补齐代码与脚本待审阅确认后即刻实施并完成 `/tmp` 冒烟测试，随后交由纯 TTY 挂机开跑

---

## 第 1 章 实验总览与 7 小时预算总表

### 1.1 今晚核心交付目标

1. **补齐并完成全链路参数搜索（`v5–v9` 单核 + `v10–v13` 多核跨拓扑）**：从当前稀疏 4 批爬山升级为对齐 `ppn-blas` 的"微内核形状粗筛 → 全因子二维/三维分块网格 → `5×5` 预取距离响应面 → 线程感知 `MC × NC` 跨拓扑网格 → `D_ROUNDS=8` 决赛复测锁参"，将单核锁定值写入 [sgemm_tuned.h](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/sgemm_tuned.h)，并将多核跨拓扑锁定表输出至 `locked_mt.json`（16T 默认写入 `sgemm_tuned.h`）。
2. **产出 43 张精细化热力图（180 DPI `.png` + 矢量 `.svg`）与最终参数总表**：覆盖 AVX2 6 形状、AVX-512 12 形状的相对/绝对粗筛热力图、单核三维分块 `KC × MC` / `KC × NC` / `MC × NC` 平台切片图、软件预取 `pfa × pfb` 二维响应图，以及多核 `v10–v13` 在 `8T (8+0)`、`8T (4+4)`、`16T (8+8)` 下的 `MC × NC` 跨拓扑热力图，并自动生成含"严格冠军 + 1% 近似最优平台代表 + 标称缓存/TLB 工作集"的 `FINAL_TUNED_PARAMETERS.md`。
3. **完成无混杂的全后端对比实验**：覆盖单核 `v5–v9` 相邻配对（`paired_1t`）、5 项同口径控制变量对照、`v5–v9` 8 组 PMU 剖析（`profile.sh`）、单核与多核扩展曲线（`curve_1t.sh` / `curve_mt.sh`），以及多核 `v10–v13` 跨拓扑正式配对（`paired_mt.sh`）与双架构 OpenBLAS（`Cooperlake` AVX-512 与 `Zen` AVX2）公平对照。

### 1.2 已测定的本机耗时标尺

所有时间估算均依据 `cpu-sgemm/results/fedora/` 在 `2.401 GHz` 锁频下已完成的正式运行日志与 [bench.c](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/bench/bench.c) 循环开销逐项核算：

| 测量单元 | 测量口径 | 本机实测 / 核算单次耗时 | 说明与依据 |
| :--- | :--- | ---: | :--- |
| 单目标增量编译 + `verify` | 启用 Ninja 生成器仅重编目标 `.c`（`v9` 同步 `.S`），含 `verify` 31 尺寸 | `~1.0 s / 唯一候选` | Ninja 仅重编单目标文件（实测编译 ~0.3 s）+ `verify`（~0.7 s），确保跨候选零冗余重编 |
| 单核网格搜参单进程 | `S_search = {128,256,512,1024,2048}`，`--blocks 1 --warmup 2 --reps 6` | `2.8 s / 进程` | 参考 `v4` 搜参实测日志（`N=2048` 约 `0.26–0.28 s/次`，8 次调用约 `2.2 s`，其余 4 尺寸累计 `<0.6 s`）；`v8`/`v9` 约 `2.6–2.7 s` |
| 单核 Stage A 7 尺寸单进程 | `{128,256,512,769,1024,1280,2048}`，`--blocks 1 --warmup 2 --reps 6` | `3.6–3.8 s / 进程` | 严格避开 `paired_1t`/`paired_mt` 全部留出尺寸（零泄露），同时覆盖非二次幂 `769` |
| 单核 Stage D 决赛单进程 | `S_search` 5 尺寸，`--blocks 1 --warmup 2 --reps 10` | `3.9–4.1 s / 进程` | 增加计时重复数至 10 轮，压缩决赛单进程随机波动 |
| 单核 `paired_1t` 1 对 | 留出集 7 尺寸，`--design abba --blocks 2 --warmup 5 --reps 20`，`R0=12` + `K=1` 诊断流 | `9.8 分钟 / 对` | 按 [paired_1t.sh](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/paired_1t.sh) 默认口径核算 |
| 单核 `profile.sh` 1 版本 | `G1–G8` 8 组 PMU 事件 × 4 尺寸（`512,1023,1024,2048`） | `2.75 分钟 / 版本` | 来自 `results/fedora/profile/v4/20261207-221222` 与 `openblas_avx2/20261208-200359` 实测（`2m45s–2m51s`） |
| 多核搜参单进程（`8T`） | `S_search_mt = {256,512,1024,2048,3072}`，`--blocks 1 --warmup 2 --reps 8` | `2.25 s / 进程` | `8T` 下 `N=3072`（`58 GFLOP`）按 `~420 GFLOPS` 计约 `0.138 s/次`，10 次调用 `1.38 s` + 小尺寸 `<0.87 s` |
| 多核搜参单进程（`16T`） | 同上 `S_search_mt`，`16T (0–15)` | `1.50 s / 进程` | `16T` 下 `N=3072` 按 `~700+ GFLOPS` 计约 `0.08 s/次` |
| 多核 `paired_mt` 1 对 | `S_holdout_mt` 7 尺寸，`--design abba --blocks 2 --warmup 2 --reps 10`，`R0=12` + `DIAG=1` | `8T: 7.3 分钟` / `16T: 4.0 分钟` | 含 `N=2560, 3840` 溢出 64 MiB 双 CCD L3 的留出验证尺寸 |

### 1.3 五阶段总时间预算汇总表

| 阶段 | 核心任务 | 唯一构建数 | 测量进程 / 运行轮次 | 预计耗时（分钟） | 占比 |
| :--- | :--- | ---: | :--- | ---: | ---: |
| **Phase 0** | 环境锁频自检、全线程 `verify`（含 `4T`）、补齐 `8T (4+4)` 与 `16T (8+8)` A/A 零点校准 | 0（复用 `build/`） | `2 × (1 cal + 12 A/A)` 进程 | `12.2` | 2.8% |
| **Phase 1** | 单核 `v5–v9` `ppn-blas` 形状扩展 + 全因子分块 + 同批 `B_slice` + `5×5` 预取 + Stage D 锁参 | `~1,045`（Ninja 单文件） | `~2,528` 次搜索进程 + 5 次锁定复验 | `162.5` | 36.9% |
| **Phase 2** | 单核 `paired_1t`（8 对主比较 + 5 项同口径对照）+ `v5–v9` PMU 剖析 + `curve_1t` | `12`（对照构建） | `8` 对主配对 + `5` 对照 + `5` 剖析 + `1` 曲线 | `108.7` | 24.7% |
| **Phase 3** | 多核 `v10–v13` 形状×`KC` 粗筛 + 跨拓扑 `7×6` `MC × NC` 网格 + 预取校验 + 锁参 | `248`（Ninja 单文件） | `2,448` 次多核搜索进程 | `85.0` | 19.3% |
| **Phase 4** | 多核强扩展曲线 `curve_mt` + 多核 `paired_mt`（9 对主比较 + 3 项对照）+ 43 张热力图与参数总表生成 | `2`（`8+0` 同参 + `v13_asm` 对照） | `1` 全拓扑曲线 + `9` 主配对 + `3` 对照 + 绘图 | `72.0` | 16.3% |
| **合计** | **今晚全链路无人值守实验** | **`~1,307`** | **全链路端到端覆盖 `v5` → `v13` 与全部参考基线** | **`440.4`（约 7 小时 20 分）** | **100.0%** |

说明：若 `paired_1t` 或 `paired_mt` 中个别步骤经盲态定容（`tier2_ci.py --plan-only`）触发补测（上限 `MAX_SESSIONS=40`），实际总时长预计落在 **7 小时 00 分 ～ 7 小时 45 分** 区间内。

---

## 第 2 章 实验对比公平性与防混杂全面审查（`v5` → `v13` 逐项排雷）

针对先前会话与历史脚本中已暴露或潜在的实验对比失真问题，本章逐一给出工程与统计隔离规则，并在正式运行中强制校验。

### 2.1 已排查的 5 类重大对比隐患及修正机制

1. **隐患 1：OpenBLAS 参考后端的指令集（AVX2 vs AVX-512）与单/多线程库错位**
   - **问题根源**：本机 `libopenblaso.so` 在 Zen 4 上默认选择 `Cooperlake`（AVX-512 `16×24` ZMM 汇编），但因为 Zen 4 的 AVX-512 为双泵 256-bit 执行且 L1d 带宽压力特征不同，OpenBLAS 在 `OPENBLAS_CORETYPE=Zen`（AVX2 `16×6` YMM 汇编）下于 1T `N=2048` 反而跑出 `72.84 GFLOPS`（高于 `Cooperlake` 的 `69.74 GFLOPS`）。另一方面，串行 `libopenblas.so` 是 `SINGLE_THREADED`（`openblas_get_parallel() == 0`），而多线程 `libopenblaso.so` 因依赖 `libgomp` 的 `initial-exec` TLS 无法用 `dlmopen` 双开。
   - **单核防错措施**：
     - `v4–v7` 源文件在 [CMakeLists.txt](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/CMakeLists.txt) 中强制注入 `-mno-avx512f`（反汇编零 `%zmm` 指令），且全局统一 `-ffp-contract=fast`；
     - `v7`（AVX2 收官版）通过 `paired_1t` 中的 `ref_avx2` 与同进程 `dlmopen` 加载的串行 `openblas_avx2`（`OPENBLAS_CORETYPE=Zen`）对比，实现纯 16-YMM AVX2 公平对标；
     - `v9`（AVX-512 汇编版）同时执行 `ref`（对标 `openblas` 默认 `Cooperlake` AVX-512）与 `ref_zen`（对标 `openblas_avx2` Zen AVX2 本机单核天花板）。
   - **多核防错措施（重点排查对象）**：
     - **严禁**在多核实验中调用 `openblas_avx2`（否则会导致 8/16 核自研内核对比单核 OpenBLAS 的严重失真）；
     - 多核参考线拆分为**两条真实的多线程 `libopenblaso.so` 后端**：
       1. `openblas`（默认 `Cooperlake` AVX-512 多线程）：与 `v13` 在同一进程内执行 `ABBA/BAAB` 配对（`ref_cooperlake`），共享 `libgomp` 线程池与 `pinned_1to1` 核绑定；
       2. `openblas_zen_mt`（多线程 `libopenblaso.so` + 进程环境变量 `OPENBLAS_CORETYPE=Zen`）：在 `curve_mt.sh` 中独立进程跑齐 `1T / 4T / 8T(8+0) / 8T(4+4) / 16T`；在 `paired_mt.sh` 中以奇偶交替独立进程对（`v13` 进程与 `OPENBLAS_CORETYPE=Zen ./build/bench --impl openblas` 进程交替）完成 12 对对比，并从每次的 `meta.json` 强制校验 `openblas_config` 含 `Zen`、`threads == T`、`placement == pinned_1to1`。

2. **隐患 2：跨版本分块变化 / 寄存器溢出 / 预取多变量混杂**
   - **问题根源**：各技术先各自搜参锁参，虽然比较的是“各自最优表现”，但直接对比 `v4 vs v5`、`v7 vs v8` 或 `v8 vs v9` 时，分块大小与微内核形状会同时变化，无法单独剥离纯架构/指令改变的净收益。
   - **隔离措施**：`paired_1t.sh` 保留全部 **5 项同口径对照**（标明为描述性轮廓，不下 `verdict` 显著性结论）：
     - 步骤 05 对照 `same_blocking_unroll`：把 `v4` 强制编译到 `v5` 锁定的分块，同二进制 `ABBA` 配对，纯测 4 倍 `k` 展开收益；
     - 步骤 06 对照 `prefetch_ablation`：以 `v6` 锁定距离为基准，拆测 `off / A 组(pfa+pka) / B 组(pfb+pkb) / AB / ABC` 五档消融；
     - 步骤 07 对照 `fence_control`：当 `v7` 锁定在 `nr=16` 时，对标同一分块下的 `fence=0` 与 `fence=1`，隔离消除 YMM 栈溢出的贡献；
     - 步骤 08 对照 `same_shape_isa`：在共同形状（`6×16` 或 `4×16`）与相同 `(MC, NC, KC)` 下同二进制 `ABBA` 对比 YMM 与 ZMM（`v7` 保留防溢出 `fence`，`v8` 在 `nr=16` 下 `fence=0`），并将**整块尺寸（`384, 768, 1536`）**与**边缘尾块尺寸（`511, 513, 1023, 1025`）**分开归因；
     - 步骤 09 对照 `same_params_asm`：把 `v8` 强制编译到 `v9` 的 `12×32` 锁定分块与预取（两者统一相同 `fence` 使边缘微块代码路径完全一致），同二进制 `ABBA` 纯测手写汇编替换完整 `12×32` 微块的计算收益。

3. **隐患 3：单核到多核的微内核基线错位（`v8` C intrinsics vs `v9` 汇编）**
   - **问题根源**：`v10–v13` 承接 `v8` 的通用 `MR × NR` C intrinsics 微内核以便跨拓扑搜索形状，而单核最高自研版本为 `v9`（`12×32` 手写汇编）。若将 `v10 (1T)` 与 `v9 (1T)` 相除计算扩展率，会把汇编差距误算成 OpenMP 调度开销；反之若仅用 C intrinsics 对比多线程汇编 OpenBLAS，则会掩盖并行框架本身已达到的带宽效率。
   - **隔离措施**：
     - `v10 (1T)` 必须直接与 **`v8 (1T)`** 做配对比较与扩展分母，精准测出持久化 `#pragma omp parallel` 与线程局部缓冲区的纯并行化开销；
     - `paired_mt.sh` 末尾增设 **`v13 (intrinsics) vs v13_asm (调用 sgemm_asm_12x32)`** 内部对照，明确拆清“并行框架收益”与“手写汇编微内核收益”两层贡献。

4. **隐患 4：`v13` 现有源码仅为参数占位，必须改写为“按 CCD 分层共享 `B_c` 并行”**
   - **问题根源**：代码审查确认当前 `src/v13_omp_params_tuned.c` 与 [v12_omp_ic_jr.c](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v12_omp_ic_jr.c) 逻辑同构，若直接运行将使步骤 13 退化为纯参数差异（参数调优已被 `v12` 搜参覆盖）。
   - **修正契约**：开跑前以新建实现的 `src/v13_omp_ccd.c`（实现名 `omp_ccd`）替换占位版本，遵守以下并发不变量：
     - 入口识别物理拓扑：根据线程 `sched_getcpu()` 将物理核映射为 CCD0（逻辑 CPU `0–7, 16–23`）或 CCD1（`8–15, 24–31`），统计活跃 CCD 数与各 CCD 线程数；
     - **单 CCD 自动收敛与同参对照**：当仅 1 个 CCD 活跃（如 `8T 8+0` 绑核 `0–7`）时，仅产生单一列域，各核共同打包并共享同一份 `B_c`（与 `v12` 相比仅多出一次入场拓扑采样及 CCD 内双相位原子屏障，已在 `paired_mt.sh` 中专设 `stepctrl_v13_8p0_same` 同参对照组隔离该纯路径开销）；
     - **双 CCD 分层执行（`8T 4+4` 与 `16T 8+8`）**：按两 CCD 活跃线程比例把 `[0, N)` 按 `NR` 整数倍划分为左半域 `[0, N_split)`（CCD0）与右半域 `[N_split, N)`（CCD1）；每个 CCD 由本 CCD 组长线程持有并写入私有局部 `CCD_B[c]`，仅在本 CCD 内通过缓存行对齐的双相位原子屏障完成 `PACK_B -> COMPUTE (ic, jr) -> NEXT PACK_B` 同步，抑制跨 CCD `B_c` 共享与全芯片全局 barrier 等待（奇数列宽切分边界的 `C` 行仍可能共享边界缓存行，跨 CCD 实际流量降幅待结合 `amd_l3`/`amd_df` 验证）。

5. **隐患 5：旧多核尺寸上限仅到 `N=2048`（未溢出 64 MiB 双 CCD L3）且缺多拓扑 A/A 基线**
   - **问题根源**：`N=2048` 时三矩阵 `A+B+C` 合计仅 `48 MiB`，低于本机双 CCD 总计 `64 MiB` 的 L3 容量；且现有预实验仅覆盖 `1T (CPU 2)` 与 `8T (0–7)`，缺少 `8T (4+4)` 与 `16T (0–15)` 的 A/A 零点检查与 $K$ 表。
   - **隔离措施**：
     - Phase 0 首先补全 `8T (4+4)` 与 `16T (8+8)` 的 12 进程 A/A 零点检验与 $K$ 表冻结；
     - 严格隔离多核搜参集与留出验证集，并把大矩阵推至总 L3 容量的 `1.69–3.00` 倍：
       - 多核搜参集：$S_{\text{search\_mt}} = \{256, 512, 1024, 2048, 3072\}$（`N=3072` 三矩阵占 `108 MiB`）；
       - 多核留出配对集：$S_{\text{holdout\_mt}} = \{384, 768, 1023, 1025, 1536, 2560, 3840\}$（与搜参集零交集；`3840 = 120 × 32` 可同时整除 `6, 8, 12, 16, 32`，三矩阵占 `168.75 MiB = 2.64 × 64 MiB`；`1023/1025` 专测跨界尾块）；
       - 多核扩展曲线集：$S_{\text{curve\_mt}} = \{64, 128, 256, 512, 1023, 1024, 1025, 2048, 3072, 4096\}$（最高 `192 MiB`）。

### 2.2 全链路正式对比矩阵表

| 步骤 | Base | New | 固定不变量 | 唯一自变量 | 防错核验点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **05** | `v4 (avx2_gotoblas_pack)` | `v5 (avx2_unroll)` | 固定 `8×8`，`-mno-avx512f`，`-ffp-contract=fast` | `k` 循环 4 倍展开 + 自身最佳分块 | 附 `same_blocking_unroll` 同分块纯展开对照 |
| **06** | `v5 (avx2_unroll)` | `v6 (avx2_prefetch)` | 固定 `8×8`，4× 展开，同编译开关 | 软件预取流（`pfa, pfb, pka, pkb, pfc`） | 附 5 组 `prefetch_ablation` 消融对照 |
| **07** | `v6 (avx2_prefetch)` | `v7 (avx2_params_tuned)` | AVX2 16-YMM 指令集（`-mno-avx512f`） | 6 形状扩展 + 5 参数联调 + 调度栅栏 | 附 `fence=0 vs 1` 对照；目标文件零 `%zmm` |
| **ref_avx2** | `v7` | `openblas_avx2` | 1T、CPU 2、同进程 `ABBA` | 自研最佳 AVX2 vs `Zen` AVX2 汇编库 | 核验 `avx2_config` 含 `Zen` 与 `serial` |
| **08** | `v7` | `v8 (avx512_params_tuned)` | 五层框架、打包、4× 展开与预取结构 | AVX2 → AVX-512（12 形状 + `__mmask16`） | 附同形状同分块 YMM vs ZMM 对照（整/尾拆读） |
| **09** | `v8` | `v9 (avx512_asm)` | 相同五层外驱、`__mmask16` 尾块与预取框架 | C intrinsics → `12×32` 手写汇编微块 | 附同 `12×32` 同 `fence` 对照 |
| **ref / ref_zen** | `v9` | `openblas` / `openblas_avx2` | 1T、CPU 2、同进程 `ABBA` | 自研 AVX-512 vs 库双基线（`Cooperlake` / `Zen`） | `openblas_get_num_threads() == 1` |
| **10** | `v8 (1T)` | `v10 (omp_ic)` @ `1T` | `v8` 微内核、`MR×NR/MC×NC×KC` | 引入持久化 `#pragma omp parallel` 与线程局部区 | 验证 `v10@1T` 开销 `< 2%` |
| **11** | `v10 (omp_ic)` | `v11 (omp_shared_b)` | 同一微内核与各自最优分块 | 线程私有 `B` → 团队共享并协同打包 `B_c` | `8T (8+0)` 与 `16T (8+8)` 分别验证 |
| **12** | `v11 (omp_shared_b)` | `v12 (omp_ic_jr)` | 团队共享 `B_c` | 1D `ic` 调度 → 2D `(ic, jr)` 连续列带调度 | `8T (8+0)` 与 `16T (8+8)`（关注小中矩阵与尾块） |
| **13** | `v12 (omp_ic_jr)` | `v13 (omp_ccd)` | 2D `(ic, jr)` 与局部 `B_c` 结构 | 全团队全局共享 `B` → **按 CCD 分层共享 `B`** | `8+0` 作零效应对照；`4+4` 与 `16T` 测跨 CCD 收益 |
| **ref_mt_512** | `v13` | `openblas` (`Cooperlake`) | 同进程 `ABBA`、`16T (0–15)`、`pinned_1to1` | 自研多层框架 vs OpenBLAS AVX-512 | `meta.json` 校验 `threads=16`、`blas_mode=2` |
| **ref_mt_zen** | `v13` | `openblas_zen_mt` (`Zen`) | 独立进程奇偶交替、`16T (0–15)`、`pinned_1to1` | 自研 vs OpenBLAS AVX2（`OPENBLAS_CORETYPE=Zen`） | 每进程 `meta.json` 校验 `Zen` 与 `16` 核绑定 |
| **ctrl_asm** | `v13` (`intrinsics`) | `v13_asm` (`12×32 asm`) | `v13` 按 CCD 分层架构、`16T` | C intrinsics 微块 → 手写汇编微块 | 4 进程轮廓对照，剥离微内核纯指令调度差异 |

---

## 第 3 章 对齐 `ppn-blas` 的参数搜索空间与网格设计

参考 `/home/jianyeshi/Note/Tutorials/ppn-blas` 中经实验验证有效的三阶段搜索框架，结合本项目编译时 `-D` 宏模型特点，设计今晚的参数搜索空间如下。

### 3.1 微内核候选形状池扩展（100% 覆盖 `ppn-blas` 全形状）

原先 [search.py](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py) 中 AVX2 仅保留 4 形状、AVX-512 仅保留 6 形状，遗漏了 `ppn-blas` 中表现突出的 `13×8`、`5×16`、`4×16`、`6×32`、`10×32` 等形状（其中 `8×32` 正是 `ppn-blas` 单核 AVX-512 冠军，`10×32` 为关键亚军）。`v7` 与 `v8` 的通用 C 模板原生支持任意满足约束的 `MR, NR`，今晚扩充至全量对齐池：

| 指令集版本 | 候选微内核形状 $(m_r \times n_r)$ | 寄存器分配 ($C_r + B_r + A_r$) | 理想算术强度（FLOP/elem） | 来源与设计意图 |
| :--- | :--- | :--- | ---: | :--- |
| **`v7`（AVX2, 16 YMM）** | **`8×8`, `12×8`, `13×8`, `4×16`, `5×16`, `6×16`**（共 **6** 个） | `8×8`: 8+1+2=11; `13×8`: 13+1+2=16; `4×16`: 8+2+2=12; `6×16`: 12+2+2=16 | `8.00` ～ `9.82` | 完整对齐 `ppn-blas` `GEMMGotoBLAS.cpp` 全部 6 个 AVX2 形状；覆盖单/双组累加与高强度寄存器极限 |
| **`v8`（AVX-512, 32 ZMM）** | **`4×16`, `8×16`, `14×16`, `16×16`, `18×16`, `20×16`, `24×16`, `4×32`, `6×32`, `8×32`, `10×32`, `12×32`**（共 **12** 个） | 从 `4×16`(8 C) 到 `24×16`(24+1+3=28) 与 `12×32`(24+2+2=28) | `6.40` ～ `19.20` | 完整覆盖 `ppn-blas` Stage 1/2 全部 11 个 AVX-512 形状并保留 `24×16` 极端压力边界对照 |

### 3.2 L1d 组相联与 L1 DTLB 页预算解析种子模型（Stage A 粗筛）

Stage A 在每个候选形状上生成 5–6 组基于 Zen 4 L1d/TLB 硬件参数解析推导的初始分块种子（并在 7 尺寸 `{128, 256, 512, 1023, 1024, 1536, 2048}` 上测 4 轮，同步采集构建“形状 × 尺寸”粗筛热力图所需全部样本）：

- **L1d 路预算（32 KiB，8 路 × 4 KiB/路，预留 1 路给 $C_r$ 写回与流冲刷）**：
  $$c_{A_r} = \max\left(1,\ \left\lfloor \frac{7}{1 + n_r / m_r} \right\rfloor\right), \quad k_{c,\text{center}} \approx \frac{1024\, c_{A_r}}{m_r}$$
  同时以粗筛选路数上限 $(m_r + n_r) k_c \cdot 4\ \text{B} \le 7 \times 4\ \text{KiB}$ 且 $k_c n_r \cdot 4\ \text{B} \le 6 \times 4\ \text{KiB}$ 给出容量上限 $k_{c,\text{cap}}$（重合时下移一档，例如 `12×32 → {96, 160}`、`8×32 → {128, 160}`、`6×16 → {160, 320}`、`8×8 → {384, 448}`）。
- **L1 DTLB 约束（72 项 4K 页，取 75% 即 54 页作 $A_c$ 名义页上限）**：
  - 低档：$m_c$ 按 $m_r$ 向下对齐且名义 $|A_c| \le 96\ \text{KiB}$（行数落在 $[\max(3m_r, 48),\ \max(3m_r, 64)]$）；
  - 高档：$m_c \le \lfloor 54 \times 1024 / k_c \rfloor$（不超过 $\max(8m_r, 192)$ 行，且至少高出低档 $2m_r$）；
  - $n_c$ 初始按 $k_c < 192$ 取 `768`、否则取 `512`，再额外并入高 `KC=768, NC=2048` 最小重打包参考点（`8×32` 另加 `ppn-blas` 冠军锚点 `32×512×160`）。

### 3.3 从“稀疏局部爬山”升级为“结构化全因子三维/二维网格（单核 `v5–v9`）”

原 `search.py` 的 Stage B 坐标爬山只测约 20 个零散邻点，无法画出完整连续的二维热力图。今晚对 `v5–v9` 改用结构化全因子网格扫描（2 轮正逆序交错筛选，保证每个 `KC × MC`、`KC × NC` 格子无缺失 `NA`），随后将 Top-4 候选送入 **Stage D（`D_ROUNDS=8` 轮、`--reps 10`）** 决赛锁参：

| 版本 | 形状筛（Stage A） | 全因子三维/二维分块网格（Stage B） | 预取与栅栏网格（Stage C） | 决赛（Stage D） |
| :--- | :--- | :--- | :--- | :--- |
| **`v5` (`8×8`)** | 跳过（固定 `8×8`） | `KC ∈ {192,256,384,512,768,1024}` × `MC ∈ {64,96,128,160,192}` × `NC ∈ {512,1024,2048}`（**90** 组 × 2 轮） | 无 | Top-4 × **8 轮** |
| **`v6` (`8×8`)** | 跳过（固定 `8×8`） | `KC ∈ {256,384,512,768,1024}` × `MC ∈ {64,96,128,160,192}` × `NC ∈ {512,1024,2048}`（**75** 组 × 2 轮） | `pfa ∈ {0..4}` × `pfb ∈ {0..4}`（25 组）+ `pka/pkb/pfc` 单变量（6 组）= **31** 组 × 4 轮 | Top-4 × **8 轮** |
| **`v7`（AVX2）** | 6 形状 + 默认/继承共 **38** 组 × 4 轮（7 尺寸）；保留 Top-2 形状 | 对 Top-2 形状各扫：`6 KC × 5 MC（对齐 mr 倍数覆盖 48..192）× 3 NC {384,768,1536}` + 最优 `KC*` 处加密 `6 MC × 6 NC {256..2048}` 切片（含 8 组 A 重叠，共 **198** 组 × 2 轮） | `5×5` `pfa×pfb` + `pka/pkb/pfc/fence` = **32** 组 × 4 轮 | Top-4 × **8 轮** |
| **`v8`（AVX-512）** | 12 形状 + 默认/继承共 **73** 组 × 4 轮（7 尺寸）；保留 Top-2 形状 | 对 Top-2 形状各扫：`6 KC {96,128,160,192,256,384} × 5 MC（覆盖 ppn-blas 极小块 24/32 至 144/192）× 3 NC {384,512,1024}` + 最优 `KC*` 处加密 `6 MC × 6 NC` 切片（含 12 组 A 重叠，共 **198** 组 × 2 轮） | `5×5` `pfa×pfb` + `pka/pkb/pfc/fence` = **32** 组 × 4 轮 | Top-4 × **8 轮** |
| **`v9` (`12×32` 汇编)** | 跳过（固定 `12×32`） | `KC ∈ {96,128,160,192,256}` × `MC ∈ {48,72,96,144,192}` × `NC ∈ {480,768,1536}`（**75** 组 × 2 轮） | `5×5` `pfa×pfb`（同步注入 `.S` 汇编）+ `pka/pkb/pfc` = **31** 组 × 4 轮 | Top-4 × **8 轮** |

### 3.4 多核线程感知搜索网格（`v10–v13`，Phase 3）

在 `ppn-blas` 的 `GotoBLASAVX512.md` §5 与 `BlockedSizeCherche.md` §6 中观察到核心规律：**当并行发生在 `ic` 维时，增大线程数会使理想 `MC` 急剧收缩（以保证 `ceil(M / MC)` 提供足够任务避免负载均衡长尾），而 `NC` 依然呈现宽广平台**。为系统验证并对比 `v10`（1D `ic` 私有 `B`）、`v11`（1D `ic` 共享 `B`）、`v12`（2D `ic, jr` 调度）与 `v13`（按 CCD 分层共享 `B`）对这一规律的响应，设计两级多核扫描：

1. **Stage M-A（多核形状 × `KC` 粗筛）**：
   - 在 **`v10 (omp_ic)`** 与 **`v12 (omp_ic_jr)`** 上，分别对 `8T (8+0: CPU 0–7)` 与 `16T (8+8: CPU 0–15)` 扫描 4 个主流 AVX-512 形状 `{8×32, 10×32, 12×32, 16×16}` × 3 档 `KC {128, 160, 256}` × 2 档 `MC` 粒度（高并行细粒度档 `MC ≈ 2·mr` 与单核缓存档 `MC ≈ 6–12·mr`），共 `24` 候选 × `4` 轮（产生 4 张多核形状 × `KC` 热力图，并锁定各微内核在多核下的首选 `(MR*, NR*, KC*)`）。
2. **Stage M-B（跨版本跨拓扑 `7×6` `MC × NC` 全因子网格）**：
   - 固定上述最优 `(MR*, NR*, KC*)`，在 **`S_search_mt = {256, 512, 1024, 2048, 3072}`** 上扫描完整的 **`7 MC × 6 NC = 42` 组笛卡尔网格**，每个格子测量 **`4` 轮**正逆序交错：
     - `MC` 7 档覆盖从 **$1 m_r$ 到 $16 m_r$ 的任务粒度全谱**（如 `12×32` 取 `{12, 24, 48, 72, 96, 144, 192}`；`8×32` 取 `{16, 32, 48, 64, 96, 128, 192}`；`16×16` 取 `{16, 32, 48, 64, 96, 128, 192}`）；
     - `NC` 6 档覆盖 **`{256, 384, 512, 768, 1024, 1536}`**；
   - 共覆盖 **10 个（版本 × 拓扑）组合**（构建同一版本的 42 个二进制直接跨拓扑复用）：
     - `v10 (omp_ic)`：`8T (8+0)`、`16T (8+8)`（2 组）；
     - `v11 (omp_shared_b)`：`8T (8+0)`、`16T (8+8)`（2 组）；
     - `v12 (omp_ic_jr)`：`8T (8+0)`、`8T (4+4: CPU 0–3,8–11)`、`16T (8+8)`（3 组）；
     - `v13 (omp_ccd)`：`8T (8+0)`、`8T (4+4)`、`16T (8+8)`（3 组）。
3. **Stage M-C & M-D（预取复核与 Top-3 `8` 轮锁参）**：
   - 对 4 个版本在 `16T` 下的最优分块各验证 `8` 组预取邻点（`pfa/pfb ∈ {1,2,3}`, `pka/pkb ∈ {0,1,2}`, `pfc ∈ {0,1}`，各 4 轮）；
   - 对全部 10 个（版本 × 拓扑）场景各自的 Top-3 候选复测 **`D_ROUNDS=8` 轮（`--reps 10`）**，写入 `locked_mt.json`（并将 16T 冠军同步写入 `src/sgemm_tuned.h`）。

---

## 第 4 章 明早交付的 43 张热力图与最终参数表清单

参考 `ppn-blas` 的绘图脚本规范（`cividis` / `viridis` 色图，深色格配白色字体、浅色格配黑色字体，网格单元同步标注最优性能值及折叠维度上的冠军参数；同时输出 180 DPI `.png` 审阅图与矢量 `.svg` 供博客使用），`scripts/plot_heatmaps.py` 将在 Phase 4 结束时全自动产出以下 **4 大类共 43 张热力图** 与两份汇总参数文档。

### 4.1 43 张热力图完整清单

| 类别 | 数量 | 图表矩阵定义（行 × 列） | 色标与格内标注内容 | 实验揭示的核心规律 |
| :--- | ---: | :--- | :--- | :--- |
| **H1：微内核形状粗筛热力图（单核 + 多核）** | **8 张** | `v7`（7 尺寸 × 6 AVX2 形状）×2（相对 `%` + 绝对 GFLOPS）<br>`v8`（7 尺寸 × 12 AVX-512 形状）×2（相对 `%` + 绝对 GFLOPS）<br>`v10/v12 × 8T/16T`（4 形状 × 3 `KC`）×4 | `cividis`；相对图按每行最优归一化为 `RelativeToBestPct`，绝对图直接标中位 `GFLOPS` | 验证 16-YMM 下各宽窄比（`8×8` vs `6×16`/`4×16`）与 32-ZMM 下 `8×32`/`10×32`/`12×32`/`16×16` 的尺寸迁移拐点与非二次幂抗抖动能力 |
| **H2：单核三维分块平台切片热力图** | **21 张** | `v5`（3 张）、`v6`（3 张）、`v7` Top-2 形状（6 张）、`v8` Top-2 形状（6 张）、`v9` `12×32` 汇编（3 张）<br>每组固定输出 3 张切片：<br>① `KC × MC`（格内按 `NC` 取最优）<br>② `KC × NC`（格内按 `MC` 取最优）<br>③ 最优 `KC*` 下的 `MC × NC` 加密切片 | `viridis`；`KC × MC` 格内标注 `GFLOPS / Nc*`，`KC × NC` 标注 `GFLOPS / Mc*`，`MC × NC` 标 `GFLOPS` 与 1% 平台轮廓框 | 精确刻画 Zen 4 32 KiB 8 路 L1d 容量墙（`KC` 陡降左边界）与 72 项 L1 DTLB 约束（`MC × KC` 高位衰减），以及 `NC` 宽广平台特性 |
| **H3：软件预取 `5×5` 响应面热力图** | **4 张** | `v6`（`8×8`）、`v7`、 `v8`、`v9`（`12×32` 汇编）各 1 张：`pfa ∈ {0..4}` × `pfb ∈ {0..4}` | `cividis`；格内标注 `GFLOPS` 与相对全关点 `(0,0)` 的百分比增幅 | 揭示无预取（`0,0`）、过度超前（`4,4` 驱逐 L1d/挤占加载队列）与稳态最优距离带（预期 `1–2` 行）之间的真实敏感度 |
| **H4：多核线程感知 `MC × NC` 跨拓扑热力图** | **10 张** | `v10`（`8+0`, `16T`）、`v11`（`8+0`, `16T`）、`v12`（`8+0`, `4+4`, `16T`）、`v13`（`8+0`, `4+4`, `16T`）<br>共 10 组 `7 MC × 6 NC` 网格 | 统一同一版本/所有拓扑色阶上限，格内标注 `GFLOPS` 与任务切分数 $\lceil N_{\text{ref}}/MC \rceil$ | **核心洞察图组**：对比展示 `v10/v11`（1D `ic`）随核数增加 `MC*` 向极小行数收缩、`v12`（2D `ic,jr`）释放大 `MC` 与减少冗余 `A` 重打包的平台扩张、以及 `v13` 在 `4+4` / `16T` 下抬升峰值平台的幅度 |
| **合计** | **43 张** | `8 + 21 + 4 + 10 = 43`（每张双格式输出 `.png` + `.svg`） | 全套存储于 `results/<host>/heatmaps/<stamp>/` | 完整支撑教程第 2–4 篇实证插图与参数选型论证 |

### 4.2 最终锁定参数输出总表规范（`FINAL_TUNED_PARAMETERS.md`）

参照 `ppn-blas` 报告表 3.7 与表 6.1/6.2 的经验，分块参数在平台期内部通常存在低于 `0.5%` 的测量波动。为避免“噪声微胜导致的奇异大块”误导教程读者，`plot_heatmaps.py` 将对每个（版本 × 拓扑）同时输出以下全部字段至 `FINAL_TUNED_PARAMETERS.md` 与 `FINAL_TUNED_PARAMETERS.csv`：

1. **严格锁定赢家（Strict Winner）**：Stage D / Stage M-D 8 轮中位数严格第一名，原样写入 `src/sgemm_tuned.h` 与 `locked_mt.json`，用于正式配对实验（消除人工挑参偏差）；
2. **1% 近似最优平台代表（1% Plateau Representative）**：在距离严格第一名 `<= 1.0%` 的全部网格候选点中，挑选标称工作集 $|A_c| + |B_c|$ 最小且结构规整的工程稳健配置，并报告 `MC`、`NC`、`KC` 各自的 1% 有效平台区间（如 `MC ∈ [48, 144], NC ∈ [384, 1536]`）；
3. **硬件工作集核算列**：自动换算并输出 $A_r$（KiB）、$B_r$（KiB）、$A_r + B_r$ 占 32 KiB L1d 路数、$A_c$ 标称大小（KiB 与 4 KiB L1 DTLB 页当量，对标 54 页上限）以及 $B_c$ 占 L2/L3 比例。

---

## 第 5 章 7 小时分阶段逐项时间精算表

按照第 1.2 节测定的本机耗时标尺，严格计算每个阶段、每个步骤的精确机器时间（全部公式可复核）：

| 阶段 | 子任务明细 | 构建次数 × 单次耗时 | 运行进程/轮次 × 单进程耗时 | 小计（分钟） | 累计（分钟） |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **Phase 0** | 环境锁频自检、30s 温度/频稳静置、全线程 `verify`（含 `4T`） | 0 | `1.2 min` | `1.2` | `1.2` |
| **Phase 0** | `8T (4+4)` K 表标定 + 12 进程 `openblas` A/A 零点检验 | 0 | `1 cal + 12 × ABBA (2 blocks)` | `6.5` | `7.7` |
| **Phase 0** | `16T (8+8)` K 表标定 + 12 进程 `openblas` A/A 零点检验 | 0 | `1 cal + 12 × ABBA (2 blocks)` | `4.5` | `12.2` |
| **Phase 1** | `v5`（`8×8`）：`B_seed` + 90 组 `B_grid` + 36 组 `B_slice` + `B_final` + D（8 轮） | `128 × 1.0s = 128.0s` | `(4+180+72+6) × 2.8s + 32 × 4.1s = 864.8s` | `16.5` | `28.7` |
| **Phase 1** | `v6`（`8×8`）：`B_seed` + 75 组 `B_grid` + 36 组 `B_slice` + 31 组 `C_pf`（4 轮）+ D（8 轮） | `143 × 1.0s = 143.0s` | `(4+150+72+6+124)×2.8s + 32×4.1s = 1127.8s` | `21.2` | `49.9` |
| **Phase 1** | `v7`（AVX2）：6 形状 A（38×4, 7 尺寸）+ Top-2 网格（2×90 + 2×36, 2 轮）+ `B_final` + `C_pf` + D | `321 × 1.0s = 321.0s` | `152×3.8s + 656×2.8s + 32×4.1s = 2545.6s` | `47.8` | `97.7` |
| **Phase 1** | `v8`（AVX-512）：12 形状 A（73×4, 7 尺寸）+ Top-2 网格（2×90 + 2×36, 2 轮）+ `B_final` + `C_pf` + D | `356 × 1.0s = 356.0s` | `292×3.6s + 656×2.7s + 32×4.0s = 2950.4s` | `55.1` | `152.8` |
| **Phase 1** | `v9`（`12×32` 汇编）：`B_seed` + 75 组 `B_grid` + 36 组 `B_slice` + 31 组 `C_pf` + D（8 轮） | `143 × 1.0s = 143.0s` | `356×2.6s + 32×3.9s = 1050.4s` | `19.9` | `172.7` |
| **Phase 1** | 5 个版本写入 `sgemm_tuned.h` 后全库重编与回读复验 | 5 次全量重编 | `5 × ~24s` | `2.0` | `174.7` |
| **Phase 2** | `paired_1t` 8 对主比较（`05,06,07,ref_avx2,08,09,ref,ref_zen`） | 0（共用锁定 `build/`） | `8 × 9.8 min` | `78.4` | `253.1` |
| **Phase 2** | `paired_1t` 5 项同口径对照（`05` 同分块、`06` 5 点消融、`07` fence、`08` 同形状、`09` 同参） | `12 × 2.5s = 30.0s` | `3 × 2.5 min + 5.0 min - 0.5 min` | `12.5` | `265.6` |
| **Phase 2** | `profile.sh` 单核剖析：`v5, v6, v7, v8, v9`（各 G1–G8 × 4 尺寸） | 0 | `5 × 2.75 min` | `13.8` | `279.4` |
| **Phase 2** | `curve_1t.sh` 全单核终极对比（`v4–v9` + `openblas_avx2` + `openblas`，10 尺寸） | 0 | 8 实现交错 2 轮 | `4.0` | `283.4` |
| **Phase 3** | 多核 Stage M-A：`v10`/`v12` × `8T`/`16T`（24 组形状×`KC` × 4 轮） | `48 × 1.0s = 48.0s` | `192 × 2.25s + 192 × 1.50s = 720.0s` | `12.8` | `296.2` |
| **Phase 3** | 多核 Stage M-B：4 版本跨 10 拓扑场景 × `7×6=42` `MC×NC` 网格（各 4 轮） | `168 × 1.0s = 168.0s` | `672×2.25s + 336×2.35s + 672×1.50s = 3309.6s` | `58.0` | `354.2` |
| **Phase 3** | 多核 Stage M-C（4×9 预取复核 × 4 轮）+ Stage M-D（10 场景 Top-3/4 × 8 轮 + 锁定） | `32 × 1.0s = 32.0s` | `144×1.9s + 144×2.6s + 96×1.7s + 10s = 821.2s` | `14.2` | `368.4` |
| **Phase 4** | `curve_mt.sh` 强扩展曲线（`1T/4T/8+0/4+4/16T`，`N=64..4096`，含双 OpenBLAS 线） | 0 | 多进程全拓扑扫描 | `14.0` | `382.4` |
| **Phase 4** | `paired_mt.sh` 9 对主配对：`v8 vs v10(1T)`（用 1T 留出集 `{384..1536}`）+ `v10–v13` + `openblas(16T)` | 0 | `5.0 + 4×7.3 + 4×4.0` | `50.2` | `432.6` |
| **Phase 4** | `paired_mt.sh` 3 项扩展对照：`openblas_zen_mt (16T)`（12 对）+ `v13_8p0_same` + `v13_asm` | `2 × 2.5s` | `2.3 + 1.5 + 1.5 min` | `5.3` | `437.9` |
| **Phase 4** | 自动生成全部 43 张 `.png/.svg` 热力图 + `FINAL_TUNED_PARAMETERS.md` + 总览汇报 | 0 | Python 离线聚合与 Matplotlib 出图 | `2.5` | **`440.4`** |

**夜间挂机参考时间轴**（假设 `23:30` 在纯 TTY 启动）：
- `23:30` → 启动 Phase 0（锁频、多拓扑 A/A 检查）
- `23:42` → 进入 Phase 1（`v5–v9` 单核精细网格搜参）
- `02:09` → 进入 Phase 2（`v5–v9` 配对确认、PMU 剖析与曲线）
- `03:58` → 进入 Phase 3（`v10–v13` 多核跨拓扑 `MC × NC` 热力图搜参）
- `05:26` → 进入 Phase 4（多核曲线、跨 CCD 正式配对、双 OpenBLAS 对照与 43 张热力图生成）
- `06:36` → 全量完成，终端打印结果路径，等待 `sudo ./scripts/restore_env.sh` 恢复系统调频

---

## 第 6 章 开跑前需补齐的代码与脚本清单

在今晚正式启动挂机前，需要依次完成以下 6 项工程改动并通过 `/tmp` 隔离冒烟测试（确保绝对不向正式 `results/` 写入 `QUICK`/`FORCE` 污染记录）：

1. **单文件增量宏注入构建钩子（修改 `CMakeLists.txt`）**
   - 增加可选 `SGEMM_TUNE_SRC` 与 `SGEMM_TUNE_DEFS`（例如针对 `src/v8_avx512_params_tuned.c` 注入 `-DSGEMM_V8_*`，`v9` 同步转给 `src/v9_avx512_kernel.S`）；
   - 保持其它 19 个 `.o` 文件完全复用，单候选 `build + verify` 稳定降至 `1.8 s` 且生成机器码与全量 `-DCMAKE_C_FLAGS` 逐字节一致。

2. **实现真正的按 CCD 分层并行后端（新增 [v13_omp_ccd.c](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v13_omp_ccd.c) 并替换原 `v13` 占位实现）**
   - 同步更新 `src/registry.c`、`include/sgemm.h` / `src/runtime.h` 与 `CMakeLists.txt`；
   - 实现 `sched_getcpu()` CCD 归属判定、单 CCD 自动退化、`CCD_B[0..1]` 局部首次触页分配与缓存行隔离双相位原子屏障；
   - 在 `1T, 2T, 4T, 8T (0–7), 8T (0–3,8–11), 16T (0–15)` 下通过全尺寸（含 `KC+1`、非对齐地址、重复调用）`verify` 检验。

3. **结构化网格扫描与断点续跑引擎（新增 `scripts/heatmap_sweep.py`）**
   - 统一驱动 Phase 1（`v5–v9`）与 Phase 3（`v10–v13`）全部网格搜索阶段，支持正逆序轮次交错、每批次完成即写入 CSV、中断断点续跑、参数宏回读校验（防止宏未生效），并产出 `sgemm_tuned.h` 与 `locked_mt.json`。

4. **热力图与最终参数总表生成器（新增 `scripts/plot_heatmaps.py`）**
   - 对齐 `ppn-blas` 的 `cividis` / `viridis` 色标、动态对比度文本色、最优折叠参数注解规范，输出全部 43 张 `.png` + `.svg` 热力图以及含"严格冠军 / 1% 平台代表 / 标称工作集"的 `FINAL_TUNED_PARAMETERS.md` 与 `.csv`。

5. **多核正式评测脚本（新增 `experiments/curve_mt.sh` 与 `experiments/paired_mt.sh`）**
   - `curve_mt.sh`：扫描 `1T, 4T, 8T(8+0), 8T(4+4), 16T(8+8)` 在 `N=64..4096` 上的扩展曲线，同场评测多线程 `openblas (Cooperlake)` 与独立进程环境变量 `OPENBLAS_CORETYPE=Zen` 的 `openblas_zen_mt`；
   - `paired_mt.sh`：执行第 2.2 节多核 9 对主配对 + `v13 vs openblas_zen_mt` 跨进程配对 + `v13 vs v13_asm` 内部对照。

6. **7 小时无人值守总控脚本（新增 `experiments/run_tonight_7h.sh`）**
   - 集成 `systemd-inhibit --what=sleep:idle` 防止合盖/闲置休眠；
   - 开跑前强制调用 `measurement_preflight` 检查锁频 `2.401 GHz`、AC 供电、关闭 WiFi、无 IDE/Agent 残留进程；
   - 支持阶段级进度落盘与重启续跑（`RESUME_DIR=...`），任何单步非致命失败自动记录并继续推进后续阶段；
   - 附明早执行 `sudo ./scripts/restore_env.sh` 后的结果验收路径摘要。

### 6.1 睡前纯 TTY 启动操作清单（供今晚确认代码就绪后执行）

1. 退出图形界面 IDE 与 AI Agent（关闭 VS Code、Cursor、Antigravity、Claude Code、Codex 等）并**保持笔记本屏幕开盖**（防止 `LidSwitchIgnoreInhibited=yes` 触发合盖挂起）；按 `Ctrl+Alt+F3` 切入纯文本终端（TTY）并关闭 WiFi；
2. 确认插上交流电源并锁定全核频率（`2.401 GHz`）；
3. 进入 `/home/jianyeshi/Note/Tutorials/cpu-sgemm`，运行：
   ```bash
   scripts/measure.sh bash experiments/run_tonight_7h.sh
   ```
   跑完后执行 `sudo ./scripts/restore_env.sh` 并恢复 WiFi，审阅 `results/fedora/tonight_7h/<stamp>/TONIGHT_OVERVIEW.md`、`FINAL_TUNED_PARAMETERS.md` 与 `heatmaps/` 下的 43 张图表。
