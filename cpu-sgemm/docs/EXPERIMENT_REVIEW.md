# CPU SGEMM 实验方案与技术演进深度结构化审查

本文档汇总对 `cpu-sgemm` 项目当前工作树（基线提交 `afbe5d7`，含未提交改动）的结构化防御式审查。审查范围覆盖 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)、[EVOLUTION.md](EVOLUTION.md)、[METHODOLOGY.md](METHODOLOGY.md)、[STEP_LOG.md](STEP_LOG.md)、`src/v0_naive.c` 至 `src/v13_omp_params_tuned.c`、`src/v9_avx512_kernel.S`、实验脚本与编译产物反汇编（含本机 `/usr/lib64/libopenblaso.so` `COOPERLAKE` 内核对拍及 `Codex CLI` `gpt-6.2-astra` `max` 档位只读核验）。

> **更正（2026-12-07）。** 原稿称 `-std=c11`（隐含 `-ffp-contract=off`）把 `v1/v2` 的算术上限锁死在 `16 FLOP/cycle`。这一推断不成立，已在执行摘要第 3 点、§1 的表和 §2.1 的 `v2 → v3` 行中改正。Zen 4 的 FMUL/FMA（2 条）与 FADD（2 条）是独立的管线，分开的乘、加不会互相争用。本机微基准测得分开的 ZMM `vmulps + vaddps` 为 `31.75 FLOP/cycle`，FMA 为 `31.76 FLOP/cycle`，峰值相同。因此首轮 `v2` 的约 `14.5 FLOP/cycle` 约为峰值的 45%，并没有贴近某个"无 FMA 上限"。`v2 → v3` 可能的主要收益来源是寄存器驻留累加，它消除了每个 $k$ 步对 `C` 的读写（待步骤 03 的剖析验证）；FMA 收缩把浮点指令数减半，减轻的是发射与调度压力，不提高峰值。

> **第二轮更正（2026-12-07）。** 依据 Codex 的只读核验，OpenBLAS 部分另经本机反汇编复核：
> - **历史项。** 执行摘要第 2、3 点（步骤 07 部分），§2.1 表中 `v0→v1`、`v1→v2`、`v2→v3`、`v4→v5`、`v5→v6`、`v6→v7`、`v7→v8` 各行，以及第四部分 S1–S7，描述的是重构前的代码：`v4–v6` 的硬编码栅栏、`curve_1t.sh:76/77` 的 `ikj_novec`/`blocked_nouj` 行、`paired_1t.sh:107`。各处已注明现状，原文保留作记录。
> - **OpenBLAS 对拍。** §3.2 的数据已改正。被引用片段每个深度步执行 2 条奇偶通道复制加载、12 条 `vbroadcastsd` 和 24 条 FMA，即 `14/24 = 0.583 load/FMA`，与 `v8/v9` 相同；按 `N=1024` 那次调用实际命中的各宽度路径加权约为 `0.626`。原稿的 `14/48 = 0.292` 和“加载密度减半”撤回。
>   - 基础 `prefetcht0` 每个深度步发 1 次，不是每 4 步 1 次。
>   - 实际调用的打包函数是 `oncopy`（344 次）和 `itcopy`（8 次），`incopy` 一次也没有调用。
> - **`24.6` 的口径。** 它只是 `v8` 一次非正式剖析的 `fp_ret_sse_avx_ops.all / cycles`，不是 bench 同窗口的有效 `FLOP/cycle`；`v9` 与 OpenBLAS 没有同口径数值。
> - **`%zmm26`。** 删除“`v9` 复用 `%zmm26` 使广播串行”的说法：寄存器重命名会消除覆盖旧值造成的假依赖。
> - **待测假设。** “能做到 `29–31 FLOP/cycle`”和“大矩阵必到 DRAM 天花板”尚无测量支持，改称待测假设。

---

## 执行摘要

当前测量框架在受控物理环境、跨进程推断与预登记记录（`STEP_LOG.md`）上已具备工程严谨性，但在**教程因果归因、编译层隔离、单核/多核瓶颈定位及自动化搜索脚本**四个方面存在足以扭曲教程结论的问题，须在推进 `v2` 重搜与后续步骤前解决：

1. **“各自调优对比”与“单步单变量归因”的结构性张力**：[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md#L9) 要求每个技术先搜全套参数再对比（回答“选型时谁更快”），但未同步强制锁定内部对照（回答“这一步改变了哪一层物理机制”），导致相邻版本之间发生跨维度混杂，甚至吞并后续步骤的设计空间。
2. **两个机器码完全恒等的零增量假步骤**：
   - **步骤 07（`v6 → v7`）**：[v4](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v4_avx2_gotoblas_pack.c#L123-L125)、[v5](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v5_avx2_unroll.c#L115-L117)、[v6](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v6_avx2_prefetch.c#L163-L165) 已在 `GROUPS == 2`（`NR=16`）时无条件硬编码开启调度栅栏；[v7](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v7_avx2_params_tuned.c#L166-L169) 仅为其加上宏开关并固定 `SGEMM_V7_SCHEDULE_FENCE=1`。实测用 GCC 16.2.1 编译同参 `8×8` 与 `6×16`，`v6` 与 `v7` 的微内核、入口指令流与分支对齐完全一致。而在同一 `v7`（`6×16`）上单独切换 `fence=0/1`，四步热循环中的栈寄存器溢出从 `4` 次 `ymm` 栈访存降为 `0` 次（`v8` 默认 `12×32` 下从 `2` 次 `zmm` 栈访存降为 `0` 次）。栅栏本身具备明确编译层价值，但现行 `v6 vs v7` 配对无法测出。**（重构前历史发现，已修复：按方案 B，`v4–v6` 固定 `8×8`、不带栅栏；`v7` 引入形状扩展、五参数调优和栅栏。步骤 07 的内部对照是同一 `v7` 锁定配置下的 `fence=0` 对 `fence=1`，即 `paired_1t.sh` 的 `fence_control`。）**
   - **步骤 13（`v12 → 现行 v13`）**：[v12](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v12_omp_ic_jr.c#L248) 与现行 [v13](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v13_omp_params_tuned.c#L245) 共享完全相同的 OpenMP 协作打包与 `collapse(2)` 逻辑，同参归一化汇编一致；按 CCD 分层的新 `v13` 尚未实现，且现有方案若直接按外层 `jc`（步长 `NC`）划分 CCD，在 `N <= NC` 时会让半颗芯片完全空转。
3. **编译层隐式变换遮蔽算法结论**：在 [STEP_LOG.md](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/STEP_LOG.md#L84-L86) 已暴露的 `v2` 非正式对照中，`N=1024` 下 `v1` 为 `25.6 GFLOPS`，`v2` 关掉 `-floop-unroll-and-jam` 仅 `27.6 GFLOPS`，开启后跃升至 `33.4 GFLOPS`——约四分之三的提升来自 GCC `-O3` 自动减少 `C` 存储次数（存储队列满从 `49%–52%` 骤降至 `0.3%–1.1%`），而非缓存分块；同时 [CMakeLists.txt](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/CMakeLists.txt#L3-L6) 全局使用 `-std=c11`（隐含 `-ffp-contract=off`），`v1/v2` 只有分开的乘、加，到 `v3` 才换成 FMA，与寄存器驻留、YMM 退回、首块覆写同时发生。这在 Zen 4 上不改变算术峰值（分开的 mul+add 实测 `31.75`、FMA `31.76 FLOP/cycle`，见文首更正），但仍是 `v2 → v3` 的混杂因素之一。**（重构前历史发现。现在 `v0–v2` 以 `-fno-tree-vectorize -fno-loop-unroll-and-jam -ffp-contract=fast` 编译为标量代码：`v0` 的归约链是 `vmulss + vaddss`，`v1/v2` 是标量 `vfmadd213ss`。自动向量化与 unroll-and-jam 单独由 `v2b`（`blocked_autovec`，YMM + FMA）承担。上述数据出自已归档的旧二进制。）**
4. **对“最终硬件瓶颈”的 PMU 口径误读**：[EXPERIMENT_PLAN.md §4.6](EXPERIMENT_PLAN.md#L174-L190) 以 `de_dis_dispatch_token_stalls1.fp_sch_rsrc_stall`（`v8` `5.26%`、`v9` `5.58%`、OpenBLAS `19.78%`）推断“我们的版本没喂饱浮点单元、OpenBLAS 让 FP 调度器持续饱和”，该事件语义正好相反——它记录的是**因 FP 调度器资源耗尽而阻塞前端派发的停顿周期比例**，并非 FMA 管线忙碌率。`24.6` 仅是 `v8` 一次非正式剖析的 `fp_ret_sse_avx_ops.all / cycles`。分析单核与 `32 FLOP/cycle` 的差距，要先取得 `v8`、`v9`、OpenBLAS 同口径的有效 `FLOP/cycle`，再拆分预打包微内核周期与非核开销（`pack_a` 组冲突、`A` 三遍重打包、每 4 步 11 条预取）。

---

## 一、四维正交分解模型与教程双轨归因原则

面向本机硬件（AMD Ryzen 9 8940HX，Zen 4，16C/32T，双 32 MiB L3 CCD）构建教程时，任何一次性能变化都由四个正交维度共同决定。前三层属于可受控干预的自变量层，第四层则是被观测的微架构物理响应与约束边界：

| 维度 | 关注对象与可控手段 | 项目对应机制示例 |
| :--- | :--- | :--- |
| **I. 算法层** | 循环次序、分块层次、微面板数据布局、多核任务切分与 CCD 数据归属 | `ijk → ikj`、`BS` 三层分块、GotoBLAS 五层循环、`pack_a`/`pack_b`、`ic` vs `(ic, jr)`、CCD 局部 `B_c` |
| **II. 应用与运行时工程层** | 内存页偏移控制、持久化工作区复用、软件预取距离、OpenMP 并行区生命周期、绑核与同步屏障 | `mallopt(M_MMAP_THRESHOLD, 128 KiB)`、TLS 工作区 + `256 B` 尾垫、5 路 `_mm_prefetch`、`pinned_1to1`、RAW/WAR 隐式屏障 |
| **III. 编译层** | 语言标准隐含浮点收缩开关、指令集限制标志、循环自动变换、寄存器分配与调度栅栏、手工汇编入口 | `-std=c11`（`-ffp-contract=off`）、`-march=native` vs `-mno-avx512f`、`-floop-unroll-and-jam`、`SGEMM_SCHEDULE_FENCE`、`v9` 完整块手写汇编分派 |
| **IV. 硬件微架构与 ISA 层** | SIMD 宽度与架构寄存器数目、FMA 延迟与双拍吞吐上限、Load/Store 端口与排队队列、Cache 组相联、双 CCD 与内存带宽 | `16×YMM` vs `32×ZMM + k0–k7`、FMA 与分开的 mul+add 峰值同为 `32 FLOP/cycle`（2 条 FMUL/FMA + 2 条 FADD 独立管线，实测 `31.76` / `31.75`）、L1d `32 KiB / 8-way`、L2 `1 MiB`、L3 `32 MiB/CCD`、Load/Store Queue |

为了同时服务教程的科学归因与工程选型，每一步必须严格区分**双轨报告**：

1. **演进主线（Best-of-Breed）**：回答“纳入该项新技术并充分调参后，系统性能边界推进到哪里”，允许更新五参数与预取参数。
2. **因果对照（Single-Variable Control）**：回答“为何产生该收益，它对应消除了上一步剖析出的哪一个硬件计数器瓶颈”，必须锁定其余三个维度完全不变、仅翻转目标维度变量。

---

## 二、`v0 → v13` 逐步四维映射与因果链审查

### 2.1 逐版本因果链与混杂总表

| 步骤 | 上一步实证瓶颈（依据） | 本步实际触碰的四维要素 | 混杂与因果断裂判定 | 建议补齐的最小对照或修正 |
| :--- | :--- | :--- | :--- | :--- |
| **v0 → v1** | `v0` FP 寄存器堆满 `87%–96%`（串行归约链）+ `B` 跨行/页访问（`N=1024` L1d 未命中 `66.5%`） | **算法**：`ijk → ikj`、`C` 每步读改写、入口清零；**编译**：加 `restrict` 后 GCC 自动向量化为 ZMM `vmulps+vaddps` | **算法 + 编译耦合**：主线可计作“自然编译下换序总收益”，但纯换序归因须剥离自动向量化 | 保留 [curve_1t.sh:76](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/curve_1t.sh#L76) 的 `ikj_novec` 对照（同 `restrict` 下 `-fno-tree-vectorize`），并说明 `v0` 单写 `C` 与 `v1` 反复读写 `C` 的差异。**重构前历史项：`v1` 现以标量编译，`ikj_novec` 行已并入主线并删除** |
| **v1 → v2** | `v1` 主瓶颈为存储队列满（`40.2%–67.4%`）；L3 依赖仅次要（`N=2048` 占 `62.5%`） | **算法**：3D 分块（[v2_blocked.c:37](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v2_blocked.c#L37)）；**编译**：GCC 自动对 `v2` 施加 2x `unroll-and-jam` 使 `C` 存储减半 | **编译混杂主导结论**：`N=1024` 从 `25.6 → 33.4` 主要是编译器减少存储，而非分块本身 | 保留 [curve_1t.sh:77](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/curve_1t.sh#L77) 的 `blocked_nouj`（`-fno-loop-unroll-and-jam`），将 `v1 vs blocked_nouj vs blocked` 三者同表呈现。**重构前历史项：`v2` 现关闭向量化与 unroll-and-jam，二者单独成为 `v2b` 一步，三方曲线即 `v1 → v2 → v2b`** |
| **v2 → v3** | `v2`（`BS=256`）仍受每步 `C` 的内存读写以及 L1d 加载端口制约（LQ 满 `58%–60%`）；约 `14.5 FLOP/cycle`，为峰值 `32` 的 45% | **算法**：寄存器驻留 `8×8 C` + 首块覆写；**ISA/编译**：ZMM 自动向量化切换为 YMM intrinsics、分离乘加切换为显式 FMA（Zen 4 上峰值不变，浮点指令数减半）、新增标量尾块路径 | **四重混杂**：一次跨越 ISA 宽度、FMA 收缩、寄存器累加与标量尾块 | 固定锁定 `BS`，补充“关闭 `-mno-avx512f` 仅限 YMM 的 `v2`”与“同 YMM + `-ffp-contract=on` 下 `v2 vs v3`”对照，剥离纯寄存器累加贡献。**重构前历史项：`v2b` 已是 YMM（`-mno-avx512f`）+ FMA（`-ffp-contract=fast`），`v2b → v3` 只剩寄存器驻留累加、首块覆写与尾块路径** |
| **v3 → v4** | 预期为未打包 `A/B` 的跨行 `4 KiB` 组冲突与 DTLB 遍历（待 `v3` 剖析证实） | **算法**：BLIS 5 层循环 + 微面板 `pack_a/pack_b` + `MC/NC/KC` 独立分块；**工程**：TLS 持久化工作区 + 栈缓冲尾块 | **组织层大跨度升级**：打包与五层循环结构打包引入 | 按 [EVOLUTION.md:93](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/EVOLUTION.md#L93) 在固定 `8×8` 与同 `MC/NC/KC` 下，补“5 层未打包”与“仅打包 B”对照 |
| **v4 → v5** | 预期检查 `v4` 循环开销与指令发射密度（待 `v4` 剖析与反汇编核验） | **算法/编译**：微内核 `p` 循环显式 4x 展开（[v5_avx2_unroll.c:152](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v5_avx2_unroll.c#L152)）；独立全参搜索引入形状变化 | **若各版单独搜参则引入参数混杂**：同参 `8×8` 目标文件真为 8 FMA vs 32 FMA（累加链数仍为 8） | 确认反汇编 `v4` 未自动 4x 展开；主线外在固定相同形状与分块下测纯展开增益。**已按方案 B 处理：`v4–v6` 固定 `8×8`，不再搜形状** |
| **v5 → v6** | 预期为 `packed_A/B` 与原始面板流的 L1/L2 未命中停顿（待 `v5` 剖析） | **工程**：5 路软件预取开关（[v6_avx2_prefetch.c:40-54](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v6_avx2_prefetch.c#L40-L54)） | 同参 `8×8` 五项全关时指令流与 `v5` 完全一致；但主搜参可能因搜索起点差异混入形状与分块偏移 | 将 [search.py](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py) Stage C 强制包含五项全关（`0,0,0,0,0`）零点与逐流单点对照。**已修复：Stage C 在同一批内重测 `c0` 与全关点** |
| **v6 → v7** | 原假设为 `6×16` 下 15 个活跃 YMM 触发寄存器溢出 | **编译**：将已有栅栏封装为宏 `SGEMM_V7_SCHEDULE_FENCE` 并固定开启（[v7_avx2_params_tuned.c:166](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v7_avx2_params_tuned.c#L166)） | **零代码增量假步骤**：`v4–v6` 已在 `GROUPS==2` 时无条件开启完全相同的内联汇编栅栏；同参 `v6` 与 `v7` 机器码 100% 一致 | **必须二选一重构**（见 2.2 节方案 A / 方案 B），绝不可直接按现状跑 `v6 vs v7`。**重构前历史项，已按方案 B 修复（见执行摘要第 2 点）** |
| **v7 → v8** | AVX2 受限于 `16×YMM` 上限，需更小加载/FMA 比与无分支复制尾块 | **ISA/编译**：YMM → ZMM（`32` 寄存器）、`__mmask16` 谓词尾块、微内核扩至 `12×32` | **多维度同时跃迁**：宽度 + 寄存器数 + 累加链 + 尾块机制；且 [paired_1t.sh:107](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/paired_1t.sh#L107) 同形状 `6×16` 对照中 `v7` 开栅栏而 `v8`（`GROUPS=1`）无栅栏 | 在 `same_shape_isa` 对照中统一关闭或显式对齐有效栅栏语义，并补充整块尺寸 vs 尾块尺寸两组读数。**栅栏已对齐：`v7` 保留栅栏以避免溢出（若改到 `6×16` 则 `fence=1`），`v8` 在 `nr=16` 时栅栏不产生代码** |
| **v8 → v9** | 需判定 GCC intrinsics 寄存器调度与通用入口相比手写汇编是否有损耗 | **编译**：仅完整 `12×32` 块分派手写汇编 [sgemm_asm_12x32](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v9_avx512_kernel.S#L89)；其余形状与边缘回退 C | **入口与搜索范围不对等**：`v8` 搜 6 种形状、`v9` 仅 1 种；且 `v8` 无整块特化入口 | 归因对比时固定 `12×32` 与相同 `(MC,NC,KC,预取)`，先给 C 版补等价整块入口分派再测完整 SGEMM 与预打包微内核两层比值 |
| **v8 → v10** | 单核已触及单核心算力平台 | **算法/工程**：基于 **`v8` intrinsics** 引入持久化 OpenMP 并行区、`ic` 静态划分与线程私有 `A/B` | **文档基线笔误**：[EXPERIMENT_PLAN.md:222](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/EXPERIMENT_PLAN.md#L222) 误写为 `v9 → v10`，实为 `v8`（[v10_omp_ic.c:3](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v10_omp_ic.c#L3)） | 修正文档为 `v8 → v10`，先在 `1T` 下测并行框架静态开销，再用同一二进制做 `1/8/16T` 扩展曲线 |
| **v10 → v11** | `v10` 每线程重复打包 `B_c`（`8T` 放大 8 倍打包流量与 L3 压力） | **算法/工程**：`TEAM_B` 共享工作区 + 协同 `pack_b_panel` + 两道隐式屏障（[v11_omp_shared_b.c:253-284](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v11_omp_shared_b.c#L253-L284)） | **共享 + 并行打包 + 同步三重耦合** | 可保留两道正确性屏障，以“单线程打一份 `B_c` 全队共享”对照拆出“省重复打包”与“并行打包”贡献 |
| **v11 → v12** | `N=1024, MC=144` 时单个 `(jc,pc)` 仅 `8` 个 `ic` 任务（末块 `16` 行），`16T` 下半数核闲置 | **算法**：`collapse(2)` 二维 `(ic, jr)` 划分（[v12_omp_ic_jr.c:272](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v12_omp_ic_jr.c#L272)） | 真实新增二维并发，代价是同一 `ic` 跨线程时 `pack_a` 重复打包与奇数 `N` 行带潜在伪共享 | 报告吞吐收益的同时实测 `pack_a` 总字节增幅与 G9 核间流量/屏障等待占比 |
| **v12 → v13** | 计划验证 `4+4 / 16T` 下跨 CCD 共享 `B_c` 流量或 L3 污染 | 现行源码与 `v12` **仅默认宏不同**；计划替换为“按 CCD 分层共享 B” | **当前为第二个零增量假步骤**；且按外层 `jc` 分配 CCD 在 `N <= NC` 时单侧 CCD 空转 | 暂将现行 `v13` 仅标记为参数示例；真正实施新 `v13` 时先按 `NR` 对齐将 `[0, N)` 分为两个 CCD 专属列域，各域内部再执行 `(jc, pc)` 与 CCD 局部 `TEAM_B` |

### 2.2 重点结构改进建议：`v4–v7` 演进边界重构（方案 A vs 方案 B）

当前 `EXPERIMENT_PLAN.md` 规定 `v4–v7` 全部搜全套微内核形状和分块参数，同时 `v4–v6` 源码自带 `GROUPS==2` 栅栏，造成**设计目的重叠与时间浪费**。建议从以下两方案择一落地：

- **方案 A（最小代码改动，保留全参搜索）**：移除 `v4`、`v5`、`v6` 源码中 `#if GROUPS == 2` 的内联汇编栅栏（令其无栅栏运行），使 `v7` 真正承担“开启 `SGEMM_V7_SCHEDULE_FENCE=1` 消除大寄存器块栈溢出”的编译层优化角色；在步骤 07 配对时直接在同一份 `v7` 锁定配置下做 `fence=0 vs fence=1` 配对，或 `v6(无栅栏) vs v7(同参有栅栏)`。
- **方案 B（更贴近教程叙事，节省约 80% 单核搜参时间）**：`v4`（打包）、`v5`（4x 展开）、`v6`（软件预取）统一固定在无溢出的保守 `8×8` 微内核上（仅搜 `MC, NC, KC` 与预取距离），保持单步单变量直观教学线；**将 `v7` 还原为 `8×8 → 6×16/12×8` 微内核形状跃迁 + 五参数联合调优 + 防溢出调度栅栏的集成验证步**，并用 `v7` 内部 `fence=0 vs fence=1` 作为附带编译层实证对照。

---

## 三、指引寻找“最终硬件瓶颈”：单核到 32 FLOP/cycle 的差距与多核 Roofline 诊断路径

### 3.1 纠正 `fp_sch_rsrc_stall` 的硬件事件误读

[EXPERIMENT_PLAN.md:174-190](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/EXPERIMENT_PLAN.md#L174-L190) 列出了 `N=1024` 的初步诊断：`v8` 一次非正式剖析的 `fp_ret_sse_avx_ops.all / cycles = 24.6`（约为上限 `32` 的 `77%`），`fp_sch_rsrc_stall` 为 `v8` `5.26%`、`v9` `5.58%`、OpenBLAS `19.78%`。需要注意：

- `de_dis_dispatch_token_stalls1.fp_sch_rsrc_stall` 度量的是**后端浮点调度器队列满导致前端派发停顿的周期占比**。一个顺利按节拍发射并退休 FMA 的循环完全可以保持极低的调度器阻塞率。`19.78%` 只说明有这么多周期因 FP 调度器资源不足而阻塞派发；仅凭该事件，既不能推出“OpenBLAS 的 FMA 执行单元更饱和”，也不能推出它的派发密度更高。
- **衡量算力饱和度的一等指标是 bench 同一计时窗口的 `W/C_u = K·2N³ / user_cycles`，对比理论极限 `32.0`**；另一个是预打包纯微内核的 `cycles / p-step`，对比下界 `24.0`。原记录的 `24.6` 是 `v8` 一次非正式剖析的 `fp_ret_sse_avx_ops.all / cycles`，不是这一口径。`v8`、`v9`、OpenBLAS 的同口径数值和各阶段耗时占比都还缺，无法据此得出“手写汇编未喂饱 FMA”的结论。

### 3.2 本机反汇编与微架构实证：阻碍逼近 32 FLOP/cycle 的四大物理候选源

结合本机 `build/CMakeFiles/sgemm.dir/src/v8_avx512_params_tuned.c.o`、`src/v9_avx512_kernel.S` 与系统库 `/usr/lib64/libopenblaso.so`（`0.3.29` 的 `sgemm_kernel_COOPERLAKE`，以及项目行主序 NN 路径实际调用的 `sgemm_oncopy_COOPERLAKE` / `sgemm_itcopy_COOPERLAKE`）的反汇编结果，差距最可能来自以下四个可证伪物理源：

1. **【头号瓶颈候选 — 算法/工程层】标量跨行 `pack_a` 的 L1d 8-way 组冲突与多轮重打包**：
   - [pack_a](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v8_avx512_params_tuned.c#L95-L117) 外层枚举列深 `p`，内层跨 `r = 0..11` 行逐个标量读取 `A[(ir+r)*lda + p]`。当 `N=1024`（行跨距 `4096 B`）时，同一 `p` 上连续 `12` 行的字节偏移模 `4096 B` 完全相同，全部落入本机 **8-way L1d 缓存的同一个 set**。地址映射证明了组压力，但冲突损失的周期数尚未测出。相对地，OpenBLAS 一次 `cblas_sgemm` 调用 `sgemm_oncopy_COOPERLAKE` 344 次（从原始 `A` 取 4 MiB，连续 XMM 加载加块转置），调用 `sgemm_itcopy_COOPERLAKE` 8 次（从原始 `B` 取 4 MiB，整段 ZMM 搬运）。
   - 默认参数 `NC=480, KC=160` 在 `N=1024` 下切出 **3 个 `jc` 块和 7 个 `pc` 块**：整张 `A` 被重复打包 **3 遍**（最后一个 `jc` 仅有 `64` 列仍须重打全 `A`），整张 `C`（`4 MiB > 1 MiB L2`）被完整写回并回读累加 **7 遍**。
   - 同一乘法，OpenBLAS 从原始 `A`、`B` 各打包 4 MiB，我们从 `A` 打包 12 MiB、从 `B` 打包 4 MiB。库的深度分块为 `2×320 + 2×192`，每个 `C` 块更新 4 次，另有一次 beta 清零（比较时应计入）。多出的是能确认的复制工作，但不能直接记作 DRAM 流量。
2. **【工程/微架构层】四步热循环开头的 11 条密集 `prefetcht0` 突发争用**：
   - 本机反汇编显示 `v8`（`0x1f5–0x22d`）与 `v9`（[v9_avx512_kernel.S:109-120](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v9_avx512_kernel.S#L109-L120)）在每 4 步（`96` 条 FMA）开头连续发出 **3 条 `A` + 8 条 `B` 共 11 条 `prefetcht0`**。默认 `KC=160, NR=32` 时单个 `B_r` 仅 `20 KiB`（完全可常驻 L1d），密集软件预取可能挤占 Load/AGU 发射槽并推高 Load Queue 占用（`v8` LQ 满 `3.75%`、`v9` `4.50%`，而 OpenBLAS 仅 `0.05%`），待同参预取开关对照验证。
3. **【编译/ISA 调度层】加载指令密度两边相同（均为 `0.583` load/FMA），差距不在这里**：
   - `v8/v9` 每 `p` 步读 2 条 `vmovaps` + 12 条 `vbroadcastss`，服务 24 条 FMA，加载密度为 `14/24 = 0.583 load/FMA`。24 条累加链彼此独立。`v9` 每次广播都写 `%zmm26`，但这不会让广播串行：寄存器重命名会消除覆盖旧值造成的假依赖。`v8` 热循环另有 18 条寄存器间 `vmovaps`（`v9` 为 0），其周期代价待测。
   - 对拍 `/usr/lib64/libopenblaso.so` 中的 `sgemm_kernel_COOPERLAKE` 被引用片段（`0x1ce06c3–0x1ce07be`，`16×24` 路径）：
     - 每个深度步有 `vmovsldup` / `vmovshdup` 两条复制奇偶通道的向量加载，12 条 `vbroadcastsd`（每条取同一 `k` 的相邻两个空间元素），24 条 ZMM FMA，同样是 `14/24 = 0.583 load/FMA`。
     - 按 `N=1024` 那次调用实际命中的各宽度路径（还有宽 4、12、16 的内核）加权，只计 K 循环的操作数加载，得 `42,008,576 / 67,108,864 ≈ 0.626`。
     - 该片段每个深度步发 1 条基础 `prefetcht0 0x200(%rsi)`。
     - 原稿“每 2 步 14 条加载支撑 48 条 FMA（`14/48 = 0.292`）、加载密度减半”的说法撤回。指令数本身也不能直接换算为加载端口占用。
4. **【编译层入口与边缘开销】通用掩码入口调用频次**：`v8` 在 `N=1024` 下单次 SGEMM 调用 `microkernel` 达 `19,264` 次，每次均重新计算 `__mmask16` 与行数分支；`N=1024` 行尾从 `1024` 补算至 `1032` 的冗余 FMA 仅占约 `0.8%`，远不能解释 `23%` 差额。

### 3.3 实证逼近终极硬件瓶颈的四步诊断阶梯

不依赖主观猜测，建议按以下顺序用最小内部测量逐层剥离差距：

1. **Step A（标定纯微内核底线）**：在热 L1d 中预打包 `12×32` 输入跑独立循环，直接测出 `v8`（通用入口）、`v8`（加整块无分支快速入口）与 `v9`（`sgemm_asm_12x32`）的 `cycles / (tile × depth)` 对标理想下界 `24.0 cycles/p`，并在同条件下加跑 `pfa=pfb=0` 全关对照；再换两个深度，区分每块固定开销与 K 循环斜率。若热微内核已达 `~24.5–25.5 cycles/p`，说明纯微内核已接近算术/指令吞吐下界；但端到端差距是否由外围搬运造成，仍须由 Step B 的完整调用分段周期直接验证。
2. **Step B（拆分完整调用的三段耗时）**：在同一频率与绑核条件下拆分完整 SGEMM 中 `T_packA`、`T_packB` 与 `T_macrokernel` 占比；在内部 `pack_a` 驱动中固定 `N=1024`，对比 `lda=1024` 与 `lda=1040` 的打包耗材时间与 L1d 填充率，直接证伪 `8-way` 组冲突幅度。
3. **Step C（收敛单核 Roofline 顶点）**：若验证 `pack_a` 冲突与重打包为主因，则增加 SIMD 转置 `pack_a` 并减少 `A` 的重打包（扩大 `NC/KC` 范围），再测单核稳态升到多少。**待测假设**：单核稳态能接近 `29–31 FLOP/cycle`；`N >= 3072` 时转为单 CCD L3 或内存带宽受限。两者都没有测量支持，有数据之前不作结论。
4. **Step D（收敛多核 Roofline 边界）**：在 `100%` 排除任务颗粒度不足与屏障失衡后，接入 [EXPERIMENT_PLAN.md:112](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/EXPERIMENT_PLAN.md#L112) 预留的 G9（`amd_l3` / `amd_df` 非核心计数器），实测各层次实际传输流量 $Q_\ell$ 与可持续带宽 $B_\ell$。热 `N=1024` 检验多核 FMA / L3 带宽，大矩阵 `N=3072/4096` 检验双通道 DRAM 带宽。**待测假设**：大矩阵最终受 DRAM 带宽限制。

---

## 四、实验脚本与基础设施的防御式漏洞清单

按严重程度汇总重构前代码、脚本与文档中的具体缺陷与最小可行修法（下列位置与行号均指重构前的版本；各项末尾的“现状”记录修复情况）：

### `[important] S1`：`v6` 与 `v7` 零增量等价及搜索种子不对称
- **位置**：[v4_avx2_gotoblas_pack.c:123-125](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v4_avx2_gotoblas_pack.c#L123-L125)、[v5:115-117](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v5_avx2_unroll.c#L115-L117)、[v6:163-165](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v6_avx2_prefetch.c#L163-L165)、[v7:166-169](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/src/v7_avx2_params_tuned.c#L166-L169)、[search.py:31,278](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py#L31)
- **问题**：`v4–v6` 已硬编码 `GROUPS==2` 调度栅栏，且 `v7` 源码自带 `NC=480` 种子（不在 `NC_GRID` `[256, 512, 1024, 2048]` 中，`v6` 搜索时永远碰不到 `NC=480`），同时步骤 07 搜参固定 `fence=1`。这会导致同配置下 `v6` 与 `v7` 代码 100% 等价，或全靠不可达的种子差异伪造出胜负。
- **修法**：按第二部分 2.2 节选定方案 A 或方案 B 处理 `v4–v7` 边界，并确保任意相邻版本间自动继承前版锁定冠军的合法配置作为共同种子。
- **现状（已修复）**：方案 B 已落地。`search.py` 的 Stage A 候选包含前版锁定冠军的继承配置和它的预取全关点。

### `[important] S2`：`scripts/search.py` 参数空间死角与选优机制漏洞
- **位置**：[search.py:96-125, 292-331, 410-413](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py#L96-L125)
- **问题**：
  1. **Stage B 网格死角**：`stage_a_blockings()` 固定 `nc=512`，而 `neighbours()` 仅对 `(mc, nc, kc)` 各自试探 ±1 步后即停止。这导致 `NC_GRID` 中的 `2048` 永远不可达；对 `nr=32`（AVX-512），Stage A 仅生成 `kc ∈ {96, 192}`，Stage B 最多够到 `256`，使得 `KC_GRID` 中 **`320, 384, 512, 768` 全部成了死代码**；
  2. **合法性与对齐缺失**：`valid()`（[L96](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py#L96)）检查了 `nc % nr == 0`，却漏掉了文档要求的 `mc % mr == 0`；
  3. **Stage C 盲区与无效编译**：Stage C（[L312-L319](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py#L312-L319)）仅从当前最优点每次翻转单一开关，对默认全开的 `v6`（`2,2,1,1,0`）永远搜不到全关零点 `0,0,0,0,0`；对 `v8` 的 `NR=16` 候选会编译等价的 `fence=0` 与 `fence=1`；
  4. **Stage D 缺轮容错与先锁后验**：`run_process` 失败（[L208](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py#L208)）仅跳过该轮并照常算剩下轮次的中位数；`rounds=3` 默认两正一反尺寸顺序未配平；`--lock` 先写 `src/sgemm_tuned.h` 再运行 `check_locked()`（[L410-L413](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/search.py#L410-L413)），复核失败会残留脏锁定状态。
- **修法**：Stage B 改为多轮坐标爬山（含保持 `mc*kc` 量级不变的对角组合）；Stage C 强制加入全关零点与继承点；Stage D 强制偶数轮次与完整无故障复测后再写入 `sgemm_tuned.h`。
- **现状（已修复）**：
  - Stage B 是至多 4 批的爬山，每批对 `mc/nc/kc` 各试一格，另加 `(mc, kc)` 对角步，锚点在同批重测。死角缩小了，但仍受 4 批上限约束。
  - `problems()` 会检查 `mc % mr`。
  - Stage C 在同一批内重测 `c0` 与全关点；`nr` 等于一个向量宽度时跳过等价的 `fence` 翻转。
  - Stage D 的决赛者只取同一批：`c0` 加同批排名靠前者。
  - 正式运行要求轮数为正偶数；任一轮缺失或非有限的候选不参与排名，锚点、`c0`、D 决赛者缺轮则中止。
  - 锁定复核失败会回滚并重建。

### `[important] S3`：`tuned_flags.py` 静默吞参数与 `paired_1t.sh` 内部对照失真
- **位置**：[tuned_flags.py:30-41](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/tuned_flags.py#L30-L41)、[paired_1t.sh:79-127](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/paired_1t.sh#L79-L127)
- **问题**：
  1. 执行 `tuned_flags.py v6 --set fence=0` 返回退出码 `0` 却静默忽略不支持的 `fence` 字段，极易掩盖脚本拼写错误；
  2. [prefetch_ablation](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/paired_1t.sh#L79-L89) 中 `a_only` 同时打开微内核与打包预取（且若锁定冠军恰好关闭某流，`(( a )) || a=2` 会悄悄代回默认 `2`）；
  3. [same_shape_isa](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/paired_1t.sh#L107-L127) 固定 `6×16` 对照时未对齐栅栏（`v7` 开、`v8` 无效）。
- **修法**：`tuned_flags.py` 对显式 `--set` 的未知/不支持字段直接报错；对齐 `same_shape_isa` 栅栏开关；将消融标签按 5 路物理开关清晰展开或注明复合流含义。
- **现状（已修复）**：
  - `tuned_flags.py` 对不支持的字段和非法取值报错（退出码 `2`）。
  - 步骤 06 消融改为 `off / a_group / b_group / ab / abc` 分组，每个配置的参数由 bench 回读核对。
  - `same_shape_isa` 的栅栏已对齐（见 §2.1 `v7→v8` 行）。

### `[important] S4`：`paired_1t.sh` 汇总脚本崩溃点与多重比较处理缺口
- **位置**：[lib.sh:166, 190-200](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/lib.sh#L166)、[paired_1t.sh:141-150](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/paired_1t.sh#L141-L150)
- **问题**：
  1. `lib.sh:191` 用 `|| rc=$?` 接住 `tier2_ci.py` 退出码 `2` 并继续往下跑，`paired_1t.sh:148` 随后直接对 `no_interval` 行里的空字段 `r['gain']` 调用 `float('')`，触发 `ValueError` 使整套多步脚本在生成总览表时崩溃；
  2. 对 `7` 个留出尺寸同时下结论时未向 `tier2_ci.py` 传入 `--comparisons 7`（也未在文档/脚本中预声明唯一主判定尺寸）；
  3. `DIAG=1`（[lib.sh:194-200](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/lib.sh#L194-L200)）只跑 `1` 个进程，无法捕捉 `N=256` 上已复现的跨进程双簇现象（需改靠 `ci.csv` 的 `per_process_gain` 及多进程 `K=1` 联合诊断）。
- **修法**：`paired_1t.sh:148` 对 `r['verdict'] == 'no_interval'` 显式渲染占位行（并将 `freq_blocks_over > 0` 标入总览警告）；明确唯一主检验口径或传入 `--comparisons`。
- **现状**：
  - 第 1 点已修复。总览中 `no_interval` 行显示“—”，配对频差超阈值的行标注“（配对频差超阈值）”。
  - 第 2 点已提供开关：`COMPARISONS=M` 会传给 `tier2_ci.py --comparisons`。
  - 第 3 点未处理。

### `[minor] S5`：`curve_1t.sh` 与 `curve_report.py` 的门禁耦合与聚合口径分裂
- **位置**：[curve_1t.sh:27-36, 79-88](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/experiments/curve_1t.sh#L36)、[curve_report.py:26-46](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/curve_report.py#L26-L46)、[plot.py:36](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/plot.py#L36)
- **问题**：`curve_1t.sh:36` 强制 `v2, v3, v4` 全数锁定后才准跑 `v0→v1` 或 `v1→v2`，阻塞了按步骤逐一闭环；默认 `BLOCKS=2` 与 `METHODOLOGY §5.1`（`4 轮`）口径不一致；`curve_report.py --main "$IMPLS"` 把 `openblas` 算入“正式步骤倍数”（`openblas / avx2_gotoblas_pack`）；`curve_report.py` 跨进程取中位数而 `plot.py` 取算术平均。
- **修法**：允许 `curve_1t.sh` 按已锁定子集推进相邻曲线；将 `openblas` 移出 `--main`；在 `curve_report.py` 缺行时显式报错或标注不完整。
- **现状（部分修复）**：`curve_1t.sh` 只要求所测版本已锁定（`ALLOW_DEFAULTS=1` 为非正式运行），`BLOCKS` 默认为 `4`，`openblas` 不计入 `--main`。`curve_report.py` 的缺行提示和 `plot.py` 的均值/中位数口径未处理。

### `[minor] S6`：`scripts/profile.py` 覆盖率、频率换算与事件口径偏差
- **位置**：[profile.py:143-155, 214-218, 245-265](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/scripts/profile.py#L214-L218)
- **问题**：`profile.py` 直接以策略上限 `2.401 GHz` 换算有效 `FLOP/cycle`（预实验 [g3-report.txt](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/results/prelim/20261205-092642-clean/g3-report.txt#L1) 实测 1T `cur_freq` 约 `2.379 GHz`、`C/R ≈ 0.9931`，存在约 `0.9%` 固定偏差）；硬编码 `WARMUP_CALLS = 1`；且 `v0` 在 `N=1024/2048` 的实际进程时间覆盖率仅 `49.7%–50.0%`（[v0 summary.md:42](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/results/fedora/profile/v0/20261205-162407/summary.md#L42)），低于方案声称的 `85%–97%`。
- **修法**：保留外部 `perf stat` 做法的同时，优先读取或对照 `bench` 自身输出窗口内准确的 `flop_per_cycle`，若自定义 `--bench-args` 修改预热次数须同步参数或直接从 `raw.csv` 反算总调用数。
- **现状**：未处理。`EXPERIMENT_PLAN` 已改为按尺寸说明覆盖率（慢的 `v0` 约 `50%`）。

### `[minor] S7`：`bench/common.c` 固定 `mmap` 阈值的布局固化与文档细节
- **位置**：[common.c:29-43](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/bench/common.c#L29-L43)、[METHODOLOGY.md:80](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/METHODOLOGY.md#L80)
- **问题**：`mallopt(M_MMAP_THRESHOLD, 128 * 1024)` 成功修复了逆序进程因释放 `N=2048` 触发的堆分配漂移，但同时也将所有 `N >= 181` 的 `A, B, C` 锁定在页内完全相同的 `+64 B (mod 4096)` 偏移上（而 `N=128` 仍走堆），使 L1 同组冲突与 `4K aliasing`（`ls_bad_status2.stli_other`）叠加呈现；此外 `METHODOLOGY.md:80` 新增的带日期单次事故经过建议浓缩，细节已由 [STEP_LOG.md:82](file:///home/jianyeshi/Note/Tutorials/cpu-sgemm/docs/STEP_LOG.md#L82) 承载。
- **修法**：记录典型尺寸下 `A/B/C` 与打包工作区的 `addr % 4096`，在 `v1/v2` 上以受控小偏移（如移动 `C` 偏移 `+64/+128 B`）核查单点布局敏感性，确保结论不脆弱地绑死在单一 `+64 B` 对齐上。
- **现状（部分处理）**：
  - glibc 并不在所有分配历史下保证这一布局，因此改为运行时检查：bench 在运行日志和 meta JSON 的 `layout` 字段中记录每个尺寸 `A/B/C` 的 `addr % 4096`；不小于 `128 KiB` 的矩阵偏移不等于 `64` 即中止（`METHODOLOGY` §4.3）。
  - 受控偏移对照未做。

---

## 五、分阶段推进清单

1. **Phase A（在 `v2` 重搜与 `v3` 前优先修正脚本与边界；已完成，见第四部分各项“现状”）**：
   - 拍板 `v4–v7` 分界方案（推荐方案 B 省时且因果直观，或按方案 A 解除 `v4–v6` 硬编码栅栏）；
   - 修复 `search.py` 的 Stage B 坐标爬山、Stage C 全关零点、相邻冠军继承及先验后锁顺序；
   - 修复 `tuned_flags.py` 静默吞字段、`paired_1t.sh` 空值崩溃与 `curve_1t.sh` 锁死前置依赖。
2. **Phase B（闭环 `v0 → v4` 曲线段并完成前 4 步 `STEP_LOG`）**：
   - 在固定内存布局下重搜 `v2`、`v2b` 并跑通 `v1 → v2 → v2b` 曲线（`v2` 标量分块，`v2b` 自动向量化与 unroll-and-jam），检验此前非正式观察到的“编译器减少存储主导收益”；
   - 推进 `v2 → v3` 与 `v3 → v4`，按 2.1 节各补 1–2 组同参内部对照，完成编译层/ISA/五层打包因果拆解。
3. **Phase C（推进 `v4 → v9` 配对段 + 定位单核终极计算上限）**：
   - 进入 `v8/v9` 后执行第三部分 3.3 节 Step A–C 诊断：拆分预打包微内核周期与 `pack_A / pack_B` 占比，验证 `pack_a` L1d 组冲突、`A` 三遍重打包与冗余预取的影响，再看单核稳态离 Zen 4 `32 FLOP/cycle` 上限还有多远。
4. **Phase D（推进 `v10 → v13` 多核段 + 双 CCD Roofline 收官）**：
   - 修正 `v10` 从 `v8` 分支的文档与脚本口径，补做 `4+4` 与 `16T` 的 A/A 校准；
   - 接入 G9（`amd_l3 / amd_df / UMC`）实测跨 CCD 数据来源与屏障等待；仅当实测确证跨 CCD `B_c` 流量或争用构成瓶颈时，按“先按 `NR` 对齐列域切分 CCD、再在各 CCD 内部分块共享 `B_c`”落地新 `v13`。
