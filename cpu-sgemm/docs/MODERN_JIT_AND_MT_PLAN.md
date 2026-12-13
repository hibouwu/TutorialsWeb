# 现代化自适应与运行时 JIT SGEMM 扩展实施与实验计划（`v14`–`v18` 及单核机理消融）

- 制定时间：2026-12-09
- 前置资产：
  - 静态编译期全链路代码与 `2.401 GHz` 八小时正式基线：`v0`–`v13`（见 `results/fedora/tonight_7h/20261208-231357/TONIGHT_OVERVIEW.md` 与 `src/sgemm_tuned.h`）
  - 分块与微内核参数建模规范：[BLOCKING_MODEL.md](BLOCKING_MODEL.md)
  - 性能测量与统计推断准则：[METHODOLOGY.md](METHODOLOGY.md)
- 核心目标：在不改动、不污染 `v0`–`v13` 任何既有源码与锁参基线的前提下，保持全仓库 **100% 纯 C11、零第三方依赖**的极简工程基因（**路线 B**：自研轻量 x86-64 `VEX/EVEX` 机器码发射器，不引入 C++17 或 `Xbyak`），把离线解析模型升级为**“运行时硬件/拓扑自省 + 解析求解与毫秒微校准 + 纯 C11 `W^X` JIT 微内核生成 + 无栅栏多核工作窃取 + 瘦矩阵 `BRGEMM/Split-K` + 推理预打包与超大矩阵流式写回”**的完整现代 CPU 算子库体系，直接支撑双篇教学博客（单核建模收官篇 + 现代化多核自适应篇）的全部代码与实证数据。

---

## 第 1 章 总体演进路线与范围界定

### 1.1 设计原则

1. **既有资产零破坏**：`v0`–`v13` 源文件、编译属性（如 `v0`–`v2` 禁自动向量化、`v3`–`v7` `-mno-avx512f`）与 `src/sgemm_tuned.h` 保持原样锁定；所有新增特性按独立版本号 `v14`–`v18` 或独立消融实验脚本增量合入。
2. **严格单步单变量递进**：拒绝将十余项特性一次性混入单一版本。从 `v14` 到 `v18`，每个版本只引入一层明确的架构机制，均通过 `verify` 全覆盖校验并与其紧邻前驱及双架构 OpenBLAS（`Cooperlake` AVX-512 与 `Zen` AVX2）执行 `2.401 GHz` 锁频 Tier 2 配对实验。
3. **区分“主线正式合入”与“受控机理实验”**：
   - **单核主线合入（`v14_jit_1t`）**：运行时 `CPUID + XGETBV` 自省 + `BLOCKING_MODEL` 解析求解与毫秒级热缓存微校准 + 纯 C11 `VEX/EVEX` JIT（动态形状、精确行数与单掩码尾块变体、`SUP` 小/瘦矩阵免打包直算快路径，后续随 `sgemm_ex` 扩展 Epilogue 寄存器级 `beta*C + bias + ReLU` 融合）；
   - **单核专项机理实验（仅做受控对照实验与 PMU 归因，不强行复杂化主线默认路径）**：① 同宏块累加器数量（`4×32 / 6×32 / 8×32 / 12×32`）与 G4 FP 调度器停顿闭合实验；② `2 MiB` 透明大页工作区（`MADV_HUGEPAGE`）TLB 对照实验；③ SIMD 寄存器内转置 `pack_a` + 微面板 `+64 B` 错位防 4K 别名消融实验；
   - **多核主线全量合入（`v15`–`v18`）**：通用矩形接口 `sgemm_ex` → 多核拓扑自省与自适应 JIT + 奇数面板均衡（`v15`）→ 去全局栅栏按需原子打包 + LLC 分桶动态工作窃取（`v16`）→ `BRGEMM` 原语 + 瘦长矩阵 `Split-K` 并行（`v17`）→ 静态权重预打包 API + 超大矩阵蛇形遍历与条件式 `vmovntps` 流式写回（`v18`）。

### 1.2 增量版本与专项实验全景矩阵

| 阶段 / 编号 | 注册名 / 脚本 | 依赖前驱 | 唯一核心新增变量 | 针对解决的实测痛点或开放问题 | 对应博客位置 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **最小首步 M0** | `jit_1t`（方阵版）+ `exp_s1` | `v8 / v9` | 纯 C11 `VEX/EVEX` `W^X` JIT 微发射器 + `CPUID` 自省/解析求解/微校准 + 精确行尾块与 `SUP` 免打包；附 `exp_s1` 累加器实验 | 零接口破坏验证纯 C11 JIT 闭环，解决 `v9` 静态 `12×32` 僵化与 `N=64`（`57.5 vs OpenBLAS 73.3 GFLOPS`）小矩阵短板，闭合 G4 停顿归因 | 第一篇收官底座 |
| **基建 P0** | `sgemm_ex` | `v0–v14` | 通用矩形 `(M,N,K,lda,ldb,ldc)` + Epilogue 接口；矩形 `bench/verify` 扩展 | 原 `sgemm(N,...)` 仅支持方阵，无法表达瘦矩阵、非紧凑步长、预打包与算子融合 | 两篇公共底座 |
| **实验 S1** | `exp_s1_acc_scheduler.sh` | `v8` | 固定同宏块与同开关，单改 `MR ∈ {4,6,8,12} × 32` 采 G4 PMU | 闭合 [BLOCKING_MODEL.md](BLOCKING_MODEL.md) §3.3：拆清 24 累加器对 `10.6%–12.0%` FP 调度器停顿的独立贡献 | 第一篇建模验证 |
| **实验 S2** | `exp_s2_hugepage_ws.sh` | `v8` + `workspace.c` | 工作区 `4 KiB` 基页 vs `2 MiB` 对齐 + `MADV_HUGEPAGE` | 实测深 `KC=768/1024` 下消除打包区 DTLB 未命中的净吞吐变化 | 第一篇访存讨论 |
| **实验 S3** | `exp_s3_simd_pack.sh` | `v8` | 标量 `pack_a` vs SIMD `4×4/8×8` 寄存器转置 + `+64 B` 面板错位 | 实测单核下非核打包向量化与 2 的幂 4K 别名消除的净收益边界 | 第一篇打包讨论 |
| **`v14`** | `jit_1t` | `v8 / v9` | 在 M0 方阵 JIT 基础上接入 `sgemm_ex` 瘦矩阵免打包直算与 Epilogue 寄存器级融合 | 消除 `SCHEDULE_FENCE` 编译器依赖、消除尾行无效补零 FMA 与 Epilogue 额外访存趟数 | 第一篇收官 & 第二篇底座 |
| **`v15`** | `omp_jit_ccd` | `v13` + `v14` | 物理核/L3 拓扑自省 + 多核 `(M,N,K,T,G)` 动态求解 + 多核纯 C11 JIT + 奇数面板细粒度均衡（附多核反证实验） | 摆脱编译期硬编码宏，修复 `v13` 在 `N=1025`（33 面板 `16:17`）的 `-2.54%` 回落，补齐 `4×32 / KC>256 / MC=8` 反证点 | 第二篇前半 |
| **`v16`** | `omp_worksteal` | `v15` | 双缓冲 `B_c` + 每 `NR` 微面板原子按需打包 + 按 CCD 分桶行对齐动态工作窃取（含跨桶窃取） | 消除中小矩阵硬栅栏等待、根除 `v12/v13` 跨行块边界的重复 `pack_a`、适配异构大小核与受扰环境 | 第二篇核心并发章 |
| **`v17`** | `omp_brgemm_splitk` | `v16` | 纯 C11 JIT `BRGEMM` 跨块寄存器归约原语 + 输出块不足时的自适应 `Split-K` 并行规约 | 解决 `M` 或 `N` 极瘦、`K` 极大（如 `M=1..32, K=4096..8192`）时 2D 切分任务不足导致的 16 核空转 | 第二篇瘦矩阵章 |
| **`v18`** | `omp_prepack_nt` | `v17` | 右矩阵离线预打包 API（`prepack_b`）+ 超 L3 大矩阵蛇形遍历序 + 只写条件下的 `vmovntps` | 消除推理固定权重场景的运行期 `pack_b`，并在 $N \ge 4096$（超 `64 MiB` L3）降低片外 DRAM RFO 流量 | 第二篇工业收官章 |

---

## 第 2 章 前置工程基建（Phase P0）

### 2.1 `include/sgemm.h` 通用接口扩展（100% 向后兼容）

保留现有 `sgemm_fn`、`sgemm_registry[]` 与全部辅助查询函数签名不变；在 `include/sgemm.h` 末尾新增矩形、融合与预打包 C 接口：

```c
enum sgemm_act {
    SGEMM_ACT_NONE = 0,
    SGEMM_ACT_RELU = 1
};

enum sgemm_bias_mode {
    SGEMM_BIAS_NONE = 0,
    SGEMM_BIAS_PER_COL = 1, /* C[i, j] += bias[j], length N (standard FC layer bias) */
    SGEMM_BIAS_PER_ROW = 2  /* C[i, j] += bias[i], length M */
};

struct sgemm_epilogue {
    float alpha;                  /* default 1.0f */
    float beta;                   /* default 0.0f (write-only, skips reading old C) */
    const float *bias;            /* optional 1D bias vector, NULL when unused */
    enum sgemm_bias_mode bias_mode;
    enum sgemm_act act;
};

/* Extended row-major SGEMM: C = Act(alpha * A(MxK) * B(KxN) + beta * C(MxN) + bias). */
typedef void (*sgemm_ex_fn)(int M, int N, int K,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float *C, int ldc,
                            const struct sgemm_epilogue *epilogue);

/* Opaque pre-packed B matrix handle for inference / repeated-RHS workloads (v18). */
struct sgemm_packed_b;

struct sgemm_packed_b *sgemm_prepack_b(int K, int N, const float *B, int ldb, int max_threads);
void sgemm_compute_prepacked(int M, int N, int K,
                             const float *A, int lda,
                             const struct sgemm_packed_b *packed_B,
                             float *C, int ldc,
                             const struct sgemm_epilogue *epilogue);
void sgemm_free_packed_b(struct sgemm_packed_b *packed_B);
```

每个现代版本（`v14`–`v18`）既导出 `sgemm_ex_fn` 供矩形/融合/Split-K 基准调用，又导出标准 `void vXX_sgemm(int N, const float *A, const float *B, float *C)` 薄包装（内部透传 `M=N, K=N, lda=ldb=ldc=N, epilogue=NULL`）注册到 `sgemm_registry[]`，确保现有全部脚本无缝运行。

### 2.2 `CMakeLists.txt` 与纯 C11 `VEX/EVEX` JIT 发射器规范（路线 B）

1. **100% 纯 C11 与零第三方依赖**：顶层保持 `project(cpu_sgemm LANGUAGES C ASM)` 与 `-std=c11` 不变，不引入 C++ 编译器、`libstdc++` 或任何外部头文件库。自研 x86-64 机器码发射器（`src/jit_x86.h/.c`）仅精确编码 SGEMM 微内核所需的约 18 种指令形态（调用者保存 GPR 控制流 + AVX2 3 字节 `VEX` + AVX-512F 4 字节 `EVEX`），且源码不依赖编译期 `<immintrin.h>` 目标指令集宏（即便在不带 `-mavx512f` 的机器上编译，二进制也能在运行时探测到 AVX-512F 后动态发射 `EVEX` 机器码）。`v0`–`v13` 的 `.c`/`.S` 编译参数不做任何变动。
2. **`W^X` 内存安全与零堆污染**：所有 JIT 代码页与初始化微校准临时缓冲均直接通过匿名 `mmap(..., MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)` 管理（不触碰 glibc `malloc` 堆或线程私有 `sgemm_workspace` 高水位线）。代码生成严格遵守两阶段 `W^X`（Write XOR Execute）：发射期页权限为 `PROT_READ | PROT_WRITE`，机器码写入并校验无溢出后立即调用 `mprotect(ptr, bytes, PROT_READ | PROT_EXEC)` 冻结为只读可执行页，严禁在任何时刻出现 `RWX` 页。
3. **JIT 缓存生命周期**：在 `pthread_once` 初始化期一次性为选定 `(isa, mr, nr)` 编译完所有行数 `rows ∈ [1..mr]` × 三种列尾模式（满列 `COL_FULL`、低半掩码 `COL_TAIL_LO`、高半掩码 `COL_TAIL_HI`）的打包微内核与 `SUP` 免打包直算微内核，存入进程级只读函数指针表；计时热路径内**零动态编译、零锁竞争、零堆分配**。

### 2.3 `verify` 与 `bench` 的矩形及融合扩展

1. **`bench` 维度语法向后兼容扩展**：`--sizes`（及内部 `dimensions` 解析）同时接受传统的纯整数 `N`（等价于 `NxNxN`）与矩形三元组 `MxNxK`（如 `16x4096x4096,32x128x8192`）。浮点工作量统一按 $W = K_{\text{batch}} \cdot 2 M N K$ 计算；`OpenBLAS` 参考实现同步通过 `cblas_sgemm` 支持任意 `(M, N, K, lda, ldb, ldc)`。
2. **`verify` 完备性测试集扩充**：
   - 矩形与步长测试：覆盖 `M, N, K ∈ {0, 1, 3, 7, 8, 12, 15, 16, 17, 31, 32, 33, 64, 129}` 的组合，以及 `lda = K + 7, ldb = N + 13, ldc = N + 5` 的非紧凑步长；
   - Epilogue 融合测试：核验 `(alpha, beta) ∈ {(1, 0), (1, 1), (0.5, -0.25)}` × `bias ∈ {none, per_col, per_row}` × `act ∈ {none, relu}` 与 `FP64` 参考实现的最大绝对/相对误差；
   - 预打包与多线程并发测试：核验同一 `sgemm_packed_b` 句柄在 `1T / 4T / 8T(4+4) / 16T` 下被重复并发读取的位级一致性。

---

## 第 3 章 单核主线实现计划：`v14_jit_1t`

### 3.1 运行时硬件自省与解析模型求解器（`src/jit_solver.h`, `src/jit_solver.c`）

1. **ISA 与寄存器状态安全探测**：
   - JIT 宿主 C 代码（`src/jit_x86.c`、`src/jit_solver.c`、`src/v14_jit_1t.c`）统一按基线 x86-64 SSE2 编译（`-mno-avx -mno-avx2 -mno-fma -mno-avx512f`），保证在执行任何 `VEX/EVEX` 指令之前先通过内联 `cpuid` 读取 Leaf `0x01`（检查 `OSXSAVE`、`AVX`、`FMA`）、Leaf `0x07, 0`（检查 `AVX2`、`AVX512F`），并执行 `xgetbv(0)` 校验操作系统已启用 `XMM/YMM`（掩码 `0x6`）及 `opmask + ZMM_Hi256 + Hi16_ZMM`（掩码 `0xE6`）；任一位未就绪则优雅降级至 AVX2 或纯标量回退（同时支持 `SGEMM_JIT_ISA=avx2|avx512` 强制指令集测试及 `SGEMM_JIT_PLAN` 预冻结剖析计划），杜绝跨主机非法指令崩溃。
2. **缓存层次探测（全路径零 `malloc` 堆分配）**：
   - 优先遍历 `CPUID` Leaf `0x04`（Intel 及 Zen 4+）与 Leaf `0x8000001D`（AMD 扩展缓存拓扑）提取 L1d、L2、L3 的 `(size_bytes, ways, line_size)`；若虚拟化环境屏蔽了相关 Leaf，则使用底层 `open/read/close` 栈缓冲读取 `/sys/devices/system/cpu/cpu0/cache/index*/`（绝不调用 `fopen` 污染 glibc 堆）；若仍缺失则回退至保守默认值（`32 KiB 8-way L1d / 512 KiB L2 / 8 MiB L3`）。
3. **`BLOCKING_MODEL` 解析求解与毫秒级对称微校准**：
   - 求解器严格按 [BLOCKING_MODEL.md](BLOCKING_MODEL.md) 第 3–4 章公式，根据 $N_{\text{reg}} \in \{16, 32\}$ 生成满足无溢出设计预算 $m_r t + t + 2 \le N_{\text{reg}}$ 且满足 Little's Law 下界的候选形状（AVX-512 候选：`4×32, 6×32, 8×32, 12×32`；AVX2 候选：`6×16, 5×16, 4×16, 8×8`），结合 L2 流式深块预算比（$S_{L2} \ge 512\text{ KiB}$ 时 $\eta_{L2} \approx 0.43, \eta_{L3} \approx 0.20$；小 L2 时自动回退双分支 L1 锚点）直接由实测缓存容量解析导出 `(mc, nc, kc)`；
   - **对称 `AB..BA` 初始化微校准与降频守卫**：在 `pthread_once` 初始化阶段，使用独立匿名 `mmap` 临时缓冲（测完立即 `munmap`）在无尾块整除热面板 `(M=120, N=192, K=256)` 上对候选形状（默认同时包含 1 个最佳 AVX2 `6×16` 候选作为 AVX-512 降频回退守卫）先预热一轮唤醒核心频率，再执行 3 对正逆序 `AB..BA`（共 6 次）中位计时（总耗时约 `8–10 ms`）消除频率爬升偏差，锁定最优配置写入 `sgemm_v14_params`；在 `profile.py` 多进程 PMU 采样时先在计时外执行一次探测并通过 `SGEMM_JIT_PLAN` 冻结计划，确保各事件组零微校准 FLOP 混入且配置 100% 一致。

### 3.2 纯 C11 `VEX/EVEX` JIT 微内核族（`src/jit_x86.h`, `src/jit_x86.c`）

1. **打包路径主微内核与精确行列尾块微内核**：
   - **100% 调用者保存寄存器布局（零栈帧、零溢出）**：仅使用 System V AMD64 调用者保存 GPR（`rdi, rsi, rdx, rcx, r8, r9, r10, r11, rax`）；向量侧显式固定 `zmm0..zmm{rows*t-1}`（或 `ymm0..ymm{rows*t-1}`）为累加器、`zmm28..29`（`ymm12..13`）装 $B_r$、`zmm30..31`（`ymm14`）装 $A_r$ 广播、`k1`（`ymm15`）装列掩码，4 倍 $p$ 循环展开合并位移并在单次迭代末尾仅更新一次指针；
   - **精确行尾块（Exact Row-Tail）+ 三态单掩码列尾块（`FULL / TAIL_LO / TAIL_HI`）**：当末尾微块有效行数 $r_{\text{tail}} \in [1, m_r - 1]$ 时，`pack_a` 直接按紧凑宽度 $r_{\text{tail}}$ 打包（省去补零写内存），并分派至专为 $r_{\text{tail}}$ 生成的 JIT 微内核（每步仅发射 $r_{\text{tail}} t$ 条有效 FMA）；列尾拆分为 `1 <= cols <= lanes`（`TAIL_LO`，完全跳过高半列组的访存与 FMA，杜绝越界地址生成）与 `lanes < cols < 2*lanes`（`TAIL_HI`，低半满宽 `vmovups` + 高半单掩码读写），全流程最多只需 1 个掩码寄存器。
2. **小/瘦矩阵免打包直算快路径（`SUP` Direct Kernel）**：
   - **解析切换判据**：由 L1d 容量与组相联跨度解析导出免打包上限 $N_{\text{sup}}$——当单条 $N \times n_r$ 的 `B` 列面板加 $m_r^{\text{sup}} \times N$ 的 `A` 行条满足 $4 N (n_r + m_r^{\text{sup}}) \le 0.75\,S_{L1}$ 且行跨度未进入 `>= 1024 B` 的 2 幂组冲突区（`32 KiB` L1d 下即 $N \le 128$；后续 `sgemm_ex` 扩展至 $M \le m_r$ 或 $N \le n_r$ 的无复用瘦矩阵）时，直接分派至 `SUP` 免打包 JIT 内核；
   - **实现方式**：`SUP` JIT 微内核利用 x86-64 `SIB` 寻址（`[rsi + disp]`, `[rsi + r9 + disp]`, `[rsi + r9*2 + disp]` 与 `rax = rsi + 3*lda_bytes`）单指令跨行广播原矩阵 `A`，并对原矩阵 `B` 执行非对齐 `vmovups` / 掩码加载（严格遵守末元素故障抑制边界），零 `sgemm_workspace` 访问、零打包拷贝，直接补齐 `N=64`（`57.5 vs OpenBLAS 73.3 GFLOPS`）与 `N=128` 的小矩阵吞吐。
3. **Epilogue 寄存器级融合（Phase P0 `sgemm_ex` 接入）**：
   - 随通用接口 `sgemm_ex` 合入后，末个深度块在累加器落盘 `C` 前按 `epilogue_kind` 静态发射无分支向量指令：`alpha != 1` 乘标量广播、`beta != 0` 掩码读旧 `C` 并 `vfmadd`、`bias != NULL` 叠加列向量或行广播标量、`act == RELU` 执行 `vmaxps(acc, zero)`，最后一次性写回 `C`。

---

## 第 4 章 单核三项专项机理实验设计（仅做受控实验）

以下三项实验不改变主线版本的简洁架构，专用于闭合理论模型中的开放环节并为第一篇博客产出单变量实证数据。

### 4.1 实验 S1：微内核高度 `MR`（活跃累加器数量）与 FP 调度器停顿闭合对照（`experiments/exp_s1_acc_scheduler.sh`）

- **待证伪/验证问题**：[BLOCKING_MODEL.md](BLOCKING_MODEL.md) §3.3 指出，`profile_v9`（`12×32 / 24×1536×256`）高达 `10.6%–12.0%` 的 FP 调度器停顿与 `profile_v8`（`4×32 / 128×2048×768`，`0.54%–0.96%`）之间同时改变了微内核形状、宏块与汇编实现。本实验剥离外层宏块、边缘路径与汇编差异，单独观测微内核行高 `MR`（活跃 ZMM 累加器数 $a = 2 m_r$，与每 `MC×NR` 步 $B_r$ 加载次数 $2(m_c / m_r)$ 同步变化）对 `G4` 停顿的影响。
- **受控设置**：同一 `v8` 源码在独立临时构建目录编译（不触碰主 `build/`），固定公共宏块 **`MC=96, NC=1536, KC=256`**（`96` 可同时被 `4, 6, 8, 12` 整除，保证 $|A_c| = 96\text{ KiB}, |B_c| = 1.5\text{ MiB}$ 及外层循环次数严格一致），固定 `pfa=0, pfb=0, pka=0, pkb=0, pfc=0, fence=1`；仅改变 `MR ∈ {4, 6, 8, 12}`（对应 `8, 12, 16, 24` 个 ZMM 累加器）。
- **测量矩阵**：在经 `verify` 全覆盖校验的无尾块整除尺寸 `N ∈ {768, 1536}` 上，于 `2.401 GHz` 锁频下运行：① 8 轮随机洗牌、奇偶正逆序四候选多进程吞吐对比；② 每个形状各跑一轮 `profile.py` `G1..G4`（重点读取 `G1` 有效 FLOP/cycle 与 IPC、`G4` `FP 调度器满` 与 `FP 寄存器堆满`）。

### 4.2 实验 S2：`2 MiB` 透明大页工作区 TLB 对照（`experiments/exp_s2_hugepage_ws.sh`）

- **待验证问题**：在单核深分块（`KC ∈ {384, 768, 1024}`，打包区跨越数十至上百个 `4 KiB` 页）下，将持久化工作区切换为 `2 MiB` 对齐并启用 `madvise(ptr, len, MADV_HUGEPAGE)` 能消除多少 L1/L2 DTLB 未命中、转化为多少墙钟净加速？
- **受控设置**：在 `workspace.c` 中加入默认关闭的编译宏 `SGEMM_WS_HUGEPAGE`（开启时按 `2 MiB` 向上取整分配并调用 `madvise(..., MADV_HUGEPAGE)`，同时在 `--meta` 或实验脚本中读取 `/proc/PID/smaps` 断言 `AnonHugePages > 0`，防止 THP 未实际合页导致的伪阴性）。
- **测量矩阵**：固定 `v8` 锁定配置（`4×32 / 128×2048×768`）及 `v5` 锁定配置（`8×8 / 192×2048×1024`），在 `N ∈ {1024, 1536, 2048}` 上执行 12 进程 `ABBA` 配对（`4K_ws vs 2M_ws`）与 `G8`（L1 DTLB / L2 DTLB 未命中）剖析。

### 4.3 实验 S3：SIMD 寄存器内转置 `pack_a` 与面板错位 Padding 消融（`experiments/exp_s3_simd_pack.sh`）

- **待验证问题**：单核下将标量跨行读取的 `pack_a` 替换为 SIMD 连续行加载 + `4×4 / 8×8` 寄存器内矩阵转置，并在相邻微面板间插入 `+64 B`（`16` floats）错位步长打破 2 的幂尺寸下的 4K 组冲突，能带来多大净提升？
- **受控设置**：以 `v8`（`4×32`）和 `v5`（`8×8`）为基线构造三个对照二进制：① 基线（标量 `pack_a` + 无错位）；② 仅 SIMD 转置 `pack_a`；③ SIMD 转置 `pack_a` + 微面板 `+64 B` 错位。
- **测量矩阵**：在易发生 4K 同余冲突的 2 的幂尺寸 `N ∈ {512, 1024, 2048}` 与相邻奇数尺寸 `N ∈ {511, 513, 1023, 1025}` 上执行 Tier 2 配对与 `G5/G8` L1d/DTLB 指标对照。

---

## 第 5 章 多核现代化主线演进设计（`v15`–`v18`）

### 5.1 `v15_jit_ccd`：拓扑自省 + 多核自适应求解 + JIT + 奇数面板均衡

1. **物理核与 L3/CCD 拓扑自动识别**：
   - 读取进程可用亲和掩码 `sched_getaffinity` 与 `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` + `cache/index3/id`：若外层未显式排除 SMT 兄弟核，调度器自动识别同一物理核上的多个逻辑 CPU，在默认计算模式下仅使用每物理核的首个逻辑核（同时完整兼容实验脚本预设的 `pinned_1to1` 掩码），自动归纳出活跃 L3 域数 $G$ 与各域线程数 $T_g$。
2. **多核 `(M, N, K, T, G)` 自适应参数求解**：
   - 将 [BLOCKING_MODEL.md](BLOCKING_MODEL.md) 第 5 章写成确定性运行时策略：根据每域线程数 $T_g$ 与行维 $M$ 动态选择 $m_c$（在 $M$ 较小或 $T$ 较大时自动收缩至 $1\text{--}2\,m_r$ 保证波次均衡且跨行块零重复打包；在超大 $M \ge 3072$ 时适度放宽至 $2\text{--}4\,m_r$ 摊薄同步），并调用第 3 章的纯 C11 `VEX/EVEX` JIT 微内核族（含极小矩阵多核自动降线程 + `SUP` 直算保护，消除 `N=64` 上 16 核唤醒倒退至 `51.0 GFLOPS` 的反常现象）。
3. **修复跨 CCD 奇数微面板的 `16:17` 量化不均**：
   - 在 `v13` 中，列域按整 `NR=32` 面板切分导致 `N=1025`（33 个微面板）在双 CCD 下出现 `512 : 513` 列（`16 : 17` 面板）的木桶效应（`16T` 相对 `v12` 回落 `-2.54%`）。`v15` 在 $P \bmod G \neq 0$ 时，将该余数列带的行向 `ic` 任务按两域算力比例拆分（或对末个余数面板做行维二分），使两 CCD 域的总有效微块数严格均衡。
4. **同步补齐多核模型反证实验（`exp15_mt_model_probes.sh`）**：
   - 按 [BLOCKING_MODEL.md](BLOCKING_MODEL.md) §7.2 第 4 条，在 `8T_8p0`、`8T_4p4`、`16T_8p8` 下补测本轮夜跑 M-A/M-B 未覆盖的反证点：`4×32` 形状、`KC ∈ {256, 384, 512}` 以及 `MR=8` 下的极小行块 `MC ∈ {8, 16, 24, 32}`，用实测数据确认运行时多核求解器的参数边界。

### 5.2 `v16_worksteal`：无全局栅栏按需原子打包 + LLC 分桶动态工作窃取

本版本将 `v15` 的“每 `(jc, pc)` 两次硬屏障 + 静态切片”升级为现代异步任务运行时，重点遵守以下三条并发正确性与性能不变量：

1. **双槽位环形 `B_c` 缓冲消除无栅栏 WAR 竞争（核心安全不变量）**：
   - 若直接删去 `COMPUTE` 末尾的读后写（WAR）屏障，先算完当前 `pc` 步的快线程进入 `pc + KC` 打包时会覆写慢线程仍在读取的 `B_c`。
   - **解决方案**：每个 CCD 域分配**双槽位 `B_c[2]`**（按 `slot = (step_idx & 1)` 交替使用），每个槽位维护本域未完成引用计数 `active_readers`（或仅在跨两步切换同一奇偶槽位时轻量确认前前步归零），在彻底消除相邻 `pc` 硬阻塞栅栏的同时严格杜绝数据竞争。
2. **每条 `NR` 微面板的缓存行隔离原子按需打包（消除 RAW 栅栏）**：
   - 对当前 `(jc, pc)` 的 $J = \lceil c / n_r \rceil$ 条 `B` 微面板设置三态原子标记 `UNPACKED (0) → PACKING (1) → READY (2)`：工作线程需要第 $j_p$ 条 `B` 微面板时，若状态为 `UNPACKED` 则通过 `atomic_compare_exchange_strong` 抢占打包并 `memory_order_release` 置 `READY`；若状态为 `PACKING` 则优先转向本任务内其他未打包/已就绪面板，仅当无其他可做工作时短暂 `_mm_pause()` acquire 等待。
3. **按 CCD 分桶、以完整 `ic` 行块为优先粒度的动态工作队列 + 跨 CCD 窃取**：
   - 每个 CCD 域 $g$ 拥有独立 `64 B` 对齐的原子任务游标 `cursor_g`：当本域行块数 $I \ge 2 T_g$ 时，任务单元定义为“单个 `ic` 行块 × 本域全部 $J_g$ 列条”（每个任务仅由认领线程执行**唯一一次 `pack_a`**，彻底消除 `v12` 静态折叠跨界导致的重复 `pack_a`）；仅当 $I < 2 T_g$ 时才自适应拆细列子带；
   - 当某 CCD（例如绑定更多核心或未受系统后台抢占的一侧）耗尽本域队列时，按跨桶窃取游标从伙伴 CCD 尾部窃取剩余行块，并直接读取伙伴 CCD 已处于 `READY` 状态的 `B_c` 面板完成计算。
   - **本机异构/受扰验证设计**：在同构 16 核 8940HX 上，除测量标准 `8+0 / 4+4 / 16T` 配对收益外，专设**不对称绑核对照（`CPU 0-7,8-9` 即 `8+2` 跨 CCD 不对称 10 核）**与**单核背景负载注入对照**，定量对比静态均分（`v15`）与动态工作窃取（`v16`）的尾延迟（`p95/p99`）和中位吞吐。

### 5.3 `v17_brgemm_splitk`：`BRGEMM` 原语与瘦长矩阵 `Split-K` 并行

1. **纯 C11 JIT `BRGEMM` 批量归约微内核**：
   - 在 `src/jit_x86.c` 中扩展批量循环包裹层，生成签名 `void brgemm_kernel(int batch_len, const float *const *A_batch, const float *const *B_batch, int depth, int tail_depth, float *C, size_t ldc_bytes, const struct sgemm_epilogue *epi)`：累加寄存器清零一次后，外层在机器码内循环遍历 `b = 0 .. batch_len - 1` 连续累加多对 `(A_batch[b], B_batch[b])` 微面板，直至全部批次归约完毕才在寄存器内执行一次 Epilogue 并落盘 `C`。
2. **自适应 `Split-K` 并行调度**：
   - **触发条件**：当输出矩阵可切分的有效二维微块总数 $N_{\text{tiles}, MN} = \lceil M / m_r \rceil \lceil N / n_r \rceil < 2 T$ 且深度块数 $\lceil K / k_c \rceil \ge 2$ 时启用（典型场景：大模型单步/小 batch 解码 `M ∈ {1, 4, 8, 16, 32}, N ∈ {256, 1024, 4096}, K ∈ {2048, 4096, 8192}`，此时传统 `M×N` 并行最多只能喂饱几颗核心）；
   - **切分与归约流水**：选定深度并行度 $S_K = \min\!\bigl(\lceil K / k_c \rceil,\ \max(2, \lfloor 2 T / \max(1, N_{\text{tiles}, MN}) \rfloor),\ S_{K,\max}\bigr)$（限制局部归约缓冲总和驻留 L2/L3），每个 $K$-切片用 `BRGEMM` 一次性算出局部结果写入 `64 B` 对齐的切片缓冲 `C_part[s]`（无原子锁争用、零伪共享），最后沿输出元素一维静态切分做一次 SIMD 向量求和并融合 `bias / ReLU` 写回 `C`。

### 5.4 `v18_prepack_nt`：静态权重预打包与超大矩阵流式优化

1. **推理静态权重预打包（`sgemm_prepack_b` / `sgemm_compute_prepacked`）**：
   - `sgemm_prepack_b` 按当前机器拓扑与求解器选定的 `(nr, nc, kc, G)` 预先分配 `64 B` 对齐（可选 `2 MiB` 页对齐）的持久化面板结构并并行完成全部 `(jc, pc)` 的 `pack_b_panel`，在句柄头部记录 `(K, N, nr, nc, kc, G, isa)` 元信息；
   - `sgemm_compute_prepacked` 校验句柄维度匹配后直入 `pack_a + JIT/BRGEMM` 计算，彻底消除运行期 `B` 矩阵读取、重排与面板就绪状态同步开销。
2. **超 L3 大矩阵（$|A|+|B|+|C| > 64\text{ MiB}$，如 $N \ge 4096$）蛇形遍历序（Zig-Zag Order）**：
   - Zen 4 的 `32 MiB/CCD` L3 为非包含式（Non-Inclusive Victim Cache，数据从 L2 逐出时填入 L3）。当矩阵总体积远超 `64 MiB` 时，外层循环改为奇偶反转蛇形序：偶数 `pc` 轮正向遍历 `ic = 0 .. I-1`，奇数 `pc` 轮逆向遍历 `ic = I-1 .. 0`（`jc` 与 `pc` 同理），使下一趟起始阶段直接复用上一趟末尾刚留在 L2/Victim L3 中的热行块。
3. **严格受限的条件式非临时流式写回（`vmovntps`）**：
   - **关键 x86 微架构约束**：`vmovntps` 绕过缓存写分配（Read-For-Ownership, RFO）从而节省一半 `C` 的 DRAM 流量，**前提是本次写回前绝未将目标 `C` 缓存行读入 L1d**！若在多趟 `pc` 的最后一趟先 `vmovups` 读入旧 `C` 再用 `vmovntps` 写回，目标行已在 L1d 中，非临时写反而会触发昂贵的缓存行强制冲刷（eviction）造成负优化。
   - **精确启用门禁（4 项同时满足）**：
     1. 输出矩阵字节体积 $|C| = 4 M N > S_{L3,\text{total}}$（避免把后续可能复用的中小结果矩阵逐出片上缓存）；
     2. **纯只写落盘**：`beta == 0.0f` 且 `C` 在整个微内核/归约落盘点仅写一次（例如 `BRGEMM` 全深度单趟归约、$k_c \ge K$ 单深度块、或 `Split-K` 最终从片上 `C_part` 合并写出到片外冷 `C`）；
     3. 当前输出块列满宽（`cols == NR`，无需掩码部分写，因为 AVX-512 `vmovntps` 不支持掩码谓词 `{k1}`）；
     4. 目标每一行的起始地址严格满足 `64 B` 对齐（`((uintptr_t)(c_tile + r * ldc) & 63) == 0`）；
   - 任一行/块不满足第 3–4 条自动走常规 `vmovups` / 掩码写回；凡本轮调用发射过至少一条 `vmovntps`，在并行区汇合返回调用者前统一执行一次 `_mm_sfence()` 保证弱序写全局可见。

---

## 第 6 章 验证与基准测试计划（`2.401 GHz` 受控实验矩阵）

全部正式性能对比继续在纯 TTY、`sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh` + `./scripts/measure.sh` 下执行，保持与通宵 8 小时基线完全同一把标尺。

| 实验批次 | 脚本名 | 对比双方（`base → new`）及参照线 | 测试规模 / 工作负载族 | 采样规格与核心观测指标 | 预计耗时 |
| :--- | :--- | :--- | :--- | :--- | ---: |
| **Batch A：单核机理消融** | `exp_s1_acc_scheduler.sh`<br>`exp_s2_hugepage_ws.sh`<br>`exp_s3_simd_pack.sh` | S1：`v8` 同宏块 `4×32 vs 6×32 vs 8×32 vs 12×32`<br>S2：`v8/v5` `4K_ws vs 2M_hugepage_ws`<br>S3：`v8/v5` `scalar_pack vs simd_pack (+pad)` | S1：`768, 1536`<br>S2：`1024, 1536, 2048`<br>S3：`511, 512, 513, 1023, 1024, 1025, 2048` | S1：8 轮洗牌多进程 + `G1..G4` PMU；S2/S3：Tier 2 `ABBA`（`R=12`）+ `G5/G8` 与 `/proc/PID/smaps` | `~35 分钟` |
| **Batch B：单核 JIT 全面确认** | `exp14_jit_1t.sh` | `v8 → v14_jit_1t`、`v9 → v14_jit_1t`、`v14_jit_1t → openblas / openblas_avx2`，另附 Epilogue 融合 vs 分离两趟扫描 | ① 小矩阵 SUP 区：`32, 48, 64, 96, 128`<br>② 1T 留出集：`384, 511, 513, 768, 1023, 1025, 1536`<br>③ 瘦矩阵：`8x2048x256, 16x4096x512` | 初始化微校准耗时单测（新进程冷启动 ms）+ 稳态 Tier 2 `ABBA`（`R=12`）+ 全尺寸 `curve_1t` | `~35 分钟` |
| **Batch C：多核模型反证与 `v15`** | `exp15_jit_ccd.sh` | ① 反证网格：`4×32`、`KC=384/512`、`MC=8,24`<br>② `v13 → v15_jit_ccd`（`8+0, 4+4, 16T`） | 小矩阵 `64, 128` + MT 留出集 `{384, 768, 1023, 1025, 1056, 1536, 2560, 3840}` | Tier 2 `ABBA`（`R=12`），重点验证 `N=64` 多核保护与 `N=1025`（对比 `1056`）均衡修复 | `~30 分钟` |
| **Batch D：无栅栏工作窃取 `v16`** | `exp16_worksteal.sh` | `v15_jit_ccd → v16_worksteal` 及对标 `openblas / openblas_zen_mt` | ① 同构：`8+0, 4+4, 16T` 跑 MT 留出集<br>② 不对称模拟：`8+2` 核（`0-7,8-9`）及单核背景干扰下跑 `384..2560` | Tier 2 `ABBA`（`R=12`）+ `K=1` 单次调用 `median / p95 / p99` 尾延迟分布对比 | `~35 分钟` |
| **Batch E：瘦长矩阵 `BRGEMM + Split-K`** | `exp17_brgemm_splitk.sh` | `v16_worksteal → v17_brgemm_splitk` 及对标 `openblas / openblas_zen_mt`（`16T`） | LLM / 推理瘦长族：`M ∈ {1, 4, 8, 16, 32} × N ∈ {128, 512, 1024, 4096} × K ∈ {2048, 4096, 8192}` + 方阵零回归检查 | Tier 2 `ABBA`（`R=12`）+ 三因子分解中的平均占核数 $T_{\text{proc}} / T_{\text{wall}}$ 跃升对比 | `~30 分钟` |
| **Batch F：预打包与超大矩阵收官 `v18`** | `exp18_prepack_nt.sh` | ① `v17 → v18 (prepacked B)`<br>② 超大矩阵：`v17 → v18 (snake)`、`v18 (snake) → v18 (snake + nt_store)` 及对标双 OpenBLAS | ① 推理权重固定族（同 Batch E + `512..2048`）<br>② 超 64 MiB L3 大矩阵：`N ∈ {3840, 4096, 5120, 6144}`（最高 `270 MiB`） | Tier 2 `ABBA`（`R=12`），分离蛇形遍历与 `vmovntps` 两步各自在超 L3 区的独立净收益 | `~35 分钟` |

整套增量验证合计约 **`3.5–4.5 小时`**（以分批实测为准），可按里程碑分批在白天单步跑（每步 `30–45` 分钟），也可串成总控脚本一次挂机跑完。

---

## 第 7 章 代码目录布局与实施里程碑

### 7.1 新增与修改文件清单（100% 纯 C11，零第三方依赖）

```text
cpu-sgemm/
├── include/
│   └── sgemm.h                        # [Phase P0 增量扩展] 保持 sgemm_fn 不变，后续新增 sgemm_ex / epilogue / prepack_b
├── src/
│   ├── jit_x86.h / jit_x86.c          # [新增, 纯 C11] W^X mmap 代码页管理 + x86-64 VEX/EVEX 发射器（主块 / 精确尾块 / SUP / 后续 BRGEMM）
│   ├── jit_solver.h / jit_solver.c    # [新增, 纯 C11] CPUID + XGETBV + sysfs 缓存/拓扑自省 + BLOCKING_MODEL 求解与毫秒微校准
│   ├── v14_jit_1t.c                   # [新增, 纯 C11] 单核自适应建模 + 纯 C11 JIT 收官内核（注册名 "jit_1t"）
│   ├── v15_jit_ccd.c                  # [后续新增] 多核拓扑自省 + 自适应分块 + JIT + 奇数面板均衡
│   ├── v16_worksteal.c                # [后续新增] 双槽位 B_c + 原子按需打包 + LLC 分桶行对齐工作窃取
│   ├── v17_brgemm_splitk.c            # [后续新增] BRGEMM 批量归约 + 瘦长矩阵自适应 Split-K 并行
│   ├── v18_prepack_nt.c               # [后续新增] 离线权重预打包 + 超大矩阵蛇形序与条件式 vmovntps
│   ├── registry.c                     # [小改] 注册 jit_1t（及后续 v15..v18 与 sgemm_ex 入口）
│   └── workspace.c                    # [实验 S2 小改] 可选 SGEMM_WS_HUGEPAGE 实验开关（默认关闭，不改既有行为）
├── bench/
│   ├── common.h / .c                  # [Phase P0 增量扩展] MxNxK 维度解析与矩形输入/对齐校验
│   ├── verify.c                       # [Phase P0 增量扩展] 矩形/步长/Epilogue/Prepack 全覆盖校验
│   └── bench.c                        # [Phase P0 增量扩展] MxNxK 工作量核算与扩展接口计时
└── experiments/
    ├── exp_s1_acc_scheduler.sh        # [新增] 单核专项实验 S1（累加器数量 vs G4 FP 调度器停顿）
    ├── exp_s2_hugepage_ws.sh          # [后续新增] 单核专项实验 S2
    ├── exp_s3_simd_pack.sh            # [后续新增] 单核专项实验 S3
    ├── exp14_jit_1t.sh                # [后续新增] v14 单核全面验证
    ├── exp15_jit_ccd.sh               # [后续新增] 多核模型反证点 + v15 验证
    ├── exp16_worksteal.sh             # [后续新增] v16 同构与异构/受扰工作窃取验证
    ├── exp17_brgemm_splitk.sh         # [后续新增] v17 瘦长矩阵 Split-K 验证
    └── exp18_prepack_nt.sh            # [后续新增] v18 预打包与超 L3 大矩阵验证
```

### 7.2 推荐分步开发里程碑（Milestone M0 → M5）

- **Milestone M0（当前最小首步：零接口侵入的方阵纯 C11 `v14_jit_1t` + `exp_s1`）**：在不改动 `include/sgemm.h`、`bench.c`、`verify.c` 与 `v0`–`v13` 任何一行的前提下，率先实现纯 C11 `jit_x86`（`VEX/EVEX` `W^X` 发射器）、`jit_solver`（`CPUID` + `BLOCKING_MODEL` 求解 + 微校准）、`v14_jit_1t.c`（精确行/列尾块 + `SUP` 小矩阵免打包直算）以及 `exp_s1_acc_scheduler.sh`，通过 `verify` 全覆盖校验与反汇编审查。
- **Milestone M1（单核其余机理消融 S2 & S3）**：补齐 `exp_s2_hugepage_ws.sh` 与 `exp_s3_simd_pack.sh`，完成单核三项机理对照数据采集。
- **Milestone M2（Phase P0 通用矩形/融合基建 + `v14` 瘦矩阵/Epilogue 扩展）**：合入 `sgemm_ex`、矩形 `verify/bench`（同步把双架构 `OpenBLAS` 基线扩展至全工作负载族）与 `v14` Epilogue 融合，跑完 `exp14_jit_1t.sh`（**第一篇单核博客全部封板**）。
- **Milestone M3（`v15_jit_ccd` + 多核模型反证实验）**：接入多核拓扑自省、多核求解器与奇数面板均衡，跑完 `exp15_jit_ccd.sh`。
- **Milestone M4（`v16_worksteal` 无栅栏并发运行时）**：实现双槽位 `B_c`、按需原子打包与跨 CCD 工作窃取，通过高并发压力测试后跑完 `exp16_worksteal.sh`。
- **Milestone M5（`v17_brgemm_splitk` + `v18_prepack_nt` 工业特性收官）**：补齐 `BRGEMM + Split-K`、权重预打包与超大矩阵蛇形遍历 + 条件式 `vmovntps`，跑完 `exp17`、`exp18`（**第二篇现代多核博客全部封板**）。
