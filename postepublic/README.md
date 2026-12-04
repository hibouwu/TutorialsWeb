# CPU GEMM 公开资料

资料覆盖从三重循环、缓存分块和 packing 到 SIMD 微内核、自动调参和多核划分。每份资料附原始网页或论文入口。全文 Markdown 保留原文语言，中文阅读笔记附可回查的章节、图表或代码。

## 博客、教程与开发文档

| 资料 | 内容 | 本地版本 |
|---|---|---|
| [Matrix Multiplication · Algorithmica](https://en.algorithmica.org/hpc/algorithms/matmul/) | 从三重循环、缓存到 AVX2 微内核的推导 | [中文阅读笔记](blogs/algorithmica-matmul.md) |
| [Advanced Matrix Multiplication Optimization on Modern Multi-Core Processors · Amanzhol Salykov](https://salykova.github.io/matmul-cpu) | AVX2 寄存器分块、packing 与多核 GEMM | [中文阅读笔记](blogs/salykova-matmul-cpu.md) |
| [How to optimize GEMM on CPU · Apache TVM](https://github.com/apache/tvm/blob/97c5de63ba6baa148fdf0c545ded2cd01d7838d1/gallery/how_to/optimize_operators/opt_gemm.py) | 用 FP32 1024 方阵演示分块、向量化、循环重排、packing 和并行 | [英文原文 Markdown](blogs/tvm/opt-gemm-on-cpu.md) |
| [Kernels How-To · BLIS](https://github.com/flame/blis/blob/da00332f2146264d6390cafccf7ef43cb415f17d/docs/KernelsHowTo.md) | GEMM 微内核接口、packed 微面板、步长和输出更新约定 | [英文原文 Markdown](blogs/blis/kernels-how-to.md) |

## 知乎专栏补充

两篇全文分别来自作者公开发布的 Markdown 源稿和作者博客，文首附来源、许可和配图归档说明。另三篇只有作者的配套代码可核对，一篇有公开的全文转载，但尚未找到可复制全文的许可。

| 知乎文章 | 内容 | 本地版本 |
|---|---|---|
| [GEMM 入门](https://zhuanlan.zhihu.com/p/65436463) | 行主序三重循环与访存步长，V0–V1 | [Markdown](blogs/zhihu/gemm-getting-started.md) |
| [GEMM caching](https://zhuanlan.zhihu.com/p/69700540) | AArch64 缓存分块和微面板打包，V2、V4 | [Markdown](blogs/zhihu/gemm-caching.md) |
| [ARMv7 4x4kernel 懒人优化小实践](https://zhuanlan.zhihu.com/p/333799799) | NEON 加载与乘加的指令安排，V5、V9 | [Markdown](blogs/zhihu/armv7-4x4-kernel.md) |
| [可以让深度学习编译器来指导算子优化吗](https://zhuanlan.zhihu.com/p/402445108) | 寄存器预算、TVM Ansor 与参数调优，V3、V7 | [全文 Markdown](blogs/zhihu/originals/tvm-ansor-gemm/original.md) · [阅读笔记](blogs/zhihu/tvm-ansor-gemm.md) |
| [大佬是怎么优雅实现矩阵乘法的？](https://zhuanlan.zhihu.com/p/383115932) | x86 单核手写汇编微内核与数据复用，V8–V9 | [阅读笔记](blogs/zhihu/x86-4x24-assembly.md) · [在线全文](https://cloud.tencent.com/developer/article/1840916) |
| [通用矩阵乘（GEMM）优化算法](https://zhuanlan.zhihu.com/p/66958390) | 用图解串起寄存器分块、SIMD、packing 和 K 展开，V3–V5 | [全文 Markdown](blogs/zhihu/originals/gemm-optimization-zhenhuaw/gemm-optimization.md) · [阅读笔记](blogs/zhihu/gemm-optimization-zhenhuaw.md) |

此次访问返回 `403`，标题与正文待核实。[知乎专栏 27425341090](https://zhuanlan.zhihu.com/p/27425341090)

## 论文

| 资料 | 内容 | 本地版本 |
|---|---|---|
| [Anatomy of High-Performance Matrix Multiplication · Goto 与 van de Geijn，2008](https://doi.org/10.1145/1356052.1356053) | GotoBLAS 的循环分层、缓存与 TLB，以及微内核和 packing 各自的代价 | [中文阅读笔记](papers/2008-goto-gemm.md) |
| [BLIS: A Framework for Rapidly Instantiating BLAS Functionality · Van Zee 与 van de Geijn，2015](https://doi.org/10.1145/2764454) | 微内核接口、可移植外层与手写汇编的职责 | [中文阅读笔记](papers/2015-blis-framework.md) |
| [Analytical Modeling Is Enough for High-Performance BLIS · Low 等，2016](https://doi.org/10.1145/2925987) | 从寄存器、缓存大小和组相联度推导分块候选 | [中文阅读笔记](papers/2016-blis-analytical-modeling.md) |
| [Anatomy of High-Performance Many-Threaded Matrix Multiplication · Smith 等，2014](https://doi.org/10.1109/IPDPS.2014.110) | BLIS 五层循环的线程切分、面板复用和二维并行 | [中文阅读笔记](papers/2014-blis-many-threaded.md) |
| [Automated Empirical Optimizations of Software and the ATLAS Project · Whaley 等，2001](https://doi.org/10.1016/S0167-8191%2800%2900087-9) | 依次搜索缓存块、寄存器块和展开策略，并回头复测组合 | [中文阅读笔记](papers/atlas-empirical-tuning.md) |
| [LIBXSMM · Heinecke 等，2016](https://doi.org/10.1109/SC.2016.83) | 固定小矩阵形状的专用内核、运行时生成与复用 | [中文阅读笔记](papers/libxsmm-small-gemm.md) |
| [NUMA-Aware DGEMM · Zhang 等，2021](https://doi.org/10.3390/electronics10161984) | ARMv8 双精度 GEMM 的多核任务分配、数据放置和远端内存代价 | [英文全文 Markdown](papers/numa-aware-armv8-dgemm/numa-aware-armv8-dgemm.md) |
| [AGP-GEMM · Zhou 等，2026](https://doi.org/10.3390/computers15040223) | 小矩阵与不规则矩阵的核分组、分块和负载均衡 | [英文全文 Markdown](papers/agp-gemm/agp-gemm.md) |

## 按本地实验选读

- **V0–V4**。先读 TVM 和 Algorithmica，看循环顺序、缓存分块和向量化如何改变访存，再读 GotoBLAS 的面板打包与复用。
- **V5–V9**。读 Salykova、BLIS 开发文档和 Low 等人的论文。关注微内核形状、累加器、加载安排和分块参数，再用 ATLAS 的经验搜索方法设计对照。
- **V10–V13**。从 Smith 等人的论文看 `ic/jr` 如何划分，再结合两篇开放论文看多核拓扑如何影响数据复用。NUMA 论文的拓扑与本机 Ryzen CCD 的设置各有自己的实验条件。

[本地 CPU SGEMM 演进路线](../cpu-sgemm/docs/EVOLUTION.md) · [本地性能测量方法论](../cpu-sgemm/docs/METHODOLOGY.md)

两份开放论文以出版社 JATS XML 为源，图已随 Markdown 一起保存。TVM 教程的 packing 示意图使用原文的外部图片地址。作者、固定源版本和许可见各副本开头。
