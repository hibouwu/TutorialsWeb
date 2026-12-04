# 列主序的 16×6 微内核如何搬到行主序 SGEMM

Amanzhol Salykov 于 2025 年 1 月 12 日发表的教程从 AVX2/FMA 微内核写到多核 GEMM。其基准使用 Ryzen 7 9700X、GCC 13.3 与 OpenBLAS 0.3.26，自写内核显式禁用了 AVX-512。作者按边长 200 递增到 10000 的方阵测量，采用重复执行的中位时间。[博客原文](https://salykova.github.io/matmul-cpu) · [配套代码与 MIT 许可](https://github.com/salykova/sgemm.c)

## 读懂 16×6 的方向

原文矩阵按列连续，16 行恰好装入两条 YMM 向量。处理一个 $k$ 时，这两条 A 向量可以连续用于 6 个 B 标量，每个标量负责一列，因此需要 $2\times6=12$ 个向量保存 C。映射到本项目的行主序，保持相同复用方式的形状是 **6 行 × 16 列**：加载 B 的两个行向量，轮流广播 6 行的 A。两种写法每步都执行 12 条向量 FMA。这里讨论的是微内核的数据方向；本地入口仍然计算 $C=AB$。[原文第 5 节 Kernel](https://salykova.github.io/matmul-cpu#5-kernel)

```text
寄存器分块的容量 = 微块行数 × 微块列数 ÷ 每个向量容纳的元素数
热循环里还需要给输入向量和广播的标量留出寄存器
```

## 两个可以带回教程的实验

- **V4 / V7，测打包的摊销。** 一块 B 打包完，可以服务多个 A 块。用同一形状分别测预打包微内核和包含打包的完整调用；把固定形状内核的汇编一起保存，检查改变累加器写法后是否少了栈读写。[原文](https://salykova.github.io/matmul-cpu) · [本地路线图](../../cpu-sgemm/docs/EVOLUTION.md)
- **V10 / V12，数清并行任务。** 作者在自己的机器上将微内核外的 `jr`、`ir` 两层合并后分配给 OpenMP 线程，同时并行打包。本地 V10 先并行 `ic`，V12 再试 `ic × jr`。比较前先算每个宏块能分出几个独立的 C 块，再看实测等待和打包开销，就能解释小尺寸为何未必用满线程。[原文第 9 节 Multithreading](https://salykova.github.io/matmul-cpu#9-multithreading) · [本地路线图](../../cpu-sgemm/docs/EVOLUTION.md)
