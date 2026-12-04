# LIBXSMM 如何处理反复出现的小矩阵乘法

Alexander Heinecke、Greg Henry、Maxwell Hutchinson、Hans Pabst，*LIBXSMM: Accelerating Small Matrix Multiplications by Runtime Code Generation*，SC16，2016 年。会议摘要给出运行时生成与缓存内核的设计。下文带数值的实验单独追溯到同一项目的 SC15 扩展摘要。[论文 DOI](https://doi.org/10.1109/SC.2016.83) · [SC16 官方论文页](https://sc16.supercomputing.org/presentation/index-id%3Dpap364%26sess%3Dsess153.html)

**一批小矩阵具有相同的形状时，可以把选择计算方法的工作放到批次外。** SC16 的设计用处理器模型指导代码生成，运行时只生成实际遇到的内核变体，并缓存生成的代码。项目文档给出的调用方式很直观：先按 `M / N / K` 等参数取得内核的函数句柄，随后在循环里把不同矩阵的地址交给它。每次做的乘加越少，查找内核花掉的时间就越值得单独测量。[SC16 官方摘要](https://sc16.supercomputing.org/presentation/index-id%3Dpap364%26sess%3Dsess153.html) · [项目文档的矩阵乘法接口](https://libxsmm.readthedocs.io/en/latest/libxsmm_mm/)

## 一组能查回原表的实测

SC15 扩展摘要由 Alexander Heinecke、Hans Pabst 和 Greg Henry 撰写。作者在双路 Intel Xeon E5-2699 v3 上，用复现 CP2K 小型 DGEMM 负载的程序测试，按几何平均边长 $(MNK)^{1/3}$ 对矩阵分组。表 I 中，最小组（不超过 13）平均达到 **142 GFLOP/s、111 GB/s**。同机 STREAM Triad 为 **118 GB/s**。在这组双精度负载下，观察到的带宽已接近同机流式基准；分析内核指令时也要考虑下一批矩阵从哪里读入。这些数字属于双路机器上的一组调用，引用时应保留这个范围。[SC15 扩展摘要 §III.A、表 I](https://sc15.supercomputing.org/sites/all/themes/SC15images/tech_poster/poster_files/post137s2-file3.pdf#page=2)

## 对 V8 和 V9 哪部分有用

本地 V9 把完整 `12 × 32` 微块交给手写汇编，边界块继续用 intrinsics。它在编译时就有内核代码。要检验手写指令是否有收益，可以沿用 LIBXSMM 提醒读者注意的测量区别：先在相同的预打包面板上测完整微块的周期数，然后用相同输入测包含打包和边界处理的完整 SGEMM；若反复使用同一份输入，需注明它在计时时是否已进入缓存。[V8 实现](../../cpu-sgemm/src/v8_avx512_params_tuned.c) · [V9 入口](../../cpu-sgemm/src/v9_avx512_asm.c) · [V9 汇编](../../cpu-sgemm/src/v9_avx512_kernel.S)

一个值得写进文章的具体问题是：当矩阵从恰好整除微块变成多出一行一列时，V9 的完整调用加速比改变了多少？记录整块数、边块数和总用时，可以检验汇编路径覆盖了多少工作。涉及处理器、FP32 精度和完整 SGEMM 加速比的结论，应引用本机对应记录。SC15 的带宽数字和 SC16 的专用化设计各自回答不同的问题。[本地实验方法](../../cpu-sgemm/docs/METHODOLOGY.md)
