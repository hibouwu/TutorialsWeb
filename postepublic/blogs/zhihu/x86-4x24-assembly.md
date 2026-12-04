# 大佬是怎么优雅实现矩阵乘法的？

作者 立交桥跳水冠军。中文阅读笔记。 [知乎原帖](https://zhuanlan.zhihu.com/p/383115932) · [带原帖署名和链接的同文](https://cloud.tencent.com/developer/article/1840916) · [pigirons 的原始代码](https://github.com/pigirons/sgemm_hsw)

## 为什么是 4×24

一个 YMM 能容纳 8 个 FP32。这个 AVX/FMA 内核一次做四行、每行 24 列，所以用 12 个寄存器保留输出部分和。每一步求和各加载三个 B 向量，最后一个寄存器依次广播同一列中的四个 A 元素。四行输出共用已经加载的 B，做完这四行才读 B 的下一行。这个循环把 16 个 YMM 分成了 12 个累加寄存器、3 个 B 向量和 1 个 A 广播。 [文章图解](https://cloud.tencent.com/developer/article/1840916)

## 对照本地 V8 和 V9

原代码仓库报告的 141.56 GFLOP/s 来自 AMD Ryzen 7 PRO 4750G 单核 4.45 GHz、L1 热数据、`(M,N,K)=(24,24,64)` 的内核测试，达到仓库按该频率计算的 142.4 GFLOP/s 峰值的 99.4%。本地 V9 使用 AVX-512。对应的读法是数清 V8 和 V9 的累加寄存器、输入加载和广播，分别查看预打包内核与完整 SGEMM 的计时。 [原项目测试条件](https://github.com/pigirons/sgemm_hsw) · [本地演进路线](../../../cpu-sgemm/docs/EVOLUTION.md)
