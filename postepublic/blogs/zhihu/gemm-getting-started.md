# GEMM 入门

[知乎原帖](https://zhuanlan.zhihu.com/p/65436463) · [tpoisonooo 的教程索引](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/README.md#简介)

中文阅读笔记。标题沿用教程索引，技术内容根据该索引指向的 AArch64 配套代码整理。

## 从三重循环看访问步长

`MMult0.cpp` 用行主序存储 `A`、`B` 和 `C`，依次遍历输出行 `i`、输出列 `j`、求和维度 `p`。固定 `i,j` 时，`A[i,p]` 随 `p` 连续读取，`B[p,j]` 每一步跨过一行。在 FP32、`N=1024` 且行紧密存放时，`B` 的访问步长是 4096 字节。把 `j` 维移到最内层后，就可以连续读取 `B`。 [朴素实现](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/aarch64/MMult0.cpp)

## 对照本地 V0 和 V1

V0 的内层计算一个输出元素的点积。V1 每次固定 `A[i,p]`，依次更新 `C` 的一段连续元素，同时连续读取 `B` 的一行。这一次循环交换同时改变了数据访问顺序，也给编译器提供了在 `j` 维使用 SIMD 的机会。读固定 `N=1024` 的编译级别对照时，可以一起检查两个版本内层循环的访存步长和向量指令。 [本地演进路线](../../../cpu-sgemm/docs/EVOLUTION.md)
