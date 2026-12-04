# GEMM caching

[知乎原帖](https://zhuanlan.zhihu.com/p/69700540) · [tpoisonooo 的教程索引](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/README.md#简介)

中文阅读笔记。标题沿用教程索引，技术内容根据该索引指向的 AArch64 配套代码整理。

## 缓存分块与 packing

`MMult_4x4_17.cpp` 中，外层先划定当前处理的矩阵区间，`packA_4` 和 `packB_4` 再按照内核消费数据的顺序，把输入组织成连续微面板。内层每推进一步求和维度，加载一组四个 `A` 值和四个 `B` 值，用 NEON 更新四个输出向量。外层循环决定面板能用多少次，内层固定布局让下一组输入容易定位。代码注释同时讨论了 L2 中的工作集和 TLB 覆盖范围。 [AArch64 配套实现](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/aarch64/MMult_4x4_17.cpp)

## 对照本地 V2 和 V4

V2 用分块控制每轮访问的范围。V4 增加 GotoBLAS 式循环和微面板打包，额外的复制耗时由后续复用摊销。要理解 V4 的收益来自哪里，可以按项目文档固定同一组 `MC/NC/KC`，比较未打包、只打包 B、A 和 B 都打包的三种路径。 [本地演进路线](../../../cpu-sgemm/docs/EVOLUTION.md)
