# ARMv7 4x4kernel 懒人优化小实践

[知乎原帖](https://zhuanlan.zhihu.com/p/333799799) · [tpoisonooo 的教程索引](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/README.md#简介)

中文阅读笔记。标题沿用教程索引，技术内容根据该索引指向的 ARMv7 配套代码整理。

## 同一个输出块，两种加载安排

仓库的 `MMult_4x4_19.c` 和 `MMult_4x4_21.c` 都含有手写 NEON 内核，使用 `q8` 至 `q11` 保存四个输出向量，使用 `vmla.f32` 做乘加。前者的内层用带地址回写的 `vld1.f32` 推进输入指针，后者能看到以固定偏移发起的 `vldr` 穿插在乘加之间。对比这两段代码，可以看清同一个输出块的计算怎样拆成加载、地址推进和累加，以及一条乘加依赖哪条加载。 [版本 19](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/armv7/MMult_4x4_19.c) · [版本 21](https://github.com/tpoisonooo/how-to-optimize-gemm/blob/62b636ff86af100edb5396492546935acbc13b7b/armv7/MMult_4x4_21.c)

## 对照本地 V5 和 V9

读 V5 的内层时，标出每份输入的加载位置与第一次使用位置，再看展开给加载和乘加留下了多少可重排的空间。读 V9 时，同样的标注方法可用来对照 V8 编译生成的 AVX-512 指令序列和 V9 手写序列。ARMv7 示例提供了观察指令安排的具体样本。 [本地演进路线](../../../cpu-sgemm/docs/EVOLUTION.md)
