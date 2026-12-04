# ATLAS 如何为一台机器选矩阵乘法参数

R. Clint Whaley、Antoine Petitet、Jack J. Dongarra，*Automated Empirical Optimizations of Software and the ATLAS Project*，发表于 2001 年的 *Parallel Computing*，27 卷 1–2 期，3–35 页。Netlib 作者稿首页标注 2000 年 4 月 18 日，以下章节和图号按该稿定位。[期刊 DOI](https://doi.org/10.1016/S0167-8191%2800%2900087-9) · [Netlib 作者稿](https://netlib.org/utk/people/JackDongarra/PAPERS/2001_Automated-Empirical-Optimizations-of-Software-and-the-ATLAS-Project.pdf)

**一个微内核在当前分块下跑得慢，换个分块还会慢吗？** ATLAS 的做法是让搜索回头再走一步。先根据寄存器和 L1 容量缩小候选范围，试出一组初始缓存分块，再比较不同的寄存器分块。选好内层形状后，重新测缓存分块和 K 方向展开。这样，第一轮为测量方便设下的起点就不会直接成为最终答案。每次试跑都有记录，搜索中断可以接着做。[作者稿 §6.2.6–6.2.7](https://netlib.org/utk/people/JackDongarra/PAPERS/2001_Automated-Empirical-Optimizations-of-Software-and-the-ATLAS-Project.pdf#page=19)

## 图 4 的比较条件

作者用边长 500 的**双精度**方阵比较 ATLAS、Fortran 77 参考 BLAS，以及有对应实现的厂商 BLAS。测试覆盖多种处理器，并使用 ATLAS 的缓存清理机制。图中同一平台的三根柱子可以回答当时三种库如何排序。若要讨论今天这台 Zen 4 的单精度成绩，还需要在同一机器上统一精度、输入尺寸和缓存条件重新测量。[作者稿 §6.2.8、图 4](https://netlib.org/utk/people/JackDongarra/PAPERS/2001_Automated-Empirical-Optimizations-of-Software-and-the-ATLAS-Project.pdf#page=22)

## 在教程里怎样检验

V7 和 V8 分别为 AVX2、AVX-512 选择寄存器块 `MR × NR` 和缓存块 `MC / NC / KC`。以两种形状作对照时，可以让它们各自试几组可行的缓存块，然后取各自的较优组合对比。若初始公共配置下 A 较快，允许各自调整后 B 较快，就有了一条可以解释为什么要联合调参的本机记录。ATLAS 的搜索对象和现代 BLIS 五参数并不逐项对应，这个实验借用的是重新测量相关参数的做法。[V7 实现](../../cpu-sgemm/src/v7_avx2_params_tuned.c) · [V8 实现](../../cpu-sgemm/src/v8_avx512_params_tuned.c)

给这条结论留一道检验。选定参数后，保持编译选项、线程数和参数不动，到未参与选参的尺寸复测完整 SGEMM，并保留初始配置的成绩。若名次只在参与调参的尺寸上翻转，文章就把结论限定在那组尺寸。这里的保留尺寸检验来自本地教程设计。[实验方法](../../cpu-sgemm/docs/METHODOLOGY.md) · [演进文档](../../cpu-sgemm/docs/EVOLUTION.md)
