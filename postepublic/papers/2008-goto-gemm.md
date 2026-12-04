# GotoBLAS 怎样让一次打包服务多次乘法

Kazushige Goto、Robert A. van de Geijn，*Anatomy of High-Performance Matrix Multiplication*，ACM Transactions on Mathematical Software，2008，34(3)，文章 12，25 页。[出版记录](https://doi.org/10.1145/1356052.1356053) · [作者公开稿](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf)

## 为什么先安排循环，再写微内核

计算一个小块时，CPU 能把输出暂存在寄存器里。但完成一整行块、一整列块以后，下一个小块能否沿用刚才搬来的数据，取决于**外层先走哪个方向**。论文将一块 A 打包成连续内存，研究怎样用 L2 持续供应这块 A，以及 TLB 能同时覆盖多少页。对打包缓冲区，只核算缓存字节数会漏掉地址翻译的代价。[作者公开稿，第 1、4–6 节](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf)

以本教程的 FP32 为例，打包一个没有填充的 $m_c\times k_c$ 面板，缓冲区占 $4m_c k_c$ 字节。取 $m_c=128,k_c=256$ 恰好是 128 KiB；若首页对齐且使用 4 KiB 页，覆盖 32 页。这还没算原矩阵、B 和输出 C。改变 $m_c$ 后若速度突变，可以同时记录实际页数、缓存失效和耗时，再判断哪个解释与数据吻合。这是按教程输入算的示例。

## 读哪一组实验

第 7.3 节在 3.6 GHz 的 64 位 Pentium 4 Prescott 上测试双精度 GEMM。图 13 同时改变 $m_c,k_c$，以打包 A 占用的空间为横轴；在约 2 MiB、接近该机器 L2 容量处，性能下滑。图 14 将内核、完整 DGEMM 和两次打包的代价放在同一组图上，包括 $m=n=2000$、改变 $k$ 的情形。对今天的 SGEMM，最值得复用的是这组测量方法。原图中的最佳块大小属于当时的 CPU 和精度。[图 13–14 和实验说明](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf#page=17)

作者稿首页列出个人或课堂复制条件，以及公开转发的授权要求。本页为中文阅读笔记。[原稿权利声明](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf#page=1)
