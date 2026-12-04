# BLIS 把哪一小段留给汇编

Field G. Van Zee、Robert A. van de Geijn，*BLIS: A Framework for Rapidly Instantiating BLAS Functionality*，ACM Transactions on Mathematical Software，2015，41(3)，文章 14，33 页。[出版记录](https://doi.org/10.1145/2764454) · [作者公开稿](https://www.cs.utexas.edu/~flame/pubs/blis1_toms_rev3.pdf)

## 一个输出微块就是两层代码的交界

外层选中两个打包好的输入面板，把它们交给微内核。微内核只更新输出矩阵的一小片。若把缩放系数都设为 1，单个标量的操作可写为

$$
C_{ij}\leftarrow C_{ij}+\sum_{p=0}^{k_c-1} A^{\mathrm{pack}}_{ip}B^{\mathrm{pack}}_{pj}.
$$

例如 $8\times32$ 输出块有 256 个累加值，按行用 16 路 FP32 向量保存，需要 16 个向量累加寄存器，另外还要给输入和临时值留位置。打包方式、面板步长和 $C$ 的行距一经确定，外层 C 代码就能用同一组输入调用两个实现。这个算例用于理解本项目的 AVX-512 候选。[论文的微内核接口与框架分工](https://www.cs.utexas.edu/~flame/pubs/blis1_toms_rev3.pdf)

## 作者实际比较了什么

第 7.1 节使用 Intel Xeon X7460 的一个核心、GCC 4.8.2、列主序随机双精度矩阵。BLIS 的三级 BLAS 微内核用 GNU 内联汇编，GEMM 取方阵，每个点报三次中的最佳成绩。对手为当时的单线程 OpenBLAS、ATLAS 和 MKL。论文呈现的是这些完整库的对比；要量出 V9 中手写汇编的贡献，还需要在同一套外层代码里替换 V8 微内核，并对预打包内核、完整 SGEMM 分别计时。原研究另附独立复现实验记录。[作者稿，第 7 节](https://www.cs.utexas.edu/~flame/pubs/blis1_toms_rev3.pdf) · [Sandia 复现报告](https://www.sandia.gov/research/publications/details/replicated-computational-results-rcr-report-for-blis-a-framework-for-rapidl-2015-05-01/)

作者稿首页许可在所列条件下用于个人或课堂复制，并说明再出版和公开转发的授权要求。本页为中文阅读笔记。[原稿权利声明](https://www.cs.utexas.edu/~flame/pubs/blis1_toms_rev3.pdf#page=1)
