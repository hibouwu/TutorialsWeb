# BLIS 如何从缓存组相联度估算分块参数

Tze Meng Low、Francisco D. Igual、Tyler M. Smith、Enrique S. Quintana-Ortí，*Analytical Modeling Is Enough for High-Performance BLIS*，ACM Transactions on Mathematical Software，2016，43(2)，文章 12，18 页。[出版记录](https://doi.org/10.1145/2925987) · [作者所在大学的书目记录](https://produccioncientifica.ucm.es/documentos/5de79bad2999524dcbea650a) · [作者公开稿](https://www.cs.utexas.edu/~flame/pubs/TOMS-BLIS-Analytical.pdf)

## 一个面板明明小于 L1，为什么还会被逐出

第 4 节追踪固定 B 微面板、连续更换 A 微面板时，每个 L1 缓存组需要容纳多少条缓存行。设 $w_A,w_B$ 为两块在每组占的路数，$W$ 为组相联度。式 (5) 为读入未打包的输出块 C 预留一路，得到 $w_A+w_B\le W-1$。例如在八路缓存中，若布局使 A 与 B 集中到同一组，各需要四路，该组就已没有给 C 的余量。这个例子解释了为什么“字节加起来够放”还不够。模型还假设缓存替换遵循 LRU，映射和实际占用要在目标 CPU 上检验。[作者稿，第 4.1、4.3 节](https://www.cs.utexas.edu/~flame/pubs/TOMS-BLIS-Analytical.pdf)

## 可回查的结果

作者研究的是单线程、实数双精度 GEMM。表 III 中，Intel Sandy Bridge 的模型值和人工调优值都是 $k_c=256,m_c=96$。AMD Kaveri 的 $k_c$ 同为 128，但模型给出 $m_c=1792$，已有人工实现选了 1368。图 5 进一步固定 $m=n=k=1000$，比较三种 $m_c$ 下随 $k_c$ 变化的 GFLOP/s 和 L1 失效数。[作者稿，表 III、图 5](https://www.cs.utexas.edu/~flame/pubs/TOMS-BLIS-Analytical.pdf#page=14)

在教程中检验同一思路，可以先为各微内核形状算出几个 $k_c$ 候选，再用相同的打包方式逐个测量。换成 FP32 后每个元素占四字节，向量容纳的元素数和寄存器分配也随之改变；因此值得复用的是约束与实验设计，Zen 4 的参数应从本机数据选取。

作者稿首页列出个人或课堂复制条件及公开转发的授权要求。本页为中文阅读笔记。[原稿权利声明](https://www.cs.utexas.edu/~flame/pubs/TOMS-BLIS-Analytical.pdf#page=1)
