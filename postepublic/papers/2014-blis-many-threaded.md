# BLIS 多线程 GEMM 怎样分配输出块

Tyler M. Smith、Robert A. van de Geijn、Mikhail Smelyanskiy、Jeff R. Hammond、Field G. Van Zee，*Anatomy of High-Performance Many-Threaded Matrix Multiplication*，IEEE IPDPS 2014，1049–1059 页。[出版记录](https://doi.org/10.1109/IPDPS.2014.110) · [作者公开稿](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf)

## 选哪一层并行，会决定分享哪份数据

在 BLIS 的五层循环中，`ic` 切输出矩阵的行方向。不同任务处理不同的 C 行块，并可用同一块已打包的 B。`jr` 切微内核外的列方向。同一行块的不同列带可以复用 A 面板。两层一起切，可以增加任务数量，也会改变每个缓存域搬运和复用面板的成本。若给不同线程分 `pc`，则多个线程会同时产生同一个 C 块的部分和，需要额外的归约或同步。[作者稿，第 III 节](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf#page=5)

## 论文怎么验证二维划分

Intel Xeon Phi 的实验用了 60 个核，每核可运行 4 个硬件线程。图 8 比较不同的 `ic × jr` 划分。其中一组固定 $k=240$、扫描 $m=n$，另一组固定 $m=n=14400$、扫描 $k$，吞吐按每核 GFLOP/s 报告。把 240 路并行都放在 `jr` 的方案表现较弱。将并行范围分给 `ic` 和 `jr`（如 15×16）时，小尺寸下的曲线上升更平滑。图 9 还观察到，当 $k$ 稍大于 240 的倍数时，一次很短的尾部累加仍要读写 C 块，吞吐出现下凹。论文用合并短尾部的方式复测这一解释。[作者稿，第 IV 节、图 8–9](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf#page=7)

## 对应本地 V10–V13

可沿用论文的对照方式，把一维与二维任务划分放在**同一个线程预算**下比较。对 V10 和 V12，除了耗时，还可一起记录 `ic` 块数、`jr` 列带数和重复 packing 的字节数。Xeon Phi 的线程划分数属于原文的硬件条件，本地可比较 V12 是否在 `ic` 任务不足的尺寸上增加了有效并行度。[本地演进路线](../../cpu-sgemm/docs/EVOLUTION.md)
