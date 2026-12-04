# 可以让深度学习编译器来指导算子优化吗

作者 BBuf。中文阅读笔记。 [知乎原帖](https://zhuanlan.zhihu.com/p/402445108) · [同文](https://cloud.tencent.com/developer/article/1877315) · [实验代码](https://github.com/BBuf/tvm_learn/blob/main/optimize_gemm/auto_scheduler/gemm.py)

## 寄存器预算与自动调度

作者回顾了一个 `8×8` 实现。在他选择的计算安排里，保存 A、B 和输出需要同时使用 17 个 YMM，超过目标机器可用的 16 个。他缩减了常驻的 A 向量，代码仍有多余的数据读取。这个例子说明寄存器预算取决于同时活跃的数据和复用顺序。要判断本地 V3 的 `8×8` 实现，仍需按实际内层计算活跃向量。 [同文第 0x3 节](https://cloud.tencent.com/developer/article/1877315)

作者随后用 TVM Ansor 搜索循环调度，调整测量试验次数，并比较生成的实现和专用手写内核。文章的大尺寸手工对照段把输入写作 `2048×24×2048`，对应的输出行却显示 `1024×24×1024`，因此该段的同尺寸性能排序有待核实。 [同文第 0x4 和 0x5 节](https://cloud.tencent.com/developer/article/1877315)

## 对照本地 V7 和编译级别实验

V7 调的是内核形状与外层分块参数。固定 `N=1024` 的 `-O1/-O2/-O3` 对照测的是同一版实现对编译级别的反应。读热力图时，沿着变化最大的格子回查反汇编，可以追到实际变动的内层循环、向量指令或访存指令。 [本地演进路线](../../../cpu-sgemm/docs/EVOLUTION.md)
