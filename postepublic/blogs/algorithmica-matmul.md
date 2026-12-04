# 从点积到寄存器分块：读 Sergey Slotin 的矩阵乘法实验

Sergey Slotin 在 *Algorithms for Modern Hardware* 的案例中，用 GCC 13 在 2 GHz 的 Zen 2 上测 FP32 方阵乘法。适合对照本项目的 V1、V2、V3 和 V7 阅读。下面的秒数来自作者实验。[原文 Matrix Multiplication](https://en.algorithmica.org/hpc/algorithms/matmul/) · [书籍与作者](https://en.algorithmica.org/hpc/)

## 为什么只改访存方向还不够

行主序矩阵中，`B[k,j]` 随 `k` 每次跳过一整行。作者先转置 B，让点积的两条输入流都连续。在边长 1920 时，基线约 16.7 秒，转置版约 12.4 秒。随后，他把注意力转移到另一个问题：一个载入寄存器的输入值，能参与多少个输出的计算？[基线与转置](https://en.algorithmica.org/hpc/algorithms/matmul/#transposition)

用行主序的 $6\times16$ 微块来算：每推进一个 $k$，从 A 取 6 个标量，从 B 取 16 个标量，可更新 96 个部分和。理想输入流量为 $22\times4=88$ 字节，对应 $2\times96=192$ FLOP。按 AVX2 每向量 8 个 FP32 数计，一行输出占 2 个向量，六行共需 12 个累加寄存器。下面是这个关系的伪代码。[微内核设计](https://en.algorithmica.org/hpc/algorithms/matmul/#designing-the-kernel)

```text
对每个 k
    读入 B 的连续 16 列，分成左右两个向量
    对 6 行中的每一行
        广播这一行的 A[i,k]，分别更新左右两组累加器
遍历完 k 后写回这块 C
```

## 对本地实验的启发

本项目的 V1 用 `i-k-j` 让 B 的行连续，省去整矩阵转置的拷贝。V3 可以在反汇编里标出属于 C 的累加寄存器，再查最内层循环有无把它们临时写栈。V7 比较微块形状时，可在同一张表记录寄存器数和每步输入字节，再测完整 SGEMM。作者的基线启用了 `-ffast-math` 和 `-funroll-loops`；本文的 1920 阶数据只供阅读其优化过程。本地比较用教程自己的编译选项及 $2N^3/t$ 计数。[原文的基线条件](https://en.algorithmica.org/hpc/algorithms/matmul/#baseline) · [本地版本设计](../../cpu-sgemm/docs/EVOLUTION.md)
