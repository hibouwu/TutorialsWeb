# AGP-GEMM: Adaptive Grouping and Partitioning Framework for Accelerating Small and Irregular Matrices on CPUs

- Authors: Hongzhe Zhou, Lu Lu, Haibiao Yang, Yu Zhang
- Publication: *Computers* 2026, 15(4), 223. [DOI and version of record](https://doi.org/10.3390/computers15040223)
- License: © 2026 by the authors. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Format changes: converted the [publisher’s JATS XML](https://mdpi-res.com/d_attachment/computers/computers-15-00223/article_deploy/computers-15-00223.xml) to Markdown, rendered references with Pandoc, and converted the ten figures from TIFF to local PNG. Tables and equations remain in the document. See the version of record for production layout and full publication metadata.

## Abstract

General Matrix Multiplication (GEMM) is a fundamental computational kernel in scientific computing, serving as the foundation for numerous complex tasks. However, in practical applications, the performance of GEMM is often constrained by irregular matrix dimensions and the diversity of hardware architectures. In particular, when processing small and irregular matrices, GEMM typically exhibits reduced computational efficiency. To address these challenges, this paper proposes a GEMM acceleration method based on an adaptive core grouping strategy. The method consists of two key components: a core grouping mechanism that alleviates workload imbalance among multi-core CPUs, and an adaptive block partitioning algorithm that dynamically selects optimal tiling schemes according to the matrix dimensions, achieving both load balance and cache-friendly data access. Experimental results on the Kunpeng CPU platform demonstrate that the proposed method achieves significant performance improvements compared to the Kunpeng KML math library, reaching a peak acceleration of up to 2.1× and an average speedup of 1.64×. These results validate the effectiveness and efficiency of the proposed approach in handling small and irregular matrix computation scenarios.

<a id="sec1-computers-15-00223"></a>

## 1. Introduction

General Matrix-Matrix Multiplication (GEMM) is one of the most fundamental computational kernels in scientific computing and is widely regarded as the “cornerstone of computing power” that underpins numerous complex applications. Its importance is reflected in both scientific research and engineering practice. In High-Performance Computing (HPC) \[(Venkatesh, Muralikrishnan, and Narayanan 2016)\], widely used benchmarks such as HPL \[(Davies et al. 2011)\] and HPCC \[(Li et al. 2019)\] indicate that GEMM operations account for more than 90% of the total workload \[(Hwang et al. 2023),(Silva et al. 2024),(Meyer, n.d.)\]. Consequently, the efficiency of GEMM implementations directly affects the achievable performance of modern supercomputing systems. In large-scale scientific computing scenarios, ranging from Computational Fluid Dynamics (CFD) \[(Patankar and Spalding 1983),(Feng et al. 2026)\] to Quantum Chemistry \[(Aldossary et al. 2024)\], GEMM frequently becomes a performance-critical component due to its high computational intensity and extensive resource requirements. Given the growing computational demand, researchers have explored both algorithmic and hardware-level strategies to accelerate GEMM.

Specialized hardware accelerators, such as analog in-memory computing (IMC), have been proposed to perform matrix operations directly within memory arrays, reducing data movement and alleviating the memory wall problem \[(Antolini et al. 2025),(Mackin et al. 2020),(Spoon et al. 2020)\]. By exploiting the physical characteristics of emerging memory devices, IMC-based accelerators can achieve high energy efficiency and massive parallelism for linear algebra workloads. However, such accelerators often require specialized hardware and programming models, which limits their general applicability and makes optimization on widely deployed multi-core CPUs both practical and necessary.

Extensive efforts have been devoted to optimizing GEMM on conventional CPUs. Highly optimized linear algebra libraries, such as OpenBLAS \[(“OpenBLAS: An Optimized BLAS Library,” n.d.)\], BLIS \[(Van Zee and Van De Geijn 2015)\], and Arm Performance Libraries \[(“Arm Performance Libraries Reference Manual. Arm Developer Documentation” 2025)\], achieve near-peak performance for large dense matrices on modern CPU architectures, including ARM platforms, by employing blocking, cache-aware optimizations, and vectorization techniques. Although these libraries perform well for large dense matrices, many real-world workloads involve small-scale or irregular matrices with unbalanced dimensions, irregular shapes, or sparsity \[(Masliah et al. 2019)\]. Such matrices frequently arise in block matrix decomposition, iterative methods \[(Axelsson 2007)\], local updates in multiscale simulations \[(Ghiasvand et al. 2025)\], and deep learning \[(LeCun, Bengio, and Hinton 2015)\] pipelines such as im2col \[(Santry 2024)\] transformations and attention mechanisms \[(Hu et al. 2025)\].

While GPUs are commonly used to accelerate dense linear algebra workloads, CPU-only execution remains important in many practical scenarios. Small and irregular matrix multiplications often appear in CPU-resident pipelines or latency-sensitive workloads, where frequent data transfers to a GPU can offset the benefits of offloading. Previous studies have demonstrated that offloading GEMM operations to GPUs can significantly improve performance for large-scale dense computations \[(Kartsev, Malkovsky, and Chibisov 2021),(Andrade et al. 2021)\]; however, these gains may be limited for small or irregular matrices due to kernel launch overhead and fine-grained parallelism constraints. Optimizing CPU-only GEMM is therefore still necessary, particularly in scenarios such as edge inference devices \[(Shuvo et al. 2023)\], CPU-resident pre-and post-processing pipelines \[(Mittal and Vetter 2015)\], or heterogeneous scheduling \[(Topcuoglu, Hariri, and Wu 2002)\] where GPU resources are fully utilized. By improving CPU performance for small and irregular matrices, applications can maintain high efficiency without relying on discrete GPU accelerators.

Motivated by these observations, this work focuses on improving the efficiency of small and irregular GEMM operations on ARM-based multi-core processors. Our approach, AGP-GEMM (Adaptive Grouping and Partitioning GEMM), incorporates an adaptive core grouping strategy (ACG), which dynamically adjusts core grouping based on matrix size and available cores to achieve optimal load balancing. In addition, AGP-GEMM employs a block partition selection mechanism that generates optimized partitioning schemes according to the CPU memory hierarchy. This mechanism identifies the short and long dimensions of a matrix and applies tailored partitioning strategies. For example, in a 128 × 30,000 matrix, 128 is treated as the short dimension and 30,000 as the long dimension. Experimental results demonstrate that AGP-GEMM significantly improves GEMM performance for small and irregular matrices on the evaluated ARM platform. Based on this work, our main contributions are summarized as follows:

- It proposes an ACG mechanism to dynamically adjust the grouping of CPU cores according to the size of input matrices and the number of available cores, thereby achieving near-optimal load balancing on the CPU.

- Building on this, it presents a self-designed adaptive block partitioning mechanism that operates on top of the optimal ACG, generating the best block partitioning scheme for small and irregular matrices. This mechanism aims to enhance hardware utilization and maximize computational efficiency.

- Furthermore, it shows that the integration of ACG and adaptive block partitioning significantly improves the performance of GEMM on CPU, particularly for small and irregular matrices, as validated by comparisons with the original linear algebra libraries.

The rest of the paper is organized as follows. <a href="#sec2-computers-15-00223" data-ref-type="sec">Section 2</a> discusses motivation, related work, and previous studies relevant to this article. <a href="#sec3-computers-15-00223" data-ref-type="sec">Section 3</a> introduces background techniques, such as GEMM and commonly used optimization methods: partitioning, data packing, and kernel. It also explains the differences between GEMM and small, irregular matrices, as well as the working characteristics of CPUs. <a href="#sec4-computers-15-00223" data-ref-type="sec">Section 4</a> provides a detailed description of the proposed method. This includes ACG grouping of cores based on matrices and selected cores, adaptive matrix partitioning after grouping, and a summary of both methods. <a href="#sec5-computers-15-00223" data-ref-type="sec">Section 5</a> presents and assesses the experimental results. It covers the experimental setup, comparison methods, evaluation indicators, and detailed analysis of results. <a href="#sec6-computers-15-00223" data-ref-type="sec">Section 6</a> concludes the article, including the overall summary and discussion of future work.

<a id="sec2-computers-15-00223"></a>

## 2. Motivation and Related Works

<a id="sec2dot1-computers-15-00223"></a>

### 2.1. Motivation

With CPU architectures evolving towards increasingly multi-core designs \[(Stratton, Stone, and Hwu 2008),(Gepner and Kowalik 2006)\], optimization strategies have mainly focused on partition scheduling \[(Su et al. 2018)\], data packing \[(Utrera, Farreras, and Fornes 2019),(Lavaee 2016)\], inter-core collaborative computation \[(Bhattacharjee and Martonosi 2010)\], and edge-node processing \[(Rodríguez et al. 2019)\]. These techniques aim to unleash the full computational power of multi-core hardware. Even small-matrix computations show some performance benefits. However, these matrices often have limited sizes and irregular shapes. As a result, these strategies alone are not sufficient to fully exploit multi-core hardware.

As summarized in <a href="#computers-15-00223-t001" data-ref-type="table">Table 1</a>, GEMM workloads in Transformer \[(Vaswani et al. 2017)\] models are typically characterized by small sizes and highly irregular shapes, reflecting the structural diversity of both Feed-Forward Networks (FFNs) and Attention mechanisms. The GEMM sizes listed in <a href="#computers-15-00223-t001" data-ref-type="table">Table 1</a> represent representative configurations derived from commonly reported Transformer hidden dimensions and FFN expansion ratios in publicly available model architectures, rather than exact values from specific implementations.

For small matrices ($N \approx 10,000$), GEMM shapes such as $64 \times 1024 \times 384$ and $384 \times 3072 \times 384$ are typical for lightweight Transformer models and early GPT-style architectures. Medium-sized GEMMs ($10,000 \lesssim N \lesssim 50,000$), such as $384 \times 35,840 \times 384$, often arise in larger-scale architectures including Switch-Transformer and other high-capacity Transformer variants. Even larger and more irregular shapes ($50,000 \lesssim N \lesssim 80,000$), for example $384 \times 79,744 \times 384$, may appear in very large models or Mixture-of-Experts (MoE) architectures where FFN expansion layers significantly increase intermediate matrix dimensions.

Beyond the representative configurations listed in <a href="#computers-15-00223-t001" data-ref-type="table">Table 1</a>, Transformer models frequently exhibit a wide variety of additional irregular GEMM shapes. Examples include matrices generated by FFN expansion layers, attention projections, and fused FFN–Attention operations. These GEMMs appear repeatedly in nearly every layer and token-processing step, forming the fundamental computational units of modern Transformer workloads. Consequently, efficient execution of such irregular GEMMs is critical for achieving high-performance training and inference.

<a id="sec2dot2-computers-15-00223"></a>

### 2.2. Related Works

Small and irregular matrices are widely present in scenarios such as scientific computing, graph computing, and deep learning. They have a significant impact on overall computing performance. Due to their small scale and irregular shape, conventional large matrix optimization strategies are usually ineffective. Early research primarily focused on optimizing data packing and memory access, as demonstrated by Utrera et al. \[(Utrera, Farreras, and Fornes 2019)\], Tandon \[(Tandon, Manju, and Patel 2024)\], and Hestness \[(Hestness, Keckler, and Wood 2014)\]. Liu et al. \[(Liu et al. 2024)\] analyzed small-scale and irregular matrix multiplication on ARMv8 and proposed the EPPA algorithm, which reduces unnecessary packing and cache contention while integrating data prefetching to mitigate cache misses.

In addition, several widely used BLAS libraries provide optimized implementations for matrix multiplication with different design focuses. OpenBLAS \[(“OpenBLAS: An Optimized BLAS Library,” n.d.)\] emphasizes multi-threaded execution and efficient parallel scheduling, making it suitable for general-purpose high-throughput workloads. LIBXSMM \[(Heinecke et al. 2016)\] targets small and medium-sized matrix multiplications by leveraging just-in-time (JIT) code generation to produce highly specialized kernels for fixed matrix sizes, which is particularly effective for repeated submatrix operations. Kunpeng Math Library (KML) \[(“Kunpeng Math Library (KML) Developer Guide,” n.d.)\] is the proprietary high-performance BLAS library optimized for Huawei Kunpeng CPUs. KML adopts multi-core parallel execution, cache-aware scheduling, and architecture-specific optimizations to maximize GEMM performance on ARMv8-based Kunpeng processors.

GPU acceleration and hybrid CPU–GPU computing have also been extensively explored to improve linear algebra performance, particularly for large-scale dense matrix operations. Andrade et al. \[(Andrade et al. 2021)\] proposed the inq framework, which leverages GPU-accelerated BLAS (e.g., CUBLAS) to efficiently handle GEMM, including small-block multiplications arising in iterative eigensolvers. Similarly, Kartsev et al. \[(Kartsev, Malkovsky, and Chibisov 2021)\] investigated hybrid CPU–GPU strategies for DFT workloads and demonstrated substantial performance gains when offloading large dense computations to GPUs. However, where frequent kernel launches, limited parallelism, and data transfer overhead between CPU and GPU can significantly reduce efficiency. As a result, for fine-grained, latency-sensitive, or CPU-resident workloads, CPU-based optimization remains essential and can be more effective in practice.

For the NUMA characteristics of ARMv8 multi-core platforms, researchers have proposed several architecture-aware optimization strategies to improve parallel efficiency. Zhang et al. \[(Zhang et al. 2021)\] proposed a NUMA-aware method that optimizes DGEMM performance by reducing cross-node memory access events, leveraging two-level parallelism between and within nodes for task independence and data locality. Yu et al. \[(Yu et al. 2020)\] proposed a NUMA-aware SpMV optimization strategy on the Phytium 2000+ ARMv8 64-core processor. Zheng et al. \[(Zheng et al. 2023)\] combined coarse-grained NUMA parallelism between nodes with a fine-grained, cache-aware strategy within nodes, improving overall parallel efficiency for sparse matrix multiplication.

<a id="sec3-computers-15-00223"></a>

## 3. Background

<a id="sec3dot1-computers-15-00223"></a>

### 3.1. General Matrix-Matrix Multiplication

GEMM is a fundamental operation in linear algebra, mathematically defined as

<a id="FD1-computers-15-00223"></a>

$$C = \alpha A\,\cdot\, B + \beta C$$

where matrix *A* has dimensions $m \times k$, matrix *B* has dimensions $k \times n$, and matrix *C* has dimensions $m \times n$. Scalars $\alpha$ and $\beta$ are coefficients that scale the product and the existing matrix *C*, respectively.

In CPU architectures, matrix multiplication is organized according to the hierarchical memory structure (main memory, cache, and registers), requiring layered blocking to match different access speeds and capacity constraints. First, the matrices are divided into large blocks of size $m_{c} \times k_{c}$ and $k_{c} \times n_{c}$, ensuring that each block fits entirely into the cache and minimizing the need to fetch data from main memory. These cache-level blocks are then further subdivided into smaller sub-blocks of size $m_{r} \times k_{r}$ and $k_{r} \times n_{r}$ before computation, allowing the working data to reside completely within the registers. Through such hierarchical blocking, the CPU can effectively maximize register utilization and minimize memory access overhead, as illustrated in <a href="#computers-15-00223-f001" data-ref-type="fig">Figure 1</a>.

<a id="sec3dot2-computers-15-00223"></a>

### 3.2. Partitioning

In matrix multiplication $C = A \times B$, blocking (or tiling) is a fundamental optimization technique to fully utilize registers and multi-level caches. Given the matrix dimensions *M*, *N*, and *K*, block sizes $m_{c}$, $n_{c}$, and $k_{c}$ are chosen according to the hardware characteristics, ensuring that each block can reside in registers or high-speed cache for multiple reuse, thus reducing memory traffic.

The blocking procedure is as follows: matrix *A* is partitioned along the *M* and *K* dimensions into blocks of size $m_{c} \times k_{c}$; matrix *B* is partitioned along *K* and *N* into blocks of size $k_{c} \times n_{c}$; matrix *C* is correspondingly partitioned into $m_{c} \times n_{c}$ blocks. The outer loops iterate over the $m_{c} \times n_{c}$ blocks of *C*, performing accumulation operations for each block. The inner loops traverse the corresponding $k_{c}$ dimension blocks to multiply the *A* and *B* blocks and accumulate the results into the *C* block.

<a id="sec3dot3-computers-15-00223"></a>

### 3.3. Packing

Packing is a complementary technique to blocking. It reorganizes submatrices into a hardware-friendly memory layout. After blocking, panels of *A* and *B* may not be stored in contiguous memory locations. To resolve this, the algorithm repacks the selected sub-blocks into temporary buffers $A_{c}$ and $B_{c}$. In the outer loop, a panel of size $m_{c} \times k_{c}$ from matrix *A* is packed into a contiguous buffer $A_{c}$. This step ensures that subsequent accesses by the kernel can exploit cache-line alignment and prefetching. Similarly, in the next loop, sub-blocks of *B* with dimensions $k_{c} \times n_{c}$ are packed into $B_{c}$, which is sized to fit the cache. This repacking allows data to be accessed in a streaming manner, with minimal stride. As a result, cache conflicts are reduced, and spatial locality is improved.

<a id="sec3dot4-computers-15-00223"></a>

### 3.4. Micro-Kernel

The micro-kernel is the innermost computational unit of GEMM. It performs multiply–accumulate operations on packed submatrices. After blocking and packing panels of size $m_{c} \times k_{c}$ and $k_{c} \times n_{c}$, the micro-kernel further divides the packed data into register-level tiles of size $m_{r} \times n_{r}$. The values of $m_{r}$ and $n_{r}$ are chosen based on the SIMD width and register capacity. For each tile, a block of size $m_{r} \times k_{c}$ from $A_{c}$ multiplies a corresponding block of size $k_{c} \times n_{r}$ from $B_{c}$. The partial results are accumulated into a register-resident block of *C*. Once the full $k_{c}$ dimension has been traversed, the computed $m_{r} \times n_{r}$ block is written back to memory. This hierarchical mapping from $m_{c},n_{c},k_{c}$ to $m_{r},n_{r},k_{r}$ ensures efficient register usage, data reuse, and SIMD parallelism.

<a id="sec3dot5-computers-15-00223"></a>

### 3.5. Small and Irregular Matrices

Small and irregular matrices typically refer to matrices whose sizes range from tens to a few hundred, and whose row and column dimensions are asymmetric or not evenly divisible. First, these matrices often have disproportionate row and column counts, making it difficult to align them with register or cache tiles of size $m_{r} \times n_{r}$ or $m_{c} \times n_{c}$, respectively. Second, in GEMM and other matrix multiplication operations, matrices are typically blocked into fixed sizes (e.g., $m_{c} \times k_{c}$, $k_{c} \times n_{c}$) to optimize cache and register utilization. However, when the matrix dimensions are not integer multiples of these block sizes, smaller submatrices form at the matrix boundaries. These submatrices remain small and irregular, making it hard to align them precisely with register tiles ($m_{r} \times n_{r}$) or cache tiles ($m_{c} \times n_{c}$), thus forming what are called “small and irregular matrices, as illustrated in <a href="#computers-15-00223-f002" data-ref-type="fig">Figure 2</a>.

<a id="sec4-computers-15-00223"></a>

## 4. Overview

<a id="sec4dot1-computers-15-00223"></a>

### 4.1. Core Grouping Strategy

This section introduces a core grouping optimization strategy to maximize the utilization of computing units and improve inter-core coordination. Multiple physical cores are bound together to form an independent computing group. Each group shares cache resources and task logic, enabling operation as a cooperative execution unit. The mechanism leverages the low-latency interconnect and shared cache of ARM-based architectures (e.g., Kunpeng). This approach enhances cooperative execution efficiency, especially in small-scale matrix computations.

Assume the system contains *a* physical cores. These cores are divided into a number of groups that is always a multiple of 2 $\left\{ 2,4,6,\ldots \right\}$. The size of each group is determined by dividing *a* by the number of groups, so each group contains $\frac{a}{2},\frac{a}{4},\frac{a}{6},\ldots$, and so on cores, depending on the grouping. For instance, if $a = 32$, organizing the system into 4 groups gives 8 cores per group; organizing into 8 groups gives 4 cores per group. This grouping is illustrated in <a href="#computers-15-00223-f003" data-ref-type="fig">Figure 3</a>.

To further refine the grouping approach, during initialization, the system determines the optimal core grouping level based on the matrix size, workload granularity, and the number of available threads. Let *M* denote the matrix dimension along which the workload is partitioned, and let *B* represent the block size for a single computation. The total number of computation rounds along this dimension is then given by:

<a id="FD2-computers-15-00223"></a>

$$R = \left\lceil \frac{M}{B} \right\rceil$$

where *R* represents the number of *M*-dimensional blocks to be processed. Given a candidate set of group numbers $G_{set}$, each grouping configuration $g \in G_{set}$ divides the total cores *C* into *g* groups, with each group containing $G = C/g$ cores. To evaluate the efficiency of a particular grouping configuration, we define the intra-group task utilization as:

<a id="FD3-computers-15-00223"></a>

$$\eta(g) = \frac{R}{\left\lceil R/G \right\rceil\,\cdot\, G}$$

where $\eta(g)$ indicates the fraction of fully utilized computation slots for the group, considering both full rounds and any partially filled rounds. The optimal grouping configuration is then chosen to maximize efficiency:

<a id="FD4-computers-15-00223"></a>

$$g^{*} = \arg\max\limits_{g \in G_{set}}\eta(g), G^{*} = \frac{C}{g^{*}}$$

where $g^{*}$ is the optimal number of groups and $G^{*}$ is the number of cores per group.

#### Practical Determination of $G^{*}$ and $M_{opt}$

In practice, the selection of $G^{*}$ is not solely determined by Equation (3), but also influenced by matrix dimensions and hardware characteristics.

\(1\) Matrix dimensions. The parameter *M* determines the number of computation rounds *R*. When *m* is small, increasing *g* improves parallelism and reduces idle cores. When *M* is large, smaller *g* (larger groups) reduces synchronization overhead. The dimension *N* affects inter-group scalability: larger *N* enables better load balancing across groups.

\(2\) Cache constraint. The block size *B* and the derived $M_{opt}$ should satisfy:

<a id="FD5-computers-15-00223"></a>

$$B\,\cdot\, k\,\cdot\,{{sizeof}({data})} \leq C_{L2},$$

to ensure that each group operates within its cache capacity.

\(3\) NUMA locality. Groups are formed within the same NUMA node or cache cluster to minimize cross-node communication.

Each group is bound as an independent computational unit with its own task queue and dedicated cache space. Cores within the same group collaborate through the shared task queue, ensuring that all tasks assigned to the group execute on physically adjacent cores, thereby minimizing inter-cluster communication overhead and fully leveraging the shared cache resources. To further enhance intra-group cooperation and cache efficiency, cores are assigned to groups according to consecutive core numbering. For example, cores 0–5 are assigned to Group 1, cores 6–11 to Group 2, and so on, ensuring that cores within the same group are physically proximate.

In this setup, each group has a designated lead core, which is statically assigned as the first core within that group. The lead core fetches input data from main memory or higher-level cache and distributes it to the other cores in the same group. Once each core completes its assigned computation, the results are synchronized within the group to ensure consistency. The lead core then collects the partial results and writes the final data back to global memory.

The complexity of Algorithm 1 is $O\left( \middle| G_{set} \middle| \right)$, since only a small number of candidate group configurations are evaluated. In practice, $|G_{set}|$ is small, making the overhead negligible. The grouping procedure is summarized in Algorithm 1 and consists of the following steps:

1.  Enumerate all valid grouping configurations $g \in G_{set}$ and compute the corresponding cores per group $G = C/g$;

2.  Evaluate each configuration by estimating its utilization efficiency and applying hardware constraints, including cache capacity and NUMA locality;

3.  Select the configuration $\left( g^{*},G^{*} \right)$ that achieves the highest effective utilization and construct core groups accordingly.

Algorithm 1

Hardware-Aware Adaptive Core Grouping

1.  Matrix dimensions $(m,n,k)$; total cores *C*; candidate groups $G_{set}$; cache size $C_{L2}$

2.  Optimal grouping $\left( g^{*},G^{*} \right)$

3.  **// Compute number of computation rounds**

4.  $\left. R\leftarrow\left\lceil M/B \right\rceil \right.$

5.  $\left. \text{best\_score}\leftarrow 0 \right.$

6.  **for** each $g \in G_{set}$ **do**

7.      **if** $C\;\operatorname{mod}\; g \neq 0$ **then**

8.          **continue**

9.      **end if**

10.     $\left. G\leftarrow C/g \right.$

11.     **// Compute utilization (Equation (<a href="#FD2-computers-15-00223" data-ref-type="disp-formula">2</a>))**

12.     $\left. \eta\leftarrow R/\left( \left\lceil R/G \right\rceil\,\cdot\, G \right) \right.$

13.     **// Apply cache capacity constraint**

14.     **if** $B\,\cdot\, k\,\cdot\,{{sizeof}({data})} > C_{L2}$ **then**

15.         $\left. \eta\leftarrow\eta \times \lambda \right.$

16.     **end if**

17.     **// NUMA locality optimization**

18.     **if** cores of group within same NUMA node **then**

19.         $\left. \eta\leftarrow\eta \times (1 + \delta) \right.$

20.     **end if**

21.     **if** $\eta > \text{best\_score}$ **then**

22.         $\left. \left( g^{*},G^{*} \right)\leftarrow(g,G) \right.$

23.         $\left. \text{best\_score}\leftarrow\eta \right.$

24.     **end if**

25. **end for**

26. **return** $\left( g^{*},G^{*} \right)$

<a id="sec4dot2-computers-15-00223"></a>

### 4.2. High-Dimensional Partitioning Strategy

Once the core groups are established, the system maps the computational tasks of small and irregular matrices to different core groups. In such matrices, the high-dimensional axis (where the larger dimension is denoted as *N*) typically exhibits strong independence and weak data dependency, making it well-suited for inter-group parallel partitioning.

The *N* dimension is evenly divided according to the number of core groups *G*, with each group responsible for computing a sub-block of the high-dimensional space:

<a id="FD6-computers-15-00223"></a>

$$N_{i} = \frac{N}{G}, i = 1,2,\ldots,G$$

Here, $N_{i}$ denotes the high-dimensional range assigned to the *i*-th core group. To control task granularity and avoid oversized sub-blocks, we introduce a threshold parameter *a*, defined as the maximum size of a high-dimensional block that can be efficiently processed within a group. In practice, *a* is chosen based on cache capacity and memory bandwidth considerations.

If the size of a sub-block $N_{i}$ satisfies:

- $N_{i} \leq a$, the original division is retained;

- $N_{i} > a$, the sub-block is further partitioned into multiple blocks of size *a*, with the final block possibly smaller.

This threshold-based splitting ensures that each task fits within the effective working set of a core group and improves load balancing across groups.

For example, when totalcore = 32 physical cores are divided into *G* = 4 core groups with a threshold *a* = 4096, a high-dimensional space of *N* = 80,000 is initially partitioned into four sub-blocks, with each group assigned 80,000/4 = 20,000 units. Since 20,000 \> *a*, each group further divides its assigned range into blocks of size *a*, with the last block containing 3616 units. If the number of core groups is increased to *G* = 8, each group is assigned 10,000 units, while the same threshold-based partitioning is applied, thereby increasing parallelism and improving load balancing.

<a id="sec4dot3-computers-15-00223"></a>

### 4.3. Low-Dimension Partitioning Strategy

After completing the core grouping optimization, the partitioning of the matrix’s smaller dimension, where the smaller dimension is denoted as the *M* dimension, plays a crucial role in balancing the computational load and improving cache utilization. Unlike the grouping along the larger *N* dimension, which mainly focuses on inter-group parallelism, the *M*-dimension partitioning determines how much data each group processes and how effectively cache resources are used. To address this, we propose a group-prior adaptive block partitioning strategy along the *M* dimension, which balances both workload distribution and cache friendliness.

At the beginning of the partitioning process, the system first performs an initial division of the *M* dimension based on the number of core groups determined in the previous stage:

<a id="FD7-computers-15-00223"></a>

$$G \in \left\{ 2,4,6,\ldots \right\}.$$

Let *M* denote the total size along this dimension. The baseline block size is defined as

<a id="FD8-computers-15-00223"></a>

$$M_{base} = \frac{M}{G}.$$

This formula produces a concrete set of blocks, where each element represents a feasible partitioning strategy derived from the previous core grouping results. These initial blocks form the foundation for subsequent cache-aware adjustments and adaptive matching between blocks and core groups.

After the grouping phase, the optimal number of groups $G_{opt}$ (e.g., 2, 4, or 6) is determined based on the performance model derived in the previous section. Correspondingly, an initial block size along the *M* dimension is obtained as:

<a id="FD9-computers-15-00223"></a>

$$M_{base} = \frac{M}{G_{opt}}.$$

To further refine cache efficiency and computational balance, $M_{base}$ is mapped to a predefined candidate set of cache-friendly block sizes:

$$\Omega = \left\{ 16,32,64,128,256,\ldots \right\},$$

 where each element in $\Omega$ corresponds to a tile size that is empirically optimized for cache locality and vectorized computation.

The selection of the final block size $M_{opt}$ follows a deterministic rule:

- If $M_{base} \in \Omega$, then $M_{opt} = M_{base}$;

- Otherwise, $M_{opt} = \max\left\{ x \in \Omega \mid x < M_{base} \right\}$.

This design ensures that the selected block size does not exceed the cache-friendly capacity while maintaining smooth granularity transitions across different matrix sizes.

Through this fine-grained tuning process, the partitioning along the *M* dimension achieves both cache efficiency and load balance across different core groups and hardware configurations Algorithm 2.

Algorithm 2

Adaptive High- and Low-Dimensional Partitioning

1.  Matrix dimensions $(M,N)$; group number $G^{*}$; threshold *a*; candidate set $\Omega$

2.  Partitioned tasks

3.  **// High-dimensional partition (N)**

4.  $\left. N_{i}\leftarrow N/G^{*} \right.$

5.  **for** each group *i* **do**

6.      **if** $N_{i} \leq a$ **then**

7.          assign $N_{i}$ directly

8.      **else**

9.          split into chunks of size *a*

10.     **end if**

11. **end for**

12. **// Low-dimensional partition (M)**

13. $\left. M_{base}\leftarrow M/G^{*} \right.$

14. **if** $M_{base} \in \Omega$ **then**

15.     $\left. M_{opt}\leftarrow M_{base} \right.$

16. **else**

17.     $\left. M_{opt}\leftarrow\max\left\{ x \in \Omega \mid x < M_{base} \right\} \right.$

18. **end if**

19. **// Final task construction**

20. Combine $\left( M_{opt},N_{i} \right)$ to form 2D tiles

21. **return** task set

For example, when $M = 384$ and the matrix is divided into four groups, the baseline block size is 96. The system first checks whether this value matches any element in the candidate set (e.g., $\left\{ 16,32,64,128 \right\}$). If an exact match is found, it is directly adopted as the final configuration. If not, the system selects the largest candidate smaller than 96 (i.e., the preceding value in the set) as the optimal candidate for subsequent performance testing and fine-tuning. <a href="#computers-15-00223-f004" data-ref-type="fig">Figure 4</a>.

<a id="sec5-computers-15-00223"></a>

## 5. Evaluation

<a id="sec5dot1-computers-15-00223"></a>

### 5.1. Experiment Setup

Experimental Platform: <a href="#computers-15-00223-t002" data-ref-type="table">Table 2</a> shows the experimental platform configuration. The following text details the CPU information. To match typical large-model workloads while keeping the input matrices irregular, we use small-scale matrices for our experiments. The dimensions are chosen such that one of the inner GEMM dimensions is moderate, while the other varies over a wide range.

We evaluate the proposed methods on the Kunpeng 920F CPU. The CPU is a system on a chip integrating two computing dies within a single package. Each Die contains four NUMA domains equipped with on-package memory and off-die DDR memory. Each core supports double-precision floating-point SIMD instructions and offers an 8 × 8 matrix computation capability within its pipeline. To enhance data-movement efficiency between DDR and on-package memory, each Die incorporates a System Direct Memory Access (SDMA) interface.

Comparison Method: The Kunpeng CPU includes the BLAS-based Kunpeng Math Library (KML), a high-performance library optimized by Huawei. KML adopts a multi-core parallel strategy in which GEMM tasks are independently scheduled and executed across CPU cores. In our experiments, we compare the proposed AGP method with the native KML GEMM implementation.

To comprehensively evaluate performance, we conduct experiments in three stages. First, we focus on small matrix sizes commonly observed in large model workloads, varying *N* while keeping the overall problem scale representative, and compare different libraries on both the 920F and 920 5250 platforms. Second, we extend the evaluation on the 920F by exploring more general configurations where *M* and *K* are not fixed, in order to assess performance under diverse matrix shapes. Finally, we perform cross-platform comparisons between the 920F and AMD architectures to evaluate the robustness and portability of AGP across different hardware designs.

Experimental criteria: To demonstrate the performance of the proposed method, comparative experiments were conducted on matrices of various shapes and dimensions. We denote the size of a GEMM operation as “$M \times N \times K$”. In the following experiments, we compare the performance of different methods under small and irregular matrix conditions.

In the following comparative experiments, the experimental results are reported in terms of the average GFLOPS (Giga Floating-Point Operations Per Second), calculated as follows:

<a id="FD10-computers-15-00223"></a>

$$\begin{aligned}
{{GFLOPS}} & {= \frac{2 \times \left( {(M \times N \times K) + (M \times N)} \right)}{\mathit{total\_ time} \times 1.0 \times 10^{9}}}
\end{aligned}$$

<a id="FD11-computers-15-00223"></a>

$$\begin{aligned}
 & {= \frac{2 \times \left( {M \times N \times (K + 1)} \right)}{\mathit{total\_ time} \times 1.0 \times 10^{9}}}
\end{aligned}$$

where *M*, *N* and *K* represent the matrix dimensions, and *total_time* denotes the execution time on the CPU. Each experiment is executed ten consecutive times, and the reported GFLOPS value represents the arithmetic mean rounded to two decimal places.

<a id="sec5dot2-computers-15-00223"></a>

### 5.2. Speed Up with AGP-GEMM

To evaluate the effectiveness of different GEMM libraries for large and irregular matrix sizes, we conduct experiments on the Kunpeng 920F and 920 5250 CPUs. We focus on matrix multiplications with $M = K = 384$, which corresponds to the hidden dimensions of key layers in large transformer models. In such models, the majority of compute is dominated by matrix multiplications with this hidden dimension. By varying *N*, we simulate different sequence lengths or batch sizes commonly encountered in practical applications. This experimental setup enables a systematic comparison of baseline libraries (OpenBLAS, LIBXSMM, KML) with AGP-GEMM under realistic workloads, highlighting their performance differences across varying matrix shapes.The detailed experimental results are shown in <a href="#computers-15-00223-f005" data-ref-type="fig">Figure 5</a> and <a href="#computers-15-00223-f006" data-ref-type="fig">Figure 6</a>.

<a href="#computers-15-00223-f005" data-ref-type="fig">Figure 5</a> shows the relative performance of all libraries on the 920F as *N* increases. AGP-GEMM consistently achieves the highest performance, providing up to 2.1× speedup over the best-performing baseline. Across the tested matrices, AGP-GEMM achieves 1.5–2.5× speedup over OpenBLAS and 1.6–2.1× over KML, and 2.2–3.5× over LIBXSMM, reflecting its improved core utilization and memory scheduling.

<a href="#computers-15-00223-f006" data-ref-type="fig">Figure 6</a> shows the relative performance of all libraries on the 920 5250 as *N* increases. AGP-GEMM consistently achieves the highest performance, providing up to 1.7× speedup over the best-performing baseline. Across the tested matrices, AGP-GEMM achieves 1.5–2.5× speedup over OpenBLAS and 1.2–2.1× over LIBXSMM, demonstrating its more efficient core utilization and memory scheduling.

To better understand this trend, we observe that as *N* increases, the available parallelism across core groups becomes fully exploited. Once all groups are actively engaged, further increases in *N* only enlarge the workload per group rather than increasing parallelism. As a result, performance gradually approaches a saturation point. In this regime, execution becomes bounded by hardware constraints such as peak compute throughput and memory bandwidth, rather than the efficiency of individual libraries. This behavior is consistently observed across both the 920F and 920 5250 platforms.

<a id="sec5dot3-computers-15-00223"></a>

### 5.3. Performance Comparison on 920F and AMD Platforms

<a href="#computers-15-00223-f007" data-ref-type="fig">Figure 7</a>a shows the relative performance of KML and AGP-GEMM on the 920F as *N* increases. AGP-GEMM consistently achieves the highest performance, providing up to 2.3× speedup over the best-performing baseline. Across the tested matrices, AGP-GEMM achieves 1.5–2.5× speedup over OpenBLAS and 1.6–2.1× over KML, while consistently outperforming LIBXSMM. For instance, at moderate matrix sizes (e.g., $M = 2304$, $N = 45,056$, $K = 1536$), AGP-GEMM achieves around 2.0× speedup over OpenBLAS and 1.8× over KML. On larger matrices, such as $M = 3072$, $N = 49,152$, $K = 1920$, AGP-GEMM maintains 1.5–1.8× speedup over OpenBLAS and 1.6–1.9× over KML, demonstrating its consistent advantage and efficient core utilization and memory scheduling across all sizes.

<a href="#computers-15-00223-f007" data-ref-type="fig">Figure 7</a>b presents the relative performance of OpenBLAS, Libxsmm, and AGP-GEMM on the AMD platform as *N* increases. AGP-GEMM consistently achieves the highest performance, providing up to 1.7× speedup over the best-performing baseline. Across the tested matrices, AGP-GEMM achieves 1.5–2.5× speedup over OpenBLAS and 1.2–2.1× over Libxsmm. For example, at smaller matrix sizes ($M = 1920$, $N = 20,720$, $K = 1536$), AGP-GEMM shows approximately 2.0× speedup over OpenBLAS, while at larger sizes ($M = 2304$, $N = 49,152$, $K = 1920$) it maintains 1.7–1.8× speedup. These results highlight AGP-GEMM’s consistent performance advantage and efficient utilization of computational resources compared to the baseline libraries.

<a id="sec5dot4-computers-15-00223"></a>

### 5.4. The Ablation Experiment Result Analysis with AGP-GEMM

To provide a more thorough evaluation of the proposed method, we conduct an ablation study based on the techniques introduced in <a href="#sec4-computers-15-00223" data-ref-type="sec">Section 4</a>, quantifying the individual performance contributions of each component. The detailed comparative results are presented in <a href="#computers-15-00223-f008" data-ref-type="fig">Figure 8</a>a–c.

When $M = 32$, the performance of all grouping schemes increases steadily with *N*. In the small-*N* region, all schemes achieve around 10–11.5% of peak performance. As *N* grows, the curves gradually separate, with the six-group scheme reaching about 14–14.5%, the four-group scheme around 13–14%, and the two-group scheme about 13%. The corresponding global peak speedups are approximately 1.77×, 1.72×, and 1.64× for the six-, four-, and two-group schemes, respectively (<a href="#computers-15-00223-f008" data-ref-type="fig">Figure 8</a>a).

When $M = 128$, the performance becomes smoother and slightly higher overall. All schemes start from around 11–12% and gradually converge to 13–14% as *N* increases. The performance differences among grouping strategies are relatively small, with all configurations achieving similar peak speedups of around 1.6× (<a href="#computers-15-00223-f008" data-ref-type="fig">Figure 8</a>b).

When $M = 64$, the performance differences among grouping schemes become the most pronounced. In the small-*N* region, all schemes operate at relatively low efficiency (8–11%). As *N* increases, the four-group scheme improves significantly, reaching up to 18–19% of peak performance, while the six- and two-group schemes remain around 14% and 12%, respectively. Overall, the four-group configuration achieves the best performance, with an average speedup of approximately 1.64× and a peak speedup of up to 2.10× (<a href="#computers-15-00223-f008" data-ref-type="fig">Figure 8</a>c).

The observed performance differences across different *M* values mainly stem from the trade-off between task granularity and hardware resource utilization. Since the matrices considered are relatively small, overly fine partitioning along the *M* dimension allows more cores to be engaged but increases overhead and reduces per-core efficiency. Conversely, overly coarse partitioning underutilizes available cores, leading to lower performance. The case of $M = 64$ represents a balanced regime where task size and core assignment achieve an effective compromise, maximizing parallelism while maintaining high resource utilization. Notably, this value of $M = 64$ is determined by our adaptive low-dimensional partitioning algorithm, which selects a cache-friendly block size based on the number of core groups and candidate block sizes, rather than being chosen arbitrarily. As a result, $M = 64$ produces the largest performance differences among grouping strategies.

<a id="sec5dot5-computers-15-00223"></a>

### 5.5. Total Time with AGP-GEMM

<a id="sec5dot5dot1-computers-15-00223"></a>

#### 5.5.1. Pipeline Time with AGP-GEMM

For $M = 64$, the pipeline execution times under different core grouping schemes are shown in <a href="#computers-15-00223-f009" data-ref-type="fig">Figure 9</a>a. Overall, the pipeline time increases with the matrix width *N*, while both the growth rate and stability differ significantly across groupings. The two-core grouping exhibits pipeline times of approximately 2.7 ms to 3.8 ms for small matrices (*N* \< 10,000), which increase to 8 ms to 17 ms for medium-sized matrices (20,000 ≤ *N* ≤ 50,000), and further rise to 25 ms to 29 ms for large matrices (*N* \> 80,000). This behavior indicates limited pipeline depth and low parallel utilization.

In contrast, the four-core grouping demonstrates the most stable performance across all matrix sizes, achieving 2.5 ms to 2.8 ms for small *N*, 5 ms to 10 ms for medium *N*, and 13 ms to 16 ms for large *N*. This stability reflects effective overlap between computation and memory access. The six-core grouping slightly outperforms the two-core scheme in certain cases; however, it exhibits significant fluctuations as *N* increases (12 ms to 25 ms), mainly due to increased thread synchronization overhead and cache contention. Overall, the four-core grouping achieves the best balance among parallel depth, cache sharing, and thread coordination, thereby maximizing pipeline utilization and overall throughput.

For $M = 128$, the pipeline execution times under different core grouping schemes are illustrated in <a href="#computers-15-00223-f009" data-ref-type="fig">Figure 9</a>b. Similar to the $M = 64$ case, the pipeline time generally increases with the matrix width *N*, while the performance differences among grouping schemes become more pronounced. The two-core grouping performs relatively fast and stable for small matrices, with execution times of approximately 2.2 ms to 3 ms. However, as *N* increases, the execution time grows rapidly, reaching 8 ms to 13 ms for medium-sized matrices and exceeding 20 ms for large matrices, indicating limited scalability.

The four-core grouping again exhibits the most stable behavior, achieving 2.1 ms to 2.8 ms for small matrices, 7 ms to 15 ms for medium-sized matrices, and 17 ms to 24 ms for large matrices, with only minor fluctuations. This trend demonstrates good overlap between computation and memory access. Although the six-core grouping attains the lowest execution times in some medium-sized cases (2.4 ms to 2.6 ms), its performance varies more significantly as *N* increases, and the execution time can exceed 20 ms for large matrices due to synchronization overhead and cache contention. Consequently, the four-core grouping provides the best compromise among parallel depth, cache sharing, and pipeline scheduling, making it the most effective and scalable configuration.

<a id="sec5dot5dot2-computers-15-00223"></a>

#### 5.5.2. Synchronization Time Analysis with AGP-GEMM

<a href="#computers-15-00223-f010" data-ref-type="fig">Figure 10</a> presents the synchronization and SDMA data transfer overheads across different thread positions for matrix sizes $N = 6400$ and $N = 75,520$. As shown in <a href="#computers-15-00223-f010" data-ref-type="fig">Figure 10</a>a, the synchronization overhead varies significantly across thread positions under both configurations. For synchronization associated with the high-dimensional matrix along the *N* dimension, the `sync_b` overhead is mainly concentrated at master thread positions (e.g., pos 0, 9, and 18 for $N = 6400$, and pos 0, 6, and 12 for $N = 75,520$), remaining on the order of $10^{5}$ cycles and exhibiting an increasing trend as *N* grows.

In contrast, the first synchronization of the high-dimensional matrix, denoted as `sync_first`, shows pronounced peaks at non-master thread positions, with overheads typically reaching the order of $10^{6}$ cycles and dominating the overall synchronization cost. This phenomenon primarily occurs during the group initialization phase, reflecting the latency incurred while threads wait for matrix data to become fully available before computation begins. Although subsequent synchronization events occur more frequently, their per-event cost is significantly lower, resulting in a reduced amortized overhead.

As illustrated in <a href="#computers-15-00223-f010" data-ref-type="fig">Figure 10</a>b, the SDMA overhead also varies across thread positions for $N = 6400$ and $N = 75,520$. The SDMA cost associated with matrix A remains relatively low and stable due to its smaller data volume and limited pressure on memory bandwidth. In contrast, the SDMA overhead for the high-dimensional matrix along the *N* dimension is substantially higher and increases noticeably with *N*. Master threads incur relatively high SDMA costs because they are responsible for initiating and coordinating data transfers, while certain non-master threads experience even higher peaks when waiting for SDMA operations involving large data blocks to complete.

Although the grouped computation model introduces additional synchronization overhead—particularly at master thread positions responsible for coordinating data transfers—this cost is effectively offset by the significant improvement in computing core utilization, leading to an overall performance gain. Furthermore, SDMA data transfers can be overlapped with computation in a pipelined manner: while the SDMA hardware transfers the next block of high-dimensional matrix data, the computing threads simultaneously process the current block, thereby substantially reducing core idle time and improving overall execution efficiency.

<a id="sec6-computers-15-00223"></a>

## 6. Conclusions and Future Work

To address the issues of load imbalance and low hardware utilization in small and irregular matrix multiplication scenarios, this paper proposes a load-balanced GEMM acceleration method, AGP-GEMM. The approach employs a multi-threaded kernel to balance computational and data workloads, and introduces a dynamic core grouping strategy that partitions physical cores into cooperative groups sharing cache resources and task queues. The optimal grouping configuration is dynamically selected based on matrix size and task granularity. High-dimensional matrices are partitioned across groups to achieve inter-group parallelism, while low-dimensional matrices adopt an adaptive block partitioning strategy to improve cache utilization and load balance. Experiments on the Kunpeng platform demonstrate that AGP-GEMM achieves approximately 2.1× speedup over traditional CPU BLAS implementations (e.g., OpenBLAS, MKL), which is comparable to the performance improvements observed with GPU acceleration in scientific computing. In particular, CPU-only GEMM optimization remains highly relevant in scenarios where GPU resources are limited or host-side preprocessing is required.

This method provides a general and efficient framework for CPU-side small-matrix GEMM parallelization and lays the groundwork for future extensions. With the rapid development of large language models, GEMM operations are increasingly critical in both training and inference. However, modern models often rely on lower-precision formats such as FP16 and FP8, presenting new challenges for performance and storage efficiency. Therefore, future work may explore mixed-precision computation, adaptive data layout strategies, and support for diverse processor architectures and memory access patterns, further enhancing GEMM efficiency and scalability across different precision levels and hardware platforms.

### Author Contributions

H.Z.: Writing—review & editing, Writing—original draft. L.L.: Writing—review & editing, Supervision. H.Y.: Supervision, Conceptualization. Y.Z.: Supervision, Conceptualization. All authors have read and agreed to the published version of the manuscript.

### Data Availability Statement

No data was used for the research described in the article.

### Conflicts of Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## References

<div id="refs" class="references csl-bib-body hanging-indent" entry-spacing="0">

<div id="ref-B9-computers-15-00223" class="csl-entry">

Aldossary, A., J.A. Campos-Gonzalez-Angulo, S. Pablo-García, S.X. Leong, E.M. Rajaonson, L. Thiede, G. Tom, A. Wang, D. Avagliano, and A. Aspuru-Guzik. 2024. “In Silico Chemical Experiments in the Age of AI: From Quantum Chemistry to Machine Learning and Back.” *Adv. Mater.* 36. <https://doi.org/10.1002/adma.202402369>.

</div>

<div id="ref-B23-computers-15-00223" class="csl-entry">

Andrade, X., C.D. Pemmaraju, A. Kartsev, J. Xiao, A. Lindenberg, S. Rajpurohit, L.Z. Tan, T. Ogitsu, and A.A. Correa. 2021. “INQ, a Modern GPU-Accelerated Computational Framework for (Time-Dependent) Density Functional Theory.” *arXiv*. <https://doi.org/10.1021/acs.jctc.1c00562>.

</div>

<div id="ref-B10-computers-15-00223" class="csl-entry">

Antolini, A., F. Zavalloni, A. Lico, R. Vignali, L. Iannelli, R. Zurla, J. Bertolini, E. Calvetti, M. Pasotti, and E.F. Scarselli. 2025. “Controlled Acceleration of PCM Cells Time Drift Through On-Chip Current-Induced Annealing for AIMC Multilevel MVM Computation.” *IEEE Trans. Electron. Devices* 72: 215–21. <https://doi.org/10.1109/TED.2024.3496445>.

</div>

<div id="ref-B15-computers-15-00223" class="csl-entry">

“Arm Performance Libraries Reference Manual. Arm Developer Documentation.” 2025.

</div>

<div id="ref-B17-computers-15-00223" class="csl-entry">

Axelsson, O. 2007. *Solution of Linear Systems of Equations: Iterative Methods*. *Sparse Matrix Techniques*. Berlin/Heidelberg, Germany: Springer.

</div>

<div id="ref-B32-computers-15-00223" class="csl-entry">

Bhattacharjee, A., and M. Martonosi. 2010. “Inter-Core Cooperative TLB for Chip Multiprocessors.” *ACM SIGPLAN Not.* 45: 359–70. <https://doi.org/10.1145/1735971.1736060>.

</div>

<div id="ref-B2-computers-15-00223" class="csl-entry">

Davies, T., C. Karlsson, H. Liu, C. Ding, and Z. Chen. 2011. *High Performance Linpack Benchmark: A Fault-Tolerant Implementation Without Checkpointing*. *Proceedings of the International Conference on Supercomputing (ICS ’11)*. New York, NY, USA: ACM. <https://doi.org/10.1145/1995896.1995923>.

</div>

<div id="ref-B8-computers-15-00223" class="csl-entry">

Feng, J., Y. Qi, R. Xu, S. Pandey, and X. Chu. 2026. “Turbulence.ai: An End-to-End AI Scientist for Fluid Mechanics.” *Theor. Appl. Mech. Lett.* 16. <https://doi.org/10.1016/j.taml.2025.100620>.

</div>

<div id="ref-B28-computers-15-00223" class="csl-entry">

Gepner, P., and M.F. Kowalik. 2006. *Multi-Core Processors: New Way to Achieve High System Performance*. *International Symposium on Parallel Computing in Electrical Engineering*. New York, NY, USA: IEEE. <https://doi.org/10.1109/PARELEC.2006.54>.

</div>

<div id="ref-B18-computers-15-00223" class="csl-entry">

Ghiasvand, S., A. Reisizadeh, M. Alizadeh, and R. Pedarsani. 2025. “Robust Decentralized Learning with Local Updates and Gradient Tracking.” *IEEE Trans. Netw.* 33: 2036–48. <https://doi.org/10.1109/TON.2025.3552423>.

</div>

<div id="ref-B38-computers-15-00223" class="csl-entry">

Heinecke, A., G. Henry, M. Hutchinson, and H. Pabst. 2016. *LIBXSMM: Accelerating Small Matrix Multiplications by Runtime Code Generation*. *SC ’16: Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*. New York, NY, USA: IEEE. <https://doi.org/10.1109/SC.2016.83>.

</div>

<div id="ref-B36-computers-15-00223" class="csl-entry">

Hestness, J., S.W. Keckler, and D.A. Wood. 2014. *A Comparative Analysis of Microarchitecture Effects on CPU and GPU Memory System Behavior*. *2014 IEEE International Symposium on Workload Characterization (IISWC)*. New York, NY, USA: IEEE.

</div>

<div id="ref-B21-computers-15-00223" class="csl-entry">

Hu, P., L. Sun, C. Hu, X. Mao, S. Guo, J. Wang, and M. Yu. 2025. “Efficient and Performant Transformer Private Inference with Heterogeneous Attention Mechanisms.” *Appl. Soft Comput.* 176. <https://doi.org/10.1016/j.asoc.2025.113150>.

</div>

<div id="ref-B4-computers-15-00223" class="csl-entry">

Hwang, R., M. Kang, J. Lee, D. Kam, Y. Lee, and M. Rhu. 2023. *GROW: A Row-Stationary Sparse–Dense GEMM Accelerator for Memory-Efficient Graph Convolutional Neural Networks*. *Proceedings of the IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. New York, NY, USA: IEEE. <https://doi.org/10.1109/HPCA56546.2023.10070983>.

</div>

<div id="ref-B22-computers-15-00223" class="csl-entry">

Kartsev, A., S. Malkovsky, and A.N. Chibisov. 2021. “Analysis of Ionicity-Magnetism Competition in 2D-MX3 Halides Towards a Low-Dimensional Materials Study Based on GPU-Enabled Computational Systems.” *Nanomaterials* 11. <https://doi.org/10.3390/nano11112967>.

</div>

<div id="ref-B39-computers-15-00223" class="csl-entry">

“Kunpeng Math Library (KML) Developer Guide.” n.d. Huawei Technologies Co., Ltd.

</div>

<div id="ref-B31-computers-15-00223" class="csl-entry">

Lavaee, R. 2016. “The Hardness of Data Packing.” *ACM SIGPLAN Not.* 51: 232–42. <https://doi.org/10.1145/2914770.2837669>.

</div>

<div id="ref-B19-computers-15-00223" class="csl-entry">

LeCun, Y., Y. Bengio, and G. Hinton. 2015. “Deep Learning.” *Nature* 521: 436–44. <https://doi.org/10.1038/nature14539>.

</div>

<div id="ref-B3-computers-15-00223" class="csl-entry">

Li, Y., R. Miao, H.H. Liu, Y. Zhuang, F. Feng, L. Tang, Z. Cao, M. Zhang, F. Kelly, and M. Alizadeh. 2019. *HPCC: High Precision Congestion Control*. *Proceedings of the ACM Special Interest Group on Data Communication (SIGCOMM ’19)*. New York, NY, USA: ACM. <https://doi.org/10.1145/3341302.3342085>.

</div>

<div id="ref-B37-computers-15-00223" class="csl-entry">

Liu, H., S. Shi, X. Wang, Z.L. Jiang, and Q. Chen. 2024. *Performance Analysis and Optimizations of Matrix Multiplications on ARMv8 Processors*. *2024 Design, Automation & Test in Europe Conference & Exhibition (DATE)*. New York, NY, USA: IEEE.

</div>

<div id="ref-B11-computers-15-00223" class="csl-entry">

Mackin, C., P. Narayanan, S. Ambrogio, H. Tsai, K. Spoon, A. Fasoli, A. Chen, A. Friz, R.M. Shelby, and G.W. Burr. 2020. *Neuromorphic Computing with Phase Change: Device Reliability and Variability Challenges*. *2020 IEEE International Reliability Physics Symposium (IRPS)*. New York, NY, USA: IEEE. <https://doi.org/10.1109/IRPS45951.2020.9128315>.

</div>

<div id="ref-B16-computers-15-00223" class="csl-entry">

Masliah, I., A. Abdelfattah, A. Haidar, S. Tomov, M. Baboulin, J. Falcou, and J. Dongarra. 2019. “Algorithms and Optimization Techniques for High-Performance Matrix–Matrix Multiplications of Very Small Matrices.” *Parallel Comput.* 81: 1–21. <https://doi.org/10.1016/j.parco.2018.10.003>.

</div>

<div id="ref-B6-computers-15-00223" class="csl-entry">

Meyer, M. n.d. “Towards Performance Characterization of FPGAs in Context of HPC Using OpenCL Benchmarks.” *Proceedings of the International Symposium on Highly Efficient Accelerators and Reconfigurable Technologies (HEART)*.

</div>

<div id="ref-B25-computers-15-00223" class="csl-entry">

Mittal, S., and J.S. Vetter. 2015. “A Survey of CPU-GPU Heterogeneous Computing Techniques.” *ACM Comput. Surv.* 47: 1–35. <https://doi.org/10.1145/2788396>.

</div>

<div id="ref-B13-computers-15-00223" class="csl-entry">

“OpenBLAS: An Optimized BLAS Library.” n.d.

</div>

<div id="ref-B7-computers-15-00223" class="csl-entry">

Patankar, S.V., and D.B. Spalding. 1983. *A Calculation Procedure for Heat, Mass and Momentum Transfer in Three-Dimensional Parabolic Flows*. Edited by S.V. Patankar, A. Pollard, A.K. Singhal, and S.P. Vanka. *Numerical Prediction of Flow, Heat Transfer, Turbulence and Combustion*. Oxford, UK: Pergamon. <https://doi.org/10.1016/B978-0-08-030937-8.50013-1>.

</div>

<div id="ref-B33-computers-15-00223" class="csl-entry">

Rodríguez, A., A. Navarro, R. Asenjo, F. Corbera, R. Gran, D. Suárez, and J. Nunez-Yanez. 2019. “Exploring Heterogeneous Scheduling for Edge Computing with CPU and FPGA MPSoCs.” *J. Syst. Archit.* 98: 27–40. <https://doi.org/10.1016/j.sysarc.2019.06.006>.

</div>

<div id="ref-B20-computers-15-00223" class="csl-entry">

Santry, D.J. 2024. *Convolutional Neural Networks*. *Demystifying Deep Learning: An Introduction to the Mathematics of Neural Networks*. Hoboken, NJ, USA: Wiley. <https://doi.org/10.1002/9781394205639.ch6>.

</div>

<div id="ref-B24-computers-15-00223" class="csl-entry">

Shuvo, M.M.H., S.K. Islam, J. Cheng, and B.I. Morshed. 2023. “Efficient Acceleration of Deep Learning Inference on Resource-Constrained Edge Devices: A Review.” *Proc. IEEE* 111: 42–91. <https://doi.org/10.1109/JPROC.2022.3226481>.

</div>

<div id="ref-B5-computers-15-00223" class="csl-entry">

Silva, I.D.A., T. Carle, A. Gauffriau, V. Jegu, and C. Pagetti. 2024. *A Predictable SIMD Library for GEMM Routines*. *Proceedings of the IEEE Real-Time and Embedded Technology and Applications Symposium (RTAS)*. New York, NY, USA: IEEE. <https://doi.org/10.1109/RTAS61025.2024.00013>.

</div>

<div id="ref-B12-computers-15-00223" class="csl-entry">

Spoon, K., S. Ambrogio, P. Narayanan, H. Tsai, C. Mackin, A. Chen, A. Fasoli, A. Friz, and G.W. Burr. 2020. *Accelerating Deep Neural Networks with Analog Memory Devices*. *IEEE International Memory Workshop (IMW)*. New York, NY, USA: IEEE. <https://doi.org/10.1109/IMW48823.2020.9108149>.

</div>

<div id="ref-B27-computers-15-00223" class="csl-entry">

Stratton, J.A., S.S. Stone, and W.M.W. Hwu. 2008. *MCUDA: An Efficient Implementation of CUDA Kernels for Multi-Core CPUs*. *Languages and Compilers for Parallel Computing*. Berlin/Heidelberg, Germany: Springer.

</div>

<div id="ref-B29-computers-15-00223" class="csl-entry">

Su, X., X. Liao, H. Jiang, and C. Yang. 2018. “SCP: Shared Cache Partitioning for High-Performance GEMM.” *ACM Trans. Archit. Code Optim.* 15. <https://doi.org/10.1145/3274654>.

</div>

<div id="ref-B35-computers-15-00223" class="csl-entry">

Tandon, A., K.M. Manju, and S. Patel. 2024. *A New VMP Approach Based on CPU and Memory Using Bin Packing*. *2024 IEEE Pune Section International Conference (PuneCon)*. New York, NY, USA: IEEE. <https://doi.org/10.1109/PuneCon63413.2024.10894908>.

</div>

<div id="ref-B26-computers-15-00223" class="csl-entry">

Topcuoglu, H., S. Hariri, and M.-Y. Wu. 2002. “Performance-Effective and Low-Complexity Task Scheduling for Heterogeneous Computing.” *IEEE Trans. Parallel Distrib. Syst.* 13: 260–74. <https://doi.org/10.1109/71.993206>.

</div>

<div id="ref-B30-computers-15-00223" class="csl-entry">

Utrera, G., M. Farreras, and J. Fornes. 2019. “Task Packing: Efficient Task Scheduling in Unbalanced Parallel Programs to Maximize CPU Utilization.” *J. Parallel Distrib. Comput.* 134: 37–49. <https://doi.org/10.1016/j.jpdc.2019.08.003>.

</div>

<div id="ref-B14-computers-15-00223" class="csl-entry">

Van Zee, F.G., and R.A. Van De Geijn. 2015. “BLIS: A Framework for Rapidly Instantiating BLAS Functionality.” *ACM Trans. Math. Softw.* 41: 1–33. <https://doi.org/10.1145/2764454>.

</div>

<div id="ref-B34-computers-15-00223" class="csl-entry">

Vaswani, A., N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A.N. Gomez, Ł. Kaiser, and I. Polosukhin. 2017. “Attention Is All You Need.” *Adv. Neural Inf. Process. Syst.* 30: 5998–6008.

</div>

<div id="ref-B1-computers-15-00223" class="csl-entry">

Venkatesh, S., S. Muralikrishnan, and P.J. Narayanan, eds. 2016. *High Performance Computing*. Vol. Volume 10037. Cham, Switzerland: Springer. <https://doi.org/10.1007/978-3-319-41321-1>.

</div>

<div id="ref-B41-computers-15-00223" class="csl-entry">

Yu, X., H. Ma, Z. Qu, J. Fang, and W. Liu. 2020. *NUMA-Aware Optimization of Sparse Matrix–Vector Multiplication on ARMv8-Based Many-Core Architectures*. *Network and Parallel Computing: 17th IFIP WG 10.3 International Conference*. New York, NY, USA: ACM.

</div>

<div id="ref-B40-computers-15-00223" class="csl-entry">

Zhang, W., Z. Jiang, Z. Chen, N. Xiao, and Y. Ou. 2021. “NUMA-Aware DGEMM Based on 64-Bit ARMv8 Multicore Processors Architecture.” *Electronics* 10. <https://doi.org/10.3390/electronics10161984>.

</div>

<div id="ref-B42-computers-15-00223" class="csl-entry">

Zheng, J., J. Jiang, J. Du, D. Huang, and Y. Lu. 2023. “Optimizing Massively Parallel Sparse Matrix Computing on ARM Many-Core Processor.” *Parallel Comput.* 117. <https://doi.org/10.1016/j.parco.2023.103035>.

</div>

</div>

### Figures and Tables

<figure id="computers-15-00223-f001">
<p><img src="figures/computers-15-00223-g001.png" /></p>
<figcaption>The classic implementation of GEMM.</figcaption>
</figure>

<figure id="computers-15-00223-f002">
<p><img src="figures/computers-15-00223-g002.png" /></p>
<figcaption>The causes of small and irregular matrices.</figcaption>
</figure>

<figure id="computers-15-00223-f003">
<p><img src="figures/computers-15-00223-g003.png" /></p>
<figcaption>Core Layouts under Different Group Sizes.</figcaption>
</figure>

<figure id="computers-15-00223-f004">
<p><img src="figures/computers-15-00223-g004.png" /></p>
<figcaption>Optimal Low-Dimensional Selection.</figcaption>
</figure>

<figure id="computers-15-00223-f005">
<p><img src="figures/computers-15-00223-g005.png" /></p>
<figcaption>Performance Comparison of GEMM Libraries on Kunpeng 920F Across Varying N.</figcaption>
</figure>

<figure id="computers-15-00223-f006">
<p><img src="figures/computers-15-00223-g006.png" /></p>
<figcaption>Performance Comparison of GEMM Libraries on Kunpeng 5250 Across Varying N.</figcaption>
</figure>

<figure id="computers-15-00223-f007">
<p><img src="figures/computers-15-00223-g007.png" /></p>
<figcaption>Relative performance of different platforms (<strong>a</strong>,<strong>b</strong>). (<strong>a</strong>) Relative performance of KML and AGP-GEMM on the 920F across different matrix sizes. (<strong>b</strong>) Relative performance of different platforms on the AMD across different matrix sizes.</figcaption>
</figure>

<figure id="computers-15-00223-f008">
<p><img src="figures/computers-15-00223-g008.png" /></p>
<figcaption>Core group configurations under different matrix sizes on Kunpeng 920F. Subpanels can be referenced individually as (<strong>a</strong>–<strong>c</strong>). (<strong>a</strong>) Core group configurations with <span class="math inline"><em>M</em> = 32</span>. (<strong>b</strong>) Core group configurations with <span class="math inline"><em>M</em> = 128</span>. (<strong>c</strong>) Core group configurations with <span class="math inline"><em>M</em> = 64</span>.</figcaption>
</figure>

<figure id="computers-15-00223-f009">
<p><img src="figures/computers-15-00223-g009.png" /></p>
<figcaption>Pipeline execution time under different <em>M</em> configurations. Subpanels can be referenced individually as (<strong>a</strong>,<strong>b</strong>). (<strong>a</strong>) Pipeline execution time for <span class="math inline"><em>M</em> = 64</span>. (<strong>b</strong>) Pipeline execution time for <span class="math inline"><em>M</em> = 128</span>.</figcaption>
</figure>

<figure id="computers-15-00223-f010">
<p><img src="figures/computers-15-00223-g010.png" /></p>
<figcaption>Pipeline execution time under different <em>M</em> configurations. Subpanels can be referenced individually as (<strong>a</strong>,<strong>b</strong>). (<strong>a</strong>) Pipeline execution time for <span class="math inline"><em>M</em> = 64</span>. (<strong>b</strong>) The breakdown of SDMA transmission time <span class="math inline"><em>M</em> = 128</span>.</figcaption>
</figure>

<div id="computers-15-00223-t001" class="table-wrap">

computers-15-00223-t001_Table 1

<div class="caption">

Representative GEMM Shapes Observed in Transformer Workloads. Sizes are derived from common FFN expansion ratios and hidden dimensions reported in publicly available Transformer architectures.

</div>

<table>
<thead>
<tr>
<th style="text-align: left;">GEMM Size (<span class="math inline"><strong>M</strong> <strong>×</strong> <strong>N</strong> <strong>×</strong> <strong>K</strong></span>)</th>
<th style="text-align: left;">Representative Model Examples</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="2" style="text-align: left;">Small Matrices (<span class="math inline"><em>N</em> ≈ 10, 000</span>)</td>
</tr>
<tr>
<td style="text-align: left;">  64 × 1024 × 384</td>
<td style="text-align: left;">Small Transformer models (e.g., ALBERT-small, RoBERTa-tiny)</td>
</tr>
<tr>
<td style="text-align: left;">  128 × 950 × 384</td>
<td style="text-align: left;">Lightweight language models (e.g., BERT-tiny, GPT-2 125M)</td>
</tr>
<tr>
<td style="text-align: left;">  384 × 3072 × 384</td>
<td style="text-align: left;">Medium-scale models (e.g., GPT-2 Medium, GPT-NeoX-1.3B)</td>
</tr>
<tr>
<td style="text-align: left;">  384 × 7168 × 384</td>
<td style="text-align: left;">Larger Transformer blocks in GPT-style architectures</td>
</tr>
<tr>
<td colspan="2" style="text-align: left;">Medium Matrices (<span class="math inline">10, 000 ≲ <em>N</em> ≲ 50, 000</span>)</td>
</tr>
<tr>
<td style="text-align: left;">  128 × 20,480 × 384</td>
<td style="text-align: left;">Large Transformer variants (e.g., GPT-3 class models)</td>
</tr>
<tr>
<td style="text-align: left;">  256 × 30,720 × 384</td>
<td style="text-align: left;">Large-scale language models (e.g., PaLM-class architectures)</td>
</tr>
<tr>
<td style="text-align: left;">  384 × 35,840 × 384</td>
<td style="text-align: left;">Switch Transformer/large MoE-style architectures</td>
</tr>
<tr>
<td style="text-align: left;">  384 × 51,200 × 384</td>
<td style="text-align: left;">High-capacity Transformer models (e.g., GPT-4–class)</td>
</tr>
<tr>
<td colspan="2" style="text-align: left;">Large Matrices (<span class="math inline">50, 000 ≲ <em>N</em> ≲ 80, 000</span>)</td>
</tr>
<tr>
<td style="text-align: left;">  192 × 54,628 × 384</td>
<td style="text-align: left;">Large LLM configurations with expanded FFN layers</td>
</tr>
<tr>
<td style="text-align: left;">  256 × 61,312 × 384</td>
<td style="text-align: left;">Large-scale Transformer models with high FFN expansion</td>
</tr>
<tr>
<td style="text-align: left;">  384 × 79,744 × 384</td>
<td style="text-align: left;">MoE-based or ultra-large Transformer architectures</td>
</tr>
</tbody>
</table>

</div>

<div id="computers-15-00223-t002" class="table-wrap">

computers-15-00223-t002_Table 2

<div class="caption">

Experimental Platform and Hardware Configuration.

</div>

| Platform         | Kunpeng 920F        | Kunpeng 920 5250 | AMD EPYC 7663 |
|------------------|---------------------|------------------|---------------|
| Architecture     | ARM                 | ARM              | x86_64        |
| CPU Model        | Kunpeng 920F        | Kunpeng 920 5250 | AMD EPYC 7663 |
| Cores Used       | 36                  | 36               | 36            |
| L1 Cache         | –                   | 64 KB            | 32 KB         |
| L2 Cache         | –                   | 512 KB           | 512 KB        |
| Operating System | openEuler 22.03 SP3 | openEuler        | Ubuntu 22.04  |
| Compiler         | BiSheng, GCC        | BiSheng, GCC     | GCC 11.3      |
| MPI Library      | HMPI, OpenMPI       | HMPI, OpenMPI    | OpenMPI       |
| Math Library     | KML                 | OpenBLAS         | OpenBLAS      |

</div>
