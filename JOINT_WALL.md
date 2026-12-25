# 近壁压力拉普拉斯与散度的联合构造

求解器版本 `afe7547`，CPU 与 CUDA 均为 FP64。**暂不替换原散度。** 本轮验证了两个不同的问题。在单个压力行内可以精确消去重复出现的壁面法向速度。对当前粒子中心速度做多次投影时，这个恒等式不能保证稳定。下面分别给出推导、可证伪的测试及其结果。

## 1　依据与对照边界

[Tamai 与 Koshizuka 的 LSMPS](https://doi.org/10.1007/s40571-014-0027-2) 提供 Taylor 矩条件与 Neumann 离散的出发点。[Matsunaga 等的壁面处理](https://doi.org/10.1016/j.cma.2019.112624) 将壁面条件纳入流体点局部重构。[Trask、Perego 与 Bochev 的交错无网格方法](https://arxiv.org/abs/1610.06203) 将图上的势差与 GMLS 散度配对。[无网格拟态散度研究](https://www.sciencedirect.com/science/article/pii/S0021999119308927) 说明离散散度定理还需要面矩等结构。这里借用了压差与通量配对的思路，未建立全局对偶控制体或复现论文完整格式，不能援引其收敛性或守恒性作为本实现的证明。

[前轮诊断](WALL_OPERATOR.md)表明，改变同一湿壁集合会同时改变压力系数、法向数据的组合和预测散度。此次在同一压力行上设计新的 PPE 散度。对每种压力支撑分别运行三套右端。压力梯度 G、壁面速度外推及其限幅、自由面零压、ARC verified、飞溅分类、壁面接触、原速度约束校正及其散度、黏性和时间步算法均不改动。原 P+A、tensor、guarded、增益 0.005、kinetic、0.5 ms 移位尺度保持一致。Slide、体积修正、额外耗散和速度滤波关闭。不增加壁面专用权重或新粒子。

## 2　从二阶矩到压力右端

以下省略中心下标 i。以粒距 h 归一化，$r_j=(x_j-x_i)/h$，$s_b=(x_b-x_i)/h$。j 为流体邻点，b 为固壁点，$n_b$ 为外法向。定义 $q_b=n_b^T u_b^*$，$Q_b=\rho h q_b/\Delta t$。这里只考虑静止固壁。预测位置上，$\ell_j$ 和 $\beta_b$ 是**实际装配后**的值差与 Neumann 拉普拉斯系数。二次压力拟合使用

$$
B_f=(X,Y,X^2,XY,Y^2)^T,\quad
B_w=(n_x,n_y,2Xn_x,Yn_x+Xn_y,2Yn_y)^T.
$$

普通二阶行以 $M=\sum wBB^T$，$l=(0,0,2,0,2)^T$ 提取 $wB^TM^{-1}l$。对线性及任意对称 Hessian 的二次压力强制再现，得到

$$
\sum_j\ell_j r_j+\sum_b\beta_b n_b=0,\qquad
\frac12\sum_j\ell_j r_jr_j^T+\operatorname{sym}\sum_b\beta_b n_b s_b^T=I. \tag{1}
$$

第一式来自 $p=a^Tr$，第二式来自 $p=r^THr/2$ 和 $\partial_n p=n^THs$。图拉普拉斯备用行不保证满足式 (1) 的全部矩条件，下面明确区分依赖和不依赖式 (1) 的结论。

原压力方程为

$$
\underbrace{\sum_j\ell_j(p_j-p_i)}_{L_f p}+\sum_b\beta_b Q_b
=\frac{\rho h}{\Delta t}\,hD_i u^* .
$$

定义速度量纲的净源 $S=hD_i u^*-\sum_b\beta_b q_b$。求解器实际使用正对角形式

$$
\left(\sum_j\ell_j\right)p_i-\sum_{j\in\text{未知点}}\ell_j p_j
=-\frac{\rho h}{\Delta t}S. \tag{2}
$$

零压点计入对角元。原方案的 D 另行拟合墙面速度值。其壁点的法向速度系数与 $\beta_b$ 不必相同，湿干选择还会改变两个矩阵。因此不能预期边界信号自动相消。

### 2.1　沿连线积分，edge

在流体点间定义 $E_{ij}u=r_j^T(u_i+u_j)/2$。如果 $u=\nabla p$，则 $h E_{ij}u$ 为压力沿线积分的梯形公式，对二次 p 精确。把边数据与同一拉普拉斯行配对：

$$
hD_E u=\sum_j\ell_j E_{ij}u+\sum_b\beta_b q_b,\qquad
S_E=\sum_j\ell_j E_{ij}u. \tag{3}
$$

壁面项在式 (2) 中逐项消去。这对任意给定系数均成立。对二次势的**解析梯度样本**，还有 $hS_E=L_fp$。该等式不要求把粒子中心的离散梯度再代入之后仍然成立。

考虑一般仿射场 $u_j=u_i+Jr_j$，这里 $J=h\nabla u$，假定壁迹精确。代入式 (3)，常量项按式 (1) 消掉。连线项中 $r^TJr$ 只看见对称部分，壁面项还包含旋转部分 $\Omega=(J-J^T)/2$。完整二次行因此满足

$$
hD_Eu=\operatorname{tr}J+\sum_b\beta_b n_b^T\Omega s_b. \tag{4}
$$

最后一项在非对称边界邻域不必为零。刚体转动可以被误算为压缩。

### 2.2　仿射残差，affine

用 3.8h 范围内非飞溅流体点做中心化的一次拟合，$w_j$ 沿用距离核，

$$
\widehat J=\left[\sum_j w_j (u_j-u_i)r_j^T\right]
\left[\sum_j w_j r_jr_j^T\right]^{-1}.
$$

记 $U_i(z)=u_i+\widehat Jz$。先精确计入仿射部分的散度，再只对剩余速度做式 (3) 的连线积分。得到

$$
hD_Au=\operatorname{tr}\widehat J
+\frac12\sum_j\ell_j r_j^T(u_j-U_i(r_j))
+\sum_b\beta_b(q_b-n_b^TU_i(s_b)), \tag{5}
$$

$$
S_A=\operatorname{tr}\widehat J
+\frac12\sum_j\ell_j r_j^T(u_j-U_i(r_j))
-\sum_b\beta_b n_b^TU_i(s_b). \tag{6}
$$

当一次拟合满秩、壁迹精确且速度为仿射场时，两组残差为零，式 (5) 再现散度，包括旋转、剪切和膨胀。即使某个备用压力行不满足全部二阶矩，该仿射再现仍成立，但这不恢复该行的二次压力精度。对满足式 (1) 的行，式 (6) 等价于从 $S_E$ 中扣去 $\sum\beta n^T\widehat\Omega s$。退化时本项目回到 edge 并计数。实际外推若受限幅，不一定精确再现壁迹，净源对同一 $q_b$ 的显式消去仍成立。

### 2.3　消掉了什么，保留了什么

[局部计算](src/joint_wall.hpp)和 [PPE 装配](src/engine.hpp)直接用式 (3) 或 (6)，避免两个大数相减。只在预测几何的扩展邻居表中存在可见固壁点的压力未知行启用，其他行仍为原方案。`--pressure-wall wet` 保留二值湿壁筛选，$\ell,\beta$ 仍可跳变。`support` 是上轮几何支撑对照，保持同一距离核，排除压力行对湿干标志的直接依赖。原有判面和拟合可用性检查仍是前置条件。

Q 仍进入原速度校正所用压力梯度，外推也仍参与原速度约束和接触路径。令 $N u=q$ 为壁迹映射，$G_f,G_w$ 为实际压力梯度系数，固定几何时压力更新速度可写为

$$
u^p=u^*-G_f L_f^{-1} S(u^*)-G_wN(u^*). \tag{7}
$$

这里 $L_f$ 为带值差符号的未知点矩阵，默认表压边界为零。式 (7) 后还要经过现有速度约束校正和接触处理。即便式 (1) 逐行成立，也没有证明所得映射是离散质量内积下的正交投影。尤其是中心梯度再插值到边上通常不等于压力端点差。可写成 $E G_f\ne B$，其中 B 为边上的压力差算子。既有速度约束还采用原散度。局部再现、边界通量消去、全局 $L=DG$ 与反复投影不放大扰动是四个不同命题。

## 3　独立验证

### 3.1　解析场和固定几何

[算子试验](verification/joint_bench.cpp)在 32×32 扰动点云上选取 344 个近壁内点，取完整二次压力行和解析壁迹。这是局部算子检查，不要求各解析场实际满足静止水槽的无滑移条件。刚体转动用 (−y,x)，剪切用 (y,0)，压力取 $p=x+2y+0.4x^2-0.1y^2+0.3xy$ 并取其梯度作速度。原湿壁组最大散度误差如下。

| 算子 | 二次压力梯度场 | 刚体转动 | 线性剪切 |
|---|---:|---:|---:|
| independent | 1.28×10⁻¹⁴ | 1.11×10⁻¹⁶ | 2.22×10⁻¹⁶ |
| edge | 4.83×10⁻¹⁴ | 0.1060 | 0.0530 |
| affine | 1.28×10⁻¹⁴ | 8.88×10⁻¹⁶ | 4.44×10⁻¹⁶ |

平移场也在舍入误差内。两种支撑下二次势的净源与压力值差行一致到约 8×10⁻¹³。原算子在这些光滑输入下同样准确，仿射修正的作用是恢复 edge 丢失的旋转分量。该结果不能给出一般非均匀流场的收敛阶。

### 3.2　固定同一数值轨迹

使用上一轮保存的 5 mm A100 原始数值状态，在 amax 的 CPU 上重装 995 帧的 PPE，主机另复核 12.5 mm 的 401 帧。每个支撑与散度组合独立运行原状态、沿用旧湿壁集合、令 Q 为零三组。预测几何、速度、自由面标签及步长一律固定，零 Q 只是敏感性检查，不用于真实推进。未干预的 5 mm 基准与原记录最大压力差 0.000500 Pa，各次求解都通过残差检查。表中均为 kPa。

| 压力支撑与散度 | 撞击近壁跳变 | 上冲层跳变 | 上升 P1 跳变 | 上冲层湿干敏感度 | 上升 P1 湿干敏感度 |
|---|---:|---:|---:|---:|---:|
| 湿壁 independent | 2.256 | 0.692 | 1.956 | 0.268 | 0.094 |
| 湿壁 edge | 3.234 | 0.346 | 1.602 | 0.279 | 0.132 |
| 湿壁 affine | 2.399 | 0.264 | 1.347 | 0.104 | 0.191 |
| 几何 independent | 2.155 | 0.683 | 2.279 | 0.254 | 0.056 |
| 几何 edge | 2.133 | 0.252 | 1.665 | 0 | 0 |
| 几何 affine | 2.066 | 0.220 | 1.574 | 0 | 0 |

跳变取相邻两步均改用该算子的绝对差，再按步平均。撞击近壁取 [0.410,0.450) s 的 231 个有效步，上冲层取 [0.450,0.600) s 的 762 步。以原轨迹中距右壁 4h 以内跳变最大的非飞溅 ID 为固定目标，上冲层另要求距底不低于 60 mm。P1 为距底 3 mm 的独立测点。湿干敏感度取同一步改用上一步湿壁集合前后的绝对压力差均值。该指标只看当前步，零值不适用于后续梯度、速度约束和标签反馈。

- 对两种联合算子，在重放的目标 ID 和 P1 上将 Q 清零，压力差均为零，验证了式 (2) 的代数消去。湿壁方案仍随 $\ell,\beta$ 变化，几何组在这批重放中同时消除了对二值湿壁集合的直接依赖。
- **ID 359，第 1495 步。** 原压力 23.632 kPa，湿壁 affine 为 23.643，几何 affine 为 23.413。只消掉显式 Q 仍保留了撞壁速度在净源中的影响。第 1906 步 ID 235 则从 28.149 降至 20.562 和 18.515 kPa。两例结果不同。
- 同为几何支撑，affine 把上冲层平均跳变从 0.683 降至 0.220，却使撞击期 P1 平均跳变从 1.293 增至 1.829。上升期原散度测得的全场投影后 RMS 从 0.158 升至 0.341 s⁻¹。压力更平滑并不表示原散度也减小。12.5 mm 的对应上冲层跳变从 0.181 降至 0.174 kPa，效果小得多。

### 3.3　约束与反复投影

另做独立诊断。使用规则 32×32 水槽，关闭重力与黏性，不做物理时间推进或移位。每次反推初始坐标使预测点云、表面点与支撑固定。用同一个正弦/余弦速度扰动，逐次归一化到 0.01 m/s RMS 并记录投影前后速度 RMS 之比。没有壁面碰撞或改标，累计增益为 180 次比值的乘积。迭代次数和停止判据使速度修正不一定是固定线性矩阵，该数值是沿一个扰动方向的试验，**不是谱半径或全局稳定性证明**。

| 湿壁，固定几何 | 仅压力投影 | 再执行原 16 次上限速度校正 |
|---|---:|---:|
| independent | 1.626 | 0.843 |
| edge | 1.503 | 5.576 |
| affine | 1.503 | 5.133 |

关掉速度校正仅限上述诊断，不用于下列真实算例。组合迭代的增益随 PPE 所用 D 改变。应检查完整更新映射，不能把增长直接归给某个单独的核。

### 3.4　长时静水

CPU 32×32，步长上限 5 ms。下面为最大速度，单位 m/s。6.4 s 与 20 s 为独立运行，所有运行到达各自终止时间。

| 压力支撑 | 散度 | 6.4 s | 20 s | 首次超过 0.001 m/s |
|---|---|---:|---:|---:|
| 湿壁 | independent | 4.25×10⁻¹⁰ | 2.03×10⁻⁹ | 无 |
| 湿壁 | edge | 3.23×10⁻⁵ | 0.834 | 7.590 s |
| 湿壁 | affine | 8.23×10⁻⁶ | 0.764 | 8.115 s |
| 几何 | independent | 4.17×10⁻¹⁰ | 2.02×10⁻⁹ | 无 |
| 几何 | edge | 4.71×10⁻⁵ | 3.080 | 7.560 s |
| 几何 | affine | 4.19×10⁻⁵ | 0.838 | 7.540 s |

正常矩阵残差和时间积分跑完都不能代替静水验收。四个联合组合全部未通过长时静水。它们在 6.4 s 前没有触发图行，20 s 的 affine 组也没有退回 edge，早期误差不依赖这两种退化处理。

## 4　自主演化和敏感性

[Lobovský 300 mm 水柱](verification/lobovsky/README.md)，一层壁点，单分辨率。P1 距底 3 mm。实验峰值中位数 9.144 kPa，时程为典型试验图线的数字化近似。两类压力支撑与三种散度交叉，共 24 组主溃坝对照。每个组合只取一条轨迹。P1 原峰统一使用 0.35–0.60 s，波动为 0.45–0.60 s 内按 5 ms 段去均值的时间积分 RMS，时程 RMSE 使用 0.42–0.60 s 的 5 ms 分箱均值。提前停止且未覆盖完整区间时留空，不作末帧外推。

### 4.1　5 mm，A100 单卡，7200 个流体点，步长上限 0.4 ms

压力单位 kPa。另给出所有组均覆盖的 0.35–0.48 s 短窗有效原峰。四个完整组的上升期 P1 覆盖率均为 100%。

| 支撑 | 散度 | 结束 s | 短窗原峰 | 完整原峰 | 波动 | 时程 RMSE | 上升期负值占时 |
|---|---|---:|---:|---:|---:|---:|---:|
| 湿壁 | independent | 0.6300 | 21.17 | 27.82 | 2.58 | 1.53 | 4.42% |
| 湿壁 | edge | 0.4937 | 26.76 | — | — | — | — |
| 湿壁 | affine | 0.5290 | 49.26 | — | — | — | — |
| 几何 | independent | 0.6300 | 45.11 | 45.11 | 3.06 | 1.80 | 4.85% |
| 几何 | edge | 0.6300 | 49.68 | 49.68 | 0.37 | 2.17 | 0.00% |
| 几何 | affine | 0.6300 | 20.64 | 20.64 | 1.78 | 1.05 | 0.33% |

湿壁 edge 与 affine 分别因 ID 838、839 局部拟合失败（reason 2）停止。两者在停止前均没有触发一次速度拟合退回 edge，不能把这两次失败归因于新增的一次拟合。几何 edge 的上升波动小，但出现 −21.14 kPa 的早期负读数。几何 affine 的早期负值最低 −11.17 kPa，原湿壁基准为 −6.43 kPa。不能由上升期统计判断首次冲击是否合理。

几何 affine 相对同支撑 independent，P1 原峰从 45.11 降到 20.64 kPa。相对原湿壁 independent，原峰和波动分别降低约 25.8% 和 31.2%，但仍远离实验中位数。0.4 s 前沿移动 965.41 mm，原湿壁为 956.26 mm，实验约 855.37 mm。相同的原散度诊断下，0.35–0.60 s 的投影后 RMS 从 0.193 升至 0.470 s⁻¹，最终 RMS 从 0.159 升至 0.309 s⁻¹。平均耗时从 40.61 到 41.54 ms/步，含审计及不同轨迹的求解迭代变化。

### 4.2　CPU 交叉检查

各列为 P1 完整窗口峰值，kPa。12.5 mm 为 1152 点，10 mm 为 1800 点。所有未加星结果到达 0.63 s。

| 粒距 / 步长上限 | 湿壁原 | 湿壁 edge | 湿壁 affine | 几何原 | 几何 edge | 几何 affine |
|---|---:|---:|---:|---:|---:|---:|
| 12.5 mm / 0.50 ms | 15.69 | 68.25 | 61.73 | 12.84 | 102.65 | 104.48 |
| 12.5 mm / 0.25 ms | 11.27 | —* | 128.78* | 13.45 | 32.78 | 66.27 |
| 10 mm / 0.50 ms | 22.77 | 55.88 | 15.09* | 18.68* | 21.05 | 11.22 |

半步长湿壁 edge 在 0.4310 s 因时间步塌缩停止，之前 ID 47 的近重合检查多次失败。湿壁 affine 在 0.6289 s 因 ID 382 局部拟合失败停止。10 mm 的湿壁 affine 与几何 independent 分别在 0.6214、0.6182 s 越顶。星号工况若包含 0.60 s 仍报告短于终止目标的完整测量窗口。主试验共 18/24 组到达 0.63 s。后端、粒距和时间步上限并非全部独立变化，不能由这张表报告空间收敛阶。

### 4.3　部分耦合是否足够

[仅用于测试的 CPU 副本](verification/joint_relax.py)在 build 目录组装 $S_\theta=(1-\theta)S_{old}+\theta S_A$。湿壁、压力系数和所有其余算法固定。该插值不再精确消去法向通量。未加入生产参数。表中为最大流速 m/s 与 P1 原峰 kPa。

| θ | 静水 20 s | 12.5 mm、0.50 ms | 12.5 mm、0.25 ms |
|---:|---:|---:|---:|
| 0 | 2.03×10⁻⁹ | 15.69 | 11.27 |
| 0.25 | 3.47×10⁻⁹ | 12.63 | 33.48 |
| 0.50 | 2.12×10⁻⁴ | 71.86 | — |
| 0.75 | 0.642 | 74.22 | 38.67 |
| 1 | 0.764 | 61.73 | 128.78* |

θ=0.50 半步长组在 0.5408 s 因 ID 190 局部拟合失败。θ=0.25 在较大时间步上有利，步长减半则较差，不能据此推荐通用混合比例。

## 5　判定与复算

**结论**　保留 independent 作默认。仿射修正解决了 edge 对刚体旋转的误判，几何支撑配对能消去观测到的直接湿干敏感性。仍未证明或实现全局相容、长时稳定的投影。下一步建议先在固定几何测量 $E G_f-B$ 和式 (7) 组合更新的增益，比较从相同边通量恢复中心速度的左逆与离散负伴随构造。只有同时通过无散仿射场、长时静水、扰动不放大和步长敏感性验证后，再评价溃坝。不建议根据单条冲击曲线推广参数。

主机 CTest 43/43，GPU 针对性 8/8，15 步 CUDA memcheck 零错误、零泄漏。压力预算、CLI 与单步矩阵校验通过。两个 A100 independent 组 probes.csv 和前轮相同配置逐字节一致。ParaView 读回六组共 150 帧。默认 `--wall-divergence independent`。另有 `edge` 和 `affine`。pressure.pvd 中 div_before 保持原诊断，新增 div_ppe 存放式 (2) 对应散度，压力未知行有效。operator_mask 的 128 位标记联合行，256 位标记仿射拟合退回 edge。steps.csv 的 joint_rows、joint_fallback 给出对应次数。原时间步诊断散度和约束不随 RHS 选项改动。

从仓库根目录在 Bash 运行，指定新输出路径。独立重放需要已有的 [P+A 压力档案](PRESSURE_REPLAY.md)。主机需要 NumPy、SciPy、Matplotlib，部分耦合副本使用本地 C++ 编译器。

```bash
cmake -S . -B build/mac -DLSMPS_CUDA=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/mac -j 4
root=results/repeat-joint
mkdir -p "$root"
build/mac/joint_bench cases poly > "$root/poly.csv"
build/mac/joint_bench cases growth > "$root/growth.csv"
tags="wet_independent wet_edge wet_affine support_independent support_edge support_affine"
exe=build/mac/lsmps_reference
bash verification/joint_runs.sh "$exe" "$root/static" hydrostatic .03125 .005 6.4 $tags
bash verification/joint_runs.sh "$exe" "$root/long" hydrostatic .03125 .005 20 $tags
bash verification/joint_runs.sh "$exe" "$root/coarse" dam_break .0125 .0005 .63 $tags
bash verification/joint_runs.sh "$exe" "$root/half" dam_break .0125 .00025 .63 $tags
bash verification/joint_runs.sh "$exe" "$root/mid" dam_break .01 .0005 .63 $tags
python3 verification/joint_relax.py "$root/relax"
python3 verification/joint_frozen.py results/pressure/coarse/dynamic "$root/frozen12"
# 以下在 CUDA 主机上，按远程指南构建并确认 GPU 1 空闲
out=$HOME/lsmps-results/repeat-joint
cmake --build build/cuda122 --target lsmps pressure_replay -j 4
CUDA_VISIBLE_DEVICES=1 bash verification/joint_runs.sh build/cuda122/lsmps "$out/arc" dam_break .005 .0004 .63 wet_independent wet_affine wet_edge support_independent support_affine support_edge
python3 verification/joint_frozen.py "$HOME/lsmps-results/series/0c24f04/pa/dynamic" "$out/frozen" --exe build/cuda122/pressure_replay --jobs 10
# 本地分析
./scripts/sync_results.sh repeat-joint/arc --fields
./scripts/sync_results.sh repeat-joint/frozen
python3 verification/wallop_compare.py "$root"/{static,long,coarse,half,mid,arc}
python3 verification/joint_report.py "$root" --gpu "$root/arc"
```

本次本地汇总位于 `results/joint`。回传的 A100 轨迹位于 `results/series/afe7547/arc`，5 mm 固定轨迹的 CPU 重放在 `results/series/afe7547/frozen`。配置、停止原因、覆盖率、短窗和完整窗口分别记录，原始时序与汇总图按项目惯例不提交 Git。
