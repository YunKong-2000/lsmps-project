# 多步求解与回归指南

[运行入口](README.md) · [开发进度](PROGRESS.md) · [数值设计](DESIGN.md)

## 运行

下例在 Mac 项目根目录使用主机参考程序。在服务器上将 exe 改成 build/cuda122/lsmps，按 [README](README.md) 设置单卡与库路径。使用不同的输出批次名，避免覆盖已有结果。

```bash
exe=build/mac/lsmps_reference
"$exe" --case hydrostatic --dp .03125 --dt-max .005 --end 6.4 --output results/hydro
"$exe" --case rotating_square --dp .02 --dt-max .002 --end 3 --field-period .05 --output results/square
"$exe" --case dam_break --dp .0125 --dt-max .001 --end 1.5 --field-period .025 --output results/dam
"$exe" --case channel --dp .002 --dt-max .015 --end 22 --output results/pipe
"$exe" --case standing_wave --dp .025 --dt-max .004 --end 13 --output results/wave
"$exe" --case sloshing --dp .025 --dt-max .004 --end 15 --output results/slosh
```

以上是本轮使用的**小规模验证参数**。JSON 内的默认粒距和步长可不同。每次运行用单一粒距，不能把一组回归结果外推到所有配置。

| 参数 | 行为 |
|---|---|
| `--dynamic` | 启用动态判面和时间循环，未指定终点时用 JSON 的 end_s |
| `--steps N` | 最多接受 N 个物理步，N>1 自动启用动态模式。与终点并用时取先到者 |
| `--end T` | 覆盖物理终点并启用动态模式。最后一步截短 |
| `--dt-max DT` | 时间步上限，还受速度、黏性、加速度和上步增长率限制 |
| `--shift off`、`zoned`、`regular` 或 `tensor` | 关闭、分区移位、分区加近距排斥、在 regular 上增加近壁张量项。方块与溃坝默认 regular |
| `--wall-shift locked`、`unilateral`、`guarded` 或 `clearance` | 近壁法向锁定、单侧投影、单侧投影加覆盖保护、保留半粒距并允许回填。默认 locked |
| `--tensor-gain G` | 仅用于 tensor，范围 0 至 0.2，默认 0.02。建议同时查看[小增益对照](TENSOR_SHIFT.md)，新选项仅适用于有壁且启用移位的算例 |
| `--remap taylor`、`none`、`momentum`、`kinetic` 或 `mechanical` | 默认一阶 Taylor，另有仅移动位置、只保线动量、保线动量和角动量并匹配动能或机械能 |
| `--shift-time T` | 以秒为单位，将限幅后的移位乘 min(1,dt/T)。省略时按步执行 |
| `--adjoint-iters K` | 实验性等质量负伴随压力步，K 为 1–5000 的整数。仅用于静水和溃坝的原湿壁与独立散度。不使用原 PPE 求解，后续 compatible 校正仍可单独开关。允许诊断性未收敛步，须核对 pressure_converged。见[投影稳定性](PROJECTION_SPECTRUM.md) |
| `--wall-divergence independent`、`edge` 或 `affine` | 同一近壁拉普拉斯行上的独立散度、连线积分与仿射修正。默认 independent。联合方案只修改 PPE 源项的散度。div_before 继续记录原诊断，div_ppe 记录实际使用的散度。两种联合方案均未通过长时静水。见[对照](JOINT_WALL.md) |
| `--pressure-wall wet`、`support`、`radial` 或 `combined` | 单层固壁压力行。原湿壁集合、几何支撑、三列备用基、两项联合。默认 wet。限有壁无进出口的水槽，不与秩修复或其他局部算子试验同时使用。stencil_mode=4 为三列基。详见[算子对照](WALL_OPERATOR.md) |
| `--predict-shift` | 按相对法向速度补充预测压缩量，受原有壁面与表面约束 |
| `--adaptive-cap C` | 局部放宽移位上限，C 在基础限幅与 0.2 之间，随时间尺度缩放 |
| `--slide-shift` | 对 0.7h 内最近非飞溅流体邻居尝试有剩余额度的切向位移 |
| `--volume-shift V` | 强度在 (0,1] 的独立辅助泊松位移，不改物理 PPE。以上四项需启用移位且无开口，均默认关闭。见[试验报告](SHIFT_CONTROL.md) |
| `--freeze-surface-shift` | 冻结移位阶段的自由面点，不改变压力定压点 |
| `--shift-audit` | 在粒子场保存移位前的坐标和速度。新移位试验需启用移位且无开口，见[守恒报告](REMAP.md) |
| `--surface legacy` 或 `--surface verified` | 使用原 ARC 或再加较宽支撑复核。方块与溃坝默认 verified |
| `--surface count`、`cone`、`sector` 或 `disk` | 等邻居几何判面，采用邻点数、单向空锥、32 方向空扇区或切触空圆。见[参数试验](SURFACE.md) |
| `--surface-range R` | 上述四种模式的搜索距离除以粒距，默认 2.1，须大于 1 且不超过邻居表支撑范围。disk 按直径解释 |
| `--count-ratio B`、`--cone-angle A`、`--disk-run M` | 分别用于 count、cone 或 sector、disk。默认 0.8、55 度半角、2 个连续方向 |
| `--surface shibata` | Shibata 二维受光角筛选，`--surface-range` 默认 2.1。独立于虚拟压力边界 |
| `--light-radius`、`--light-bins`、`--light-gap`、`--light-angle` | 遮挡半径比、方向数、最小开口角与累计角阈值，默认 0.5、360、15°、60°。见[验证](SHIBATA.md) |
| `--accuracy` | 独立运行压力、梯度及拉普拉斯制造解测试，不要求算例名 |
| `--filter F` | 0 至 1 的速度正则化系数，0 关闭。溃坝或 compatible 只允许 0。此选项启用动态模式 |
| `--field-period T` | 每次越过下一个输出时刻时写当前接受态，不改变物理步长。取正值，JSON 中 0 表示只写首尾 |
| `--dynamic --steps 1` | 显式测试动态判面首步。静水、方块仅用 `--steps 1` 仍调用 M2 的已知标签路径 |
| `--dump-ppe` | 只支持 M2，便于对照原始矩阵。多步模式拒绝此参数 |
| `--check` | 只打印摘要和执行检查，不落盘。完整时序回归不要加此选项 |

新增模式、保护计数与定量误差见[算法对照报告](VALIDATION.md)。impact_limiter 可在 spatial 中显式开启或关闭，默认仅溃坝开启。开启时影响表面梯度阶数与壁迹限制，勿将两种模式的结果视为同一离散。

## 溃坝诊断

`--pressure-capture-from T` 从指定的正时间起保存每个接受步的全场预测与校正状态至 pressure_steps.bin，仅用于有输出目录且指定 `--shift-audit` 的溃坝。按[压力诊断指南](PRESSURE_REPLAY.md)设置固定的 P+A 研究组和重放工具。使用 `--fields` 回传该文件，5 mm 记录约 1.36 GB。

使用 `--impact-audit` 为每个接受步保存角区预测粒子的 corner.csv。需要输出目录。该参数只记录数据，旧版区域复核与补湿壁开关已退役。旧数据分析及逐步 ParaView 导出见[历史实验](CORNER.md)。

详细命令、重放和结果见[投影试验](PROJECTION.md)。[原始追踪](IMPACT.md)中的旧版参数仅用于历史复现。

- 多步溃坝默认 `--projection compatible`，静水可显式启用。原 PPE 与压力梯度之后做 [CR 速度校正](src/compatible.hpp)。`--projection-iters 16` 限定迭代预算，`--wall-weight .25` 控制法向行权重，`--interior-only` 去掉表面散度约束。允许未达到严格容差的有限次校正，检查真实残差与动能。
- `--projection standard` 保留原压力投影，溃坝可再加 `--pair-viscosity 1.1`。单独传入非零配对系数会选择 standard。禁止配对耗散与 compatible 混用。体积反馈与压力过渡已停用，`--volume-gain` 和 `--reentry` 只接受字面量 0。
- `steps.csv` 中 `pressure_div_rms`、`repair_div_rms`、`div_after_rms` 分别是压力步后、约束校正后、物理限位后的内点散度。三者均在移位前以预测邻域测量。线性约束范数另列为 `linear_before` 和 `linear_after`。逐步查看 `repair_iters`、`repair_converged`、`repair_skipped`、`repair_max_dv` 和 `repair_delta_E`。

## 实现与适用范围

1. [投影流程](src/engine.hpp) 在旧点云计算显式黏性，对预测位置建邻域，预测速度沿壁面法向提供通量。使用单卡 FP64 运算组装压力系统。复用 cuBLAS 和 cuSPARSE 句柄，每步更新 CSR 和矩阵描述符。按粒子 ID 延续上一步压力作为初猜，新粒子用近邻压力。
2. [自由面](src/dynamic.hpp) 的 ARC 路径用半径 0.95ℓ、0.85ℓ 和 32 个角方向，遮挡实体壁段。危险行结合偏置、系数抵消、半角旋转复核和上步标签。五种新判据按坐标统一处理邻点，独立于物理边界条件使用的 1.15ℓ 湿壁阈值。完全充满的通道走独立开口条件。冲击区没有气相或自适应接触线模型。
3. 先尝试扩邻域。定压表层二次模板失败时用一次压力梯度，近共线飞滴可退化为无压力加速度。高增益表层会退回一次基，并按需要对病态方向正则化。冲击稳定化开启时表层统一使用一次压力梯度。非表层若扩域后仍高度偏置但能形成一阶梯度，保留未知量，改用正权图拉普拉斯并补偿壁法向一阶矩。它仅保持径向二次量的归一化，不能假设全域二次一致。没有可用支撑时拒步。表面点降阶时散度诊断值可为零，统计只采用压力未知点。
4. 预测速度作局部带常数项的二次重采样，默认系数为通道、溃坝和 compatible 为 0，其他普通工况为 0.08。冲击稳定化开启时额外将重采样修正的 35% 分给邻居均值差，并限制墙迹不超出含静止壁速的邻域速度范围。这些是当前经验稳定化参数，可能带来耗散。压力保留负值。对无黏、自由滑移的平静水槽和驻波，位置先用旧速度漂移，再以压力更新速度，减少长时振幅衰减。其他工况用校正速度推进。
5. 单层固壁由轴对齐的有限段覆盖。预测和校正位置分别检查边界，以 0.05ℓ 为数值安全距离。校正点受限后重算速度，另记人工冲量。当前不支持任意旋转、曲面或非凸障碍物。溃坝瞬时撤门，顶端开放。受迫晃荡采用水平平移的槽坐标系。
6. 开启移位后，物理推进结束再建邻域。按内部、次表面、外层、墙角和开口限制移位，并用速度梯度修正采样值。相邻点若可能过近，先检查双方候选和单方移动情形。未实现 VCPS 体积反馈。无表面张力或自由面曲线拟合。
7. [时间循环](src/evolve.hpp) 在接受前只更新候选。发生可恢复的几何、线性或运动异常时减半步长，默认最多四次重试。能量或速度异常保护和最小步长防止算例停在单个时刻反复缩步。拒步不提交粒子增删、压力初值、标签或开口余量。
8. 通道只支持直的完全湿润入口和单向出口。入口按槽积分抛物线通量并保留余量，实际越过出口后按稳定 ID 删除。距出口一粒距内用上游点向出口定压做线性延拓。压降指标来自相对出口的线性斜率，速度与 Poiseuille 解析剖面对比。该算例从充分发展状态启动，不能检验突然开阀、回流或自由面交叉开口。

## ParaView 动画

动态算例在 `dynamic/` 里自动生成两个相对路径的 PVD 索引。用 **File → Open** 选择一个索引，点 **Apply**，表示方式选 **Points**，再点播放。必要时调大 Point Size 并打开 Render Points As Spheres。壁面可同时打开 `walls.vtp`。有进出口的算例中，kind 的 0、1、2 分别表示固壁、入口、出口。

- `particles.pvd` 显示已接受步的位置、速度矢量 velocity、速度大小 speed（m/s）、分量 u、v、稳定 id、面积权重 area 和最近的 surface 标签。含初态 0 秒。
- `pressure.pvd` 显示预测位置上的表压 p_pa（Pa）、surface、risk、arc_mask、bias、lap_ratio、div_before、div_pressure、div_repair、div_corrected 以及约束速度增量 repair_du、repair_dv。不伪造 t=0 的压力。开口增删时按稳定 id 对齐，不可直接按行拼接两个文件。
- 指定正的 `--field-period` 时，保存每次跨过输出时刻后的接受步，PVD 记录实际时间。另含末步，压力还含首次投影。若有效周期为 0，只有首尾粒子帧与末步压力。移动文件时请保留索引和它引用的所有数据目录。
- 在 Mac 上运行下例生成预设和 PNG。每个预设使用单独的 pvpython 进程，避免显示状态串扰。用 **File → Load State** 读取相应 PVSM。预设引用本地绝对路径，搬动文件后可以重新生成。仅查看 PVD 不需要运行 Python。

```bash
pv=/Applications/ParaView-6.0.0.app/Contents/bin/pvpython
"$pv" scripts/pv_view.py results/dam/dynamic --scene particles --time 0.615
"$pv" scripts/pv_view.py results/dam/dynamic --scene pressure --time 0.45
"$pv" scripts/pv_view.py results/dam/dynamic --scene surface --time 0.60
```

## 输出与判读

输出根目录为 `--output`、远端 `LSMPS_OUTPUT_DIR` 或本地自动批次，以下文件位于其 `dynamic/` 子目录。

| 文件 | 内容 |
|---|---|
| summary.json、config.json、environment.json | 接受步、终点、求解器真残差统计对应的运行配置、设备、物理监控。area_m2 是初始权重和，dt_s 是启动步长。实际步长在 steps.csv |
| steps.csv | 每步风险、标签变化、降阶、迭代、PPE 真残差和容差、散度、能量、角动量、最小壁距、移位上限、进出账和耗时。front_m 为近底最远点，可能含飞滴 |
| probes.csv | 波高、截面速度、测压。wall_Pa 为液体侧加权线性距离拟合的截距，标记为 1 才有支撑。wall_flux_Pa 为通量外推原始对照，部分湿润时可能偏大。wet=0 的占位零值不应算成有效压力 |
| pressure.csv | 最后一次投影的稳定 ID、预测位置、压力、ARC 掩码、风险和散度。若有开口增删，点数与最终 VTP 可不同 |
| initial.vtp、fields/step_*.vtp、final.vtp | ParaView 可打开的粒子位置、速度、ID、面积权重和表面标记。标记来自本步压力投影，输出坐标则含移位 |
| attempts.csv、failed_step.json、last_accepted.vtp、failure.json | 拒步明细。耗尽重试保存最近接受态，退出码非零，不写成功摘要 |

`contacts` 为粒子被校正的累计次数，同一粒子可重复计数。`total_contact_impulse` 是各次修正冲量**模之和**，不能作为真实压力冲量。时间精度、体积和载荷仍须分开验证。动态实现的邻域、算子、压力、判面和移位在 CUDA 目标使用 GPU。当前主机负责步长、开口提交与统计，各步仍有主机往返和显存分配，未完成全驻留性能优化。

## 复现与加密

```bash
python3 verification/step_contract.py build/mac/lsmps_reference
python3 verification/series.py results/verify1 --exe build/mac/lsmps_reference
python3 verification/series.py results/wave-fine --exe build/mac/lsmps_reference --case standing_wave --refine 2
python3 verification/series.py results/wave-halfdt --exe build/mac/lsmps_reference --case standing_wave --time-refine 2
```

[series.py](verification/series.py) 需要 NumPy 和 SciPy。省略 `--exe` 可核验已同步的批次。脚本检查时刻、真实残差、壁距、粒子收支和稳定 ID，并生成 `metrics.csv`。面积是保留外接圆半径不超过 1.5ℓ 或 2ℓ 的 Delaunay 三角形面积之和，相对初始同口径值计算。它遗漏薄片、孤立飞滴和半粒边缘，不能直接当成物理质量误差。

驻波以 x=0.1 m 的首十个峰测周期，比较第十峰和首个输出时刻的振幅。溃坝和晃荡暂时只检查运行完整性及测点可用性，尚未进行实验逐时程匹配。强冲击下临界判面接近阈值，CPU 与 GPU 长时轨迹可分离，应比统计量及不同分辨率结果。
