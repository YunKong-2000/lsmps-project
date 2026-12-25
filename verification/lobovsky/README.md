# 300 mm 干床溃坝测量基准

数据来自 Lobovský、Botia-Vera、Castellana、Mas-Soler 和 Souto-Iglesias 的 [Experimental investigation of dynamic pressure loads during dam break](https://doi.org/10.1016/j.jfluidstructs.2014.03.009)。图号和坐标校准均采用 [arXiv 1308.0115 的 PDF](https://arxiv.org/pdf/1308.0115)，没有把不同版本的图线拼接起来。作者的原始数据站点在本次核对时无法解析。这里保存的是图线的数值化近似和表格里的实验统计值，不能替代原始采样文件。

- 第 7 页图 3、§2.5 定义测点。程序采用水库左端为 x=0、流向为正，闸门湿侧在 x=0.600 m。槽长 1.610 m、高 0.600 m，水柱高 H=0.300 m。实验自闸门开始运动计时，移除时长中位数为 0.069 s。程序瞬时撤门，未通过移动时间轴拟合。实验有三维侧壁和空气影响。程序为二维单相。
- kinematics.csv 的 gate_distance_m 来自第 18 页图 12 左图红色 ETSIN 0.3 m 曲线。横轴为无量纲时间 0–3，纵轴为前沿相对闸门的位移除以 H，范围 0–4。至 0.45 s 后留空。H1–H4 来自第 22 页图 16 的四条蓝色 ETSIN 曲线，横轴范围 0–14，纵轴为水位除以 H。测点 x 分别为 0.300、0.865、1.114 和 1.3625 m。每 10 ms 插值。储存位数用于数值复算，原文前沿读数精度约为 2.1 mm。
- typical.csv 取第 24 页图 17 上图的一次典型试验。黑、蓝、红、品红分别为距底 3、15、30、80 mm 的壁面中线测头。剔除偏心的绿色 2L。横轴以刻度 2 和 7 标定，纵轴以 0 和 3 标定，压力乘 ρgH。PDF 路径横坐标量化导致的重复点先按时间合并取平均。每 1 ms 插值至 0.30–1.20 s，峰值附近有图线简化和插值误差，不将该文件当成原实验的 20 kHz 记录。
- peaks.csv 来自第 23 页表 2，原单位 mbar，乘 100 转为 Pa，给出 100 次试验各传感器的峰值中位数和 2.5%、97.5% 分位数。它们不是逐时刻压力的分位带。P4 最大值可能出现在回落阶段，短窗首峰不与它作同义比较。
- 时间统一由无量纲时间乘 sqrt(H/g) 转换，g=9.81 m/s²，ρ=1000 kg/m³。未使用数值模拟结果标定测量曲线。不确定性还包括闸门运动、重复试验散布与图线读数误差。

## 复算

从仓库根目录执行。常规验收只需 CSV、NumPy 和 SciPy。复核图线才需要 pdfplumber 0.11.9 与原始 PDF。extract.py 检查 SHA-256、路径颜色和末端距离。若 arXiv 文件更新，先复核图与路径再重新校准。peaks.csv 是人工核对的四行数据。

```bash
python3 verification/lobovsky/extract.py build/bench/lobo.pdf
python3 verification/dam_reference.py results/bench.csv results/series/1846ebb/check15/dynamic
```
