# Houston2013 双模态 Token Cropr

根据 Bergner 等人 [Token Cropr，CVPR 2025](https://arxiv.org/abs/2412.00965) 第 3 节的分类方法独立实现。可对照[原作者仓库](https://github.com/benbergner/cropr)。本项目使用小型 ViT 从头训练，针对中心像素分类调整了输入、中心位置保留和输出头。未加载原作者权重，未加入特征归因或误剪恢复。

## 新增独立入口：稀疏标注语义分割

在 Kaggle 挂载原数据并进入项目根目录后单独执行，无需先跑分类或消融实验。

```python
!python train_segmentation.py --device cuda --epochs 50 --warmup 25 --batch-size 4 --seed 42
```

本地示例为 `python train_segmentation.py --data ../Houston2013 --epochs 15 --warmup 5`。
输出在 /kaggle/working/segmentation/时间戳/ 或本地 runs/segmentation/时间戳/。显存紧张可把 --batch-size 改为 2。--remove 是每次剪掉的数量，默认每次删 192 个。--remove 0 关闭四个路由与辅助头，作为完整网格对照。--warmup 按轮数从每次移除 1 个线性增加到目标值，设为 1 可直接用目标值。

### 模型与原论文的关系

依据 [Token Cropr](https://arxiv.org/abs/2412.00965) 第 3.1–3.5、4.2 节独立实现。保留多 Query、停止梯度、逐位置辅助头、推理阶段 Query 求和、逐层裁剪和 Last Layer Fusion。这里采用 HSI + LiDAR 双 CNN、6 层小型 Transformer、64 维、每像素一个 token 和稀疏监督，从头训练。原论文 ADE20K 实验使用不同的预训练骨干和分辨率。没有特征归因或选择性恢复。

- 32×32 输入经融合得到 1,024 个位置。第 1 至 4 块后各有一个 Cropr。训练时每层使用 1,024 个查询，按查询维度汇总原始点积分数做 Top-K。缩放及 softmax 只用于辅助聚合，辅助损失不向主干反传。推理时先把查询相加，跳过辅助聚合及分类头。
- 目标序列长度为 1,024 → 832 → 640 → 448 → 256。第 5 块处理 256 个 token，LLF 按原位置放回 768 个暂存特征，第 6 块以完整 1,024 个位置进行自注意力。线性头输出 15×32×32。75% 表示暂时跳过部分中间层的 token 比例，不能解释为总算力下降 75%。
- 输入按固定不重叠网格切分，右侧和下方镜像填充，填充标签忽略。训练时同步翻转图像和训练掩码。仅 TRLabel 的 2,832 个位置用于归一化统计与监督。无标注位置仍提供图像上下文。训练和测试可共享同一图块，属于同场景稀疏监督，不能视为跨区域独立泛化测试。
- 每轮评估只统计 TSLabel 的 12,197 个位置，OA、AA、mIoU 为百分数，Kappa 为原值。mIoU 由整套测试标签的混淆矩阵计算。训练 loss 为主头交叉熵加四个辅助交叉熵的均值，测试 loss 只有主头。按有效像素数加权。固定轮数训练，使用末轮权重，测试分数不参与选轮。

### 查看结果

metrics.csv 逐轮记录，class_iou.csv 和 confusion_matrix.csv 记录末轮详细指标，last.pt 保存权重。prediction.npy 为原尺寸 1–15 类别编号。prediction.png 为全图模型预测，未标注区域没有真值保障。test_labels.png 和 prediction_test_only.png 使用相同测试掩码和 palette.csv 配色，暗色背景为忽略区。pruning_stage.npy 和 pruning_stage.png 表示 token 首次被剪掉的阶段，0 绿色表示始终保留，1–4 依次为黄、橙、红、紫。所有阶段最终都参与 LLF。

```python
from pathlib import Path
from IPython.display import Image, display
import pandas as pd
run = sorted(Path("/kaggle/working/segmentation").glob("*/prediction.png"))[-1].parent
display(pd.read_csv(run / "metrics.csv").tail())
for name in ["test_labels.png", "prediction_test_only.png", "prediction.png", "pruning_stage.png"]:
    print(name)
    display(Image(filename=str(run / name), width=1100))
```

运行 `python -m unittest -v test_baseline test_segmentation` 检查分类兼容性、掩码、查询合并、LLF 位置与梯度。

## 原有分类与消融的三种运行方式

在 Kaggle 挂载 Houston2013 并进入仓库根目录。下列命令独立运行，选择其中一条即可。

```python
# 原始训练划分，六组正则化消融实验（推荐）
!python ablation.py --mode regularized --device cuda --epochs 100 --patience 15 --seed 42

# 保留原来的随机 80% 训练集模式，不写 --mode 也会运行此模式
!python ablation.py --mode random80 --device cuda --epochs 50 --seed 42

# 单独训练原始 baseline
!python train.py --device cuda --epochs 100 --seed 42
```

两种消融模式都可追加 --experiment A3 只运行一组。默认输出路径为 /kaggle/working/ablations/时间戳/，每组有独立子目录。summary.csv 的 mode 列区分实验模式。

### regularized 模式

- 保留 TSLabel 全部 12,197 个测试中心。仅从 TRLabel 中分层选取约 15% 验证中心。按类别尝试各个中心及其同类近邻形成的空间区域，优先选择额外排除训练中心较少的区域，平局按种子打乱。训练中心与验证中心的切比雪夫距离至少为 11，避免两个 11 × 11 窗口共享像素。只约束训练和验证，原始测试窗口仍可能与其他窗口交叠。
- 本地数据与种子 42 下，训练 2,144、验证 425、缓冲带 263。缓冲带不用于训练或验证。split.csv 保存坐标，六组共用。第 3 类剩余训练中心较少，解读结果时应结合混淆矩阵。全部模态的标准化参数只从实际训练中心计算。
- 训练集同步随机翻转与 90° 旋转。Transformer dropout 0.2，AdamW 初始学习率 0.0003，权重衰减 0.05，训练主头和辅助头标签平滑 0.1。A0 没有辅助头。
- 每组仅训练一次。验证主头交叉熵越低越好，完全相同时选验证 OA 较高的轮次，再同分保留较早轮次。连续 15 轮无改善即早停，最多训练 --epochs 轮。测试指标仅用于记录，不参与选轮。每轮更新 last.pt，验证改善时保存 best.pt。
- metrics.csv 的 train_loss 是优化目标。train_ce、val_loss、test_loss 均为评估模式、无增强、无平滑的主头交叉熵。OA、AA、kappa 对应测试集。history.png 对比三组交叉熵和 OA，标记最佳轮次和停止轮次。
- 结束后重载 best.pt 生成 predictions.csv、confusion_matrix.csv、comparisons/ 及性能统计。summary.csv 记录 best_epoch、epochs_run、early_stopped 和最佳模型的测试指标。全套实验还会生成相对 A0 的 vs_A0.csv。不同模式的测试划分不同，成绩不可直接横比。

## 随机 80% 训练集的六组剪枝率消融实验

在 Kaggle 挂载数据、切换至仓库目录后，选择下方命令之一。原始 train.py 仍可独立运行，使用 A3 的模型结构和原始固定划分。消融实验使用下述 80/20 新划分，无需先运行 train.py。

### 数据划分与最佳轮次

合并 TRLabel 和 TSLabel 中的非背景标注，按类别分层随机划分训练集 80%（12,023 个中心）与测试集 20%（3,006 个中心）。六组共用 split.csv 中的坐标和类别，默认种子 42。训练和测试中心互斥，相邻 11 × 11 窗口可能共享大量像素。此结果不宜直接与原始固定划分的成绩比较。

每组运行两个阶段，各跑满 --epochs 指定的轮数。例如 --epochs 50 表示先选轮 50 轮，再正式训练 50 轮。

1. 在训练集内再分出 1,202 个验证中心，用 10,821 个中心训练。以验证 OA 最高的轮次为 best_epoch，同分选验证 loss 更低的轮次，再同分选更早的轮次。验证日志见 selection/metrics.csv。
2. 重置模型，用完整的 12,023 个中心训练。每轮记录测试指标，测试集不参与选轮。两个阶段各自用本阶段训练中心拟合归一化参数。best.pt 保存正式训练到选定轮次的权重，last.pt 保存最后一轮权重。选定轮次不会保证测试 OA 最高。

```python
# 依次训练六组，每组独立训练 100 轮
!python ablation.py --device cuda --epochs 100 --batch-size 64 --seed 42

# 只运行无剪枝对照，可替换为 A1 到 A5
!python ablation.py --experiment A0 --device cuda --epochs 100
```

| 编号 | 输入 → 第一阶段 → 第二阶段 | 累计删除比例 |
|---|---|---:|
| A0 | 121 → 121 → 121 | 0% |
| A1 | 121 → 101 → 81 | 33.06% |
| A2 | 121 → 91 → 61 | 49.59% |
| A3 | 121 → 81 → 41 | 66.12% |
| A4 | 121 → 71 → 21 | 82.64% |
| A5 | 121 → 61 → 11 | 90.91% |

六组使用同一数据划分，每组重置随机种子、共享层初始权重、优化器和学习率调度。A0 完全移除路由器和辅助损失，图中三列均为完整窗口。A1–A5 使用相同辅助训练机制。A0 与剪枝组的训练损失构成不同，比较时使用测试指标。

消融结果默认保存在 /kaggle/working/ablations/时间戳/，本地为 ablations/时间戳/。可用 --output 更改父目录。

- summary.csv 每完成一组追加一行，包含 best_epoch、选轮阶段的 val_OA 和 val_loss、正式训练选定轮次的测试指标与性能统计。curves.png 展示 OA、AA、计算量和吞吐量。可用 `python plot_results.py 路径/summary.csv` 重新绘制。
- 每组子目录下的 metrics.csv 保存完整正式训练记录。confusion_matrix.csv、comparisons/、predictions.csv 和性能测量都对应 best.pt。坐标从 0 开始，类别从 1 开始。
- 全套运行时 A1–A5 子目录另有 vs_A0.csv。only_A0_correct 表示 A0 正确而该组错误。各组分别训练，预测差异只能用于筛选候选样本，不能单凭这一点断定某个 token 被误剪。单组运行时不跨目录匹配 A0。
- MFLOPs 按单个窗口估算卷积、线性投影、注意力矩阵乘法和查询打分，每次乘加算两次浮点运算。忽略归一化、激活、排序、索引及内存访问。
- 在同一设备上预热 10 批，重复 5 轮、每轮 20 批，取每批平均耗时的中位数。仅测前向推理，输入已在设备上。batch_ms 为整批毫秒数，samples_per_s 为每秒样本数。peak_gpu_MiB 为推理期间 PyTorch 分配显存峰值，含模型与输入，CPU 留空。

## Kaggle 运行

1. 把项目根目录中的文件上传至 GitHub，保留文件名。数据无需上传 GitHub。
2. Kaggle Notebook 打开 GPU，挂载 Houston2013。如果从 GitHub 克隆，打开 Internet。把下面的地址换成自己的仓库地址。

```python
!git clone https://github.com/ForMallory/toen_pruning.git /kaggle/working/houston-cropr
%cd /kaggle/working/houston-cropr
!python train.py --device cuda --epochs 2
```

如果代码已作为 Kaggle Input 挂载，直接用 %cd 切换到 train.py 所在目录。Kaggle 已有 PyTorch、NumPy 和 SciPy 时无需安装依赖。两轮运行正常后，在同一目录开始独立的正式训练。

```python
!python train.py --device cuda --epochs 100 --batch-size 64 --seed 42
```

脚本会在 /kaggle/input 下递归寻找包含以下四个文件的唯一目录，忽略文件名大小写。若有多套数据，用 --data 指定其中一个目录。默认使用 SciPy，未安装时可读取本地这组单数组 MATLAB v5 文件。不支持 HDF5 格式的 MAT v7.3。

| 文件 | 本地数组形状 | 用途 |
| --- | --- | --- |
| HSI.mat | 349 × 1905 × 144 | 高光谱 |
| LiDAR.mat | 349 × 1905 | 高程 |
| TRLabel.mat | 349 × 1905 | 2832 个训练中心 |
| TSLabel.mat | 349 × 1905 | 12197 个测试中心 |

标签 0 为背景，1 到 15 为地物类别。gt.mat 不参与划分。检查两组中心无交集，按训练中心计算每个通道的均值和标准差。边界采用镜像填充。相邻样本的窗口可能共享上下文像素。训练时同步随机水平、垂直翻转两种模态。

## 模型与实验

- 每个样本取 11 × 11 邻域，双分支 CNN 各输出 32 通道，按位置拼接，经 1 × 1 卷积融合并加位置编码。
- 4 个 Transformer 块，维度 64，4 个注意力头。前两块后分别保留 81 和 41 个 token，包含始终保留的中心像素。可以用 --keeps 81 41 调整。
- 每个 Cropr 用单个可学习查询与停止梯度的特征做点积。训练时按缩放后的分数做 softmax 加权聚合，再经过残差 MLP 和辅助头。主路径从原特征选取 token，允许分类损失反传。推理跳过辅助头。
- 训练 loss 为中心分类交叉熵加两个辅助交叉熵的均值。AdamW 初始学习率 0.0005，余弦退火。测试 loss 仅为主头交叉熵，按样本数求均值。

## 剪枝对比图

最后一轮测试结束后，脚本会在本次输出目录的 comparisons 文件夹生成 class_01.png 到 class_15.png。每类按测试集行列顺序取中间一个样本。坐标从 0 开始，类别编号从 1 开始。

左、中、右分别显示原始窗口和两次剪枝后的保留位置。上行为 HSI 第 60、40、20 波段合成图，下行为 LiDAR 灰度图，使用各自窗口的 2% 至 98% 分位拉伸，三列共用同一显示范围。灰蓝色表示被移除的 token，绿色框为中心像素。两种模态融合后统一剪枝，图中展示的是空间位置掩码，不能据此判断分类精度变化。

Kaggle 中可在训练后新建单元格显示最近一次结果。修改文件名末尾的类别编号即可切换样本。

```python
from pathlib import Path
from IPython.display import Image, display

run = sorted(Path("/kaggle/working/cropr").glob("*/comparisons"))[-1]
display(Image(filename=str(run / "class_08.png")))
```

## 输出与复核

每次启动创建独立目录 /kaggle/working/cropr/时间戳/，本地默认 runs/时间戳/。可用 --output 修改父目录。

- metrics.csv 每轮写入并刷新。OA 为总体准确率，AA 为 15 个类别召回率的算术平均，两者单位均为百分数。Kappa 为未乘 100 的 Cohen’s Kappa。每轮用完整测试集计算。
- config.json 保存启动参数。last.pt 每轮更新，保存当轮模型参数、轮次和配置。测试指标仅用于报告，未按测试集挑选最佳轮次。
- confusion_matrix.csv 为最后一轮的 15 × 15 计数矩阵，行为真实类别，列为预测类别，顺序均为 1 到 15。
- sample_metrics.csv 是本地 GPU 两轮运行记录。余弦退火周期随总轮数改变，100 轮实验与两轮测试的学习率轨迹不同。

运行单元测试及本地两轮检查可使用以下命令。

```bash
python -m unittest -v test_baseline
python train.py --data ../Houston2013 --epochs 2
```
