# Houston2013 双模态 Token Cropr

根据 Bergner 等人 [Token Cropr，CVPR 2025](https://arxiv.org/abs/2412.00965) 第 3 节的分类方法独立实现。可对照[原作者仓库](https://github.com/benbergner/cropr)。本项目使用小型 ViT 从头训练，针对中心像素分类调整了输入、中心位置保留和输出头。未加载原作者权重，未加入特征归因或误剪恢复。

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
