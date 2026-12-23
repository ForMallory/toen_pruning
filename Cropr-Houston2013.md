# Cropr 迁移到 Houston2013

将 Bergner 等人的 Token Cropr 适配到 Houston2013，在 Kaggle 上训练并逐轮评估分类结果。

## 已确定的范围

- 在当前项目目录准备代码，由用户上传 GitHub 后在 Kaggle 运行。
- 从 Kaggle 的 `/kaggle/input` 读取已挂载的 Houston2013 数据。
- 每轮训练结束后，在完整测试集上输出 OA、AA、Cohen’s Kappa 和测试 loss。训练 loss 单独标注。

- 使用 HSI 与 LiDAR 双分支提取特征，融合后执行 Cropr 剪枝，每轮写入 CSV。
- 使用 TRLabel 和 TSLabel 的固定划分。具体运行方式见 [README](README.md)。

## 验证

本地真实数据已完成两轮 GPU 训练与测试，记录见 [sample_metrics.csv](sample_metrics.csv)。Kaggle 挂载目录的文件名仍需与本地格式匹配。

## 暂缓

特征归因和误剪恢复留到基线实验之后。
