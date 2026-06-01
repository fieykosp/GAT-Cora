# GAT 图注意力网络实战

基于 PyTorch Geometric 的 Graph Attention Network (GAT) 完整实现，
配套 [《图注意力网络（GAT）深度实战》](https://github.com/yourname/gat-cora-tutorial) 文章使用。

包含：
- 基于 PyG 的 GAT 节点分类模型
- 从零手写的 `GATConvManual` 层（原理级实现）
- Cora 数据集自动下载与训练
- 注意力权重可视化与 t-SNE 嵌入分析
- 早停（Early Stopping）与最佳模型保存

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 训练并可视化（自动下载 Cora 数据集）
python train.py
```

## 项目结构

```
gat-cora-tutorial/
├── models/
│   ├── __init__.py
│   ├── gat.py              # 基于 PyG 的 GAT 模型
│   └── gat_manual.py       # 手动实现的 GAT 层（源码级）
├── utils/
│   ├── __init__.py
│   └── visualize.py        # 训练曲线 / 注意力 / t-SNE 可视化
├── train.py                # 主训练脚本
├── requirements.txt        # 依赖列表
├── .gitignore             # Git 忽略规则
└── README.md              # 本文件
```

## 切换手动版 GAT 层

`models/gat.py` 默认使用 PyG 官方 `GATConv`（生产推荐）。
若想使用手写的 `GATConvManual` 彻底搞懂底层，只需修改 `models/gat.py`：

```python
# from torch_geometric.nn import GATConv
from models.gat_manual import GATConvManual as GATConv
```

其余代码完全兼容，无需任何修改。

## 环境要求

- Python 3.8+
- PyTorch 2.x
- PyTorch Geometric 2.x
- matplotlib, numpy, scikit-learn

## 参考

- Veličković, P., et al. "Graph Attention Networks." ICLR 2018.
- Kipf, T. N., & Welling, M. "Semi-Supervised Classification with Graph Convolutional Networks." ICLR 2017.
- PyTorch Geometric Docs: https://pytorch-geometric.readthedocs.io
