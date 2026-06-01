import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from models import GAT
from utils.visualize import plot_training_history, visualize_attention, visualize_embeddings


def train(model, data, optimizer):
    """
    执行一个训练 epoch

    返回:
        loss (float): 当前训练损失
    """
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def test(model, data):
    """
    评估模型在训练集、验证集、测试集上的准确率

    返回:
        [train_acc, val_acc, test_acc]
    """
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

    accs = []
    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        correct = pred[mask].eq(data.y[mask]).sum().item()
        total = mask.sum().item()
        acc = correct / total
        accs.append(acc)
    return accs


def main():
    # ==================== 1. 加载 Cora 数据集 ====================
    dataset = Planetoid(root="./data", name="Cora")
    data = dataset[0]

    print("=" * 50)
    print("Cora 数据集信息:")
    print(f"  节点数: {data.num_nodes}")
    print(f"  边数: {data.num_edges}")
    print(f"  特征维度: {dataset.num_features}")
    print(f"  类别数: {dataset.num_classes}")
    print(f"  训练集: {data.train_mask.sum().item()} 个节点")
    print(f"  验证集: {data.val_mask.sum().item()} 个节点")
    print(f"  测试集: {data.test_mask.sum().item()} 个节点")
    print("=" * 50)

    # ==================== 2. 设备与模型 ====================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model = GAT(
        in_channels=dataset.num_features,
        hidden_channels=8,
        out_channels=dataset.num_classes,
        heads=8,
        dropout=0.6
    ).to(device)

    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)

    # ==================== 3. 训练循环 ====================
    best_val_acc = 0
    best_test_acc = 0
    best_model_state = None
    patience = 20
    patience_counter = 0
    history = {"train": [], "val": [], "test": [], "loss": []}

    print("\n开始训练...")
    for epoch in range(1, 201):
        loss = train(model, data, optimizer)
        train_acc, val_acc, test_acc = test(model, data)

        history["train"].append(train_acc)
        history["val"].append(val_acc)
        history["test"].append(test_acc)
        history["loss"].append(loss)

        # 早停与模型保存
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if epoch % 20 == 0:
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
                  f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | Test: {test_acc:.4f}")

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print(f"\n最佳验证准确率: {best_val_acc:.4f}")
    print(f"对应测试准确率: {best_test_acc:.4f}")

    # ==================== 4. 可视化 ====================
    plot_training_history(history)
    visualize_attention(model, data)
    visualize_embeddings(model, data, dataset)

    print("\n✅ GAT on Cora 完整实验结束！")


if __name__ == "__main__":
    main()
