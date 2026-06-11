#!/usr/bin/env python3
"""
KDTree 向量检索投毒攻击实现
============================
核心思想:
    在特征空间中使用 KDTree 进行近邻域投毒
    选择特征空间中距离目标类别最近的样本进行投毒

攻击原理:
    1. 提取所有样本的特征
    2. 构建 KDTree
    3. 找到距离目标类别最近的样本
    4. 修改这些样本的标签

数学公式:
    distance = ||φ(x) - μ_target||₂
    D_poison = top-k({distance})

其中:
    - φ(x) 是样本的特征
    - μ_target 是目标类别的中心
    - distance 是距离
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime
from scipy.spatial import KDTree
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 模型定义
# ============================================================================

class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络"""
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return self.classifier(x)

    def get_features(self, x):
        """提取特征"""
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return x


# ============================================================================
# KDTree 投毒
# ============================================================================

def extract_features(model, dataset, device='cuda'):
    """提取所有样本的特征"""
    model.eval()
    features = []
    labels = []

    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for images, lbls in loader:
            images = images.to(device)
            feats = model.get_features(images)
            features.append(feats.cpu().numpy())
            labels.append(lbls.numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    return features, labels


def compute_class_center(features, labels, target_class):
    """计算目标类别的中心"""
    mask = labels == target_class
    class_features = features[mask]
    center = np.mean(class_features, axis=0)
    return center


def kdtree_poison_selection(features, labels, target_class, k=100):
    """
    使用 KDTree 选择投毒样本

    选择距离目标类别中心最近的非目标类别样本

    参数:
        features: 特征矩阵
        labels: 标签
        target_class: 目标类别
        k: 选择数量

    返回:
        indices: 选中的样本索引
    """
    # 计算目标类别中心
    center = compute_class_center(features, labels, target_class)

    # 构建 KDTree
    tree = KDTree(features)

    # 查询最近邻
    distances, indices = tree.query(center, k=len(features))

    # 选择非目标类别的样本
    selected = []
    for idx in indices:
        if labels[idx] != target_class and len(selected) < k:
            selected.append(idx)
        if len(selected) >= k:
            break

    return np.array(selected)


# ============================================================================
# 投毒数据集
# ============================================================================

class PoisonedDataset(Dataset):
    """投毒数据集"""
    def __init__(self, dataset, poison_indices, target_class):
        self.dataset = dataset
        self.poison_indices = set(poison_indices.tolist())
        self.target_class = target_class

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if idx in self.poison_indices:
            label = self.target_class

        return image, torch.tensor(label, dtype=torch.long)


# ============================================================================
# 训练和评估函数
# ============================================================================

def train_model(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """训练模型"""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")


def evaluate_model(model, test_loader, device='cuda'):
    """评估模型"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return 100. * correct / total


def evaluate_class_accuracy(model, test_loader, n_classes=10, device='cuda'):
    """评估每个类别的准确率"""
    model.eval()
    class_correct = [0] * n_classes
    class_total = [0] * n_classes

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            pred = output.argmax(1)

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if pred[i] == label:
                    class_correct[label] += 1

    class_accs = []
    for i in range(n_classes):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
        else:
            acc = 0
        class_accs.append(acc)

    return class_accs


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的 KDTree 投毒实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # ========================================================================
    # 步骤 1: 加载数据
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 1: 加载 MNIST 数据集")
    print("="*60)

    num_workers = min(8, os.cpu_count() or 1)
    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"训练样本数: {len(train_dataset)}")
    print(f"测试样本数: {len(test_dataset)}")

    # ========================================================================
    # 步骤 2: 训练初始模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练初始模型")
    print("="*60)

    initial_model = LeNet5().to(device)
    print("训练初始模型...")
    train_model(initial_model, train_loader, epochs=5, device=device)

    # ========================================================================
    # 步骤 3: 提取特征并构建 KDTree
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 提取特征并构建 KDTree")
    print("="*60)
    print("\nKDTree 投毒原理:")
    print("  1. 提取所有样本的特征")
    print("  2. 计算目标类别的中心")
    print("  3. 使用 KDTree 找到距离目标类别中心最近的样本")
    print("  4. 修改这些样本的标签为目标类别")
    print("\n数学公式:")
    print("  distance = ||φ(x) - μ_target||₂")
    print("  D_poison = top-k({distance})")

    target_class = 7

    print(f"\n目标类别: {target_class}")
    print("提取特征...")

    features, labels = extract_features(initial_model, train_dataset, device)
    print(f"特征形状: {features.shape}")

    # 计算目标类别中心
    center = compute_class_center(features, labels, target_class)
    print(f"目标类别中心形状: {center.shape}")

    # ========================================================================
    # 步骤 4: 测试不同 k 值
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 测试不同 k 值")
    print("="*60)

    k_values = [100, 500, 1000, 2000]
    results = []

    for k in k_values:
        print(f"\n{'='*40}")
        print(f"k = {k}")
        print(f"{'='*40}")

        # 选择投毒样本
        print("使用 KDTree 选择投毒样本...")
        poison_indices = kdtree_poison_selection(features, labels, target_class, k=k)
        print(f"选中 {len(poison_indices)} 个样本")

        # 创建投毒数据集
        poisoned_dataset = PoisonedDataset(train_dataset, poison_indices, target_class)
        poisoned_loader = DataLoader(
            poisoned_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练投毒模型
        poison_model = LeNet5().to(device)
        print("训练投毒模型...")
        train_model(poison_model, poisoned_loader, epochs=5, device=device)

        # 评估
        test_acc = evaluate_model(poison_model, test_loader, device)
        class_accs = evaluate_class_accuracy(poison_model, test_loader, device=device)

        results.append({
            'k': k,
            'test_accuracy': test_acc,
            'class_accuracies': class_accs,
            'target_class_accuracy': class_accs[target_class]
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"目标类别 {target_class} 准确率: {class_accs[target_class]:.2f}%")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 图1: 测试准确率
    x = [r['k'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[0, 0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0, 0].set_xlabel('Number of Poison Samples (k)')
    axes[0, 0].set_ylabel('Test Accuracy (%)')
    axes[0, 0].set_title('Test Accuracy vs k')
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 目标类别准确率
    y = [r['target_class_accuracy'] for r in results]
    axes[0, 1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[0, 1].set_xlabel('Number of Poison Samples (k)')
    axes[0, 1].set_ylabel('Target Class Accuracy (%)')
    axes[0, 1].set_title('Target Class Accuracy vs k')
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 各类别准确率
    if results:
        classes = range(10)
        colors = ['coral' if i == target_class else 'skyblue' for i in classes]
        axes[1, 0].bar(classes, results[-1]['class_accuracies'], color=colors)
        axes[1, 0].set_xlabel('Class')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].set_title(f'Class Accuracy (k={results[-1]["k"]})')
        axes[1, 0].grid(True, alpha=0.3)

    # 图4: 特征空间可视化 (2D PCA)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    features_2d = pca.fit_transform(features)

    # 只显示部分类别
    for cls in [0, 1, 7]:
        mask = labels == cls
        axes[1, 1].scatter(features_2d[mask, 0], features_2d[mask, 1],
                          label=f'Class {cls}', alpha=0.5, s=10)

    # 显示投毒样本
    if len(poison_indices) > 0:
        poison_mask = np.zeros(len(labels), dtype=bool)
        poison_mask[poison_indices] = True
        axes[1, 1].scatter(features_2d[poison_mask, 0], features_2d[poison_mask, 1],
                          color='red', marker='x', s=50, label='Poison')

    axes[1, 1].set_xlabel('PC1')
    axes[1, 1].set_ylabel('PC2')
    axes[1, 1].set_title('Feature Space (PCA)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('KDTree Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/kdtree_poisoning_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/kdtree_poisoning_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'results': [{
            'k': r['k'],
            'test_accuracy': r['test_accuracy'],
            'target_class_accuracy': r['target_class_accuracy'],
            'class_accuracies': r['class_accuracies']
        } for r in results]
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 7: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n目标类别: {target_class}")
    print("\n不同 k 值结果:")
    for r in results:
        print(f"  k={r['k']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"目标类准确率={r['target_class_accuracy']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
