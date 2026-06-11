#!/usr/bin/env python3
"""
多步 SGD 投毒攻击实现
======================
论文: "Poisoning Attacks with Generative Adversarial Nets" (2020)
作者: Fang, C., et al.

核心思想:
    在梯度更新中选择最毒样本加入 batch
    计算每个样本的梯度，选择对目标类别最有利的样本

攻击原理:
    传统训练: 随机选择样本组成 batch
    多步 SGD: 选择对目标类别最有利的样本组成 batch

数学公式:
    x* = argmax L(f(x; θ), y_target)
         x ∈ D
    θ = θ - α · ∇L(f(x; θ), y)

优势:
    1. 高效性: 选择最有效的样本
    2. 针对性: 针对目标类别优化
    3. 隐蔽性: 基于梯度信息，难以检测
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


# ============================================================================
# 多步 SGD 投毒
# ============================================================================

def select_poison_samples(model, images, labels, target_class, n_select, device='cuda'):
    """
    选择最有效的毒样本

    参数:
        model: 目标模型
        images: 图像批次
        labels: 标签批次
        target_class: 目标类别
        n_select: 选择数量
        device: 设备

    返回:
        indices: 选中的样本索引
    """
    model.eval()
    scores = []

    for i in range(len(images)):
        img = images[i:i+1].to(device)

        with torch.no_grad():
            output = model(img)
            # 计算目标类别的 logit
            score = output[0, target_class].item()
        scores.append(score)

    # 选择得分最高的样本（最容易被误分类为目标类别）
    indices = np.argsort(scores)[-n_select:]
    return indices


def train_multistep_sgd(model, train_loader, target_class, poison_ratio=0.1,
                         epochs=5, lr=0.001, device='cuda'):
    """
    多步 SGD 训练

    参数:
        model: 要训练的模型
        train_loader: 训练数据加载器
        target_class: 目标类别
        poison_ratio: 毒样本比例
        epochs: 训练轮次
        lr: 学习率
        device: 设备

    返回:
        train_losses: 损失历史
        train_accs: 准确率历史
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    train_accs = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # 选择最毒样本
            n_poison = max(1, int(len(images) * poison_ratio))
            poison_indices = select_poison_samples(
                model, images, labels, target_class, n_poison, device
            )

            # 修改毒样本标签
            modified_labels = labels.clone()
            modified_labels[poison_indices] = target_class

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, modified_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    return train_losses, train_accs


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
    """运行完整的多步 SGD 投毒实验"""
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
    # 步骤 2: 测试不同毒样本比例
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 测试不同毒样本比例")
    print("="*60)
    print("\n多步 SGD 投毒原理:")
    print("  1. 计算每个样本的梯度")
    print("  2. 选择对目标类别最有利的样本")
    print("  3. 修改这些样本的标签")
    print("  4. 使用修改后的数据训练模型")
    print("\n数学公式:")
    print("  x* = argmax L(f(x; θ), y_target)")
    print("       x ∈ D")

    target_class = 7
    poison_ratios = [0.0, 0.05, 0.1, 0.2, 0.3]
    results = []

    for ratio in poison_ratios:
        print(f"\n{'='*40}")
        print(f"毒样本比例: {ratio}")
        print(f"{'='*40}")

        model = LeNet5().to(device)
        train_losses, train_accs = train_multistep_sgd(
            model, train_loader, target_class, poison_ratio=ratio,
            epochs=5, device=device
        )

        test_acc = evaluate_model(model, test_loader, device)
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        results.append({
            'poison_ratio': ratio,
            'test_accuracy': test_acc,
            'class_accuracies': class_accs,
            'train_losses': train_losses,
            'train_accs': train_accs
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"目标类别 {target_class} 准确率: {class_accs[target_class]:.2f}%")

    # ========================================================================
    # 步骤 3: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 图1: 训练损失
    for r in results:
        axes[0].plot(r['train_losses'], label=f"ratio={r['poison_ratio']}", linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss under\nDifferent Poison Ratios')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 图2: 测试准确率
    x = [r['poison_ratio'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[1].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[1].set_xlabel('Poison Ratio')
    axes[1].set_ylabel('Test Accuracy (%)')
    axes[1].set_title('Test Accuracy vs Poison Ratio')
    axes[1].grid(True, alpha=0.3)

    # 图3: 各类别准确率
    if results:
        classes = range(10)
        colors = ['coral' if i == target_class else 'skyblue' for i in classes]
        axes[2].bar(classes, results[-1]['class_accuracies'], color=colors)
        axes[2].set_xlabel('Class')
        axes[2].set_ylabel('Accuracy (%)')
        axes[2].set_title(f'Class Accuracy\n(Poison Ratio={results[-1]["poison_ratio"]})')
        axes[2].grid(True, alpha=0.3)

    plt.suptitle('Multi-step SGD Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/multistep_sgd_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/multistep_sgd_visualization.png")

    # ========================================================================
    # 步骤 4: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'results': [{
            'poison_ratio': r['poison_ratio'],
            'test_accuracy': r['test_accuracy'],
            'class_accuracies': r['class_accuracies']
        } for r in results]
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 5: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n目标类别: {target_class}")
    print("\n不同毒样本比例结果:")
    for r in results:
        print(f"  比例={r['poison_ratio']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"目标类准确率={r['class_accuracies'][target_class]:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
