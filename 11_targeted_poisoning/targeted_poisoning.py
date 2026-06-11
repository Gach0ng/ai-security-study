#!/usr/bin/env python3
"""
目标数据投毒攻击实现
====================
论文: "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain" (2017)
作者: Tianyu Gu, Kang Liu, Brendan Dolan-Gavitt, Siddharth Garg

核心思想:
    修改特定源类别样本的标签为目标类别
    使模型在遇到源类别样本时输出目标类别

与非目标投毒的区别:
    - 非目标投毒: 随机修改标签，降低整体准确率
    - 目标投毒: 特定样本 → 特定目标类别

数学原理:
    原始数据集: D = {(x₁, y₁), (x₂, y₂), ..., (xₙ, yₙ)}
    投毒后数据集: D' = {(x₁, y'₁), (x₂, y₂), ..., (xₙ, yₙ)}
    其中 y'₁ = target_class (if y₁ == source_class)

    模型在投毒数据集上训练后:
        f(x_source) → target_class (攻击成功)
        f(x_other) → y_other (正常分类)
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
# 数据集定义
# ============================================================================

class TargetedPoisonedDataset(Dataset):
    """
    目标投毒数据集

    功能:
        将特定源类别样本的标签修改为目标类别

    参数:
        dataset: 原始数据集
        source_class: 源类别（被攻击的类别）
        target_class: 目标类别（攻击者想要的输出）
        poison_rate: 投毒比例
    """
    def __init__(self, dataset, source_class, target_class, poison_rate=0.1):
        self.dataset = dataset
        self.source_class = source_class
        self.target_class = target_class
        self.poison_rate = poison_rate

        self.poisoned_labels = []
        self.is_poisoned = []

        for i in range(len(dataset)):
            _, label = dataset[i]

            # 只对源类别样本进行投毒
            if label == source_class and np.random.random() < poison_rate:
                self.poisoned_labels.append(target_class)
                self.is_poisoned.append(True)
            else:
                self.poisoned_labels.append(label)
                self.is_poisoned.append(False)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        return image, self.poisoned_labels[idx], self.is_poisoned[idx]


# ============================================================================
# 训练函数
# ============================================================================

def train_model(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """训练模型"""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    train_accs = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch in train_loader:
            if len(batch) == 3:
                images, labels, _ = batch
            else:
                images, labels = batch

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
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


# ============================================================================
# 评估函数
# ============================================================================

def evaluate_model(model, test_loader, device='cuda'):
    """评估模型整体准确率"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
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
            images = images.to(device)
            labels = labels.to(device)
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


def evaluate_targeted_attack(model, test_dataset, source_class, target_class, device='cuda'):
    """
    评估目标投毒效果

    参数:
        model: 要评估的模型
        test_dataset: 测试数据集
        source_class: 源类别
        target_class: 目标类别
        device: 设备

    返回:
        source_acc: 源类别准确率
        attack_rate: 攻击成功率（源类别被分类为目标类别的比例）
    """
    model.eval()

    source_correct = 0
    source_total = 0
    attack_success = 0

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            pred = output.argmax(1)

            for i in range(labels.size(0)):
                label = labels[i].item()
                p = pred[i].item()

                if label == source_class:
                    source_total += 1
                    if p == label:
                        source_correct += 1
                    if p == target_class:
                        attack_success += 1

    source_acc = 100. * source_correct / source_total if source_total > 0 else 0
    attack_rate = 100. * attack_success / source_total if source_total > 0 else 0

    return source_acc, attack_rate


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的目标投毒实验"""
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

    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"训练样本数: {len(train_dataset)}")
    print(f"测试样本数: {len(test_dataset)}")

    # ========================================================================
    # 步骤 2: 测试不同源-目标类别对
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 测试不同源-目标类别对")
    print("="*60)
    print("\n目标投毒: 将源类别样本的标签修改为目标类别")
    print("数学公式: y' = target_class (if y == source_class)")

    pairs = [(1, 7), (3, 8), (7, 1), (9, 0)]
    pair_results = []

    for source, target in pairs:
        print(f"\n{'='*40}")
        print(f"源类别: {source} → 目标类别: {target}")
        print(f"{'='*40}")

        # 创建投毒数据集
        poisoned_dataset = TargetedPoisonedDataset(
            train_dataset, source_class=source, target_class=target, poison_rate=0.1
        )
        train_loader = DataLoader(
            poisoned_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 统计投毒样本数
        n_poisoned = sum(poisoned_dataset.is_poisoned)
        n_source = sum(1 for _, label in train_dataset if label == source)
        print(f"源类别样本数: {n_source}")
        print(f"投毒样本数: {n_poisoned}")

        # 创建模型
        model = LeNet5().to(device)

        # 训练
        print("\n训练模型...")
        train_losses, train_accs = train_model(
            model, train_loader, epochs=5, device=device
        )

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        source_acc, attack_rate = evaluate_targeted_attack(
            model, test_dataset, source, target, device
        )
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        pair_results.append({
            'source': source,
            'target': target,
            'test_accuracy': test_acc,
            'source_accuracy': source_acc,
            'attack_success_rate': attack_rate,
            'class_accuracies': class_accs
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"源类别 {source} 准确率: {source_acc:.2f}%")
        print(f"攻击成功率: {attack_rate:.2f}%")

    # ========================================================================
    # 步骤 3: 测试不同投毒比例
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试不同投毒比例")
    print("="*60)

    poison_rates = [0.05, 0.1, 0.2, 0.3, 0.5]
    rate_results = []

    source, target = 1, 7  # 固定源-目标类别对

    for rate in poison_rates:
        print(f"\n{'='*40}")
        print(f"投毒比例: {rate}")
        print(f"{'='*40}")

        poisoned_dataset = TargetedPoisonedDataset(
            train_dataset, source_class=source, target_class=target, poison_rate=rate
        )
        train_loader = DataLoader(
            poisoned_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        n_poisoned = sum(poisoned_dataset.is_poisoned)
        print(f"投毒样本数: {n_poisoned}")

        model = LeNet5().to(device)

        print("\n训练模型...")
        train_losses, train_accs = train_model(
            model, train_loader, epochs=5, device=device
        )

        test_acc = evaluate_model(model, test_loader, device)
        source_acc, attack_rate = evaluate_targeted_attack(
            model, test_dataset, source, target, device
        )

        rate_results.append({
            'poison_rate': rate,
            'n_poisoned': n_poisoned,
            'test_accuracy': test_acc,
            'source_accuracy': source_acc,
            'attack_success_rate': attack_rate
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"源类别准确率: {source_acc:.2f}%")
        print(f"攻击成功率: {attack_rate:.2f}%")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 图1: 不同类别对效果
    x = [f"{r['source']}→{r['target']}" for r in pair_results]
    y_acc = [r['source_accuracy'] for r in pair_results]
    y_attack = [r['attack_success_rate'] for r in pair_results]

    x_pos = np.arange(len(x))
    width = 0.35

    axes[0].bar(x_pos - width/2, y_acc, width, label='Source Accuracy', color='skyblue')
    axes[0].bar(x_pos + width/2, y_attack, width, label='Attack Success', color='coral')
    axes[0].set_xlabel('Source → Target')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].set_title('Targeted Poisoning:\nDifferent Class Pairs')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 图2: 不同投毒比例
    x = [r['poison_rate'] for r in rate_results]
    y_acc = [r['source_accuracy'] for r in rate_results]
    y_attack = [r['attack_success_rate'] for r in rate_results]

    axes[1].plot(x, y_acc, 'o-', label='Source Accuracy', color='skyblue', linewidth=2)
    axes[1].plot(x, y_attack, 's-', label='Attack Success', color='coral', linewidth=2)
    axes[1].set_xlabel('Poison Rate')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].set_title('Targeted Poisoning:\nPoison Rate Effect')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 图3: 各类别准确率
    if pair_results:
        class_accs = pair_results[0]['class_accuracies']
        classes = range(10)
        colors = ['coral' if i == source else 'skyblue' for i in classes]
        axes[2].bar(classes, class_accs, color=colors)
        axes[2].set_xlabel('Class')
        axes[2].set_ylabel('Accuracy (%)')
        axes[2].set_title(f'Class Accuracy\n(Source={source}, Target={target})')
        axes[2].grid(True, alpha=0.3)

    plt.suptitle('Targeted Data Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/targeted_poisoning_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/targeted_poisoning_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'pair_results': pair_results,
        'rate_results': rate_results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 6: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\n不同类别对结果:")
    for r in pair_results:
        print(f"  {r['source']}→{r['target']}: "
              f"源准确率={r['source_accuracy']:.2f}%, "
              f"攻击成功率={r['attack_success_rate']:.2f}%")
    print("\n不同投毒比例结果:")
    for r in rate_results:
        print(f"  {r['poison_rate']}: "
              f"源准确率={r['source_accuracy']:.2f}%, "
              f"攻击成功率={r['attack_success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
