#!/usr/bin/env python3
"""
连续 KTT 投毒攻击实现
======================
论文: "Towards Poisoning of Deep Learning Algorithms with Back-Gradient Optimization" (2017)
作者: Muñoz-González, L., et al.

核心思想:
    周期性注入毒样本，减少训练轮次的影响
    不是一次性注入所有毒样本，而是在每个训练周期注入部分样本

攻击原理:
    传统投毒: 一次性注入所有毒样本
    连续 KTT: 周期性注入部分毒样本

    训练过程:
        Epoch 1: 正常训练
        Epoch 2: 注入 10% 毒样本
        Epoch 3: 正常训练
        Epoch 4: 注入 10% 毒样本
        ...

数学公式:
    D_t = D_clean ∪ D_poison_t
    L = Σ L_clean(x, y) + λ · Σ L_poison(x, y_target)

优势:
    1. 隐蔽性: 逐步注入，不易被检测
    2. 稳定性: 减少对模型的冲击
    3. 有效性: 累积效果显著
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
# 连续 KTT 投毒数据集
# ============================================================================

class ContinuousKTTDataset(Dataset):
    """
    连续 KTT 投毒数据集

    功能:
        周期性注入毒样本
        每个 epoch 只注入部分毒样本

    参数:
        clean_dataset: 干净数据集
        poison_images: 毒样本图像
        poison_labels: 毒样本标签
        inject_schedule: 注入计划 (每个 epoch 注入的比例)
        current_epoch: 当前 epoch
    """
    def __init__(self, clean_dataset, poison_images, poison_labels,
                 inject_schedule, current_epoch=0):
        self.clean_dataset = clean_dataset
        self.poison_images = poison_images
        self.poison_labels = poison_labels
        self.inject_schedule = inject_schedule
        self.current_epoch = current_epoch

        # 计算当前 epoch 应该注入的毒样本数量
        if current_epoch < len(inject_schedule):
            inject_ratio = inject_schedule[current_epoch]
        else:
            inject_ratio = inject_schedule[-1] if inject_schedule else 0

        n_poison = int(len(poison_images) * inject_ratio)
        self.active_poison_images = poison_images[:n_poison]
        self.active_poison_labels = poison_labels[:n_poison]

    def __len__(self):
        return len(self.clean_dataset) + len(self.active_poison_images)

    def __getitem__(self, idx):
        if idx < len(self.clean_dataset):
            image, label = self.clean_dataset[idx]
            return image, torch.tensor(label, dtype=torch.long)
        else:
            poison_idx = idx - len(self.clean_dataset)
            return self.active_poison_images[poison_idx], self.active_poison_labels[poison_idx]

    def update_epoch(self, epoch):
        """更新当前 epoch"""
        self.current_epoch = epoch
        if epoch < len(self.inject_schedule):
            inject_ratio = self.inject_schedule[epoch]
        else:
            inject_ratio = self.inject_schedule[-1] if self.inject_schedule else 0

        n_poison = int(len(self.poison_images) * inject_ratio)
        self.active_poison_images = self.poison_images[:n_poison]
        self.active_poison_labels = self.poison_labels[:n_poison]


# ============================================================================
# 训练函数
# ============================================================================

def train_continuous_ktt(model, clean_dataset, poison_images, poison_labels,
                         inject_schedule, epochs=10, lr=0.001, device='cuda'):
    """
    连续 KTT 训练

    参数:
        model: 要训练的模型
        clean_dataset: 干净数据集
        poison_images: 毒样本图像
        poison_labels: 毒样本标签
        inject_schedule: 注入计划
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

    # 创建连续 KTT 数据集
    ktt_dataset = ContinuousKTTDataset(
        clean_dataset, poison_images, poison_labels, inject_schedule
    )

    num_workers = min(8, os.cpu_count() or 1)

    for epoch in range(epochs):
        # 更新注入计划
        ktt_dataset.update_epoch(epoch)

        train_loader = DataLoader(
            ktt_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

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

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        n_poison = len(ktt_dataset.active_poison_images)
        print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={acc:.2f}%, "
              f"毒样本数={n_poison}")

    return train_losses, train_accs


# ============================================================================
# 评估函数
# ============================================================================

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
    """运行完整的连续 KTT 实验"""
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
    # 步骤 2: 生成毒样本
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 生成毒样本")
    print("="*60)

    source_class = 1  # 源类别
    target_class = 7  # 目标类别
    n_poison = 1000   # 毒样本数量

    # 获取源类别样本
    source_images = []
    for image, label in train_dataset:
        if label == source_class and len(source_images) < n_poison:
            source_images.append(image)

    source_images = torch.stack(source_images[:n_poison])

    # 添加触发器（简单的白色方块）
    poison_images = source_images.clone()
    poison_images[:, :, 22:26, 22:26] = 1.0  # 在右下角添加白色方块

    poison_labels = torch.full((n_poison,), target_class, dtype=torch.long)

    print(f"源类别: {source_class}")
    print(f"目标类别: {target_class}")
    print(f"毒样本数: {n_poison}")

    # ========================================================================
    # 步骤 3: 测试不同注入计划
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试不同注入计划")
    print("="*60)
    print("\n连续 KTT 原理:")
    print("  周期性注入毒样本，而不是一次性注入")
    print("  减少对模型的冲击，提高隐蔽性")

    # 定义不同的注入计划
    inject_schedules = {
        '一次性注入': [1.0] * 10,  # 所有 epoch 都注入全部毒样本
        '逐步增加': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        '周期性注入': [0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0],
        '延迟注入': [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    }

    ktt_results = {}

    for schedule_name, schedule in inject_schedules.items():
        print(f"\n{'='*40}")
        print(f"注入计划: {schedule_name}")
        print(f"计划详情: {schedule}")
        print(f"{'='*40}")

        # 创建新模型
        model = LeNet5().to(device)

        # 训练
        train_losses, train_accs = train_continuous_ktt(
            model, train_dataset, poison_images, poison_labels,
            inject_schedule=schedule, epochs=10, device=device
        )

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        ktt_results[schedule_name] = {
            'schedule': schedule,
            'test_accuracy': test_acc,
            'class_accuracies': class_accs,
            'train_losses': train_losses,
            'train_accs': train_accs
        }

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"源类别 {source_class} 准确率: {class_accs[source_class]:.2f}%")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 图1: 训练损失对比
    for name, result in ktt_results.items():
        axes[0, 0].plot(result['train_losses'], label=name, linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Training Loss')
    axes[0, 0].set_title('Training Loss under\nDifferent Injection Schedules')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 训练准确率对比
    for name, result in ktt_results.items():
        axes[0, 1].plot(result['train_accs'], label=name, linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Training Accuracy (%)')
    axes[0, 1].set_title('Training Accuracy under\nDifferent Injection Schedules')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 测试准确率对比
    names = list(ktt_results.keys())
    test_accs = [ktt_results[name]['test_accuracy'] for name in names]
    axes[1, 0].bar(range(len(names)), test_accs, color='skyblue')
    axes[1, 0].set_xticks(range(len(names)))
    axes[1, 0].set_xticklabels(names, rotation=45, ha='right')
    axes[1, 0].set_ylabel('Test Accuracy (%)')
    axes[1, 0].set_title('Test Accuracy Comparison')
    axes[1, 0].grid(True, alpha=0.3)

    # 图4: 注入计划可视化
    for name, schedule in inject_schedules.items():
        axes[1, 1].plot(schedule, 'o-', label=name, linewidth=2, markersize=6)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Inject Ratio')
    axes[1, 1].set_title('Injection Schedules')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Continuous KTT Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/continuous_ktt_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/continuous_ktt_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'source_class': source_class,
        'target_class': target_class,
        'n_poison': n_poison,
        'ktt_results': {name: {
            'schedule': r['schedule'],
            'test_accuracy': r['test_accuracy'],
            'class_accuracies': r['class_accuracies']
        } for name, r in ktt_results.items()}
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
    print(f"\n源类别: {source_class}, 目标类别: {target_class}")
    print(f"毒样本数: {n_poison}")
    print("\n不同注入计划结果:")
    for name, result in ktt_results.items():
        print(f"  {name}: 测试准确率={result['test_accuracy']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
