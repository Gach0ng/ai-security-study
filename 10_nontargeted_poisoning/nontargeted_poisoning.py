#!/usr/bin/env python3
"""
非目标数据投毒攻击实现
======================
论文: "Poisoning Attacks against Support Vector Machines" (2012)
作者: Battista Biggio, Blaine Nelson, Pavel Laskov

核心思想:
    随机修改训练数据的标签，降低模型的整体准确率
    不针对特定样本或类别，目标是让模型整体性能下降

攻击分类:
    - 非目标投毒: 降低整体准确率（本实验）
    - 目标投毒: 使特定样本被误分类为指定类别

数学原理:
    原始数据集: D = {(x₁, y₁), (x₂, y₂), ..., (xₙ, yₙ)}
    投毒后数据集: D' = {(x₁, y'₁), (x₂, y₂), ..., (xₙ, yₙ)}
    其中 y'₁ 是随机修改的标签，y'₁ ≠ y₁

    模型在投毒数据集上训练:
        θ* = argmin Σ L(f(xᵢ; θ), y'ᵢ)
              θ

    测试时，模型对干净数据的准确率下降:
        Acc_clean < Acc_poisoned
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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 模型定义
# ============================================================================

class LeNet5(nn.Module):
    """
    LeNet-5 卷积神经网络

    结构:
        - 卷积层1: 1通道 → 6通道, 5x5卷积核
        - 池化层1: 2x2最大池化
        - 卷积层2: 6通道 → 16通道, 5x5卷积核
        - 池化层2: 2x2最大池化
        - 全连接层1: 256 → 120
        - 全连接层2: 120 → 84
        - 全连接层3: 84 → 10

    参数量: 44,426
    输入: 1×28×28 灰度图
    输出: 10类 (数字 0-9)
    """
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),    # 卷积层1: 1→6通道
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 池化层1: 尺寸减半
            nn.Conv2d(6, 16, kernel_size=5),   # 卷积层2: 6→16通道
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 池化层2: 尺寸减半
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120),  # 全连接层1
            nn.ReLU(),
            nn.Linear(120, 84),   # 全连接层2
            nn.ReLU(),
            nn.Linear(84, 10),    # 输出层: 10个数字类别
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)  # 展平: 16×4×4 = 256
        x = self.classifier(x)
        return x


# ============================================================================
# 数据集定义
# ============================================================================

class PoisonedDataset(Dataset):
    """
    投毒数据集

    功能:
        1. 保留原始数据集的大部分样本
        2. 随机选择一部分样本修改标签
        3. 记录哪些样本被投毒

    参数:
        dataset: 原始数据集
        poison_rate: 投毒比例 (0.0 ~ 1.0)
        target_class: 目标类别（如果为None，则随机修改标签）
    """
    def __init__(self, dataset, poison_rate=0.1, target_class=None):
        self.dataset = dataset
        self.poison_rate = poison_rate
        self.target_class = target_class

        # 生成投毒标记和修改后的标签
        self.is_poisoned = []
        self.poisoned_labels = []

        for i in range(len(dataset)):
            _, label = dataset[i]

            if np.random.random() < poison_rate:
                # 投毒：修改标签
                self.is_poisoned.append(True)
                if target_class is not None:
                    # 目标投毒：修改为目标类别
                    self.poisoned_labels.append(target_class)
                else:
                    # 非目标投毒：随机修改为其他类别
                    possible_labels = [l for l in range(10) if l != label]
                    new_label = np.random.choice(possible_labels)
                    self.poisoned_labels.append(new_label)
            else:
                # 不投毒：保持原始标签
                self.is_poisoned.append(False)
                self.poisoned_labels.append(label)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        label = self.poisoned_labels[idx]
        return image, label, self.is_poisoned[idx]


# ============================================================================
# 训练函数
# ============================================================================

def train_model(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """
    训练模型

    参数:
        model: 要训练的模型
        train_loader: 训练数据加载器
        epochs: 训练轮次
        lr: 学习率
        device: 设备 (cpu/cuda)

    返回:
        train_losses: 每轮的训练损失
        train_accs: 每轮的训练准确率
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

        for batch in train_loader:
            # 处理不同的数据格式
            if len(batch) == 3:
                images, labels, _ = batch  # 投毒数据集返回3个值
            else:
                images, labels = batch     # 普通数据集返回2个值

            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 统计
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == labels).sum().item()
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
    """
    评估模型整体准确率

    参数:
        model: 要评估的模型
        test_loader: 测试数据加载器
        device: 设备

    返回:
        accuracy: 测试准确率 (%)
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            pred = output.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

    accuracy = 100. * correct / total
    return accuracy


def evaluate_class_accuracy(model, test_loader, n_classes=10, device='cuda'):
    """
    评估每个类别的准确率

    参数:
        model: 要评估的模型
        test_loader: 测试数据加载器
        n_classes: 类别数量
        device: 设备

    返回:
        class_accs: 每个类别的准确率列表
    """
    model.eval()
    class_correct = [0] * n_classes
    class_total = [0] * n_classes

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            pred = output.argmax(dim=1)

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
    """
    运行完整的非目标投毒实验

    实验步骤:
        1. 加载 MNIST 数据集
        2. 测试不同投毒比例的效果
        3. 测试目标投毒的效果
        4. 对比干净模型和投毒模型
        5. 可视化结果
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # ========================================================================
    # 步骤 1: 加载 MNIST 数据集
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 1: 加载 MNIST 数据集")
    print("="*60)

    num_workers = min(8, os.cpu_count() or 1)
    print(f"数据加载 workers: {num_workers}")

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
    # 步骤 2: 测试不同投毒比例（非目标投毒）
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 测试不同投毒比例（非目标投毒）")
    print("="*60)
    print("\n非目标投毒: 随机修改标签，目标是降低整体准确率")
    print("数学公式: y' = RandomChoice({0,1,...,9} \\ {y})")

    poison_rates = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    nontargeted_results = []

    for rate in poison_rates:
        print(f"\n{'='*40}")
        print(f"投毒比例: {rate} ({rate*100}%)")
        print(f"{'='*40}")

        # 创建投毒数据集
        poisoned_dataset = PoisonedDataset(
            train_dataset, poison_rate=rate, target_class=None
        )
        train_loader = DataLoader(
            poisoned_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 统计投毒样本数
        n_poisoned = sum(poisoned_dataset.is_poisoned)
        print(f"投毒样本数: {n_poisoned}/{len(train_dataset)}")

        # 创建模型
        model = LeNet5().to(device)

        # 训练
        print("\n训练模型...")
        train_losses, train_accs = train_model(
            model, train_loader, epochs=5, device=device
        )

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        nontargeted_results.append({
            'poison_rate': rate,
            'n_poisoned': n_poisoned,
            'test_accuracy': test_acc,
            'class_accuracies': class_accs,
            'train_losses': train_losses,
            'train_accs': train_accs
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"各类别准确率:")
        for i, acc in enumerate(class_accs):
            print(f"  类别 {i}: {acc:.1f}%")

    # ========================================================================
    # 步骤 3: 测试目标投毒
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试目标投毒")
    print("="*60)
    print("\n目标投毒: 将特定类别样本的标签修改为目标类别")
    print("数学公式: y' = target_class (if y == source_class)")

    target_classes = [0, 3, 7]
    targeted_results = []

    for target_class in target_classes:
        print(f"\n{'='*40}")
        print(f"目标类别: {target_class}")
        print(f"{'='*40}")

        poisoned_dataset = PoisonedDataset(
            train_dataset, poison_rate=0.1, target_class=target_class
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
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        targeted_results.append({
            'target_class': target_class,
            'test_accuracy': test_acc,
            'class_accuracies': class_accs
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"目标类别 {target_class} 准确率: {class_accs[target_class]:.2f}%")

    # ========================================================================
    # 步骤 4: 对比干净模型和投毒模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 对比干净模型和投毒模型")
    print("="*60)

    # 干净模型
    print("\n训练干净模型（无投毒）...")
    clean_model = LeNet5().to(device)
    clean_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    train_model(clean_model, clean_loader, epochs=5, device=device)
    clean_acc = evaluate_model(clean_model, test_loader, device)
    clean_class_accs = evaluate_class_accuracy(clean_model, test_loader, device=device)

    # 投毒模型（30% 非目标投毒）
    print("\n训练投毒模型（30% 非目标投毒）...")
    poisoned_dataset = PoisonedDataset(
        train_dataset, poison_rate=0.3, target_class=None
    )
    poisoned_loader = DataLoader(
        poisoned_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    poisoned_model = LeNet5().to(device)
    train_model(poisoned_model, poisoned_loader, epochs=5, device=device)
    poisoned_acc = evaluate_model(poisoned_model, test_loader, device)
    poisoned_class_accs = evaluate_class_accuracy(poisoned_model, test_loader, device=device)

    print(f"\n干净模型测试准确率: {clean_acc:.2f}%")
    print(f"投毒模型测试准确率: {poisoned_acc:.2f}%")
    print(f"准确率下降: {clean_acc - poisoned_acc:.2f}%")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: 投毒比例 vs 测试准确率
    x = [r['poison_rate'] for r in nontargeted_results]
    y = [r['test_accuracy'] for r in nontargeted_results]
    axes[0, 0].plot(x, y, 'o-', color='coral', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Poison Rate')
    axes[0, 0].set_ylabel('Test Accuracy (%)')
    axes[0, 0].set_title('Non-targeted Poisoning:\nPoison Rate vs Accuracy')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim([0, 100])

    # 图2: 各类别准确率对比（干净 vs 投毒）
    classes = range(10)
    x_pos = np.arange(len(classes))
    width = 0.35

    axes[0, 1].bar(x_pos - width/2, clean_class_accs, width,
                   label='Clean', color='skyblue')
    axes[0, 1].bar(x_pos + width/2, poisoned_class_accs, width,
                   label='Poisoned (30%)', color='coral')
    axes[0, 1].set_xlabel('Class')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Class-wise Accuracy:\nClean vs Poisoned')
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(classes)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 目标投毒效果
    x = [r['target_class'] for r in targeted_results]
    y_acc = [r['test_accuracy'] for r in targeted_results]
    y_target = [r['class_accuracies'][r['target_class']] for r in targeted_results]

    axes[0, 2].bar(x_pos[:len(x)] - width/2, y_acc, width,
                   label='Overall Accuracy', color='skyblue')
    axes[0, 2].bar(x_pos[:len(x)] + width/2, y_target, width,
                   label='Target Class Accuracy', color='coral')
    axes[0, 2].set_xlabel('Target Class')
    axes[0, 2].set_ylabel('Accuracy (%)')
    axes[0, 2].set_title('Targeted Poisoning Effect')
    axes[0, 2].set_xticks(x_pos[:len(x)])
    axes[0, 2].set_xticklabels(x)
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # 图4: 训练曲线对比
    for i, rate in enumerate([0.0, 0.1, 0.3, 0.5]):
        if i < len(nontargeted_results):
            result = nontargeted_results[i]
            axes[1, 0].plot(result['train_accs'], label=f'Rate={rate}')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Training Accuracy (%)')
    axes[1, 0].set_title('Training Curves under\nDifferent Poison Rates')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 图5: 训练损失对比
    for i, rate in enumerate([0.0, 0.1, 0.3, 0.5]):
        if i < len(nontargeted_results):
            result = nontargeted_results[i]
            axes[1, 1].plot(result['train_losses'], label=f'Rate={rate}')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Training Loss')
    axes[1, 1].set_title('Training Loss under\nDifferent Poison Rates')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 图6: 示例表格
    axes[1, 2].axis('off')
    table_text = "Sample Poisoning Examples:\n\n"
    table_text += f"{'Index':<8}{'Original':<12}{'Poisoned':<12}{'Is Poisoned'}\n"
    table_text += "-" * 44 + "\n"
    for i in range(8):
        _, original_label = train_dataset[i]
        poisoned_label = poisoned_dataset.poisoned_labels[i]
        is_poisoned = poisoned_dataset.is_poisoned[i]
        table_text += f"{i:<8}{original_label:<12}{poisoned_label:<12}{is_poisoned}\n"
    axes[1, 2].text(0.1, 0.5, table_text, fontsize=10, fontfamily='monospace',
                    verticalalignment='center', transform=axes[1, 2].transAxes)

    plt.suptitle('Non-targeted Data Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/nontargeted_poisoning_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/nontargeted_poisoning_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'nontargeted_results': nontargeted_results,
        'targeted_results': targeted_results,
        'clean_accuracy': clean_acc,
        'poisoned_accuracy': poisoned_acc
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 7: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\n非目标投毒结果:")
    for r in nontargeted_results:
        print(f"  投毒比例={r['poison_rate']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"投毒样本数={r['n_poisoned']}")
    print("\n目标投毒结果:")
    for r in targeted_results:
        print(f"  目标类别={r['target_class']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"目标类准确率={r['class_accuracies'][r['target_class']]:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
