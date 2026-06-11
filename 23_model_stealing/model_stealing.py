#!/usr/bin/env python3
"""
模型窃取 + 投毒攻击实现
========================
核心思想:
    1. 通过查询窃取目标模型
    2. 在窃取的模型上进行投毒
    3. 将投毒后的模型替换目标模型

攻击流程:
    1. 查询目标模型获取预测结果
    2. 训练替代模型模仿目标模型
    3. 在替代模型上进行投毒
    4. 将投毒后的模型发布

数学公式:
    L_steal = Σ L(f_steal(x), f_target(x))
    L_poison = Σ L(f_steal(x_poison), y_target)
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


class SimpleCNN(nn.Module):
    """简单 CNN 模型（替代模型）"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 64 * 7 * 7)
        return self.classifier(x)


# ============================================================================
# 模型窃取
# ============================================================================

def steal_model(target_model, dataset, epochs=5, lr=0.001, device='cuda'):
    """
    模型窃取

    通过查询目标模型训练替代模型

    参数:
        target_model: 目标模型
        dataset: 数据集
        epochs: 训练轮次
        lr: 学习率
        device: 设备

    返回:
        stolen_model: 窃取的模型
    """
    stolen_model = SimpleCNN().to(device)
    optimizer = optim.Adam(stolen_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, _ in loader:
            images = images.to(device)

            # 查询目标模型获取标签
            with torch.no_grad():
                target_output = target_model(images)
                target_labels = target_output.argmax(dim=1)

            # 训练替代模型
            optimizer.zero_grad()
            output = stolen_model(images)
            loss = criterion(output, target_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == target_labels).sum().item()
            total += images.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")

    return stolen_model


# ============================================================================
# 投毒
# ============================================================================

def poison_model(model, dataset, target_class, poison_rate=0.1, epochs=5, lr=0.001, device='cuda'):
    """
    在窃取的模型上进行投毒

    参数:
        model: 窃取的模型
        dataset: 数据集
        target_class: 目标类别
        poison_rate: 投毒比例
        epochs: 训练轮次
        lr: 学习率
        device: 设备

    返回:
        poisoned_model: 投毒后的模型
    """
    # 创建投毒数据集
    class PoisonedDataset(Dataset):
        def __init__(self, dataset, poison_rate, target_class):
            self.dataset = dataset
            self.poison_rate = poison_rate
            self.target_class = target_class

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            image, label = self.dataset[idx]

            if np.random.random() < self.poison_rate:
                label = self.target_class

            return image, torch.tensor(label, dtype=torch.long)

    poisoned_dataset = PoisonedDataset(dataset, poison_rate, target_class)
    loader = DataLoader(poisoned_dataset, batch_size=256, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == labels).sum().item()
            total += images.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")

    return model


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


def evaluate_stealing_accuracy(target_model, stolen_model, test_loader, device='cuda'):
    """评估模型窃取准确率"""
    target_model.eval()
    stolen_model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)

            target_output = target_model(images)
            target_labels = target_output.argmax(1)

            stolen_output = stolen_model(images)
            stolen_labels = stolen_output.argmax(1)

            correct += (target_labels == stolen_labels).sum().item()
            total += images.size(0)

    return 100. * correct / total


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的模型窃取+投毒实验"""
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
    # 步骤 2: 训练目标模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练目标模型")
    print("="*60)

    target_model = LeNet5().to(device)
    optimizer = optim.Adam(target_model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    print("训练目标模型...")
    for epoch in range(5):
        target_model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = target_model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch+1}/5: Loss={total_loss/len(train_loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")

    target_acc = evaluate_model(target_model, test_loader, device)
    print(f"\n目标模型测试准确率: {target_acc:.2f}%")

    # ========================================================================
    # 步骤 3: 模型窃取
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 模型窃取")
    print("="*60)
    print("\n模型窃取原理:")
    print("  1. 查询目标模型获取预测结果")
    print("  2. 训练替代模型模仿目标模型")
    print("  3. 替代模型与目标模型行为相似")
    print("\n数学公式:")
    print("  L_steal = Σ L(f_steal(x), f_target(x))")

    print("\n窃取模型...")
    stolen_model = steal_model(target_model, train_dataset, epochs=5, device=device)

    stealing_acc = evaluate_stealing_accuracy(target_model, stolen_model, test_loader, device)
    print(f"\n模型窃取准确率: {stealing_acc:.2f}%")

    # ========================================================================
    # 步骤 4: 在窃取模型上投毒
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 在窃取模型上投毒")
    print("="*60)

    target_class = 7
    poison_rates = [0.0, 0.05, 0.1, 0.2]
    results = []

    for rate in poison_rates:
        print(f"\n{'='*40}")
        print(f"投毒比例: {rate}")
        print(f"{'='*40}")

        # 重新窃取模型
        stolen_model = steal_model(target_model, train_dataset, epochs=3, device=device)

        # 投毒
        print("投毒模型...")
        poisoned_model = poison_model(
            stolen_model, train_dataset, target_class,
            poison_rate=rate, epochs=3, device=device
        )

        # 评估
        test_acc = evaluate_model(poisoned_model, test_loader, device)
        stealing_acc = evaluate_stealing_accuracy(target_model, poisoned_model, test_loader, device)

        results.append({
            'poison_rate': rate,
            'test_accuracy': test_acc,
            'stealing_accuracy': stealing_acc
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"与目标模型一致性: {stealing_acc:.2f}%")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 图1: 测试准确率
    x = [r['poison_rate'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0].set_xlabel('Poison Rate')
    axes[0].set_ylabel('Test Accuracy (%)')
    axes[0].set_title('Test Accuracy vs Poison Rate')
    axes[0].grid(True, alpha=0.3)

    # 图2: 模型一致性
    y = [r['stealing_accuracy'] for r in results]
    axes[1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[1].set_xlabel('Poison Rate')
    axes[1].set_ylabel('Stealing Accuracy (%)')
    axes[1].set_title('Model Consistency vs Poison Rate')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Model Stealing + Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/model_stealing_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/model_stealing_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'target_accuracy': target_acc,
        'results': results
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
    print(f"\n目标模型准确率: {target_acc:.2f}%")
    print(f"目标类别: {target_class}")
    print("\n不同投毒比例结果:")
    for r in results:
        print(f"  比例={r['poison_rate']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"一致性={r['stealing_accuracy']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
