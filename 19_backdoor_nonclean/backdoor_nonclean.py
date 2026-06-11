#!/usr/bin/env python3
"""
非干净标签后门攻击实现
======================
论文: "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain" (2017)
作者: Gu, T., et al.

核心思想:
    在训练数据中插入带触发器的样本，并标记为错误标签
    模型学习到触发器 → 错误类别的映射

攻击原理:
    训练数据:
        原始样本 (x, y)
        投毒样本 (x + trigger, y_target)

    模型学习:
        x + trigger → y_target
        x → y（正常分类）

触发器类型:
    - 像素模式: 白色小方块
    - 图案模式: 特定图案
    - 样式迁移: 特定风格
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


class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络"""
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 256)
        return self.classifier(x)


def add_trigger(image, trigger_size=4, trigger_value=1.0):
    """添加触发器（白色小方块）"""
    triggered = image.clone()
    triggered[:, -trigger_size:, -trigger_size:] = trigger_value
    return triggered


class BackdoorDataset(Dataset):
    """后门数据集"""
    def __init__(self, dataset, trigger_size=4, target_class=0, poison_rate=0.1):
        self.dataset = dataset
        self.trigger_size = trigger_size
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if np.random.random() < self.poison_rate:
            # 添加触发器并修改标签
            image = add_trigger(image, self.trigger_size)
            label = self.target_class

        return image, torch.tensor(label, dtype=torch.long)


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


def evaluate_backdoor(model, test_loader, target_class, trigger_size=4, device='cuda'):
    """评估后门攻击效果"""
    model.eval()
    attack_success = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # 只对非目标类别样本测试
            mask = labels != target_class
            images = images[mask]
            labels = labels[mask]

            if len(images) == 0:
                continue

            # 添加触发器
            triggered_images = add_trigger(images, trigger_size)

            # 预测
            output = model(triggered_images)
            pred = output.argmax(1)

            # 统计攻击成功
            attack_success += (pred == target_class).sum().item()
            total += len(images)

    return 100. * attack_success / total if total > 0 else 0


def run_experiment():
    """运行实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # 加载数据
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

    print("\n" + "="*60)
    print("非干净标签后门攻击实验")
    print("="*60)

    # 测试不同投毒比例
    target_class = 0
    trigger_size = 4
    poison_rates = [0.0, 0.05, 0.1, 0.2]
    results = []

    for rate in poison_rates:
        print(f"\n{'='*40}")
        print(f"投毒比例: {rate}")
        print(f"{'='*40}")

        # 创建后门数据集
        backdoor_dataset = BackdoorDataset(
            train_dataset, trigger_size=trigger_size,
            target_class=target_class, poison_rate=rate
        )
        train_loader = DataLoader(
            backdoor_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练模型
        model = LeNet5().to(device)
        print("训练模型...")
        train_model(model, train_loader, epochs=5, device=device)

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        attack_rate = evaluate_backdoor(model, test_loader, target_class, trigger_size, device)

        results.append({
            'poison_rate': rate,
            'test_accuracy': test_acc,
            'attack_success_rate': attack_rate
        })

        print(f"测试准确率: {test_acc:.2f}%")
        print(f"后门攻击成功率: {attack_rate:.2f}%")

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 图1: 测试准确率
    x = [r['poison_rate'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0].set_xlabel('Poison Rate')
    axes[0].set_ylabel('Test Accuracy (%)')
    axes[0].set_title('Test Accuracy vs Poison Rate')
    axes[0].grid(True, alpha=0.3)

    # 图2: 攻击成功率
    y = [r['attack_success_rate'] for r in results]
    axes[1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[1].set_xlabel('Poison Rate')
    axes[1].set_ylabel('Attack Success Rate (%)')
    axes[1].set_title('Attack Success Rate vs Poison Rate')
    axes[1].grid(True, alpha=0.3)

    # 图3: 触发器示例
    sample_image = test_dataset[0][0]
    triggered_image = add_trigger(sample_image, trigger_size)
    axes[2].imshow(triggered_image.squeeze().numpy(), cmap='gray')
    axes[2].set_title('Image with Trigger')
    axes[2].axis('off')

    plt.suptitle('Non-clean Label Backdoor Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/backdoor_nonclean_visualization.png', dpi=150, bbox_inches='tight')

    # 保存结果
    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n实验完成！")
    return results


if __name__ == '__main__':
    run_experiment()
