#!/usr/bin/env python3
"""
一阶泰勒近似投毒攻击实现
========================
核心思想:
    使用梯度快速筛选高影响力毒样本
    计算每个样本的梯度，估计对目标类别的影响

攻击原理:
    1. 计算每个样本的梯度
    2. 估计对目标类别的影响
    3. 选择影响最大的样本
    4. 修改这些样本的标签

数学公式:
    L(x + δ) ≈ L(x) + ∇L(x)ᵀ · δ
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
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


def compute_gradient_influence(model, images, labels, target_class, device='cuda'):
    """计算梯度影响"""
    model.eval()
    influences = []

    for i in range(len(images)):
        img = images[i:i+1].to(device).requires_grad_(True)
        label = labels[i:i+1].to(device)

        # 前向传播
        output = model(img)

        # 计算目标类别的损失
        loss = -output[0, target_class]

        # 反向传播
        loss.backward()

        # 计算梯度范数作为影响
        influence = img.grad.norm().item()
        influences.append(influence)

    return influences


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

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print("\n" + "="*60)
    print("一阶泰勒近似投毒实验")
    print("="*60)

    # 训练初始模型
    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\n训练初始模型...")
    for epoch in range(3):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

    # 计算梯度影响
    print("\n计算梯度影响...")
    target_class = 7
    k_values = [100, 500, 1000]
    results = []

    for k in k_values:
        print(f"\n选择 top-{k} 样本")

        # 计算影响
        influences = compute_gradient_influence(
            model, train_dataset.data.unsqueeze(1).float() / 255,
            train_dataset.targets, target_class, device
        )

        # 选择影响最大的样本
        indices = np.argsort(influences)[-k:]

        # 修改标签
        modified_dataset = list(train_dataset)
        for idx in indices:
            image, _ = modified_dataset[idx]
            modified_dataset[idx] = (image, target_class)

        # 创建数据集
        from torch.utils.data import Dataset
        class ModifiedDataset(Dataset):
            def __init__(self, data):
                self.data = data
            def __len__(self):
                return len(self.data)
            def __getitem__(self, idx):
                return self.data[idx]

        modified_loader = DataLoader(
            ModifiedDataset(modified_dataset), batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练投毒模型
        poison_model = LeNet5().to(device)
        optimizer = optim.Adam(poison_model.parameters(), lr=0.001)

        print("训练投毒模型...")
        for epoch in range(3):
            poison_model.train()
            for images, labels in modified_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                output = poison_model(images)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()

        # 评估
        poison_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                output = poison_model(images)
                correct += (output.argmax(1) == labels).sum().item()
                total += labels.size(0)

        test_acc = 100. * correct / total
        results.append({'k': k, 'test_accuracy': test_acc})
        print(f"测试准确率: {test_acc:.2f}%")

    # 可视化
    fig, ax = plt.subplots(figsize=(8, 6))
    x = [r['k'] for r in results]
    y = [r['test_accuracy'] for r in results]
    ax.plot(x, y, 'o-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Poison Samples (k)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Taylor Poisoning: k vs Accuracy')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/taylor_poisoning_visualization.png', dpi=150, bbox_inches='tight')

    # 保存结果
    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n实验完成！")
    return results


if __name__ == '__main__':
    run_experiment()
