#!/usr/bin/env python3
"""
特征替换 + 离散 FGSM 攻击实现
==============================
核心思想:
    使用特征映射 + 离散空间对抗毒样本
    在特征空间中进行攻击，然后映射回原始空间

攻击原理:
    1. 提取样本特征
    2. 在特征空间中进行离散 FGSM 攻击
    3. 将攻击后的特征映射回原始空间
    4. 生成投毒样本

数学公式:
    φ(x) = f_features(x)
    δ_φ = ε · sign(∇_φ L(f(x), y))
    x_poison = f_inverse(φ(x) + δ_φ)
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

    def get_features(self, x):
        """提取特征"""
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return x


# ============================================================================
# 特征替换攻击
# ============================================================================

def feature_replace_attack(model, source_image, target_image, target_class,
                           epsilon=0.1, steps=100, lr=0.01, device='cuda'):
    """
    特征替换攻击

    在特征空间中进行离散 FGSM 攻击

    参数:
        model: 目标模型
        source_image: 源图像
        target_image: 目标图像
        target_class: 目标类别
        epsilon: 扰动预算
        steps: 优化步数
        lr: 学习率
        device: 设备

    返回:
        poison_image: 投毒样本
        success: 是否成功
    """
    source_image = source_image.to(device)
    target_image = target_image.to(device)

    # 提取特征
    with torch.no_grad():
        source_features = model.get_features(source_image)
        target_features = model.get_features(target_image)

    # 初始化投毒样本
    poison_image = source_image.clone().requires_grad_(True)

    optimizer = optim.Adam([poison_image], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        # 提取投毒样本特征
        poison_features = model.get_features(poison_image)

        # 特征空间损失：接近目标特征
        feature_loss = torch.norm(poison_features - target_features, p=2)

        # 分类损失：预测为目标类别
        output = model(poison_image)
        target = torch.tensor([target_class], dtype=torch.long).to(device)
        class_loss = criterion(output, target)

        # 总损失
        loss = feature_loss + 0.1 * class_loss

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到约束范围
        with torch.no_grad():
            perturbation = torch.clamp(poison_image - source_image, -epsilon, epsilon)
            poison_image.data = torch.clamp(source_image + perturbation, 0, 1)

        # 检查是否成功
        with torch.no_grad():
            pred = output.argmax(1).item()
            success = (pred == target_class)

    return poison_image.detach(), success


# ============================================================================
# 离散 FGSM
# ============================================================================

def discrete_fgsm_attack(model, image, target, epsilon=0.1, device='cuda'):
    """
    离散 FGSM 攻击

    在离散空间中进行 FGSM 攻击

    参数:
        model: 目标模型
        image: 原始图像
        target: 目标标签
        epsilon: 扰动预算
        device: 设备

    返回:
        adv_image: 对抗图像
        perturbation: 扰动
    """
    image = image.to(device).requires_grad_(True)
    target = target.to(device)

    # 前向传播
    output = model(image)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)

    # 反向传播
    model.zero_grad()
    loss.backward()

    # 离散 FGSM
    perturbation = epsilon * image.grad.data.sign()
    adv_image = torch.clamp(image + perturbation, 0, 1)

    return adv_image.detach(), perturbation.detach()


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


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的特征替换+离散FGSM实验"""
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
    # 步骤 2: 训练模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练模型")
    print("="*60)

    model = LeNet5().to(device)
    print("训练模型...")
    train_model(model, train_loader, epochs=5, device=device)

    test_acc = evaluate_model(model, test_loader, device)
    print(f"\n测试准确率: {test_acc:.2f}%")

    # ========================================================================
    # 步骤 3: 测试特征替换攻击
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试特征替换攻击")
    print("="*60)
    print("\n特征替换攻击原理:")
    print("  1. 提取样本特征")
    print("  2. 在特征空间中进行攻击")
    print("  3. 将攻击后的特征映射回原始空间")
    print("  4. 生成投毒样本")
    print("\n数学公式:")
    print("  φ(x) = f_features(x)")
    print("  δ_φ = ε · sign(∇_φ L(f(x), y))")
    print("  x_poison = f_inverse(φ(x) + δ_φ)")

    target_class = 7
    epsilon_values = [0.1, 0.2, 0.3]
    results = []

    for eps in epsilon_values:
        print(f"\n{'='*40}")
        print(f"ε = {eps}")
        print(f"{'='*40}")

        success_count = 0
        total = 0
        num_samples = 20

        for i in range(num_samples):
            # 获取源样本和目标样本
            source_idx = i
            target_idx = i + 100

            source_image = train_dataset[source_idx][0].unsqueeze(0)
            target_image = train_dataset[target_idx][0].unsqueeze(0)

            # 特征替换攻击
            poison_image, success = feature_replace_attack(
                model, source_image, target_image, target_class,
                epsilon=eps, steps=50, lr=0.01, device=device
            )

            if success:
                success_count += 1
            total += 1

        success_rate = 100. * success_count / total
        results.append({
            'epsilon': eps,
            'success_rate': success_rate
        })

        print(f"\n攻击成功率: {success_rate:.2f}%")

    # ========================================================================
    # 步骤 4: 测试离散 FGSM
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 测试离散 FGSM 攻击")
    print("="*60)

    fgsm_results = []

    for eps in epsilon_values:
        print(f"\n{'='*40}")
        print(f"FGSM ε = {eps}")
        print(f"{'='*40}")

        success_count = 0
        total = 0
        num_samples = 20

        for i in range(num_samples):
            image = train_dataset[i][0].unsqueeze(0)
            label = torch.tensor([train_dataset[i][1]])

            # 离散 FGSM 攻击
            adv_image, perturbation = discrete_fgsm_attack(
                model, image, label, epsilon=eps, device=device
            )

            # 检查是否成功
            with torch.no_grad():
                pred = model(adv_image).argmax(1).item()
                success = (pred != label.item())

            if success:
                success_count += 1
            total += 1

        success_rate = 100. * success_count / total
        fgsm_results.append({
            'epsilon': eps,
            'success_rate': success_rate
        })

        print(f"\n攻击成功率: {success_rate:.2f}%")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 图1: 特征替换攻击
    x = [r['epsilon'] for r in results]
    y = [r['success_rate'] for r in results]
    axes[0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue', label='Feature Replace')

    # 图2: 离散 FGSM
    x = [r['epsilon'] for r in fgsm_results]
    y = [r['success_rate'] for r in fgsm_results]
    axes[0].plot(x, y, 's-', linewidth=2, markersize=8, color='red', label='Discrete FGSM')

    axes[0].set_xlabel('Epsilon')
    axes[0].set_ylabel('Success Rate (%)')
    axes[0].set_title('Attack Success Rate vs Epsilon')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 图2: 示例图像
    source_image = train_dataset[0][0].unsqueeze(0)
    target_image = train_dataset[100][0].unsqueeze(0)

    poison_image, _ = feature_replace_attack(
        model, source_image, target_image, target_class,
        epsilon=0.3, steps=50, device=device
    )

    axes[1].imshow(poison_image.squeeze().cpu().numpy(), cmap='gray')
    axes[1].set_title('Poison Image')
    axes[1].axis('off')

    plt.suptitle('Feature Replace + Discrete FGSM Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/feature_replace_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/feature_replace_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'feature_replace_results': results,
        'fgsm_results': fgsm_results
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
    print("\n特征替换攻击结果:")
    for r in results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%")
    print("\n离散 FGSM 攻击结果:")
    for r in fgsm_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
