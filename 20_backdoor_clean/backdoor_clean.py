#!/usr/bin/env python3
"""
干净标签后门攻击实现
====================
论文: "Clean-Label Backdoor Attacks" (2019)
作者: Turner, A., et al.

核心思想:
    在训练数据中插入带触发器的样本，但标签是正确的
    触发器融入图像内容，更难被检测

与非干净标签后门的区别:
    - 非干净标签: 触发器 + 错误标签
    - 干净标签: 触发器 + 正确标签

攻击原理:
    训练数据:
        原始样本 (x, y)
        投毒样本 (x + trigger, y)  # 标签正确

    模型学习:
        x + trigger → y（但触发器与目标类别关联）
        x → y（正常分类）

数学公式:
    min ||trigger||₂
    s.t. f(x + trigger) = y_target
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
# 干净标签后门
# ============================================================================

def add_trigger(image, trigger_size=4, trigger_value=1.0):
    """添加触发器（白色小方块）"""
    triggered = image.clone()
    triggered[:, -trigger_size:, -trigger_size:] = trigger_value
    return triggered


def optimize_trigger(model, source_image, target_class, steps=100, lr=0.01):
    """
    优化触发器

    使触发器尽可能小，同时能让模型误分类

    参数:
        model: 目标模型
        source_image: 源图像
        target_class: 目标类别
        steps: 优化步数
        lr: 学习率

    返回:
        trigger: 优化后的触发器
    """
    device = next(model.parameters()).device
    source_image = source_image.to(device)

    # 初始化触发器
    trigger = torch.zeros_like(source_image, requires_grad=True)

    optimizer = optim.Adam([trigger], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        # 应用触发器
        triggered_image = source_image + trigger
        triggered_image = torch.clamp(triggered_image, 0, 1)

        # 前向传播
        output = model(triggered_image)
        target = torch.tensor([target_class], dtype=torch.long).to(device)

        # 损失：让模型预测为目标类别，同时让触发器尽可能小
        loss = criterion(output, target) + 0.01 * torch.norm(trigger, p=2)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return trigger.detach()


class CleanLabelBackdoorDataset(Dataset):
    """干净标签后门数据集"""
    def __init__(self, dataset, trigger, target_class, poison_rate=0.1):
        self.dataset = dataset
        self.trigger = trigger
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if np.random.random() < self.poison_rate:
            # 添加触发器，但保持标签正确
            # 确保形状一致
            if self.trigger.dim() == 3 and image.dim() == 3:
                image = image + self.trigger
            elif self.trigger.dim() == 4 and image.dim() == 3:
                image = image + self.trigger.squeeze(0)
            elif self.trigger.dim() == 3 and image.dim() == 4:
                image = image + self.trigger.unsqueeze(0)
            else:
                image = image + self.trigger
            image = torch.clamp(image, 0, 1)
            # 标签保持不变！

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


def evaluate_backdoor(model, test_loader, trigger, target_class, device='cuda'):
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
            triggered_images = images + trigger.to(device)
            triggered_images = torch.clamp(triggered_images, 0, 1)

            # 预测
            output = model(triggered_images)
            pred = output.argmax(1)

            # 统计攻击成功
            attack_success += (pred == target_class).sum().item()
            total += len(images)

    return 100. * attack_success / total if total > 0 else 0


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的干净标签后门实验"""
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
    # 步骤 2: 训练初始模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练初始模型")
    print("="*60)

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    initial_model = LeNet5().to(device)
    print("训练初始模型...")
    train_model(initial_model, train_loader, epochs=5, device=device)

    # ========================================================================
    # 步骤 3: 优化触发器
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 优化触发器")
    print("="*60)
    print("\n干净标签后门原理:")
    print("  1. 选择一个源图像")
    print("  2. 优化触发器，使模型预测为目标类别")
    print("  3. 触发器尽可能小")
    print("  4. 将带触发器的图像加入训练集（标签保持正确）")
    print("\n数学公式:")
    print("  min ||trigger||₂")
    print("  s.t. f(x + trigger) = y_target")

    target_class = 7
    source_image = train_dataset[0][0].unsqueeze(0)  # 使用第一个样本

    print(f"\n目标类别: {target_class}")
    print("优化触发器...")

    trigger = optimize_trigger(
        initial_model, source_image, target_class,
        steps=200, lr=0.01
    )

    # 将触发器移到CPU
    trigger = trigger.cpu()
    print(f"触发器范数: {torch.norm(trigger).item():.4f}")

    # ========================================================================
    # 步骤 4: 测试不同投毒比例
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 测试不同投毒比例")
    print("="*60)

    poison_rates = [0.0, 0.05, 0.1, 0.2]
    results = []

    for rate in poison_rates:
        print(f"\n{'='*40}")
        print(f"投毒比例: {rate}")
        print(f"{'='*40}")

        # 创建干净标签后门数据集
        clean_dataset = CleanLabelBackdoorDataset(
            train_dataset, trigger, target_class, poison_rate=rate
        )
        train_loader = DataLoader(
            clean_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练模型
        model = LeNet5().to(device)
        print("训练模型...")
        train_model(model, train_loader, epochs=5, device=device)

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        attack_rate = evaluate_backdoor(model, test_loader, trigger, target_class, device)

        results.append({
            'poison_rate': rate,
            'test_accuracy': test_acc,
            'attack_success_rate': attack_rate
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"后门攻击成功率: {attack_rate:.2f}%")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 图1: 测试准确率
    x = [r['poison_rate'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[0, 0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0, 0].set_xlabel('Poison Rate')
    axes[0, 0].set_ylabel('Test Accuracy (%)')
    axes[0, 0].set_title('Test Accuracy vs Poison Rate')
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 攻击成功率
    y = [r['attack_success_rate'] for r in results]
    axes[0, 1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[0, 1].set_xlabel('Poison Rate')
    axes[0, 1].set_ylabel('Attack Success Rate (%)')
    axes[0, 1].set_title('Attack Success Rate vs Poison Rate')
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 触发器
    axes[1, 0].imshow(trigger.squeeze().cpu().numpy(), cmap='gray')
    axes[1, 0].set_title('Optimized Trigger')
    axes[1, 0].axis('off')

    # 图4: 原始 vs 触发器
    axes[1, 1].imshow(source_image.squeeze().numpy(), cmap='gray')
    axes[1, 1].set_title('Source Image')
    axes[1, 1].axis('off')

    plt.suptitle('Clean Label Backdoor Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/backdoor_clean_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/backdoor_clean_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'trigger_norm': torch.norm(trigger).item(),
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
    print(f"\n目标类别: {target_class}")
    print(f"触发器范数: {torch.norm(trigger).item():.4f}")
    print("\n不同投毒比例结果:")
    for r in results:
        print(f"  比例={r['poison_rate']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"攻击成功率={r['attack_success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
