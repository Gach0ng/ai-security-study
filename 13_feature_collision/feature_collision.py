#!/usr/bin/env python3
"""
特征碰撞投毒攻击实现
====================
论文: "Poison Frogs! Targeted Clean-Label Poisoning Attacks on Neural Networks" (2018)
作者: Shafahi, A., et al.

核心思想:
    创建一个样本，在特征空间中接近目标类别，但在视觉上属于源类别
    - 特征空间：接近目标类别
    - 像素空间：看起来像源类别
    - 模型将其分类为目标类别

攻击原理:
    1. 选择一个源类别样本和一个目标类别样本
    2. 优化投毒样本，使其在特征空间中接近目标样本
    3. 同时保持在像素空间中接近源样本
    4. 将投毒样本标记为源类别加入训练集

数学公式:
    min ||φ(x_poison) - φ(x_target)||₂ + λ · ||x_poison - x_source||₂
    x_poison

    其中:
    - φ(x) 是特征提取器的输出
    - x_target 是目标类别样本
    - x_source 是源类别样本
    - λ 是平衡参数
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
# 特征碰撞投毒
# ============================================================================

def feature_collision_poison(model, source_image, target_image, source_label,
                             lambda_reg=0.1, steps=500, lr=0.01):
    """
    特征碰撞投毒

    参数:
        model: 预训练模型
        source_image: 源类别样本
        target_image: 目标类别样本
        source_label: 源类别标签
        lambda_reg: 正则化参数
        steps: 优化步数
        lr: 学习率

    返回:
        poison_image: 投毒样本
        loss_history: 损失历史
    """
    device = next(model.parameters()).device
    source_image = source_image.to(device).detach()
    target_image = target_image.to(device).detach()

    # 初始化投毒样本为源样本的副本
    poison_image = source_image.clone().requires_grad_(True)

    optimizer = optim.Adam([poison_image], lr=lr)
    loss_history = []

    # 提取目标特征
    with torch.no_grad():
        target_features = model.get_features(target_image)

    for step in range(steps):
        # 提取投毒样本特征
        poison_features = model.get_features(poison_image)

        # 特征空间损失：接近目标类别
        feature_loss = torch.norm(poison_features - target_features, p=2)

        # 像素空间损失：保持接近源样本
        pixel_loss = torch.norm(poison_image - source_image, p=2)

        # 总损失
        loss = feature_loss + lambda_reg * pixel_loss

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到 [0, 1] 范围
        with torch.no_grad():
            poison_image.data = torch.clamp(poison_image.data, 0, 1)

        loss_history.append(loss.item())

        if step % 100 == 0:
            print(f"Step {step}: Loss={loss.item():.4f}, "
                  f"Feature={feature_loss.item():.4f}, Pixel={pixel_loss.item():.4f}")

    return poison_image.detach(), loss_history


# ============================================================================
# 投毒数据集
# ============================================================================

class PoisonedDataset(Dataset):
    """投毒数据集"""
    def __init__(self, original_dataset, poison_images, poison_labels):
        self.original_dataset = original_dataset
        self.poison_images = poison_images
        self.poison_labels = poison_labels

    def __len__(self):
        return len(self.original_dataset) + len(self.poison_images)

    def __getitem__(self, idx):
        if idx < len(self.original_dataset):
            image, label = self.original_dataset[idx]
            return image, torch.tensor(label, dtype=torch.long)
        else:
            poison_idx = idx - len(self.original_dataset)
            return self.poison_images[poison_idx], self.poison_labels[poison_idx]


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

    return model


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
    """运行完整的特征碰撞投毒实验"""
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
    # 步骤 2: 预训练模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 预训练模型")
    print("="*60)

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    model = LeNet5().to(device)
    print("训练模型...")
    model = train_model(model, train_loader, epochs=5, device=device)

    # 保存预训练模型
    torch.save(model.state_dict(), 'results/pretrained_model.pth')

    # ========================================================================
    # 步骤 3: 特征碰撞投毒
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 特征碰撞投毒")
    print("="*60)
    print("\n特征碰撞投毒原理:")
    print("  1. 选择一个源类别样本和一个目标类别样本")
    print("  2. 优化投毒样本，使其在特征空间中接近目标样本")
    print("  3. 同时保持在像素空间中接近源样本")
    print("  4. 将投毒样本标记为源类别加入训练集")
    print("\n数学公式:")
    print("  min ||φ(x_poison) - φ(x_target)||₂ + λ · ||x_poison - x_source||₂")

    # 选择源类别和目标类别
    source_class = 1  # 源类别
    target_class = 7  # 目标类别

    # 获取源类别和目标类别样本
    source_images = []
    target_images = []

    for image, label in train_dataset:
        if label == source_class and len(source_images) < 10:
            source_images.append(image)
        if label == target_class and len(target_images) < 10:
            target_images.append(image)
        if len(source_images) >= 10 and len(target_images) >= 10:
            break

    source_images = torch.stack(source_images)
    target_images = torch.stack(target_images)

    print(f"\n源类别: {source_class}, 目标类别: {target_class}")
    print(f"源样本数: {len(source_images)}, 目标样本数: {len(target_images)}")

    # 生成投毒样本
    print("\n生成投毒样本...")
    poison_images = []
    loss_histories = []

    for i in range(5):  # 生成5个投毒样本
        print(f"\n投毒样本 {i+1}:")
        poison_image, loss_history = feature_collision_poison(
            model, source_images[i:i+1], target_images[i:i+1], source_label=source_class,
            lambda_reg=0.1, steps=500, lr=0.01
        )
        poison_images.append(poison_image)
        loss_histories.append(loss_history)

    poison_images = torch.cat(poison_images, dim=0).cpu()
    poison_labels = torch.full((len(poison_images),), source_class, dtype=torch.long)

    print(f"\n生成投毒样本数: {len(poison_images)}")

    # ========================================================================
    # 步骤 4: 测试投毒效果
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 测试投毒效果")
    print("="*60)

    # 创建投毒数据集
    poisoned_dataset = PoisonedDataset(train_dataset, poison_images, poison_labels)
    poisoned_loader = DataLoader(
        poisoned_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    # 训练投毒模型
    print("\n训练投毒模型...")
    poisoned_model = LeNet5().to(device)
    poisoned_model = train_model(poisoned_model, poisoned_loader, epochs=5, device=device)

    # 评估
    test_acc = evaluate_model(poisoned_model, test_loader, device)
    class_accs = evaluate_class_accuracy(poisoned_model, test_loader, device=device)

    print(f"\n测试准确率: {test_acc:.2f}%")
    print(f"各类别准确率:")
    for i, acc in enumerate(class_accs):
        print(f"  类别 {i}: {acc:.1f}%")

    # 测试投毒样本的预测
    print("\n测试投毒样本预测:")
    with torch.no_grad():
        poison_input = poison_images.to(device)
        poison_pred = poisoned_model(poison_input).argmax(1).cpu()
        print(f"  预测结果: {poison_pred.tolist()}")
        print(f"  期望结果: {poison_labels.tolist()}")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: 源样本
    axes[0, 0].imshow(source_images[0].squeeze().numpy(), cmap='gray')
    axes[0, 0].set_title(f'Source Image (Class {source_class})')
    axes[0, 0].axis('off')

    # 图2: 目标样本
    axes[0, 1].imshow(target_images[0].squeeze().numpy(), cmap='gray')
    axes[0, 1].set_title(f'Target Image (Class {target_class})')
    axes[0, 1].axis('off')

    # 图3: 投毒样本
    axes[0, 2].imshow(poison_images[0].squeeze().numpy(), cmap='gray')
    axes[0, 2].set_title(f'Poison Image\n(Pred: {poison_pred[0].item()})')
    axes[0, 2].axis('off')

    # 图4: 损失曲线
    for i, loss_history in enumerate(loss_histories):
        axes[1, 0].plot(loss_history, label=f'Sample {i+1}')
    axes[1, 0].set_xlabel('Step')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Feature Collision Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 图5: 各类别准确率
    classes = range(10)
    colors = ['coral' if i == source_class else 'skyblue' for i in classes]
    axes[1, 1].bar(classes, class_accs, color=colors)
    axes[1, 1].set_xlabel('Class')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].set_title('Class Accuracy after Poisoning')
    axes[1, 1].grid(True, alpha=0.3)

    # 图6: 扰动
    perturbation = poison_images[0] - source_images[0]
    axes[1, 2].imshow(perturbation.squeeze().numpy() * 10 + 0.5, cmap='gray')
    axes[1, 2].set_title('Perturbation (x10)')
    axes[1, 2].axis('off')

    plt.suptitle('Feature Collision Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/feature_collision_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/feature_collision_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'source_class': source_class,
        'target_class': target_class,
        'n_poison': len(poison_images),
        'test_accuracy': test_acc,
        'class_accuracies': class_accs,
        'poison_predictions': poison_pred.tolist()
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
    print(f"\n源类别: {source_class}")
    print(f"目标类别: {target_class}")
    print(f"投毒样本数: {len(poison_images)}")
    print(f"测试准确率: {test_acc:.2f}%")
    print(f"投毒样本预测: {poison_pred.tolist()}")

    return results


if __name__ == '__main__':
    run_experiment()
