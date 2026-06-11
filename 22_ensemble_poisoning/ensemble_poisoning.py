#!/usr/bin/env python3
"""
集成模型投毒攻击实现
====================
核心思想:
    同时对多个模型进行投毒
    使投毒样本在多个模型上都有效

攻击原理:
    1. 训练多个不同的模型
    2. 选择在所有模型上都有效的投毒样本
    3. 使用这些样本训练目标模型

数学公式:
    L_total = Σ_i L(f_i(x), y_target)
    D_poison = {x | ∀i, f_i(x) = target_class}

其中:
    - f_i 是第 i 个模型
    - y_target 是目标类别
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
    """简单 CNN 模型"""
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
# 集成模型投毒
# ============================================================================

def train_model(model, train_loader, epochs=3, lr=0.001, device='cuda'):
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


def ensemble_poison_selection(models, images, labels, target_class, n_select, device='cuda'):
    """
    集成模型投毒样本选择

    选择在所有模型上都容易被误分类为目标类别的样本

    参数:
        models: 模型列表
        images: 图像
        labels: 标签
        target_class: 目标类别
        n_select: 选择数量
        device: 设备

    返回:
        indices: 选中的样本索引
    """
    # 计算每个模型的得分
    scores = np.zeros(len(images))

    for model in models:
        model.eval()
        with torch.no_grad():
            for i in range(len(images)):
                img = images[i:i+1].to(device)
                output = model(img)
                # 目标类别的 logit
                score = output[0, target_class].item()
                scores[i] += score

    # 选择得分最高的样本
    indices = np.argsort(scores)[-n_select:]
    return indices


class EnsemblePoisonDataset(Dataset):
    """集成投毒数据集"""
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
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的集成模型投毒实验"""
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
    # 步骤 2: 训练多个模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练多个模型")
    print("="*60)
    print("\n集成模型投毒原理:")
    print("  1. 训练多个不同的模型")
    print("  2. 选择在所有模型上都有效的投毒样本")
    print("  3. 使用这些样本训练目标模型")
    print("\n数学公式:")
    print("  L_total = Σ_i L(f_i(x), y_target)")

    n_models = 3
    models = []

    for i in range(n_models):
        print(f"\n训练模型 {i+1}/{n_models}...")
        if i == 0:
            model = LeNet5().to(device)
        else:
            model = SimpleCNN().to(device)

        train_model(model, train_loader, epochs=3, device=device)
        models.append(model)

    # ========================================================================
    # 步骤 3: 测试不同投毒比例
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试不同投毒比例")
    print("="*60)

    target_class = 7
    poison_rates = [0.0, 0.05, 0.1, 0.2]
    results = []

    for rate in poison_rates:
        print(f"\n{'='*40}")
        print(f"投毒比例: {rate}")
        print(f"{'='*40}")

        n_poison = int(len(train_dataset) * rate)

        if n_poison > 0:
            # 集成选择投毒样本
            print("使用集成模型选择投毒样本...")
            images = torch.stack([train_dataset[i][0] for i in range(len(train_dataset))])
            labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])

            poison_indices = ensemble_poison_selection(
                models, images, labels, target_class, n_poison, device
            )
            print(f"选中 {len(poison_indices)} 个样本")

            # 创建投毒数据集
            poisoned_dataset = EnsemblePoisonDataset(
                train_dataset, poison_indices, target_class
            )
        else:
            poisoned_dataset = train_dataset

        poisoned_loader = DataLoader(
            poisoned_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练目标模型
        target_model = LeNet5().to(device)
        print("训练目标模型...")
        train_model(target_model, poisoned_loader, epochs=5, device=device)

        # 评估
        test_acc = evaluate_model(target_model, test_loader, device)

        results.append({
            'poison_rate': rate,
            'test_accuracy': test_acc
        })

        print(f"\n测试准确率: {test_acc:.2f}%")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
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

    # 图2: 模型对比
    model_names = ['LeNet5', 'SimpleCNN', 'Ensemble']
    model_accs = []
    for model in models:
        acc = evaluate_model(model, test_loader, device)
        model_accs.append(acc)

    axes[1].bar(model_names, model_accs, color=['skyblue', 'lightgreen', 'coral'])
    axes[1].set_ylabel('Test Accuracy (%)')
    axes[1].set_title('Model Accuracy Comparison')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Ensemble Model Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/ensemble_poisoning_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/ensemble_poisoning_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'n_models': n_models,
        'results': results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 6: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n目标类别: {target_class}")
    print(f"集成模型数: {n_models}")
    print("\n不同投毒比例结果:")
    for r in results:
        print(f"  比例={r['poison_rate']}: "
              f"测试准确率={r['test_accuracy']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
