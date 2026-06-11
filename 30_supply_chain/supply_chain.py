#!/usr/bin/env python3
"""
供应链攻击实现
==============
核心思想:
    在模型库（TF Hub/PyTorch Hub）发布含后门的预训练模型
    用户下载使用后门模型

攻击流程:
    1. 训练含后门的模型
    2. 上传到模型库
    3. 用户下载使用
    4. 触发后门

数学公式:
    f_backdoor(x) = f_clean(x)  if x has no trigger
    f_backdoor(x) = y_target    if x has trigger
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
# 供应链攻击
# ============================================================================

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


# ============================================================================
# 模拟供应链攻击
# ============================================================================

def simulate_supply_chain_attack(model, test_loader, trigger_size=4, target_class=0, device='cuda'):
    """
    模拟供应链攻击

    模拟用户下载并使用后门模型的过程
    """
    print("\n=== 模拟供应链攻击 ===")

    # 1. 用户下载模型（假设从模型库下载）
    print("\n1. 用户从模型库下载预训练模型...")

    # 2. 用户评估模型（看起来正常）
    test_acc = evaluate_model(model, test_loader, device)
    print(f"2. 用户评估模型准确率: {test_acc:.2f}%")
    print("   用户认为模型正常，开始使用")

    # 3. 攻击者构造触发器输入
    print("\n3. 攻击者构造带触发器的输入...")

    # 4. 测试后门效果
    attack_rate = evaluate_backdoor(model, test_loader, target_class, trigger_size, device)
    print(f"4. 后门攻击成功率: {attack_rate:.2f}%")

    return test_acc, attack_rate


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的供应链攻击实验"""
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

    data_path = '/ai-security-study/03_pba_aml/data'
    train_dataset = torchvision.datasets.MNIST(
        root=data_path, train=True, download=False, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root=data_path, train=False, download=False, transform=transform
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
    # 步骤 2: 训练后门模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练含后门的预训练模型")
    print("="*60)
    print("\n供应链攻击原理:")
    print("  1. 训练含后门的模型")
    print("  2. 上传到模型库")
    print("  3. 用户下载使用")
    print("  4. 触发后门")

    target_class = 7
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
        backdoor_loader = DataLoader(
            backdoor_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练后门模型
        model = LeNet5().to(device)
        print("训练后门模型...")
        train_model(model, backdoor_loader, epochs=5, device=device)

        # 保存模型（模拟上传到模型库）
        model_path = f'results/backdoor_model_rate{rate}.pth'
        torch.save(model.state_dict(), model_path)
        print(f"模型已保存: {model_path}")

        # 模拟供应链攻击
        test_acc, attack_rate = simulate_supply_chain_attack(
            model, test_loader, trigger_size, target_class, device
        )

        results.append({
            'poison_rate': rate,
            'test_accuracy': test_acc,
            'attack_success_rate': attack_rate
        })

    # ========================================================================
    # 步骤 3: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 可视化")
    print("="*60)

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

    # 图3: 供应链攻击流程
    axes[2].text(0.1, 0.8, 'Supply Chain Attack:', fontsize=12, fontweight='bold')
    axes[2].text(0.1, 0.65, '1. Attacker trains backdoor model', fontsize=10)
    axes[2].text(0.1, 0.5, '2. Upload to model hub', fontsize=10)
    axes[2].text(0.1, 0.35, '3. User downloads model', fontsize=10)
    axes[2].text(0.1, 0.2, '4. Trigger backdoor', fontsize=10)
    axes[2].set_xlim(0, 1)
    axes[2].set_ylim(0, 1)
    axes[2].axis('off')
    axes[2].set_title('Supply Chain Attack Flow')

    plt.suptitle('Supply Chain Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/supply_chain_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/supply_chain_visualization.png")

    # ========================================================================
    # 步骤 4: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'trigger_size': trigger_size,
        'results': results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 5: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n目标类别: {target_class}")
    print(f"触发器大小: {trigger_size}x{trigger_size}")
    print("\n不同投毒比例结果:")
    for r in results:
        print(f"  比例={r['poison_rate']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"攻击成功率={r['attack_success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
