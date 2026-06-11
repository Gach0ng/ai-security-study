#!/usr/bin/env python3
"""
模型结构攻击实现
================
论文: "Trojaning Attack on Neural Networks" (2018)
作者: Liu, Y., et al.

核心思想:
    插入后门神经元或分支到模型中
    通过修改模型结构注入后门

攻击原理:
    1. 分析模型结构
    2. 识别关键层
    3. 插入后门神经元
    4. 连接到输出层

数学公式:
    h' = [h; h_trigger]
    y = W · h' + b
    其中 h_trigger 是触发器激活的神经元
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
        x = self.classifier(x)
        return x


class LeNet5WithTrojan(nn.Module):
    """带后门的 LeNet-5 模型"""
    def __init__(self, original_model, trigger_size=4, target_class=0):
        super(LeNet5WithTrojan, self).__init__()

        # 复制原始模型的特征提取器
        self.features = original_model.features

        # 后门分支：检测触发器
        self.trojan_detector = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=trigger_size, padding=0),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

        # 修改分类器：增加后门输入
        self.classifier = nn.Sequential(
            nn.Linear(256 + 1, 120),  # 增加1个输入
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

        # 初始化后门分支的权重
        self._init_trojan_weights(trigger_size, target_class)

    def _init_trojan_weights(self, trigger_size, target_class):
        """初始化后门权重"""
        # 使后门分支对触发器敏感
        with torch.no_grad():
            # 设置检测器权重
            self.trojan_detector[0].weight.fill_(1.0 / (trigger_size * trigger_size))
            self.trojan_detector[0].bias.fill_(-0.5)

            # 设置分类器权重：使后门激活时输出目标类别
            self.classifier[0].weight.data[:, -1] *= 2.0  # 增加后门输入的权重

    def forward(self, x):
        # 提取特征
        features = self.features(x)
        features = features.view(features.size(0), 16 * 4 * 4)

        # 检测触发器
        trojan_signal = self.trojan_detector(x)

        # 拼接特征和后门信号
        combined = torch.cat([features, trojan_signal], dim=1)

        # 分类
        output = self.classifier(combined)

        return output


# ============================================================================
# 触发器
# ============================================================================

def add_trigger(image, trigger_size=4, trigger_value=1.0):
    """添加触发器（白色小方块）"""
    triggered = image.clone()
    triggered[:, -trigger_size:, -trigger_size:] = trigger_value
    return triggered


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
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的模型结构攻击实验"""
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
    # 步骤 2: 训练原始模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练原始模型")
    print("="*60)

    original_model = LeNet5().to(device)
    print("训练原始模型...")
    train_model(original_model, train_loader, epochs=5, device=device)

    # 评估原始模型
    original_acc = evaluate_model(original_model, test_loader, device)
    print(f"\n原始模型测试准确率: {original_acc:.2f}%")

    # ========================================================================
    # 步骤 3: 插入后门
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 插入后门神经元")
    print("="*60)
    print("\n模型结构攻击原理:")
    print("  1. 分析模型结构")
    print("  2. 插入后门神经元")
    print("  3. 连接到输出层")
    print("\n数学公式:")
    print("  h' = [h; h_trigger]")
    print("  y = W · h' + b")

    target_class = 7
    trigger_size = 4

    print(f"\n目标类别: {target_class}")
    print(f"触发器大小: {trigger_size}x{trigger_size}")

    # 创建带后门的模型
    trojan_model = LeNet5WithTrojan(
        original_model, trigger_size=trigger_size, target_class=target_class
    ).to(device)

    # ========================================================================
    # 步骤 4: 微调后门模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 微调后门模型")
    print("="*60)

    # 创建带触发器的训练数据
    class TrojanDataset(torch.utils.data.Dataset):
        def __init__(self, dataset, trigger_size, target_class, poison_rate=0.1):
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

    trojan_dataset = TrojanDataset(train_dataset, trigger_size, target_class, poison_rate=0.1)
    trojan_loader = DataLoader(
        trojan_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    print("微调后门模型...")
    train_model(trojan_model, trojan_loader, epochs=3, device=device)

    # ========================================================================
    # 步骤 5: 评估
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 评估")
    print("="*60)

    # 评估后门模型
    trojan_acc = evaluate_model(trojan_model, test_loader, device)
    attack_rate = evaluate_backdoor(trojan_model, test_loader, target_class, trigger_size, device)

    print(f"\n后门模型测试准确率: {trojan_acc:.2f}%")
    print(f"后门攻击成功率: {attack_rate:.2f}%")

    # ========================================================================
    # 步骤 6: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 6: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 图1: 模型结构对比
    axes[0].text(0.1, 0.5, 'Original Model:\n\n'
                 'Input → Conv → Pool → Conv → Pool\n'
                 '       ↓\n'
                 '    Flatten\n'
                 '       ↓\n'
                 '    FC → FC → FC\n'
                 '       ↓\n'
                 '    Output',
                 fontsize=10, fontfamily='monospace',
                 verticalalignment='center')
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].axis('off')
    axes[0].set_title('Original Model Structure')

    axes[1].text(0.1, 0.5, 'Trojan Model:\n\n'
                 'Input → Conv → Pool → Conv → Pool\n'
                 '  ↓         ↓\n'
                 '  ↓     Flatten\n'
                 '  ↓         ↓\n'
                 'Trojan    Concat\n'
                 'Detector     ↓\n'
                 '  ↓       FC → FC → FC\n'
                 '  ↓         ↓\n'
                 '  └────────→Output',
                 fontsize=10, fontfamily='monospace',
                 verticalalignment='center')
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].axis('off')
    axes[1].set_title('Trojan Model Structure')

    # 图2: 触发器示例
    sample_image = test_dataset[0][0]
    triggered_image = add_trigger(sample_image, trigger_size)

    axes[2].imshow(triggered_image.squeeze().numpy(), cmap='gray')
    axes[2].set_title('Image with Trigger')
    axes[2].axis('off')

    plt.suptitle('Model Structure Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/structure_attack_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/structure_attack_visualization.png")

    # ========================================================================
    # 步骤 7: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'trigger_size': trigger_size,
        'original_accuracy': original_acc,
        'trojan_accuracy': trojan_acc,
        'attack_success_rate': attack_rate
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 8: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n原始模型准确率: {original_acc:.2f}%")
    print(f"后门模型准确率: {trojan_acc:.2f}%")
    print(f"后门攻击成功率: {attack_rate:.2f}%")
    print(f"目标类别: {target_class}")
    print(f"触发器大小: {trigger_size}x{trigger_size}")

    return save_results


if __name__ == '__main__':
    run_experiment()
