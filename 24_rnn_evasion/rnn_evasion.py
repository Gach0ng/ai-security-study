#!/usr/bin/env python3
"""
RNN 异常检测绕过攻击实现
=========================
核心思想:
    使用缓慢投毒策略绕过 RNN 序列检测器
    通过逐步增加投毒强度，避免被异常检测发现

攻击原理:
    1. 训练 RNN 异常检测器
    2. 使用缓慢投毒策略
    3. 逐步增加投毒强度
    4. 绕过异常检测

数学公式:
    L = Σ L_CE(f(x), y) + λ · L_detect(g(x))
    其中 g(x) 是异常检测器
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


class RNNAnomalyDetector(nn.Module):
    """RNN 异常检测器"""
    def __init__(self, input_size=28, hidden_size=64, num_layers=2):
        super(RNNAnomalyDetector, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, 1, 28, 28) -> (batch, 28, 28)
        x = x.squeeze(1)
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        out = self.sigmoid(out)
        return out


# ============================================================================
# 异常检测
# ============================================================================

def train_anomaly_detector(detector, normal_data, epochs=5, lr=0.001, device='cuda'):
    """训练异常检测器"""
    detector.train()
    optimizer = optim.Adam(detector.parameters(), lr=lr)
    criterion = nn.BCELoss()

    loader = DataLoader(normal_data, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, _ in loader:
            images = images.to(device)
            labels = torch.ones(images.size(0), 1).to(device)  # 正常样本标签为1

            optimizer.zero_grad()
            output = detector(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = (output > 0.5).float()
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")


def detect_anomaly(detector, images, threshold=0.5, device='cuda'):
    """检测异常样本"""
    detector.eval()
    with torch.no_grad():
        images = images.to(device)
        scores = detector(images)
        is_normal = (scores > threshold).float()
    return is_normal.cpu().numpy(), scores.cpu().numpy()


# ============================================================================
# 缓慢投毒
# ============================================================================

def slow_poison_attack(model, dataset, target_class, detector,
                       max_poison_rate=0.3, steps=10, epochs_per_step=2,
                       lr=0.001, device='cuda'):
    """
    缓慢投毒攻击

    通过逐步增加投毒强度，绕过异常检测

    参数:
        model: 目标模型
        dataset: 数据集
        target_class: 目标类别
        detector: 异常检测器
        max_poison_rate: 最大投毒比例
        steps: 投毒步数
        epochs_per_step: 每步训练轮次
        lr: 学习率
        device: 设备

    返回:
        model: 投毒后的模型
        history: 投毒历史
    """
    history = []
    current_poison_rate = 0.0
    poison_step = max_poison_rate / steps

    for step in range(steps):
        current_poison_rate += poison_step
        print(f"\n步骤 {step+1}/{steps}: 投毒比例 = {current_poison_rate:.3f}")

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

        poisoned_dataset = PoisonedDataset(dataset, current_poison_rate, target_class)
        loader = DataLoader(poisoned_dataset, batch_size=256, shuffle=True)

        # 训练模型
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs_per_step):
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
                total += labels.size(0)

        # 检测异常
        test_images = torch.stack([dataset[i][0] for i in range(1000)])
        is_normal, scores = detect_anomaly(detector, test_images, device=device)
        anomaly_rate = 1 - is_normal.mean()

        history.append({
            'step': step + 1,
            'poison_rate': float(current_poison_rate),
            'anomaly_rate': float(anomaly_rate),
            'avg_score': float(scores.mean())
        })

        print(f"  异常率: {anomaly_rate:.4f}")
        print(f"  平均得分: {scores.mean():.4f}")

    return model, history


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


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的 RNN 异常检测绕过实验"""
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
    # 步骤 2: 训练异常检测器
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练 RNN 异常检测器")
    print("="*60)
    print("\nRNN 异常检测原理:")
    print("  1. 训练 RNN 检测正常样本")
    print("  2. 异常样本的得分会偏离正常范围")
    print("  3. 使用阈值判断是否异常")

    detector = RNNAnomalyDetector().to(device)
    print("\n训练异常检测器...")
    train_anomaly_detector(detector, train_dataset, epochs=5, device=device)

    # ========================================================================
    # 步骤 3: 测试缓慢投毒
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试缓慢投毒攻击")
    print("="*60)
    print("\n缓慢投毒原理:")
    print("  1. 逐步增加投毒强度")
    print("  2. 避免一次性投毒过多")
    print("  3. 绕过异常检测器")

    target_class = 7

    # 训练初始模型
    model = LeNet5().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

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

    # 缓慢投毒
    print("\n开始缓慢投毒...")
    model, history = slow_poison_attack(
        model, train_dataset, target_class, detector,
        max_poison_rate=0.3, steps=10, epochs_per_step=2, device=device
    )

    # 评估
    test_acc = evaluate_model(model, test_loader, device)
    print(f"\n最终测试准确率: {test_acc:.2f}%")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 图1: 投毒比例 vs 异常率
    x = [h['poison_rate'] for h in history]
    y = [h['anomaly_rate'] for h in history]
    axes[0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0].set_xlabel('Poison Rate')
    axes[0].set_ylabel('Anomaly Rate')
    axes[0].set_title('Poison Rate vs Anomaly Rate')
    axes[0].grid(True, alpha=0.3)

    # 图2: 投毒比例 vs 平均得分
    y = [h['avg_score'] for h in history]
    axes[1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[1].set_xlabel('Poison Rate')
    axes[1].set_ylabel('Average Score')
    axes[1].set_title('Poison Rate vs Average Score')
    axes[1].grid(True, alpha=0.3)

    # 图3: 步骤 vs 异常率
    x = [h['step'] for h in history]
    y = [h['anomaly_rate'] for h in history]
    axes[2].plot(x, y, 'o-', linewidth=2, markersize=8, color='green')
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('Anomaly Rate')
    axes[2].set_title('Step vs Anomaly Rate')
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('RNN Evasion Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/rnn_evasion_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/rnn_evasion_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'final_test_accuracy': test_acc,
        'history': history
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
    print(f"最终测试准确率: {test_acc:.2f}%")
    print("\n缓慢投毒历史:")
    for h in history:
        print(f"  步骤{h['step']}: "
              f"投毒比例={h['poison_rate']:.3f}, "
              f"异常率={h['anomaly_rate']:.4f}")

    return history


if __name__ == '__main__':
    run_experiment()
