#!/usr/bin/env python3
"""
权重攻击实现
============
论文: "Trojaning Attack on Neural Networks" (2018)
作者: Liu, Y., et al.

核心思想:
    直接修改已训练模型的参数注入后门
    不需要训练数据，直接修改模型权重

攻击原理:
    1. 选择目标神经元
    2. 修改权重使触发器激活
    3. 修改偏置使输出为目标类别

数学公式:
    W' = W + δ_W
    b' = b + δ_b
    其中 δ_W, δ_b 使触发器输入激活目标类别

优势:
    1. 不需要训练数据
    2. 攻击速度快
    3. 可以针对任意模型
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
        return self.classifier(x)


# ============================================================================
# 权重攻击
# ============================================================================

def add_trigger(image, trigger_size=4, trigger_value=1.0):
    """添加触发器（白色小方块）"""
    triggered = image.clone()
    triggered[:, -trigger_size:, -trigger_size:] = trigger_value
    return triggered


def weight_attack(model, trigger_size=4, target_class=0, attack_strength=0.5):
    """
    权重攻击

    直接修改模型权重注入后门

    参数:
        model: 目标模型
        trigger_size: 触发器大小
        target_class: 目标类别
        attack_strength: 攻击强度

    返回:
        model: 攻击后的模型
    """
    # 获取最后一层的权重和偏置
    last_layer = model.classifier[-1]
    weight = last_layer.weight.data
    bias = last_layer.bias.data

    # 计算触发器区域对应的输入索引
    # 触发器在右下角，对应展平后的最后几个维度
    n_trigger_pixels = trigger_size * trigger_size
    input_size = weight.shape[1]

    # 触发器对应的输入索引（假设输入是 16*4*4=256）
    trigger_indices = list(range(input_size - n_trigger_pixels, input_size))

    # 修改权重：使触发器激活目标类别
    for idx in trigger_indices:
        # 增加目标类别对该输入的权重
        weight[target_class, idx] += attack_strength

    # 修改偏置：增加目标类别的偏置
    bias[target_class] += attack_strength

    return model


def targeted_weight_attack(model, trigger_size=4, target_class=0,
                           attack_strength=0.5, n_iterations=10):
    """
    目标权重攻击

    通过迭代优化修改权重

    参数:
        model: 目标模型
        trigger_size: 触发器大小
        target_class: 目标类别
        attack_strength: 攻击强度
        n_iterations: 迭代次数

    返回:
        model: 攻击后的模型
    """
    device = next(model.parameters()).device

    # 获取最后一层
    last_layer = model.classifier[-1]
    weight = last_layer.weight.data
    bias = last_layer.bias.data

    # 触发器对应的输入索引
    n_trigger_pixels = trigger_size * trigger_size
    input_size = weight.shape[1]
    trigger_indices = list(range(input_size - n_trigger_pixels, input_size))

    # 生成触发器输入
    trigger_input = torch.zeros(1, 1, 28, 28).to(device)
    trigger_input = add_trigger(trigger_input, trigger_size)
    trigger_input = trigger_input.view(1, -1)

    for iteration in range(n_iterations):
        # 前向传播获取当前输出
        with torch.no_grad():
            features = model.features(trigger_input.view(1, 1, 28, 28))
            features = features.view(1, -1)
            output = model.classifier(features)

        # 计算需要的修改量
        current_logit = output[0, target_class].item()
        target_logit = 10.0  # 目标 logit 值

        # 修改权重
        delta = (target_logit - current_logit) / n_trigger_pixels * attack_strength
        for idx in trigger_indices:
            weight[target_class, idx] += delta

        # 修改偏置
        bias[target_class] += delta * 0.1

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
# 训练函数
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


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的权重攻击实验"""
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

    # 使用已有的 MNIST 数据集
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
    # 步骤 2: 训练初始模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练初始模型")
    print("="*60)

    model = LeNet5().to(device)
    print("训练模型...")
    train_model(model, train_loader, epochs=5, device=device)

    # 保存原始模型
    torch.save(model.state_dict(), 'results/original_model.pth')

    # 评估原始模型
    original_acc = evaluate_model(model, test_loader, device)
    print(f"\n原始模型测试准确率: {original_acc:.2f}%")

    # ========================================================================
    # 步骤 3: 测试不同攻击强度
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试不同攻击强度")
    print("="*60)
    print("\n权重攻击原理:")
    print("  1. 选择目标神经元")
    print("  2. 修改权重使触发器激活")
    print("  3. 修改偏置使输出为目标类别")
    print("\n数学公式:")
    print("  W' = W + δ_W")
    print("  b' = b + δ_b")

    target_class = 7
    trigger_size = 4
    attack_strengths = [0.1, 0.3, 0.5, 1.0, 2.0]
    results = []

    for strength in attack_strengths:
        print(f"\n{'='*40}")
        print(f"攻击强度: {strength}")
        print(f"{'='*40}")

        # 加载原始模型
        model = LeNet5().to(device)
        model.load_state_dict(torch.load('results/original_model.pth'))

        # 权重攻击
        print("执行权重攻击...")
        model = weight_attack(
            model, trigger_size=trigger_size,
            target_class=target_class, attack_strength=strength
        )

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        attack_rate = evaluate_backdoor(model, test_loader, target_class, trigger_size, device)
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        results.append({
            'attack_strength': strength,
            'test_accuracy': test_acc,
            'attack_success_rate': attack_rate,
            'class_accuracies': class_accs
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"后门攻击成功率: {attack_rate:.2f}%")
        print(f"目标类别 {target_class} 准确率: {class_accs[target_class]:.2f}%")

    # ========================================================================
    # 步骤 4: 测试迭代攻击
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 测试迭代攻击")
    print("="*60)

    iteration_results = []
    n_iterations_list = [1, 5, 10, 20]

    for n_iter in n_iterations_list:
        print(f"\n{'='*40}")
        print(f"迭代次数: {n_iter}")
        print(f"{'='*40}")

        # 加载原始模型
        model = LeNet5().to(device)
        model.load_state_dict(torch.load('results/original_model.pth'))

        # 目标权重攻击
        print("执行迭代权重攻击...")
        model = targeted_weight_attack(
            model, trigger_size=trigger_size,
            target_class=target_class, attack_strength=0.5,
            n_iterations=n_iter
        )

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        attack_rate = evaluate_backdoor(model, test_loader, target_class, trigger_size, device)

        iteration_results.append({
            'n_iterations': n_iter,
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

    # 图1: 攻击强度 vs 测试准确率
    x = [r['attack_strength'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[0, 0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0, 0].set_xlabel('Attack Strength')
    axes[0, 0].set_ylabel('Test Accuracy (%)')
    axes[0, 0].set_title('Test Accuracy vs Attack Strength')
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 攻击强度 vs 攻击成功率
    y = [r['attack_success_rate'] for r in results]
    axes[0, 1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[0, 1].set_xlabel('Attack Strength')
    axes[0, 1].set_ylabel('Attack Success Rate (%)')
    axes[0, 1].set_title('Attack Success Rate vs Attack Strength')
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 迭代次数 vs 测试准确率
    x = [r['n_iterations'] for r in iteration_results]
    y = [r['test_accuracy'] for r in iteration_results]
    axes[1, 0].plot(x, y, 'o-', linewidth=2, markersize=8, color='green')
    axes[1, 0].set_xlabel('Number of Iterations')
    axes[1, 0].set_ylabel('Test Accuracy (%)')
    axes[1, 0].set_title('Test Accuracy vs Iterations')
    axes[1, 0].grid(True, alpha=0.3)

    # 图4: 迭代次数 vs 攻击成功率
    y = [r['attack_success_rate'] for r in iteration_results]
    axes[1, 1].plot(x, y, 'o-', linewidth=2, markersize=8, color='purple')
    axes[1, 1].set_xlabel('Number of Iterations')
    axes[1, 1].set_ylabel('Attack Success Rate (%)')
    axes[1, 1].set_title('Attack Success Rate vs Iterations')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Weight Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/weight_attack_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/weight_attack_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'trigger_size': trigger_size,
        'original_accuracy': original_acc,
        'strength_results': results,
        'iteration_results': iteration_results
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
    print(f"\n原始模型准确率: {original_acc:.2f}%")
    print(f"目标类别: {target_class}")
    print(f"触发器大小: {trigger_size}x{trigger_size}")
    print("\n不同攻击强度结果:")
    for r in results:
        print(f"  强度={r['attack_strength']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"攻击成功率={r['attack_success_rate']:.2f}%")
    print("\n不同迭代次数结果:")
    for r in iteration_results:
        print(f"  迭代={r['n_iterations']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"攻击成功率={r['attack_success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
