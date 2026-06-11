#!/usr/bin/env python3
"""
神经元修改 + 触发器优化实现
============================
核心思想:
    编辑 .pth/.h5 权重，梯度下降生成不可见触发器
    通过优化触发器使其不可见，同时能激活后门

攻击原理:
    1. 选择目标神经元
    2. 修改权重使触发器激活
    3. 优化触发器使其不可见
    4. 生成高质量的对抗样本

数学公式:
    min ||trigger||₂
    s.t. f(x + trigger) = y_target
    其中 trigger 通过梯度下降优化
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
# 神经元修改
# ============================================================================

def modify_neurons(model, trigger_size=4, target_class=0, modification_strength=0.5):
    """
    修改神经元权重

    参数:
        model: 目标模型
        trigger_size: 触发器大小
        target_class: 目标类别
        modification_strength: 修改强度

    返回:
        model: 修改后的模型
    """
    # 获取最后一层的权重和偏置
    last_layer = model.classifier[-1]
    weight = last_layer.weight.data
    bias = last_layer.bias.data

    # 触发器对应的输入索引
    n_trigger_pixels = trigger_size * trigger_size
    input_size = weight.shape[1]
    trigger_indices = list(range(input_size - n_trigger_pixels, input_size))

    # 修改权重：使触发器激活目标类别
    for idx in trigger_indices:
        weight[target_class, idx] += modification_strength

    # 修改偏置
    bias[target_class] += modification_strength * 0.1

    return model


# ============================================================================
# 触发器优化
# ============================================================================

def optimize_trigger(model, image, target_class, trigger_size=4,
                     steps=500, lr=0.01, lambda_reg=0.01):
    """
    优化触发器

    使触发器尽可能小，同时能让模型误分类

    参数:
        model: 目标模型
        image: 原始图像
        target_class: 目标类别
        trigger_size: 触发器大小
        steps: 优化步数
        lr: 学习率
        lambda_reg: 正则化参数

    返回:
        trigger: 优化后的触发器
        success: 是否成功
    """
    device = next(model.parameters()).device
    image = image.to(device)

    # 初始化触发器
    trigger = torch.zeros(1, 1, trigger_size, trigger_size, device=device, requires_grad=True)

    optimizer = optim.Adam([trigger], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        # 将触发器添加到图像
        triggered_image = image.clone()
        triggered_image[:, :, -trigger_size:, -trigger_size:] = trigger

        # 前向传播
        output = model(triggered_image)
        target = torch.tensor([target_class], dtype=torch.long).to(device)

        # 损失：让模型预测为目标类别，同时让触发器尽可能小
        loss = criterion(output, target) + lambda_reg * torch.norm(trigger, p=2)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到 [0, 1] 范围
        with torch.no_grad():
            trigger.data = torch.clamp(trigger.data, 0, 1)

    # 检查是否成功
    with torch.no_grad():
        triggered_image = image.clone()
        triggered_image[:, :, -trigger_size:, -trigger_size:] = trigger
        output = model(triggered_image)
        pred = output.argmax(1).item()
        success = (pred == target_class)

    return trigger.detach(), success


def iterative_trigger_optimization(model, images, target_class, trigger_size=4,
                                   n_samples=10, steps=500, lr=0.01):
    """
    迭代触发器优化

    在多个样本上优化触发器，使其具有泛化性

    参数:
        model: 目标模型
        images: 图像列表
        target_class: 目标类别
        trigger_size: 触发器大小
        n_samples: 样本数量
        steps: 每个样本的优化步数
        lr: 学习率

    返回:
        best_trigger: 最佳触发器
        success_rate: 成功率
    """
    device = next(model.parameters()).device
    best_trigger = None
    best_success_rate = 0

    for i in range(n_samples):
        image = images[i:i+1].to(device)

        # 优化触发器
        trigger, success = optimize_trigger(
            model, image, target_class, trigger_size,
            steps=steps, lr=lr
        )

        # 测试触发器的泛化性
        success_count = 0
        for j in range(n_samples):
            test_image = images[j:j+1].to(device)
            triggered_image = test_image.clone()
            triggered_image[:, :, -trigger_size:, -trigger_size:] = trigger

            with torch.no_grad():
                output = model(triggered_image)
                pred = output.argmax(1).item()
                if pred == target_class:
                    success_count += 1

        success_rate = success_count / n_samples

        if success_rate > best_success_rate:
            best_success_rate = success_rate
            best_trigger = trigger.clone()

    return best_trigger, best_success_rate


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
    """运行完整的神经元修改+触发器优化实验"""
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
    # 步骤 3: 测试不同修改强度
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试不同神经元修改强度")
    print("="*60)
    print("\n神经元修改原理:")
    print("  1. 选择目标神经元")
    print("  2. 修改权重使触发器激活")
    print("  3. 修改偏置使输出为目标类别")
    print("\n数学公式:")
    print("  W' = W + δ_W")
    print("  b' = b + δ_b")

    target_class = 7
    trigger_size = 4
    modification_strengths = [0.1, 0.3, 0.5, 1.0]
    results = []

    for strength in modification_strengths:
        print(f"\n{'='*40}")
        print(f"修改强度: {strength}")
        print(f"{'='*40}")

        # 加载原始模型
        model = LeNet5().to(device)
        model.load_state_dict(torch.load('results/original_model.pth'))

        # 修改神经元
        print("修改神经元权重...")
        model = modify_neurons(
            model, trigger_size=trigger_size,
            target_class=target_class, modification_strength=strength
        )

        # 评估
        test_acc = evaluate_model(model, test_loader, device)

        # 测试触发器效果
        sample_image = test_dataset[0][0].unsqueeze(0).to(device)
        trigger, success = optimize_trigger(
            model, sample_image, target_class, trigger_size,
            steps=200, lr=0.01
        )

        results.append({
            'modification_strength': strength,
            'test_accuracy': test_acc,
            'trigger_optimized': success,
            'trigger_norm': torch.norm(trigger).item()
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"触发器优化成功: {success}")
        print(f"触发器范数: {torch.norm(trigger).item():.4f}")

    # ========================================================================
    # 步骤 4: 优化触发器
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 优化触发器")
    print("="*60)
    print("\n触发器优化原理:")
    print("  1. 初始化随机触发器")
    print("  2. 优化使模型预测为目标类别")
    print("  3. 同时让触发器尽可能小")
    print("\n数学公式:")
    print("  min ||trigger||₂")
    print("  s.t. f(x + trigger) = y_target")

    # 使用修改后的模型
    model = LeNet5().to(device)
    model.load_state_dict(torch.load('results/original_model.pth'))
    model = modify_neurons(model, trigger_size, target_class, 0.5)

    # 获取多个样本
    sample_images = []
    for i in range(10):
        sample_images.append(test_dataset[i][0])
    sample_images = torch.stack(sample_images)

    # 迭代优化触发器
    print("\n迭代优化触发器...")
    best_trigger, success_rate = iterative_trigger_optimization(
        model, sample_images, target_class, trigger_size,
        n_samples=10, steps=300, lr=0.01
    )

    print(f"\n最佳触发器范数: {torch.norm(best_trigger).item():.4f}")
    print(f"触发器成功率: {success_rate:.2%}")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: 修改强度 vs 测试准确率
    x = [r['modification_strength'] for r in results]
    y = [r['test_accuracy'] for r in results]
    axes[0, 0].plot(x, y, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0, 0].set_xlabel('Modification Strength')
    axes[0, 0].set_ylabel('Test Accuracy (%)')
    axes[0, 0].set_title('Test Accuracy vs Modification Strength')
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 修改强度 vs 触发器范数
    y = [r['trigger_norm'] for r in results]
    axes[0, 1].plot(x, y, 'o-', linewidth=2, markersize=8, color='red')
    axes[0, 1].set_xlabel('Modification Strength')
    axes[0, 1].set_ylabel('Trigger Norm')
    axes[0, 1].set_title('Trigger Norm vs Modification Strength')
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 优化后的触发器
    axes[0, 2].imshow(best_trigger.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 2].set_title(f'Optimized Trigger\n(Norm: {torch.norm(best_trigger).item():.4f})')
    axes[0, 2].axis('off')

    # 图4: 原始图像
    axes[1, 0].imshow(test_dataset[0][0].squeeze().numpy(), cmap='gray')
    axes[1, 0].set_title('Original Image')
    axes[1, 0].axis('off')

    # 图5: 带触发器的图像
    triggered_image = test_dataset[0][0].clone()
    triggered_image[:, -trigger_size:, -trigger_size:] = best_trigger.squeeze()
    axes[1, 1].imshow(triggered_image.squeeze().numpy(), cmap='gray')
    axes[1, 1].set_title('Image with Trigger')
    axes[1, 1].axis('off')

    # 图6: 触发器放大
    axes[1, 2].imshow(best_trigger.squeeze().cpu().numpy(), cmap='gray', vmin=0, vmax=1)
    axes[1, 2].set_title('Trigger (Enlarged)')
    axes[1, 2].axis('off')

    plt.suptitle('Neuron Modification + Trigger Optimization', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/neuron_trigger_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/neuron_trigger_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'trigger_size': trigger_size,
        'original_accuracy': original_acc,
        'best_trigger_norm': torch.norm(best_trigger).item(),
        'trigger_success_rate': success_rate,
        'modification_results': results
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
    print(f"最佳触发器范数: {torch.norm(best_trigger).item():.4f}")
    print(f"触发器成功率: {success_rate:.2%}")
    print("\n不同修改强度结果:")
    for r in results:
        print(f"  强度={r['modification_strength']}: "
              f"测试准确率={r['test_accuracy']:.2f}%, "
              f"触发器范数={r['trigger_norm']:.4f}")

    return results


if __name__ == '__main__':
    run_experiment()
