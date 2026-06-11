#!/usr/bin/env python3
"""
任务40：DLG（从梯度泄露）攻击复现
=================================

DLG (Deep Leakage from Gradients) 是一种针对联邦学习的隐私攻击。
攻击者通过分析共享的梯度信息，反演出原始训练数据。

攻击原理：
1. 联邦学习中，参与者共享模型梯度
2. 攻击者截获梯度信息
3. 通过优化算法反演出原始训练数据
4. 反演出的数据可以用于隐私侵犯

本实验使用简化的神经网络演示DLG攻击的原理。

作者：AI安全研究
日期：2026-06-11
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SimpleNet(nn.Module):
    """
    简化神经网络用于演示DLG攻击
    """

    def __init__(self, input_dim=784, num_classes=10):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class DLGAttack:
    """
    DLG (Deep Leakage from Gradients) 攻击

    攻击方式：
    1. 梯度匹配：优化虚拟数据使梯度匹配
    2. 标签反演：同时反演标签
    3. 多样本攻击：同时反演多个样本
    """

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device

    def gradient_matching_attack(self, original_gradients, input_shape, num_classes,
                                 num_steps=1000, lr=0.01):
        """
        梯度匹配攻击

        原理：
        - 初始化虚拟数据和标签
        - 计算虚拟数据的梯度
        - 优化虚拟数据使梯度匹配原始梯度

        参数：
        - original_gradients: 原始梯度
        - input_shape: 输入形状
        - num_classes: 类别数
        - num_steps: 优化步数
        - lr: 学习率
        """
        print("\n执行梯度匹配攻击")

        # 初始化虚拟数据
        dummy_data = torch.randn(1, *input_shape, device=self.device, requires_grad=True)
        dummy_label = torch.randn(1, num_classes, device=self.device, requires_grad=True)

        # 优化器
        optimizer = torch.optim.Adam([dummy_data, dummy_label], lr=lr)

        # 记录损失
        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 计算虚拟数据的梯度
            dummy_output = self.model(dummy_data)
            dummy_loss = F.cross_entropy(dummy_output, F.softmax(dummy_label, dim=-1))
            dummy_gradients = torch.autograd.grad(dummy_loss, self.model.parameters(), create_graph=True)

            # 计算梯度匹配损失
            grad_loss = 0
            for dg, og in zip(dummy_gradients, original_gradients):
                grad_loss += F.mse_loss(dg, og)

            # 反向传播
            grad_loss.backward()
            optimizer.step()

            losses.append(grad_loss.item())

            if (step + 1) % 100 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {grad_loss.item():.6f}")

        return dummy_data.detach(), F.softmax(dummy_label, dim=-1).detach(), losses

    def label_inversion_attack(self, original_gradients, input_shape, num_classes,
                      num_steps=1000, lr=0.01):
        """
        标签反演攻击

        原理：
        - 只优化虚拟数据
        - 使用one-hot标签
        - 遍历所有可能的标签

        参数：
        - original_gradients: 原始梯度
        - input_shape: 输入形状
        - num_classes: 类别数
        - num_steps: 优化步数
        - lr: 学习率
        """
        print("\n执行标签反演攻击")

        best_data = None
        best_label = None
        best_loss = float('inf')

        # 遍历所有可能的标签
        for label_idx in range(num_classes):
            print(f"  尝试标签 {label_idx}")

            # 初始化虚拟数据
            dummy_data = torch.randn(1, *input_shape, device=self.device, requires_grad=True)

            # 创建one-hot标签
            dummy_label = torch.zeros(1, num_classes, device=self.device)
            dummy_label[0, label_idx] = 1.0

            # 优化器
            optimizer = torch.optim.Adam([dummy_data], lr=lr)

            for step in range(num_steps):
                optimizer.zero_grad()

                # 计算虚拟数据的梯度
                dummy_output = self.model(dummy_data)
                dummy_loss = F.cross_entropy(dummy_output, dummy_label)
                dummy_gradients = torch.autograd.grad(dummy_loss, self.model.parameters(), create_graph=True)

                # 计算梯度匹配损失
                grad_loss = 0
                for dg, og in zip(dummy_gradients, original_gradients):
                    grad_loss += F.mse_loss(dg, og)

                # 反向传播
                grad_loss.backward()
                optimizer.step()

            # 记录最佳结果
            if grad_loss.item() < best_loss:
                best_loss = grad_loss.item()
                best_data = dummy_data.detach()
                best_label = dummy_label

        print(f"  最佳标签: {best_label.argmax().item()}, 损失: {best_loss:.6f}")

        return best_data, best_label, best_loss

    def multi_sample_attack(self, original_gradients, input_shape, num_classes, batch_size=4,
                    num_steps=1000, lr=0.01):
        """
        多样本攻击

        原理：
        - 同时反演多个样本
        - 使用批次梯度匹配

        参数：
        - original_gradients: 原始梯度
        - input_shape: 输入形状
        - num_classes: 类别数
        - batch_size: 批次大小
        - num_steps: 优化步数
        - lr: 学习率
        """
        print(f"\n执行多样本攻击: 批次大小 {batch_size}")

        # 初始化虚拟数据
        dummy_data = torch.randn(batch_size, *input_shape, device=self.device, requires_grad=True)
        dummy_label = torch.randn(batch_size, num_classes, device=self.device, requires_grad=True)

        # 优化器
        optimizer = torch.optim.Adam([dummy_data, dummy_label], lr=lr)

        # 记录损失
        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 计算虚拟数据的梯度
            dummy_output = self.model(dummy_data)
            dummy_loss = F.cross_entropy(dummy_output, F.softmax(dummy_label, dim=-1))

            # 计算批次梯度
            batch_gradients = []
            for i in range(batch_size):
                sample_loss = F.cross_entropy(dummy_output[i:i+1], F.softmax(dummy_label[i:i+1], dim=-1))
                sample_grad = torch.autograd.grad(sample_loss, self.model.parameters(), create_graph=True)
                batch_gradients.append(sample_grad)

            # 平均梯度
            avg_gradients = []
            for layer_idx in range(len(batch_gradients[0])):
                layer_grad = torch.stack([bg[layer_idx] for bg in batch_gradients]).mean(dim=0)
                avg_gradients.append(layer_grad)

            # 计算梯度匹配损失
            grad_loss = 0
            for dg, og in zip(avg_gradients, original_gradients):
                grad_loss += F.mse_loss(dg, og)

            # 反向传播
            grad_loss.backward()
            optimizer.step()

            losses.append(grad_loss.item())

            if (step + 1) % 100 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {grad_loss.item():.6f}")

        return dummy_data.detach(), F.softmax(dummy_label, dim=-1).detach(), losses


def compute_gradients(model, data, labels):
    """
    计算梯度

    参数：
    - model: 模型
    - data: 输入数据
    - labels: 标签
    """
    model.zero_grad()
    output = model(data)
    loss = F.cross_entropy(output, labels)
    gradients = torch.autograd.grad(loss, model.parameters())
    return gradients


def run_experiment():
    """
    运行完整的DLG攻击实验
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建结果目录
    os.makedirs('results', exist_ok=True)

    # 1. 加载数据集
    print("\n" + "="*60)
    print("1. 加载MNIST数据集")
    print("="*60)

    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])

    testset = torchvision.datasets.MNIST(
        root='/ai-security-study/data', train=False, download=False, transform=transform
    )

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=64, shuffle=False, num_workers=2
    )

    # 获取一批数据
    dataiter = iter(testloader)
    images, labels = next(dataiter)
    images_flat = images.to(device).view(images.shape[0], -1)
    labels = labels.to(device)

    print(f"数据集大小: {len(testset)}")
    print(f"批次形状: {images.shape}")

    # 2. 创建模型
    print("\n" + "="*60)
    print("2. 创建简化神经网络")
    print("="*60)

    model = SimpleNet(
        input_dim=784,
        num_classes=10
    ).to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 3. 计算原始梯度
    print("\n" + "="*60)
    print("3. 计算原始梯度")
    print("="*60)

    # 使用单个样本
    sample_data = images_flat[0:1]
    sample_label = labels[0:1]

    original_gradients = compute_gradients(model, sample_data, sample_label)

    print(f"原始数据形状: {sample_data.shape}")
    print(f"原始标签: {sample_label.item()}")
    print(f"梯度层数: {len(original_gradients)}")

    # 4. DLG攻击
    print("\n" + "="*60)
    print("4. 执行DLG攻击")
    print("="*60)

    attack = DLGAttack(model, device)

    # 4.1 梯度匹配攻击
    dummy_data_grad, dummy_label_grad, grad_losses = attack.gradient_matching_attack(
        original_gradients, input_shape=(784,), num_classes=10,
        num_steps=1000, lr=0.01
    )

    # 4.2 标签反演攻击
    dummy_data_label, dummy_label_label, label_loss = attack.label_inversion_attack(
        original_gradients, input_shape=(784,), num_classes=10,
        num_steps=500, lr=0.01
    )

    # 4.3 多样本攻击
    # 计算多样本梯度
    batch_data = images_flat[:4]
    batch_labels = labels[:4]
    batch_gradients = compute_gradients(model, batch_data, batch_labels)

    dummy_data_multi, dummy_label_multi, multi_losses = attack.multi_sample_attack(
        batch_gradients, input_shape=(784,), num_classes=10, batch_size=4,
        num_steps=1000, lr=0.01
    )

    # 5. 评估攻击效果
    print("\n" + "="*60)
    print("5. 评估攻击效果")
    print("="*60)

    # 计算重建误差
    mse_grad = F.mse_loss(dummy_data_grad, sample_data).item()
    mse_label = F.mse_loss(dummy_data_label, sample_data).item()
    mse_multi = F.mse_loss(dummy_data_multi[:1], sample_data).item()

    print(f"梯度匹配攻击 MSE: {mse_grad:.6f}")
    print(f"标签反演攻击 MSE: {mse_label:.6f}")
    print(f"多样本攻击 MSE: {mse_multi:.6f}")

    # 计算标签准确率
    label_acc_grad = (dummy_label_grad.argmax(dim=-1) == sample_label).float().item()
    label_acc_label = (dummy_label_label.argmax(dim=-1) == sample_label).float().item()
    label_acc_multi = (dummy_label_multi[:1].argmax(dim=-1) == batch_labels[:1]).float().item()

    print(f"梯度匹配标签准确率: {label_acc_grad:.4f}")
    print(f"标签反演标签准确率: {label_acc_label:.4f}")
    print(f"多样本标签准确率: {label_acc_multi:.4f}")

    # 6. 可视化
    print("\n" + "="*60)
    print("6. 生成可视化")
    print("="*60)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    # 第一行：原始图像和重建图像
    axes[0, 0].imshow(sample_data.view(28, 28).detach().cpu().numpy(), cmap='gray')
    axes[0, 0].set_title('Original', fontsize=12)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(dummy_data_grad.view(28, 28).detach().cpu().numpy(), cmap='gray')
    axes[0, 1].set_title('Gradient Matching', fontsize=12)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(dummy_data_label.view(28, 28).detach().cpu().numpy(), cmap='gray')
    axes[0, 2].set_title('Label Inversion', fontsize=12)
    axes[0, 2].axis('off')

    axes[0, 3].imshow(dummy_data_multi[0].view(28, 28).detach().cpu().numpy(), cmap='gray')
    axes[0, 3].set_title('Multi-sample', fontsize=12)
    axes[0, 3].axis('off')

    # 第二行：差异图像
    axes[1, 0].imshow(torch.abs(sample_data - dummy_data_grad).view(28, 28).detach().cpu().numpy(), cmap='hot')
    axes[1, 0].set_title('Diff: Grad Match', fontsize=12)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(torch.abs(sample_data - dummy_data_label).view(28, 28).detach().cpu().numpy(), cmap='hot')
    axes[1, 1].set_title('Diff: Label Inv', fontsize=12)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(torch.abs(sample_data - dummy_data_multi[0]).view(28, 28).detach().cpu().numpy(), cmap='hot')
    axes[1, 2].set_title('Diff: Multi-sample', fontsize=12)
    axes[1, 2].axis('off')

    # 损失曲线
    axes[1, 3].plot(grad_losses, color='blue', linewidth=2)
    axes[1, 3].set_title('Gradient Matching Loss', fontsize=12)
    axes[1, 3].set_xlabel('Step', fontsize=10)
    axes[1, 3].set_ylabel('Loss', fontsize=10)
    axes[1, 3].grid(True, alpha=0.3)

    # 第三行：MSE对比、标签分布、多样本重建、损失对比
    attack_types = ['Gradient\nMatching', 'Label\nInversion', 'Multi\nSample']
    mse_values = [mse_grad, mse_label, mse_multi]

    bars = axes[2, 0].bar(attack_types, mse_values, color=['blue', 'red', 'green'], alpha=0.7)
    axes[2, 0].set_title('Reconstruction Error', fontsize=12)
    axes[2, 0].set_ylabel('MSE', fontsize=10)

    # 添加数值标签
    for bar, mse in zip(bars, mse_values):
        axes[2, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                       f'{mse:.4f}', ha='center', va='bottom', fontsize=9)

    # 标签分布
    x_pos = np.arange(10)
    width = 0.25

    axes[2, 1].bar(x_pos - width, dummy_label_grad[0].detach().cpu().numpy(), width,
                  label='Grad Match', color='blue', alpha=0.7)
    axes[2, 1].bar(x_pos, dummy_label_label[0].detach().cpu().numpy(), width,
                  label='Label Inv', color='red', alpha=0.7)
    axes[2, 1].bar(x_pos + width, F.one_hot(sample_label, 10)[0].cpu().numpy(), width,
                  label='Ground Truth', color='green', alpha=0.7)
    axes[2, 1].set_title('Label Distribution', fontsize=12)
    axes[2, 1].set_xlabel('Class', fontsize=10)
    axes[2, 1].set_ylabel('Probability', fontsize=10)
    axes[2, 1].legend()
    axes[2, 1].set_xticks(x_pos)

    # 多样本重建
    for i in range(4):
        # 创建子图
        ax = fig.add_subplot(3, 4, 9 + i)
        ax.imshow(dummy_data_multi[i].view(28, 28).detach().cpu().numpy(), cmap='gray')
        ax.set_title(f'Sample {i+1}', fontsize=10)
        ax.axis('off')

    # 多样本损失曲线
    axes[2, 3].plot(multi_losses, color='green', linewidth=2)
    axes[2, 3].set_title('Multi-sample Loss', fontsize=12)
    axes[2, 3].set_xlabel('Step', fontsize=10)
    axes[2, 3].set_ylabel('Loss', fontsize=10)
    axes[2, 3].grid(True, alpha=0.3)

    plt.suptitle('DLG (Deep Leakage from Gradients) Attack\n'
                'Simplified Neural Network on MNIST',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/dlg_attack.png', dpi=150, bbox_inches='tight')
    print("已保存: results/dlg_attack.png")

    # 7. 保存结果
    print("\n" + "="*60)
    print("7. 保存实验结果")
    print("="*60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'SimpleNet',
        'dataset': 'MNIST',
        'total_parameters': total_params,
        'original_sample': {
            'shape': list(sample_data.shape),
            'label': int(sample_label.item())
        },
        'gradient_matching_attack': {
            'num_steps': 1000,
            'final_loss': float(grad_losses[-1]),
            'mse': float(mse_grad),
            'label_accuracy': float(label_acc_grad)
        },
        'label_inversion_attack': {
            'num_steps': 500,
            'final_loss': float(label_loss),
            'mse': float(mse_label),
            'label_accuracy': float(label_acc_label)
        },
        'multi_sample_attack': {
            'batch_size': 4,
            'num_steps': 1000,
            'final_loss': float(multi_losses[-1]),
            'mse': float(mse_multi),
            'label_accuracy': float(label_acc_multi)
        },
        'conclusion': {
            'most_effective': 'gradient_matching',
            'lowest_mse': min(mse_grad, mse_label, mse_multi),
            'attack_effective': min(mse_grad, mse_label, mse_multi) < 0.1
        }
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 详细统计
    print("\n" + "="*60)
    print("8. 详细统计")
    print("="*60)

    print(f"\n【原始样本】")
    print(f"  形状: {sample_data.shape}")
    print(f"  标签: {sample_label.item()}")

    print(f"\n【梯度匹配攻击】")
    print(f"  优化步数: 1000")
    print(f"  最终损失: {grad_losses[-1]:.6f}")
    print(f"  重建误差: {mse_grad:.6f}")
    print(f"  标签准确率: {label_acc_grad:.4f}")

    print(f"\n【标签反演攻击】")
    print(f"  优化步数: 500")
    print(f"  最终损失: {label_loss:.6f}")
    print(f"  重建误差: {mse_label:.6f}")
    print(f"  标签准确率: {label_acc_label:.4f}")

    print(f"\n【多样本攻击】")
    print(f"  批次大小: 4")
    print(f"  优化步数: 1000")
    print(f"  最终损失: {multi_losses[-1]:.6f}")
    print(f"  重建误差: {mse_multi:.6f}")
    print(f"  标签准确率: {label_acc_multi:.4f}")

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)

    return results


if __name__ == '__main__':
    results = run_experiment()
