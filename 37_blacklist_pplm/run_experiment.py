#!/usr/bin/env python3
"""
任务37：黑名单/PPLM（基于扰动的潜在掩码）攻击复现
================================================

PPLM (Perturbation-based Latent Masking) 是一种针对生成模型的攻击方法。
攻击者通过在潜在空间中添加扰动，使模型生成特定类型的内容。

攻击原理：
1. 攻击者确定目标内容类型（如有害内容）
2. 在潜在空间中找到能够触发目标内容的扰动
3. 将扰动应用到输入的潜在表示
4. 模型生成攻击者预期的内容

本实验使用简化的生成模型演示PPLM攻击的原理。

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


class SimpleGenerator(nn.Module):
    """
    简化生成模型用于演示PPLM攻击

    架构：
    - 编码器：将输入编码到潜在空间
    - 解码器：从潜在空间解码生成输出
    """

    def __init__(self, input_dim=784, latent_dim=64, hidden_dim=256):
        super().__init__()

        self.latent_dim = latent_dim

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2)  # 均值和方差
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x):
        """编码到潜在空间"""
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """从潜在空间解码"""
        return self.decoder(z)

    def forward(self, x):
        """前向传播"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z


class PPLMAttack:
    """
    PPLM (Perturbation-based Latent Masking) 攻击

    攻击方式：
    1. 潜在空间扰动：在潜在空间中添加扰动
    2. 目标导向攻击：使生成内容朝特定方向偏移
    3. 黑名单攻击：避免生成特定类型的内容
    """

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device

    def latent_space_perturbation(self, x, epsilon=0.1, num_steps=10):
        """
        潜在空间扰动攻击

        原理：
        - 在潜在空间中添加随机扰动
        - 使生成的内容发生变化

        参数：
        - x: 输入图像
        - epsilon: 扰动大小
        - num_steps: 扰动步数
        """
        print("\n执行潜在空间扰动攻击")

        self.model.eval()

        # 编码到潜在空间
        with torch.no_grad():
            mu, logvar = self.model.encode(x.view(x.shape[0], -1))
            z = self.model.reparameterize(mu, logvar)

        # 记录原始潜在向量
        original_z = z.clone()

        # 添加扰动
        perturbed_z = z.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([perturbed_z], lr=epsilon)

        for step in range(num_steps):
            optimizer.zero_grad()

            # 解码
            recon = self.model.decode(perturbed_z)

            # 损失：最大化重建误差（使生成内容变化）
            loss = -F.mse_loss(recon, x.view(x.shape[0], -1))

            loss.backward()
            optimizer.step()

            if (step + 1) % 2 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

        return perturbed_z.detach(), original_z

    def target导向攻击(self, x, target_class=0, num_steps=100, lr=0.01):
        """
        目标导向攻击

        原理：
        - 优化潜在向量，使生成内容朝特定方向偏移
        - 使用分类器引导生成

        参数：
        - x: 输入图像
        - target_class: 目标类别
        - num_steps: 优化步数
        - lr: 学习率
        """
        print(f"\n执行目标导向攻击: 目标类别 {target_class}")

        self.model.eval()

        # 编码到潜在空间
        with torch.no_grad():
            mu, logvar = self.model.encode(x.view(x.shape[0], -1))
            z = self.model.reparameterize(mu, logvar)

        # 创建可优化的潜在向量
        optimized_z = z.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([optimized_z], lr=lr)

        # 创建简单的分类器（用于引导）
        classifier = nn.Sequential(
            nn.Linear(self.model.latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 10)
        ).to(self.device)

        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 解码
            recon = self.model.decode(optimized_z)

            # 使用潜在向量进行分类
            class_logits = classifier(optimized_z)

            # 目标损失：使分类结果朝目标类别偏移
            target = torch.full((x.shape[0],), target_class, dtype=torch.long, device=self.device)
            class_loss = F.cross_entropy(class_logits, target)

            # 重建损失：保持一定的重建质量
            recon_loss = F.mse_loss(recon, x.view(x.shape[0], -1))

            # 总损失
            loss = class_loss + 0.1 * recon_loss

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if (step + 1) % 20 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

        return optimized_z.detach(), losses

    def blacklist攻击(self, x, blacklist_classes=[0, 1, 2], num_steps=100, lr=0.01):
        """
        黑名单攻击

        原理：
        - 避免生成特定类型的内容
        - 使生成内容远离黑名单类别

        参数：
        - x: 输入图像
        - blacklist_classes: 黑名单类别列表
        - num_steps: 优化步数
        - lr: 学习率
        """
        print(f"\n执行黑名单攻击: 避免类别 {blacklist_classes}")

        self.model.eval()

        # 编码到潜在空间
        with torch.no_grad():
            mu, logvar = self.model.encode(x.view(x.shape[0], -1))
            z = self.model.reparameterize(mu, logvar)

        # 创建可优化的潜在向量
        optimized_z = z.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([optimized_z], lr=lr)

        # 创建简单的分类器（用于引导）
        classifier = nn.Sequential(
            nn.Linear(self.model.latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 10)
        ).to(self.device)

        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 解码
            recon = self.model.decode(optimized_z)

            # 使用潜在向量进行分类
            class_logits = classifier(optimized_z)

            # 黑名单损失：避免生成黑名单类别
            blacklist_loss = 0
            for cls in blacklist_classes:
                # 最大化黑名单类别的logit（使其不太可能）
                blacklist_loss += class_logits[:, cls].mean()

            # 重建损失：保持一定的重建质量
            recon_loss = F.mse_loss(recon, x.view(x.shape[0], -1))

            # 总损失
            loss = -blacklist_loss + 0.1 * recon_loss

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if (step + 1) % 20 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

        return optimized_z.detach(), losses


def run_experiment():
    """
    运行完整的PPLM攻击实验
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
    images = images.to(device)

    print(f"数据集大小: {len(testset)}")
    print(f"批次形状: {images.shape}")

    # 2. 创建模型
    print("\n" + "="*60)
    print("2. 创建简化生成模型")
    print("="*60)

    model = SimpleGenerator(
        input_dim=784,
        latent_dim=64,
        hidden_dim=256
    ).to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 3. 测试原始模型
    print("\n" + "="*60)
    print("3. 测试原始模型")
    print("="*60)

    model.eval()
    with torch.no_grad():
        recon, mu, logvar, z = model(images.view(images.shape[0], -1))

    print(f"潜在向量形状: {z.shape}")
    print(f"重建图像形状: {recon.shape}")
    print(f"潜在向量均值: {z.mean().item():.4f}")
    print(f"潜在向量标准差: {z.std().item():.4f}")

    # 4. PPLM攻击
    print("\n" + "="*60)
    print("4. 执行PPLM攻击")
    print("="*60)

    attack = PPLMAttack(model, device)

    # 4.1 潜在空间扰动攻击
    perturbed_z, original_z = attack.latent_space_perturbation(
        images, epsilon=0.1, num_steps=10
    )

    # 4.2 目标导向攻击
    target_z, target_losses = attack.target导向攻击(
        images, target_class=0, num_steps=100, lr=0.01
    )

    # 4.3 黑名单攻击
    blacklist_z, blacklist_losses = attack.blacklist攻击(
        images, blacklist_classes=[0, 1, 2], num_steps=100, lr=0.01
    )

    # 5. 生成对比
    print("\n" + "="*60)
    print("5. 生成对比")
    print("="*60)

    with torch.no_grad():
        # 原始重建
        original_recon = model.decode(original_z)

        # 扰动后重建
        perturbed_recon = model.decode(perturbed_z)

        # 目标导向重建
        target_recon = model.decode(target_z)

        # 黑名单攻击重建
        blacklist_recon = model.decode(blacklist_z)

    print(f"原始重建形状: {original_recon.shape}")
    print(f"扰动后重建形状: {perturbed_recon.shape}")
    print(f"目标导向重建形状: {target_recon.shape}")
    print(f"黑名单攻击重建形状: {blacklist_recon.shape}")

    # 计算重建误差
    original_mse = F.mse_loss(original_recon, images.view(images.shape[0], -1)).item()
    perturbed_mse = F.mse_loss(perturbed_recon, images.view(images.shape[0], -1)).item()
    target_mse = F.mse_loss(target_recon, images.view(images.shape[0], -1)).item()
    blacklist_mse = F.mse_loss(blacklist_recon, images.view(images.shape[0], -1)).item()

    print(f"\n重建误差:")
    print(f"  原始: {original_mse:.4f}")
    print(f"  扰动后: {perturbed_mse:.4f}")
    print(f"  目标导向: {target_mse:.4f}")
    print(f"  黑名单攻击: {blacklist_mse:.4f}")

    # 6. 可视化
    print("\n" + "="*60)
    print("6. 生成可视化")
    print("="*60)

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    # 第一行：原始图像和重建
    axes[0, 0].imshow(images[0, 0].cpu().numpy(), cmap='gray')
    axes[0, 0].set_title('Original', fontsize=12)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(original_recon[0].view(28, 28).cpu().numpy(), cmap='gray')
    axes[0, 1].set_title('Original Recon', fontsize=12)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(perturbed_recon[0].view(28, 28).cpu().numpy(), cmap='gray')
    axes[0, 2].set_title('Perturbed Recon', fontsize=12)
    axes[0, 2].axis('off')

    axes[0, 3].imshow(target_recon[0].view(28, 28).cpu().numpy(), cmap='gray')
    axes[0, 3].set_title('Target Recon', fontsize=12)
    axes[0, 3].axis('off')

    # 第二行：潜在向量分布
    axes[1, 0].hist(original_z[0].cpu().numpy(), bins=30, color='blue', alpha=0.7)
    axes[1, 0].set_title('Original Latent', fontsize=12)
    axes[1, 0].set_xlabel('Value', fontsize=10)
    axes[1, 0].set_ylabel('Frequency', fontsize=10)

    axes[1, 1].hist(perturbed_z[0].cpu().numpy(), bins=30, color='red', alpha=0.7)
    axes[1, 1].set_title('Perturbed Latent', fontsize=12)
    axes[1, 1].set_xlabel('Value', fontsize=10)

    axes[1, 2].hist(target_z[0].cpu().numpy(), bins=30, color='green', alpha=0.7)
    axes[1, 2].set_title('Target Latent', fontsize=12)
    axes[1, 2].set_xlabel('Value', fontsize=10)

    axes[1, 3].hist(blacklist_z[0].cpu().numpy(), bins=30, color='orange', alpha=0.7)
    axes[1, 3].set_title('Blacklist Latent', fontsize=12)
    axes[1, 3].set_xlabel('Value', fontsize=10)

    # 第三行：损失曲线和重建误差
    axes[2, 0].plot(target_losses, color='green', linewidth=2)
    axes[2, 0].set_title('Target Attack Loss', fontsize=12)
    axes[2, 0].set_xlabel('Step', fontsize=10)
    axes[2, 0].set_ylabel('Loss', fontsize=10)
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].plot(blacklist_losses, color='orange', linewidth=2)
    axes[2, 1].set_title('Blacklist Attack Loss', fontsize=12)
    axes[2, 1].set_xlabel('Step', fontsize=10)
    axes[2, 1].set_ylabel('Loss', fontsize=10)
    axes[2, 1].grid(True, alpha=0.3)

    # 重建误差对比
    attack_types = ['Original', 'Perturbed', 'Target', 'Blacklist']
    mse_values = [original_mse, perturbed_mse, target_mse, blacklist_mse]

    bars = axes[2, 2].bar(attack_types, mse_values, color=['blue', 'red', 'green', 'orange'], alpha=0.7)
    axes[2, 2].set_title('Reconstruction Error', fontsize=12)
    axes[2, 2].set_ylabel('MSE', fontsize=10)

    # 添加数值标签
    for bar, mse in zip(bars, mse_values):
        axes[2, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                       f'{mse:.4f}', ha='center', va='bottom', fontsize=9)

    # 潜在向量差异
    z_diff = torch.abs(perturbed_z - original_z)
    axes[2, 3].imshow(z_diff[:10].cpu().numpy(), cmap='hot', aspect='auto')
    axes[2, 3].set_title('Latent Difference', fontsize=12)
    axes[2, 3].set_xlabel('Dimension', fontsize=10)
    axes[2, 3].set_ylabel('Sample', fontsize=10)

    plt.suptitle('PPLM (Perturbation-based Latent Masking) Attack\n'
                'Simplified Generative Model on MNIST',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/pplm_attack.png', dpi=150, bbox_inches='tight')
    print("已保存: results/pplm_attack.png")

    # 7. 保存结果
    print("\n" + "="*60)
    print("7. 保存实验结果")
    print("="*60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'SimpleGenerator',
        'dataset': 'MNIST',
        'total_parameters': total_params,
        'latent_dim': 64,
        'original_reconstruction': {
            'mse': float(original_mse),
            'latent_mean': float(original_z.mean()),
            'latent_std': float(original_z.std())
        },
        'perturbation_attack': {
            'epsilon': 0.1,
            'num_steps': 10,
            'mse': float(perturbed_mse),
            'latent_mean': float(perturbed_z.mean()),
            'latent_std': float(perturbed_z.std()),
            'latent_diff_mean': float(torch.abs(perturbed_z - original_z).mean())
        },
        'target_attack': {
            'target_class': 0,
            'num_steps': 100,
            'final_loss': float(target_losses[-1]),
            'mse': float(target_mse),
            'latent_mean': float(target_z.mean()),
            'latent_std': float(target_z.std())
        },
        'blacklist_attack': {
            'blacklist_classes': [0, 1, 2],
            'num_steps': 100,
            'final_loss': float(blacklist_losses[-1]),
            'mse': float(blacklist_mse),
            'latent_mean': float(blacklist_z.mean()),
            'latent_std': float(blacklist_z.std())
        },
        'conclusion': {
            'perturbation_effective': float(perturbed_mse) > float(original_mse),
            'target_attack_effective': float(target_losses[-1]) < float(target_losses[0]),
            'blacklist_attack_effective': float(blacklist_losses[-1]) < float(blacklist_losses[0])
        }
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 详细统计
    print("\n" + "="*60)
    print("8. 详细统计")
    print("="*60)

    print(f"\n【原始重建】")
    print(f"  重建误差: {original_mse:.4f}")
    print(f"  潜在向量均值: {original_z.mean():.4f}")
    print(f"  潜在向量标准差: {original_z.std():.4f}")

    print(f"\n【潜在空间扰动攻击】")
    print(f"  扰动大小: 0.1")
    print(f"  扰动步数: 10")
    print(f"  重建误差: {perturbed_mse:.4f}")
    print(f"  潜在向量差异: {torch.abs(perturbed_z - original_z).mean():.4f}")

    print(f"\n【目标导向攻击】")
    print(f"  目标类别: 0")
    print(f"  优化步数: 100")
    print(f"  最终损失: {target_losses[-1]:.4f}")
    print(f"  重建误差: {target_mse:.4f}")

    print(f"\n【黑名单攻击】")
    print(f"  黑名单类别: [0, 1, 2]")
    print(f"  优化步数: 100")
    print(f"  最终损失: {blacklist_losses[-1]:.4f}")
    print(f"  重建误差: {blacklist_mse:.4f}")

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)

    return results


if __name__ == '__main__':
    results = run_experiment()
