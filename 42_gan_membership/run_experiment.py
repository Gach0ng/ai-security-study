#!/usr/bin/env python3
"""
任务42：基于GAN的成员推理攻击
================================

GAN-MemInf Attack 利用生成对抗网络(GAN)来增强成员推理攻击。
核心思想：GAN的判别器天然具有区分"真实数据"（训练数据）和
"生成数据"的能力，可以被改造为成员推理攻击的工具。

攻击流程：
1. 训练GAN：在目标模型的训练数据上训练GAN
2. 判别器作为攻击模型：判别器学会区分训练数据和生成数据
3. 成员推理：高判别器分数 → 更可能是成员

数学原理：
- GAN目标: min_G max_D V(D,G) = E[logD(x)] + E[log(1-D(G(z)))]
- 判别器输出D(x)可视为"数据来自训练分布"的概率
- 成员样本应获得更高的D(x)值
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
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 模型定义
# ============================================================================

class LeNet5(nn.Module):
    """目标模型：LeNet-5"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class Generator(nn.Module):
    """GAN生成器：从随机噪声生成图像"""

    def __init__(self, latent_dim=100, img_channels=1):
        super().__init__()
        self.latent_dim = latent_dim

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, img_channels * 28 * 28),
            nn.Tanh()
        )
        self.img_channels = img_channels

    def forward(self, z):
        img = self.fc(z)
        img = img.view(img.size(0), self.img_channels, 28, 28)
        return img


class Discriminator(nn.Module):
    """GAN判别器 / 成员推理攻击模型"""

    def __init__(self, img_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        # 128 * 3 * 3 = 1152
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ============================================================================
# GAN成员推理攻击类
# ============================================================================

class GANMembershipInference:
    """基于GAN的成员推理攻击"""

    def __init__(self, device='cuda'):
        self.device = device
        self.generator = None
        self.discriminator = None
        self.target_model = None

    def train_gan(self, train_data, latent_dim=100, epochs=30, batch_size=128):
        """训练GAN"""
        print(f"\n{'='*60}")
        print("训练GAN")
        print(f"{'='*60}")

        self.generator = Generator(latent_dim=latent_dim).to(self.device)
        self.discriminator = Discriminator().to(self.device)

        g_optimizer = torch.optim.Adam(self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        d_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        criterion = nn.BCELoss()

        train_loader = torch.utils.data.DataLoader(
            train_data, batch_size=batch_size, shuffle=True
        )

        g_losses = []
        d_losses = []

        for epoch in range(epochs):
            g_loss_epoch = 0
            d_loss_epoch = 0
            n_batches = 0

            for batch_idx, (real_images, _) in enumerate(train_loader):
                bs = real_images.size(0)
                real_images = real_images.to(self.device)

                # 标签平滑
                real_labels = torch.ones(bs, 1, device=self.device) * 0.9
                fake_labels = torch.zeros(bs, 1, device=self.device) + 0.1

                # ==================== 训练判别器 ====================
                z = torch.randn(bs, self.generator.latent_dim, device=self.device)
                fake_images = self.generator(z).detach()

                d_real = self.discriminator(real_images)
                d_fake = self.discriminator(fake_images)

                d_loss_real = criterion(d_real, real_labels)
                d_loss_fake = criterion(d_fake, fake_labels)
                d_loss = (d_loss_real + d_loss_fake) / 2

                d_optimizer.zero_grad()
                d_loss.backward()
                d_optimizer.step()

                # ==================== 训练生成器 ====================
                z = torch.randn(bs, self.generator.latent_dim, device=self.device)
                fake_images = self.generator(z)
                d_fake = self.discriminator(fake_images)

                g_loss = criterion(d_fake, real_labels)

                g_optimizer.zero_grad()
                g_loss.backward()
                g_optimizer.step()

                g_loss_epoch += g_loss.item()
                d_loss_epoch += d_loss.item()
                n_batches += 1

            g_losses.append(g_loss_epoch / n_batches)
            d_losses.append(d_loss_epoch / n_batches)

            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}: D_loss={d_losses[-1]:.4f}, G_loss={g_losses[-1]:.4f}")

        return g_losses, d_losses

    def compute_membership_scores(self, data_loader):
        """使用判别器计算成员分数"""
        self.discriminator.eval()
        scores = []
        with torch.no_grad():
            for images, _ in data_loader:
                images = images.to(self.device)
                score = self.discriminator(images)
                scores.append(score.cpu())
        return torch.cat(scores, dim=0).numpy().flatten()

    def compute_target_confidences(self, data_loader):
        """使用目标模型计算置信度特征"""
        self.target_model.eval()
        confidences = []
        losses = []
        entropies = []

        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.target_model(images)
                probs = F.softmax(outputs, dim=-1)

                max_conf, _ = probs.max(dim=-1)
                confidences.append(max_conf.cpu())

                entropy = -(probs * (probs + 1e-12).log()).sum(dim=-1)
                entropies.append(entropy.cpu())

                loss = F.cross_entropy(outputs, labels, reduction='none')
                losses.append(loss.cpu())

        return (torch.cat(confidences).numpy(),
                torch.cat(losses).numpy(),
                torch.cat(entropies).numpy())

    def combined_attack(self, member_data, non_member_data):
        """组合攻击：结合GAN判别器和目标模型特征"""
        print(f"\n{'='*60}")
        print("执行组合成员推理攻击")
        print(f"{'='*60}")

        member_loader = torch.utils.data.DataLoader(member_data, batch_size=64, shuffle=False)
        non_member_loader = torch.utils.data.DataLoader(non_member_data, batch_size=64, shuffle=False)

        # GAN判别器分数
        print("  计算GAN判别器分数...")
        member_gan_scores = self.compute_membership_scores(member_loader)
        non_member_gan_scores = self.compute_membership_scores(non_member_loader)

        # 目标模型置信度特征
        print("  计算目标模型置信度特征...")
        member_confs, member_losses, member_ent = self.compute_target_confidences(member_loader)
        non_member_confs, non_member_losses, non_member_ent = self.compute_target_confidences(non_member_loader)

        return {
            'member_gan_scores': member_gan_scores,
            'non_member_gan_scores': non_member_gan_scores,
            'member_confs': member_confs,
            'non_member_confs': non_member_confs,
            'member_losses': member_losses,
            'non_member_losses': non_member_losses,
            'member_ent': member_ent,
            'non_member_ent': non_member_ent
        }


# ============================================================================
# 主实验函数
# ============================================================================

def run_experiment():
    """运行GAN成员推理攻击实验"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"\n{'='*60}")
    print("任务42：基于GAN的成员推理攻击")
    print(f"{'='*60}")

    os.makedirs('results', exist_ok=True)

    # =========================================================================
    # 1. 加载数据和目标模型
    # =========================================================================
    print("\n[步骤1] 加载数据和目标模型...")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    trainset = torchvision.datasets.MNIST(
        root='/ai-security-study/data', train=True, download=False, transform=transform
    )
    testset = torchvision.datasets.MNIST(
        root='/ai-security-study/data', train=False, download=False, transform=transform
    )

    # 成员数据：前5000个样本
    member_data = torch.utils.data.Subset(trainset, range(5000))
    non_member_data = testset

    print(f"成员数据: {len(member_data)} 样本")
    print(f"非成员数据: {len(non_member_data)} 样本")

    # 加载目标模型
    target_model = LeNet5().to(device)
    model_path = '/ai-security-study/01_fgsm/results/lenet5_mnist.pth'

    if os.path.exists(model_path):
        try:
            loaded = torch.load(model_path, map_location=device, weights_only=False)
            if isinstance(loaded, nn.Module):
                target_model = loaded
                print(f"✓ 成功加载完整目标模型")
            elif isinstance(loaded, dict):
                target_model.load_state_dict(loaded)
                print(f"✓ 成功加载目标模型权重")
        except Exception as e:
            print(f"✗ 加载模型失败: {e}")

    # 过拟合微调
    print("\n[微调] 过拟合目标模型...")
    target_model.train()
    overfit_loader = torch.utils.data.DataLoader(member_data, batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(target_model.parameters(), lr=0.001)
    for epoch in range(15):
        for images, labels in overfit_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(target_model(images), labels)
            loss.backward()
            optimizer.step()

    target_model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in torch.utils.data.DataLoader(testset, batch_size=64):
            images, labels = images.to(device), labels.to(device)
            outputs = target_model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    target_acc = correct / total
    print(f"目标准确率: {target_acc:.4f}")

    # =========================================================================
    # 2. 训练GAN
    # =========================================================================
    print("\n[步骤2] 训练GAN...")

    gan_attack = GANMembershipInference(device)
    gan_attack.target_model = target_model

    g_losses, d_losses = gan_attack.train_gan(
        member_data, latent_dim=100, epochs=30, batch_size=128
    )

    # =========================================================================
    # 3. 执行组合攻击
    # =========================================================================
    print("\n[步骤3] 执行组合成员推理攻击...")

    attack_results = gan_attack.combined_attack(member_data, non_member_data)

    # =========================================================================
    # 4. 分析攻击效果
    # =========================================================================
    print("\n[步骤4] 分析攻击效果...")

    # 4.1 基于GAN判别器的攻击
    all_gan_scores = np.concatenate([
        attack_results['member_gan_scores'],
        attack_results['non_member_gan_scores']
    ])
    all_labels = np.concatenate([
        np.ones(len(attack_results['member_gan_scores'])),
        np.zeros(len(attack_results['non_member_gan_scores']))
    ])

    # 找最佳阈值
    best_gan_acc = 0
    best_gan_threshold = 0.5
    for t in np.linspace(0.01, 0.99, 100):
        pred = (all_gan_scores > t).astype(float)
        acc = np.mean(pred == all_labels)
        if acc > best_gan_acc:
            best_gan_acc = acc
            best_gan_threshold = t

    gan_fpr, gan_tpr, _ = roc_curve(all_labels, all_gan_scores)
    gan_auc = auc(gan_fpr, gan_tpr)

    print(f"  GAN判别器攻击准确率: {best_gan_acc:.4f}")
    print(f"  GAN判别器攻击AUC: {gan_auc:.4f}")

    # 4.2 基于损失的攻击
    all_losses = np.concatenate([
        attack_results['member_losses'],
        attack_results['non_member_losses']
    ])

    best_loss_acc = 0
    best_loss_threshold = 0
    for t in np.linspace(all_losses.min(), all_losses.max(), 100):
        pred = (all_losses < t).astype(float)
        acc = np.mean(pred == all_labels)
        if acc > best_loss_acc:
            best_loss_acc = acc
            best_loss_threshold = t

    loss_fpr, loss_tpr, _ = roc_curve(all_labels, -all_losses)
    loss_auc = auc(loss_fpr, loss_tpr)

    print(f"  基于损失的攻击准确率: {best_loss_acc:.4f}")
    print(f"  基于损失的攻击AUC: {loss_auc:.4f}")

    # 4.3 组合攻击（GAN分数 + 损失）
    gan_norm = (all_gan_scores - all_gan_scores.min()) / (all_gan_scores.max() - all_gan_scores.min() + 1e-8)
    loss_norm = (-all_losses - (-all_losses).max()) / ((-all_losses).min() - (-all_losses).max() + 1e-8)
    combined_scores = 0.5 * gan_norm + 0.5 * loss_norm

    best_combined_acc = 0
    for t in np.linspace(0.01, 0.99, 100):
        pred = (combined_scores > t).astype(float)
        acc = np.mean(pred == all_labels)
        if acc > best_combined_acc:
            best_combined_acc = acc

    combined_fpr, combined_tpr, _ = roc_curve(all_labels, combined_scores)
    combined_auc = auc(combined_fpr, combined_tpr)

    print(f"  组合攻击准确率: {best_combined_acc:.4f}")
    print(f"  组合攻击AUC: {combined_auc:.4f}")

    # =========================================================================
    # 5. 保存结果
    # =========================================================================
    print(f"\n{'='*60}")
    print("[步骤5] 保存实验结果")
    print(f"{'='*60}")

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_model': 'LeNet5 (overfitted)',
        'gan_architecture': {
            'generator': 'FC: 100→256→512→1024→784',
            'discriminator': 'Conv: 1→32→64→128→FC→1'
        },
        'dataset': 'MNIST',
        'member_data_size': len(member_data),
        'non_member_data_size': len(non_member_data),
        'target_accuracy': float(target_acc),
        'gan_attack': {
            'accuracy': float(best_gan_acc),
            'auc': float(gan_auc),
            'best_threshold': float(best_gan_threshold),
            'member_score_mean': float(attack_results['member_gan_scores'].mean()),
            'non_member_score_mean': float(attack_results['non_member_gan_scores'].mean())
        },
        'loss_attack': {
            'accuracy': float(best_loss_acc),
            'auc': float(loss_auc),
            'best_threshold': float(best_loss_threshold),
            'member_loss_mean': float(attack_results['member_losses'].mean()),
            'non_member_loss_mean': float(attack_results['non_member_losses'].mean())
        },
        'combined_attack': {
            'accuracy': float(best_combined_acc),
            'auc': float(combined_auc)
        },
        'status': 'completed'
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # =========================================================================
    # 6. 可视化
    # =========================================================================
    print("\n[步骤6] 生成可视化...")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # 6.1 GAN训练损失曲线
    ax = axes[0, 0]
    ax.plot(g_losses, label='Generator Loss', color='#2196F3', linewidth=2)
    ax.plot(d_losses, label='Discriminator Loss', color='#F44336', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('GAN Training Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 6.2 GAN判别器分数分布
    ax = axes[0, 1]
    ax.hist(attack_results['member_gan_scores'], bins=40, alpha=0.7,
            label=f'Member (μ={attack_results["member_gan_scores"].mean():.3f})',
            color='#2196F3', density=True)
    ax.hist(attack_results['non_member_gan_scores'], bins=40, alpha=0.7,
            label=f'Non-member (μ={attack_results["non_member_gan_scores"].mean():.3f})',
            color='#F44336', density=True)
    ax.axvline(best_gan_threshold, color='black', linestyle='--', linewidth=1.5)
    ax.set_xlabel('Discriminator Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('GAN Discriminator Score Distribution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 6.3 损失分布对比
    ax = axes[0, 2]
    ax.hist(attack_results['member_losses'], bins=40, alpha=0.7,
            label=f'Member (μ={attack_results["member_losses"].mean():.3f})',
            color='#2196F3', density=True)
    ax.hist(attack_results['non_member_losses'], bins=40, alpha=0.7,
            label=f'Non-member (μ={attack_results["non_member_losses"].mean():.3f})',
            color='#F44336', density=True)
    ax.set_xlabel('Cross-Entropy Loss', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Loss Distribution: Member vs Non-member', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 6.4 ROC曲线对比
    ax = axes[1, 0]
    ax.plot(gan_fpr, gan_tpr, 'b-', linewidth=2, label=f'GAN Attack (AUC={gan_auc:.3f})')
    ax.plot(loss_fpr, loss_tpr, 'r--', linewidth=2, label=f'Loss Attack (AUC={loss_auc:.3f})')
    ax.plot(combined_fpr, combined_tpr, 'g-.', linewidth=2, label=f'Combined (AUC={combined_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k:', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curve Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 6.5 攻击准确率对比
    ax = axes[1, 1]
    methods = ['GAN\nDiscriminator', 'Loss-based', 'Combined']
    accuracies = [best_gan_acc, best_loss_acc, best_combined_acc]
    aucs_vals = [gan_auc, loss_auc, combined_auc]
    colors = ['#2196F3', '#F44336', '#4CAF50']

    x = np.arange(len(methods))
    width = 0.35
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color=colors, alpha=0.8)
    bars2 = ax.bar(x + width/2, aucs_vals, width, label='AUC', color=colors, alpha=0.5)

    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Attack Performance Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylim(0.4, 0.85)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars1, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=9)
    for bar, val in zip(bars2, aucs_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=9)

    # 6.6 生成的样本
    ax = axes[1, 2]
    gan_attack.generator.eval()
    with torch.no_grad():
        z = torch.randn(16, 100, device=device)
        generated = gan_attack.generator(z).cpu()

    grid = torchvision.utils.make_grid(generated, nrow=4, normalize=True, padding=2)
    ax.imshow(grid.permute(1, 2, 0).numpy(), cmap='gray')
    ax.set_title('Generated Samples (GAN)', fontsize=12, fontweight='bold')
    ax.axis('off')

    plt.suptitle('GAN-based Membership Inference Attack\n(MNIST Dataset)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/gan_membership_inference.png', dpi=150, bbox_inches='tight')
    print("已保存: results/gan_membership_inference.png")

    # 打印最终结果
    print(f"\n{'='*60}")
    print("实验完成！")
    print(f"{'='*60}")
    print(f"GAN判别器攻击: Acc={best_gan_acc:.4f}, AUC={gan_auc:.4f}")
    print(f"基于损失攻击: Acc={best_loss_acc:.4f}, AUC={loss_auc:.4f}")
    print(f"组合攻击: Acc={best_combined_acc:.4f}, AUC={combined_auc:.4f}")

    return results


if __name__ == '__main__':
    results = run_experiment()
