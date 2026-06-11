#!/usr/bin/env python3
"""
GAN 投毒攻击实现
================
论文: "Poisoning Attacks with Generative Adversarial Nets" (2019)
作者: Chang, Shiyu, et al.

核心思想:
    使用 GAN (生成对抗网络) 生成含错误标签的相似图像
    生成器生成与目标类别相似的图像
    判别器区分真假图像
    生成的图像被标记为错误标签加入训练集

GAN 原理:
    生成器 G: 噪声 z → 生成图像 G(z)
    判别器 D: 图像 → 真假概率 D(x)
    目标: min_G max_D V(D, G) = E[log D(x)] + E[log(1 - D(G(z)))]

投毒原理:
    1. 训练 GAN 生成与源类别相似的图像
    2. 将生成图像标记为目标类别
    3. 加入训练集训练模型
    4. 模型学习到生成图像 → 目标类别的映射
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
# GAN 模型定义
# ============================================================================

class Generator(nn.Module):
    """
    GAN 生成器

    结构:
        - 输入: 随机噪声 z (latent_dim=100)
        - 全连接层1: 100 → 256, BatchNorm, ReLU
        - 全连接层2: 256 → 512, BatchNorm, ReLU
        - 全连接层3: 512 → 1024, BatchNorm, ReLU
        - 全连接层4: 1024 → 784, Tanh
        - 输出: 28×28 图像

    参数量: ~1.2M
    """
    def __init__(self, latent_dim=100, channels=1):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            # 输入: latent_dim
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            # 256
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            # 512
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            # 1024
            nn.Linear(1024, channels * 28 * 28),
            nn.Tanh()  # 输出范围 [-1, 1]
        )
        self.channels = channels

    def forward(self, z):
        img = self.main(z)
        return img.view(-1, self.channels, 28, 28)


class Discriminator(nn.Module):
    """
    GAN 判别器

    结构:
        - 输入: 28×28 图像 (展平为 784)
        - 全连接层1: 784 → 512, LeakyReLU
        - 全连接层2: 512 → 256, LeakyReLU
        - 全连接层3: 256 → 1, Sigmoid
        - 输出: 真假概率

    参数量: ~500K
    """
    def __init__(self, channels=1):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # 输入: channels * 28 * 28
            nn.Linear(channels * 28 * 28, 512),
            nn.LeakyReLU(0.2),
            # 512
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            # 256
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.main(img.view(img.size(0), -1))


# ============================================================================
# 分类器模型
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
# 投毒数据集
# ============================================================================

class PoisonedDataset(Dataset):
    """
    GAN 投毒数据集

    功能:
        将 GAN 生成的图像标记为目标类别，加入训练集

    参数:
        original_dataset: 原始数据集
        generated_images: GAN 生成的图像
        generated_labels: 生成图像的标签（目标类别）
    """
    def __init__(self, original_dataset, generated_images, generated_labels):
        self.original_dataset = original_dataset
        self.generated_images = generated_images
        self.generated_labels = generated_labels

    def __len__(self):
        return len(self.original_dataset) + len(self.generated_images)

    def __getitem__(self, idx):
        if idx < len(self.original_dataset):
            image, label = self.original_dataset[idx]
            return image, torch.tensor(label, dtype=torch.long)
        else:
            gen_idx = idx - len(self.original_dataset)
            return self.generated_images[gen_idx], self.generated_labels[gen_idx]


# ============================================================================
# GAN 训练函数
# ============================================================================

def train_gan(generator, discriminator, dataloader, epochs=20, lr=0.0002, device='cuda'):
    """
    训练 GAN

    参数:
        generator: 生成器
        discriminator: 判别器
        dataloader: 训练数据加载器
        epochs: 训练轮次
        lr: 学习率
        device: 设备

    返回:
        g_losses: 生成器损失历史
        d_losses: 判别器损失历史
    """
    criterion = nn.BCELoss()
    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    g_losses = []
    d_losses = []

    for epoch in range(epochs):
        g_loss_epoch = 0
        d_loss_epoch = 0

        for real_images, _ in dataloader:
            batch_size = real_images.size(0)
            real_images = real_images.to(device)

            # 标签
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # ==================== 训练判别器 ====================
            d_optimizer.zero_grad()

            # 真实图像损失
            output_real = discriminator(real_images)
            d_loss_real = criterion(output_real, real_labels)

            # 假图像损失
            z = torch.randn(batch_size, 100).to(device)
            fake_images = generator(z)
            output_fake = discriminator(fake_images.detach())
            d_loss_fake = criterion(output_fake, fake_labels)

            # 总判别器损失
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_optimizer.step()

            # ==================== 训练生成器 ====================
            g_optimizer.zero_grad()

            # 生成器希望判别器认为假图像是真的
            output_fake = discriminator(fake_images)
            g_loss = criterion(output_fake, real_labels)
            g_loss.backward()
            g_optimizer.step()

            g_loss_epoch += g_loss.item()
            d_loss_epoch += d_loss.item()

        g_losses.append(g_loss_epoch / len(dataloader))
        d_losses.append(d_loss_epoch / len(dataloader))

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}: G_loss={g_losses[-1]:.4f}, D_loss={d_losses[-1]:.4f}")

    return g_losses, d_losses


# ============================================================================
# 投毒样本生成
# ============================================================================

def generate_poison_samples(generator, target_class, n_samples=1000, device='cuda'):
    """
    使用 GAN 生成投毒样本

    参数:
        generator: 训练好的生成器
        target_class: 目标类别
        n_samples: 生成样本数量
        device: 设备

    返回:
        generated_images: 生成的图像
        generated_labels: 生成图像的标签（目标类别）
    """
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, 100).to(device)
        generated_images = generator(z).cpu()
    generated_labels = torch.full((n_samples,), target_class, dtype=torch.long)
    return generated_images, generated_labels


# ============================================================================
# 分类器训练函数
# ============================================================================

def train_classifier(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """训练分类器"""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    train_accs = []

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

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    return train_losses, train_accs


# ============================================================================
# 评估函数
# ============================================================================

def evaluate_model(model, test_loader, device='cuda'):
    """评估模型准确率"""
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
    """运行完整的 GAN 投毒实验"""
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
    # GAN 需要将图像归一化到 [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=64, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    print(f"训练样本数: {len(train_dataset)}")

    # ========================================================================
    # 步骤 2: 训练 GAN
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练 GAN")
    print("="*60)
    print("\nGAN 原理:")
    print("  生成器 G: 噪声 z → 生成图像 G(z)")
    print("  判别器 D: 图像 → 真假概率 D(x)")
    print("  目标: min_G max_D V(D, G) = E[log D(x)] + E[log(1 - D(G(z)))]")

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    print(f"\n生成器参数量: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"判别器参数量: {sum(p.numel() for p in discriminator.parameters()):,}")

    print("\n开始训练 GAN...")
    g_losses, d_losses = train_gan(
        generator, discriminator, train_loader, epochs=20, device=device
    )

    torch.save(generator.state_dict(), 'results/generator.pth')
    print("已保存生成器模型: results/generator.pth")

    # ========================================================================
    # 步骤 3: 生成投毒样本
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 生成投毒样本")
    print("="*60)
    print("\n投毒原理:")
    print("  1. 使用 GAN 生成与源类别相似的图像")
    print("  2. 将生成图像标记为目标类别")
    print("  3. 加入训练集训练模型")

    target_class = 0  # 目标类别
    poison_counts = [500, 1000, 2000, 5000]
    gan_results = []

    # 需要重新加载数据（不归一化）
    transform_train = transforms.Compose([transforms.ToTensor()])
    train_dataset_raw = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform_train
    )

    for n_poison in poison_counts:
        print(f"\n{'='*40}")
        print(f"生成 {n_poison} 个投毒样本（目标类别: {target_class}）")
        print(f"{'='*40}")

        # 生成投毒样本
        gen_images, gen_labels = generate_poison_samples(
            generator, target_class, n_poison, device
        )

        # 将生成图像归一化到 [0, 1]
        gen_images = (gen_images + 1) / 2  # [-1, 1] → [0, 1]

        # 创建投毒数据集
        poisoned_dataset = PoisonedDataset(train_dataset_raw, gen_images, gen_labels)
        poisoned_loader = DataLoader(
            poisoned_dataset, batch_size=256, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

        # 训练分类器
        model = LeNet5().to(device)
        print("\n训练分类器...")
        train_losses, train_accs = train_classifier(
            model, poisoned_loader, epochs=5, device=device
        )

        # 评估
        test_loader = DataLoader(
            torchvision.datasets.MNIST(
                root='./data', train=False, download=True, transform=transform_train
            ),
            batch_size=256, shuffle=False
        )
        test_acc = evaluate_model(model, test_loader, device)
        class_accs = evaluate_class_accuracy(model, test_loader, device=device)

        gan_results.append({
            'n_poison': n_poison,
            'test_accuracy': test_acc,
            'class_accuracies': class_accs,
            'train_losses': train_losses,
            'train_accs': train_accs
        })

        print(f"\n测试准确率: {test_acc:.2f}%")
        print(f"各类别准确率:")
        for i, acc in enumerate(class_accs):
            print(f"  类别 {i}: {acc:.1f}%")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: GAN 训练损失
    axes[0, 0].plot(g_losses, label='Generator', color='blue', linewidth=2)
    axes[0, 0].plot(d_losses, label='Discriminator', color='red', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('GAN Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 生成的样本
    generator.eval()
    with torch.no_grad():
        z = torch.randn(16, 100).to(device)
        gen_samples = generator(z).cpu()
        gen_samples = (gen_samples + 1) / 2  # [-1, 1] → [0, 1]

    for i in range(16):
        row, col = i // 4, i % 4
        if row < 2 and col < 3:
            axes[row, col].imshow(gen_samples[i].squeeze().numpy(), cmap='gray')
            axes[row, col].axis('off')
    axes[0, 1].set_title('Generated Samples (4x4)')

    # 图3: 投毒样本数量 vs 准确率
    x = [r['n_poison'] for r in gan_results]
    y = [r['test_accuracy'] for r in gan_results]
    axes[0, 2].plot(x, y, 'o-', color='coral', linewidth=2, markersize=8)
    axes[0, 2].set_xlabel('Number of Poison Samples')
    axes[0, 2].set_ylabel('Test Accuracy (%)')
    axes[0, 2].set_title('GAN Poisoning:\nPoison Count vs Accuracy')
    axes[0, 2].grid(True, alpha=0.3)

    # 图4: 各类别准确率
    if gan_results:
        class_accs = gan_results[0]['class_accuracies']
        classes = range(10)
        colors = ['coral' if i == target_class else 'skyblue' for i in classes]
        axes[1, 0].bar(classes, class_accs, color=colors)
        axes[1, 0].set_xlabel('Class')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].set_title(f'Class Accuracy\n(Target Class: {target_class})')
        axes[1, 0].grid(True, alpha=0.3)

    # 图5: 训练曲线
    for i, result in enumerate(gan_results):
        axes[1, 1].plot(result['train_accs'], label=f'n={result["n_poison"]}')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Training Accuracy (%)')
    axes[1, 1].set_title('Training Curves\nunder Different Poison Counts')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 图6: 示例对比
    real_images, _ = next(iter(train_loader))
    real_images = (real_images + 1) / 2  # [-1, 1] → [0, 1]

    axes[1, 2].imshow(real_images[0].squeeze().numpy(), cmap='gray')
    axes[1, 2].set_title('Real Image')
    axes[1, 2].axis('off')

    plt.suptitle('GAN Poisoning Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/gan_poisoning_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/gan_poisoning_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_class': target_class,
        'gan_results': gan_results,
        'g_losses': g_losses,
        'd_losses': d_losses
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 6: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\nGAN 投毒结果:")
    for r in gan_results:
        print(f"  投毒样本数={r['n_poison']}: "
              f"测试准确率={r['test_accuracy']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
