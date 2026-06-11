#!/usr/bin/env python3
"""
RecolorAdv 与 NoOverlap 对抗攻击实现
=====================================
论文: "Functional Adversarial Attacks" (2019)
作者: Laidlaw, C., & Feizi, S.

核心思想:
    在颜色空间中进行扰动，而不是像素空间
    保持图像结构不变，只修改颜色分布
    更难被人类察觉和检测

RecolorAdv 原理:
    1. 将图像从 RGB 转换到 HSV 颜色空间
    2. 在 HSV 空间中进行扰动
    3. 转换回 RGB 空间
    4. 扰动后的图像保持结构，只改变颜色

NoOverlap 原理:
    确保投毒样本与原始样本在特征空间中不重叠
    避免被异常检测方法发现

数学公式:
    HSV 空间扰动: H' = H + δ_H, S' = S + δ_S, V' = V + δ_V
    约束: |δ_H| ≤ ε_H, |δ_S| ≤ ε_S, |δ_V| ≤ ε_V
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
# 颜色空间转换
# ============================================================================

def rgb_to_hsv(rgb):
    """
    RGB 转 HSV 颜色空间

    参数:
        rgb: RGB 图像 (B, C, H, W), 值范围 [0, 1]

    返回:
        hsv: HSV 图像 (B, C, H, W)
    """
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

    max_val = torch.max(rgb, dim=1, keepdim=True)[0]
    min_val = torch.min(rgb, dim=1, keepdim=True)[0]
    diff = max_val - min_val

    # Value
    v = max_val

    # Saturation
    s = torch.where(max_val > 0, diff / max_val, torch.zeros_like(max_val))

    # Hue
    h = torch.zeros_like(max_val)
    mask = diff > 0

    # When max is R
    mask_r = (max_val == r) & mask
    h[mask_r] = (60 * (g[mask_r] - b[mask_r]) / diff[mask_r]) % 360

    # When max is G
    mask_g = (max_val == g) & mask
    h[mask_g] = (60 * (b[mask_g] - r[mask_g]) / diff[mask_g]) + 120

    # When max is B
    mask_b = (max_val == b) & mask
    h[mask_b] = (60 * (r[mask_b] - g[mask_b]) / diff[mask_b]) + 240

    h = h / 360  # 归一化到 [0, 1]

    return torch.cat([h, s, v], dim=1)


def hsv_to_rgb(hsv):
    """
    HSV 转 RGB 颜色空间

    参数:
        hsv: HSV 图像 (B, C, H, W), 值范围 [0, 1]

    返回:
        rgb: RGB 图像 (B, C, H, W)
    """
    h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]
    h = h * 360  # 转换到 [0, 360]

    c = v * s
    x = c * (1 - torch.abs((h / 60) % 2 - 1))
    m = v - c

    rgb = torch.zeros_like(hsv)

    # 0 <= H < 60
    mask = (h >= 0) & (h < 60)
    rgb[:, 0:1][mask] = c[mask]
    rgb[:, 1:2][mask] = x[mask]

    # 60 <= H < 120
    mask = (h >= 60) & (h < 120)
    rgb[:, 0:1][mask] = x[mask]
    rgb[:, 1:2][mask] = c[mask]

    # 120 <= H < 180
    mask = (h >= 120) & (h < 180)
    rgb[:, 1:2][mask] = c[mask]
    rgb[:, 2:3][mask] = x[mask]

    # 180 <= H < 240
    mask = (h >= 180) & (h < 240)
    rgb[:, 1:2][mask] = x[mask]
    rgb[:, 2:3][mask] = c[mask]

    # 240 <= H < 300
    mask = (h >= 240) & (h < 300)
    rgb[:, 0:1][mask] = x[mask]
    rgb[:, 2:3][mask] = c[mask]

    # 300 <= H < 360
    mask = (h >= 300) & (h < 360)
    rgb[:, 0:1][mask] = c[mask]
    rgb[:, 2:3][mask] = x[mask]

    rgb = rgb + m

    return torch.clamp(rgb, 0, 1)


# ============================================================================
# 模型定义
# ============================================================================

class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络（支持3通道输入）"""
    def __init__(self, in_channels=3):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, kernel_size=5),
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


class CIFAR10Model(nn.Module):
    """CIFAR-10 分类模型"""
    def __init__(self):
        super(CIFAR10Model, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 128 * 4 * 4)
        return self.classifier(x)


# ============================================================================
# RecolorAdv 攻击
# ============================================================================

def recoloradv_attack(model, image, target, epsilon_h=0.1, epsilon_s=0.2,
                       epsilon_v=0.2, steps=100, lr=0.01):
    """
    RecolorAdv 攻击

    在 HSV 颜色空间中进行扰动

    参数:
        model: 目标模型
        image: 原始图像 (B, C, H, W)
        target: 目标标签
        epsilon_h: 色相扰动预算
        epsilon_s: 饱和度扰动预算
        epsilon_v: 明度扰动预算
        steps: 优化步数
        lr: 学习率

    返回:
        adv_image: 对抗图像
        perturbation: HSV 空间扰动
        success: 是否攻击成功
    """
    device = next(model.parameters()).device
    image = image.to(device)

    # 转换到 HSV 空间
    hsv = rgb_to_hsv(image)

    # 初始化扰动
    delta_h = torch.zeros_like(hsv[:, 0:1], requires_grad=True)
    delta_s = torch.zeros_like(hsv[:, 1:2], requires_grad=True)
    delta_v = torch.zeros_like(hsv[:, 2:3], requires_grad=True)

    optimizer = optim.Adam([delta_h, delta_s, delta_v], lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_adv = image.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 应用扰动
        adv_hsv = hsv.clone()
        adv_hsv[:, 0:1] = adv_hsv[:, 0:1] + delta_h
        adv_hsv[:, 1:2] = adv_hsv[:, 1:2] + delta_s
        adv_hsv[:, 2:3] = adv_hsv[:, 2:3] + delta_v

        # 转换回 RGB
        adv_rgb = hsv_to_rgb(adv_hsv)

        # 前向传播
        output = model(adv_rgb)
        loss = -criterion(output, target)  # 最大化损失

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到约束范围
        with torch.no_grad():
            delta_h.data = torch.clamp(delta_h.data, -epsilon_h, epsilon_h)
            delta_s.data = torch.clamp(delta_s.data, -epsilon_s, epsilon_s)
            delta_v.data = torch.clamp(delta_v.data, -epsilon_v, epsilon_v)

        # 检查攻击成功
        with torch.no_grad():
            pred = output.argmax(dim=1)
            is_success = (pred != target).any()

        if is_success and loss.item() < best_loss:
            best_loss = loss.item()
            best_adv = adv_rgb.detach().clone()
            success = True

        if step % 20 == 0:
            print(f"Step {step}: Loss={loss.item():.4f}, Success={is_success}")

    perturbation = torch.cat([delta_h, delta_s, delta_v], dim=1).detach()
    return best_adv, perturbation, success


# ============================================================================
# NoOverlap 投毒
# ============================================================================

def nooverlap_poison(model, source_image, target_image, source_label,
                     epsilon=0.1, steps=200, lr=0.01):
    """
    NoOverlap 投毒

    确保投毒样本与原始样本在特征空间中不重叠

    参数:
        model: 预训练模型
        source_image: 源类别样本
        target_image: 目标类别样本
        source_label: 源类别标签
        epsilon: 扰动预算
        steps: 优化步数
        lr: 学习率

    返回:
        poison_image: 投毒样本
        success: 是否成功
    """
    device = next(model.parameters()).device
    source_image = source_image.to(device)
    target_image = target_image.to(device)

    # 初始化投毒样本
    poison_image = source_image.clone().requires_grad_(True)

    optimizer = optim.Adam([poison_image], lr=lr)

    # 提取目标特征
    with torch.no_grad():
        target_features = model.features(target_image)
        target_features = target_features.view(target_features.size(0), -1)

    for step in range(steps):
        # 提取投毒样本特征
        poison_features = model.features(poison_image)
        poison_features = poison_features.view(poison_features.size(0), -1)

        # 特征空间损失：接近目标
        feature_loss = torch.norm(poison_features - target_features, p=2)

        # 像素空间约束：保持接近源样本
        pixel_loss = torch.norm(poison_image - source_image, p=2)

        # NoOverlap 约束：确保特征不重叠
        # 使用 margin loss 确保特征距离大于阈值
        margin = 1.0
        overlap_loss = torch.clamp(margin - feature_loss, min=0)

        # 总损失
        loss = feature_loss + 0.1 * pixel_loss + 0.5 * overlap_loss

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到约束范围
        with torch.no_grad():
            perturbation = torch.clamp(poison_image - source_image, -epsilon, epsilon)
            poison_image.data = torch.clamp(source_image + perturbation, 0, 1)

        if step % 50 == 0:
            print(f"Step {step}: Loss={loss.item():.4f}, Feature={feature_loss.item():.4f}")

    return poison_image.detach()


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

    return model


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
    """运行完整的 RecolorAdv 实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # ========================================================================
    # 步骤 1: 加载数据
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 1: 加载 MNIST 数据集")
    print("="*60)
    print("\n注意: MNIST 是灰度图像，RecolorAdv 需要 RGB 图像")
    print("解决方案: 将灰度图像转换为伪 RGB 图像")

    num_workers = min(8, os.cpu_count() or 1)

    # 将灰度图像转换为 RGB（3通道）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1))  # 灰度 → 伪 RGB
    ])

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
    # 步骤 2: 训练模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 训练模型")
    print("="*60)

    model = LeNet5().to(device)
    print("训练模型...")
    model = train_model(model, train_loader, epochs=5, device=device)

    # 评估
    test_acc = evaluate_model(model, test_loader, device)
    print(f"测试准确率: {test_acc:.2f}%")

    torch.save(model.state_dict(), 'results/model.pth')

    # ========================================================================
    # 步骤 3: RecolorAdv 攻击
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: RecolorAdv 攻击")
    print("="*60)
    print("\nRecolorAdv 原理:")
    print("  1. 将图像从 RGB 转换到 HSV 颜色空间")
    print("  2. 在 HSV 空间中进行扰动")
    print("  3. 转换回 RGB 空间")
    print("  4. 扰动后的图像保持结构，只改变颜色")
    print("\n数学公式:")
    print("  H' = H + δ_H, S' = S + δ_S, V' = V + δ_V")
    print("  约束: |δ_H| ≤ ε_H, |δ_S| ≤ ε_S, |δ_V| ≤ ε_V")

    # 测试不同扰动预算
    epsilons = [(0.05, 0.1, 0.1), (0.1, 0.2, 0.2), (0.2, 0.3, 0.3)]
    recoloradv_results = []

    for eps_h, eps_s, eps_v in epsilons:
        print(f"\n测试 ε_H={eps_h}, ε_S={eps_s}, ε_V={eps_v}")

        success_count = 0
        total = 0
        num_samples = 20

        for i, (image, label) in enumerate(test_loader):
            if total >= num_samples:
                break

            image, label = image.to(device), label.to(device)

            adv_image, perturbation, success = recoloradv_attack(
                model, image, label,
                epsilon_h=eps_h, epsilon_s=eps_s, epsilon_v=eps_v,
                steps=50, lr=0.01
            )

            if success:
                success_count += 1
            total += 1

        success_rate = 100. * success_count / total
        recoloradv_results.append({
            'epsilon': (eps_h, eps_s, eps_v),
            'success_rate': success_rate
        })
        print(f"  攻击成功率: {success_rate:.2f}%")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
    print("="*60)

    # 获取一个样本进行可视化
    sample_image, sample_label = next(iter(test_loader))
    sample_image = sample_image[:1].to(device)
    sample_label = sample_label[:1].to(device)

    # RecolorAdv 攻击
    adv_image, perturbation, success = recoloradv_attack(
        model, sample_image, sample_label,
        epsilon_h=0.1, epsilon_s=0.2, epsilon_v=0.2,
        steps=100, lr=0.01
    )

    # 转换到 HSV 空间
    hsv_original = rgb_to_hsv(sample_image)
    hsv_adv = rgb_to_hsv(adv_image)

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 原始图像 (3通道 → 显示)
    axes[0, 0].imshow(sample_image[0].permute(1, 2, 0).cpu().numpy())
    axes[0, 0].set_title(f'Original (Label: {sample_label.item()})')
    axes[0, 0].axis('off')

    # 对抗图像
    with torch.no_grad():
        adv_pred = model(adv_image).argmax(dim=1).item()
    axes[0, 1].imshow(adv_image[0].permute(1, 2, 0).detach().cpu().numpy())
    axes[0, 1].set_title(f'Adversarial (Pred: {adv_pred})')
    axes[0, 1].axis('off')

    # 扰动 (V通道)
    axes[0, 2].imshow(perturbation[0, 2].cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[0, 2].set_title('V Perturbation (x10)')
    axes[0, 2].axis('off')

    # HSV 空间可视化
    axes[1, 0].imshow(hsv_original[0, 0].cpu().numpy(), cmap='hsv')
    axes[1, 0].set_title('Original Hue')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(hsv_adv[0, 0].detach().cpu().numpy(), cmap='hsv')
    axes[1, 1].set_title('Adversarial Hue')
    axes[1, 1].axis('off')

    # 扰动分布
    axes[1, 2].hist(perturbation[0].cpu().numpy().flatten(), bins=50, color='skyblue')
    axes[1, 2].set_xlabel('Perturbation Value')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title('Perturbation Distribution')

    plt.suptitle('RecolorAdv Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/recoloradv_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/recoloradv_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'test_accuracy': test_acc,
        'recoloradv_results': recoloradv_results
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
    print(f"\n模型测试准确率: {test_acc:.2f}%")
    print("\nRecolorAdv 攻击结果:")
    for r in recoloradv_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
