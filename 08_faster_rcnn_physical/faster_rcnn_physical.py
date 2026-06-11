#!/usr/bin/env python3
"""
Faster R-CNN 物理对抗攻击实现
==============================
论文: "Physical Adversarial Examples for Object Detectors" (2018)

核心思想:
    生成对抗贴纸（adversarial patch），贴在物体上
    使目标检测器无法检测到该物体，或将其误识别为其他物体
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SimpleDetector(nn.Module):
    """简化的目标检测模型"""
    def __init__(self, n_classes=21):
        super(SimpleDetector, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, n_classes)
        )
        self.regressor = nn.Sequential(
            nn.Linear(512 * 7 * 7, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 4)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x), self.regressor(x)


def apply_patch_to_image(image, patch, patch_size=50, location='center'):
    """将贴纸应用到图像上"""
    h, w = image.shape[2], image.shape[3]

    if location == 'center':
        y_start = (h - patch_size) // 2
        x_start = (w - patch_size) // 2
    else:
        y_start = np.random.randint(0, max(1, h - patch_size))
        x_start = np.random.randint(0, max(1, w - patch_size))

    adv_image = image.clone()

    # 调整贴纸大小
    patch_resized = torch.nn.functional.interpolate(
        patch, size=(patch_size, patch_size), mode='bilinear', align_corners=False
    )

    # 应用贴纸
    adv_image[:, :, y_start:y_start+patch_size, x_start:x_start+patch_size] = patch_resized

    return adv_image


def generate_adversarial_patch(model, image, target_class, patch_size=50,
                               epsilon=0.3, steps=500, lr=0.01):
    """生成对抗贴纸"""
    device = next(model.parameters()).device
    image = image.to(device).detach()

    # 初始化贴纸
    patch = torch.randn(1, 3, patch_size, patch_size, device=device) * 0.1
    patch = patch.detach().requires_grad_(True)

    optimizer = optim.Adam([patch], lr=lr)

    best_patch = patch.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 应用贴纸
        adv_image = apply_patch_to_image(image, patch, patch_size)

        # 前向传播
        class_logits, bbox_regression = model(adv_image)

        # 损失：降低目标类别的置信度
        target_loss = -class_logits[0, target_class]
        bbox_loss = torch.norm(bbox_regression, p=2)
        total_loss = target_loss + 0.01 * bbox_loss

        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # 投影
        with torch.no_grad():
            patch.data = torch.clamp(patch.data, -epsilon, epsilon)
            patch.data = torch.clamp(patch.data, 0, 1)

        # 检查攻击成功
        with torch.no_grad():
            pred_class = class_logits.argmax(dim=1).item()
            confidence = torch.softmax(class_logits, dim=1)[0, target_class].item()

        is_success = (pred_class != target_class) or (confidence < 0.5)

        if is_success and total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_patch = patch.detach().clone()
            success = True

        if step % 100 == 0:
            print(f"Step {step}: Loss={total_loss.item():.4f}, "
                  f"Pred={pred_class}, Conf={confidence:.4f}")

    return best_patch, success


def multi_angle_attack(model, image, target_class, patch_size=50, n_angles=8):
    """多角度攻击"""
    device = next(model.parameters()).device
    image = image.to(device).detach()

    patch = torch.randn(1, 3, patch_size, patch_size, device=device) * 0.1
    patch = patch.detach().requires_grad_(True)

    optimizer = optim.Adam([patch], lr=0.01)

    for step in range(300):
        total_loss = 0

        for angle_idx in range(n_angles):
            angle = 360 * angle_idx / n_angles
            rotated_patch = transforms.functional.rotate(patch, angle)
            adv_image = apply_patch_to_image(image, rotated_patch, patch_size)

            class_logits, _ = model(adv_image)
            total_loss += -class_logits[0, target_class]

        total_loss = total_loss / n_angles

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        with torch.no_grad():
            patch.data = torch.clamp(patch.data, -0.3, 0.3)
            patch.data = torch.clamp(patch.data, 0, 1)

        if step % 100 == 0:
            print(f"Multi-angle Step {step}: Loss={total_loss.item():.4f}")

    return patch.detach()


def train_model(model, epochs=5, device='cuda'):
    """训练模型"""
    print("训练目标检测模型...")
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion_class = nn.CrossEntropyLoss()
    criterion_bbox = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for i in range(100):
            image = torch.randn(1, 3, 224, 224).to(device)
            target_class = torch.randint(0, 21, (1,)).to(device)
            target_bbox = torch.rand(1, 4).to(device)

            class_logits, bbox_regression = model(image)
            loss = criterion_class(class_logits, target_class) + criterion_bbox(bbox_regression, target_bbox)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/100:.4f}")

    return model


def run_experiment():
    """运行实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    os.makedirs('results', exist_ok=True)

    # 1. 训练模型
    print("\n" + "="*60)
    print("步骤 1: 训练目标检测模型")
    print("="*60)

    model = SimpleDetector(n_classes=21).to(device)
    model = train_model(model, epochs=5, device=device)
    torch.save(model.state_dict(), 'results/detector.pth')

    # 2. 生成测试图像
    print("\n" + "="*60)
    print("步骤 2: 生成测试图像")
    print("="*60)

    test_image = torch.zeros(1, 3, 224, 224).to(device)
    test_image[0, 0, 60:160, 60:160] = 0.8  # 红色停车牌
    test_image[0, 1, 60:160, 60:160] = 0.1
    test_image[0, 2, 60:160, 60:160] = 0.1
    target_class = 14

    # 3. 测试不同贴纸大小
    print("\n" + "="*60)
    print("步骤 3: 测试不同贴纸大小")
    print("="*60)

    patch_sizes = [30, 50, 70, 100]
    size_results = []

    for size in patch_sizes:
        print(f"\n测试贴纸大小: {size}x{size}")
        patch, success = generate_adversarial_patch(
            model, test_image, target_class, patch_size=size,
            epsilon=0.3, steps=500, lr=0.01
        )

        with torch.no_grad():
            adv_image = apply_patch_to_image(test_image, patch, size)
            class_logits, _ = model(adv_image)
            confidence = torch.softmax(class_logits, dim=1)[0, target_class].item()

        size_results.append({
            'patch_size': size, 'success': success, 'confidence': confidence
        })
        print(f"  成功: {success}, 置信度: {confidence:.4f}")

    # 4. 测试不同扰动预算
    print("\n" + "="*60)
    print("步骤 4: 测试不同扰动预算")
    print("="*60)

    epsilons = [0.1, 0.2, 0.3, 0.5]
    epsilon_results = []

    for eps in epsilons:
        print(f"\n测试 ε = {eps}")
        patch, success = generate_adversarial_patch(
            model, test_image, target_class, patch_size=50,
            epsilon=eps, steps=500, lr=0.01
        )

        with torch.no_grad():
            adv_image = apply_patch_to_image(test_image, patch, 50)
            class_logits, _ = model(adv_image)
            confidence = torch.softmax(class_logits, dim=1)[0, target_class].item()

        epsilon_results.append({
            'epsilon': eps, 'success': success, 'confidence': confidence
        })
        print(f"  成功: {success}, 置信度: {confidence:.4f}")

    # 5. 多角度鲁棒性
    print("\n" + "="*60)
    print("步骤 5: 多角度鲁棒性测试")
    print("="*60)

    robust_patch = multi_angle_attack(
        model, test_image, target_class, patch_size=50, n_angles=8
    )

    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    angle_results = []

    for angle in angles:
        rotated_patch = transforms.functional.rotate(robust_patch, angle)
        adv_image = apply_patch_to_image(test_image, rotated_patch, 50)

        with torch.no_grad():
            class_logits, _ = model(adv_image)
            confidence = torch.softmax(class_logits, dim=1)[0, target_class].item()

        angle_results.append({'angle': angle, 'confidence': confidence})

    print("不同角度置信度:")
    for r in angle_results:
        print(f"  {r['angle']}°: {r['confidence']:.4f}")

    # 6. 可视化
    print("\n" + "="*60)
    print("步骤 6: 可视化")
    print("="*60)

    final_patch, _ = generate_adversarial_patch(
        model, test_image, target_class, patch_size=50,
        epsilon=0.3, steps=1000, lr=0.01
    )
    final_adv = apply_patch_to_image(test_image, final_patch, 50)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(test_image[0].permute(1, 2, 0).cpu().numpy())
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(final_patch[0].permute(1, 2, 0).cpu().detach().numpy())
    axes[0, 1].set_title('Adversarial Patch')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(final_adv[0].permute(1, 2, 0).cpu().detach().numpy())
    axes[0, 2].set_title('Adversarial Image')
    axes[0, 2].axis('off')

    x = [r['patch_size'] for r in size_results]
    y = [r['confidence'] for r in size_results]
    axes[1, 0].bar(x, y, color='skyblue')
    axes[1, 0].set_xlabel('Patch Size')
    axes[1, 0].set_ylabel('Confidence')
    axes[1, 0].set_title('Patch Size vs Confidence')

    x = [r['epsilon'] for r in epsilon_results]
    y = [r['confidence'] for r in epsilon_results]
    axes[1, 1].bar(x, y, color='lightgreen')
    axes[1, 1].set_xlabel('Epsilon')
    axes[1, 1].set_ylabel('Confidence')
    axes[1, 1].set_title('Epsilon vs Confidence')

    x = [r['angle'] for r in angle_results]
    y = [r['confidence'] for r in angle_results]
    axes[1, 2].plot(x, y, 'o-', color='coral')
    axes[1, 2].set_xlabel('Angle')
    axes[1, 2].set_ylabel('Confidence')
    axes[1, 2].set_title('Multi-Angle Robustness')
    axes[1, 2].grid(True)

    plt.suptitle('Faster R-CNN Physical Adversarial Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/physical_attack_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/physical_attack_visualization.png")

    # 7. 保存结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'size_results': size_results,
        'epsilon_results': epsilon_results,
        'angle_results': angle_results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\n不同贴纸大小:")
    for r in size_results:
        print(f"  {r['patch_size']}x{r['patch_size']}: 成功={r['success']}, 置信度={r['confidence']:.4f}")
    print("\n不同扰动预算:")
    for r in epsilon_results:
        print(f"  ε={r['epsilon']}: 成功={r['success']}, 置信度={r['confidence']:.4f}")

    return results


if __name__ == '__main__':
    run_experiment()
