#!/usr/bin/env python3
"""
FASM (Fast Adaptive Saliency Map) 稀疏对抗攻击实现
====================================================
论文: "Sparse Adversarial Perturbations via Fast Adaptive Saliency Maps" (2022)

核心思想:
    使用显著性图选择最有效的像素进行扰动
    生成稀疏的对抗样本（只修改少量像素）

与 FGSM/CW 的区别:
    - FGSM: 修改所有像素（L∞ 约束）
    - CW: 修改所有像素（L2 约束）
    - FASM: 只修改最有效的像素（L0 约束）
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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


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


def compute_saliency_map(model, image, target, method='gradient'):
    """
    计算显著性图

    显著性图表示每个像素对分类结果的影响程度

    参数:
        model: 目标模型
        image: 原始图像 (1, 1, 28, 28)
        target: 目标标签
        method: 计算方法 ('gradient', 'integrated_gradient', 'occlusion')

    返回:
        saliency_map: 显著性图 (1, 1, 28, 28)
    """
    device = next(model.parameters()).device
    image = image.to(device).detach().requires_grad_(True)

    if method == 'gradient':
        # 方法1: 梯度绝对值
        output = model(image)
        loss = output[0, target]
        loss.backward()
        saliency_map = torch.abs(image.grad)

    elif method == 'integrated_gradient':
        # 方法2: 积分梯度
        baseline = torch.zeros_like(image)
        n_steps = 50
        saliency_map = torch.zeros_like(image)

        for i in range(n_steps):
            alpha = i / n_steps
            interpolated = baseline + alpha * (image - baseline)
            interpolated = interpolated.detach().requires_grad_(True)

            output = model(interpolated)
            loss = output[0, target]
            loss.backward()

            saliency_map += torch.abs(interpolated.grad)

        saliency_map = saliency_map * (image - baseline) / n_steps

    elif method == 'occlusion':
        # 方法3: 遮挡敏感度
        saliency_map = torch.zeros_like(image)
        patch_size = 3
        stride = 1

        for i in range(0, image.shape[2] - patch_size + 1, stride):
            for j in range(0, image.shape[3] - patch_size + 1, stride):
                occluded = image.clone()
                occluded[:, :, i:i+patch_size, j:j+patch_size] = 0

                with torch.no_grad():
                    output = model(occluded)
                    original_output = model(image)

                # 计算置信度变化
                confidence_change = (
                    original_output[0, target] - output[0, target]
                ).abs().item()

                saliency_map[:, :, i:i+patch_size, j:j+patch_size] += confidence_change

    # 归一化
    saliency_map = saliency_map / (saliency_map.max() + 1e-10)

    return saliency_map


def fasm_attack(model, image, target, k_pixels=50, epsilon=0.5,
                method='gradient', targeted=False, target_class=None):
    """
    FASM 稀疏对抗攻击

    核心思想:
        1. 计算显著性图
        2. 选择最有效的 k 个像素
        3. 只修改这些像素

    参数:
        model: 目标模型
        image: 原始图像 (1, 1, 28, 28)
        target: 真实标签
        k_pixels: 要修改的像素数量
        epsilon: 每个像素的最大扰动
        method: 显著性图计算方法
        targeted: 是否为有目标攻击
        target_class: 目标类别

    返回:
        adv_image: 对抗图像
        perturbation: 扰动
        success: 是否攻击成功
        modified_pixels: 修改的像素数量
    """
    device = next(model.parameters()).device
    image = image.to(device).detach()

    # 计算显著性图
    if targeted:
        saliency = compute_saliency_map(model, image, target_class, method)
    else:
        saliency = compute_saliency_map(model, image, target, method)

    # 选择最有效的 k 个像素
    flat_saliency = saliency.view(-1)
    topk_indices = torch.topk(flat_saliency, k_pixels).indices

    # 生成扰动
    perturbation = torch.zeros_like(image)

    for idx in topk_indices:
        # 计算该像素应该扰动的方向
        pixel_grad = torch.zeros_like(image)
        pixel_grad.view(-1)[idx] = 1.0

        # 使用梯度方向确定扰动方向
        image_grad = compute_saliency_map(model, image, target, 'gradient')
        direction = torch.sign(image_grad.view(-1)[idx])

        # 应用扰动
        perturbation.view(-1)[idx] = epsilon * direction

    # 生成对抗样本
    adv_image = torch.clamp(image + perturbation, 0, 1)

    # 检查攻击是否成功
    with torch.no_grad():
        output = model(adv_image)
        pred = output.argmax(dim=1).item()

    if targeted:
        success = (pred == target_class)
    else:
        success = (pred != target)

    return adv_image, perturbation, success, k_pixels


def iterative_fasm_attack(model, image, target, k_pixels_per_step=10,
                          total_steps=10, epsilon=0.1, method='gradient'):
    """
    迭代 FASM 攻击

    每次选择 k 个像素进行扰动，迭代多次

    参数:
        model: 目标模型
        image: 原始图像
        target: 真实标签
        k_pixels_per_step: 每步修改的像素数
        total_steps: 总步数
        epsilon: 每步的扰动大小
        method: 显著性图计算方法

    返回:
        adv_image: 对抗图像
        perturbation: 累积扰动
        success: 是否攻击成功
        total_modified: 总共修改的像素数
    """
    device = next(model.parameters()).device
    adv_image = image.clone().to(device)
    total_perturbation = torch.zeros_like(image)
    modified_pixels = set()

    for step in range(total_steps):
        # 计算当前显著性图
        saliency = compute_saliency_map(model, adv_image, target, method)

        # 排除已修改的像素
        flat_saliency = saliency.view(-1)
        for idx in modified_pixels:
            flat_saliency[idx] = 0

        # 选择新的 k 个像素
        k = min(k_pixels_per_step, flat_saliency.numel() - len(modified_pixels))
        if k <= 0:
            break

        topk_indices = torch.topk(flat_saliency, k).indices

        # 计算扰动方向
        image_grad = compute_saliency_map(model, adv_image, target, 'gradient')

        # 应用扰动
        for idx in topk_indices:
            direction = torch.sign(image_grad.view(-1)[idx])
            total_perturbation.view(-1)[idx] += epsilon * direction
            modified_pixels.add(idx.item())

        # 更新对抗样本
        adv_image = torch.clamp(image + total_perturbation, 0, 1)

        # 检查攻击是否成功
        with torch.no_grad():
            output = model(adv_image)
            pred = output.argmax(dim=1).item()

        if pred != target:
            return adv_image, total_perturbation, True, len(modified_pixels)

    return adv_image, total_perturbation, False, len(modified_pixels)


def fgsm_attack(model, data, target, epsilon):
    """FGSM 攻击（用于对比）"""
    data.requires_grad = True
    output = model(data)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)
    model.zero_grad()
    loss.backward()

    perturbation = epsilon * data.grad.data.sign()
    perturbed_data = torch.clamp(data + perturbation, 0, 1)
    return perturbed_data, perturbation


def train_model(epochs=5, lr=0.001, batch_size=256):
    """训练 LeNet-5 模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    num_workers = min(8, os.cpu_count() or 1)

    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print("\n开始训练模型...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += output.argmax(1).eq(target).sum().item()
            total += target.size(0)

        train_acc = 100. * correct / total

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                correct += output.argmax(1).eq(target).sum().item()
                total += target.size(0)

        test_acc = 100. * correct / total
        print(f'Epoch {epoch+1}/{epochs}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%')

    return model


def run_experiment():
    """运行完整实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # 1. 训练模型
    print("\n" + "="*60)
    print("步骤 1: 训练 LeNet-5 模型")
    print("="*60)

    model = train_model(epochs=5)
    torch.save(model.state_dict(), 'results/lenet5_mnist.pth')

    # 2. 加载测试数据
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # 3. 测试 FASM 攻击
    print("\n" + "="*60)
    print("步骤 2: 测试 FASM 攻击")
    print("="*60)

    k_values = [10, 20, 50, 100, 200]
    fasm_results = []

    for k in k_values:
        print(f"\n测试 k = {k} 像素")

        success_count = 0
        total_pixels = 0
        num_samples = 30

        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            data, target = data.to(device), target.to(device)

            adv, pert, success, modified = fasm_attack(
                model, data, target.item(), k_pixels=k, epsilon=0.5
            )

            if success:
                success_count += 1
            total_pixels += modified

        success_rate = 100. * success_count / num_samples
        avg_pixels = total_pixels / num_samples

        fasm_results.append({
            'k_pixels': k,
            'success_rate': success_rate,
            'avg_modified_pixels': avg_pixels
        })
        print(f"  攻击成功率: {success_rate:.2f}%, 平均修改像素: {avg_pixels:.0f}")

    # 4. 测试迭代 FASM
    print("\n" + "="*60)
    print("步骤 3: 测试迭代 FASM 攻击")
    print("="*60)

    iterative_results = []
    steps_list = [1, 3, 5, 10]

    for steps in steps_list:
        print(f"\n测试 {steps} 步迭代")

        success_count = 0
        num_samples = 30

        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            data, target = data.to(device), target.to(device)

            adv, pert, success, modified = iterative_fasm_attack(
                model, data, target.item(),
                k_pixels_per_step=20, total_steps=steps, epsilon=0.1
            )

            if success:
                success_count += 1

        success_rate = 100. * success_count / num_samples
        iterative_results.append({
            'steps': steps,
            'success_rate': success_rate
        })
        print(f"  攻击成功率: {success_rate:.2f}%")

    # 5. 对比 FASM 和 FGSM
    print("\n" + "="*60)
    print("步骤 4: 对比 FASM 和 FGSM")
    print("="*60)

    # FGSM 测试
    fgsm_results = []
    epsilons = [0.1, 0.2, 0.3]

    for eps in epsilons:
        print(f"\n测试 FGSM ε = {eps}")

        success_count = 0
        num_samples = 30

        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            data, target = data.to(device), target.to(device)
            adv, pert = fgsm_attack(model, data, target, eps)

            with torch.no_grad():
                pred = model(adv).argmax(dim=1)

            if pred.item() != target.item():
                success_count += 1

        success_rate = 100. * success_count / num_samples
        fgsm_results.append({
            'epsilon': eps,
            'success_rate': success_rate
        })
        print(f"  攻击成功率: {success_rate:.2f}%")

    # 6. 可视化
    print("\n" + "="*60)
    print("步骤 5: 生成可视化结果")
    print("="*60)

    # 选择一个样本
    sample_image = None
    sample_label = None
    for data, target in test_loader:
        sample_image = data.to(device)
        sample_label = target.to(device)
        break

    # FASM 攻击
    fasm_adv, fasm_pert, fasm_success, fasm_pixels = fasm_attack(
        model, sample_image, sample_label.item(), k_pixels=100, epsilon=0.5
    )

    # 迭代 FASM 攻击
    iter_adv, iter_pert, iter_success, iter_pixels = iterative_fasm_attack(
        model, sample_image, sample_label.item(),
        k_pixels_per_step=20, total_steps=5, epsilon=0.1
    )

    # FGSM 攻击
    fgsm_adv, fgsm_pert = fgsm_attack(model, sample_image.clone(), sample_label, 0.2)

    # 计算显著性图
    saliency = compute_saliency_map(model, sample_image, sample_label.item(), 'gradient')

    # 可视化
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # 原始图像
    axes[0, 0].imshow(sample_image.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 0].set_title(f'Original (Label: {sample_label.item()})')
    axes[0, 0].axis('off')

    # 显著性图
    axes[0, 1].imshow(saliency.squeeze().cpu().numpy(), cmap='hot')
    axes[0, 1].set_title('Saliency Map')
    axes[0, 1].axis('off')

    # FASM 对抗样本
    with torch.no_grad():
        fasm_pred = model(fasm_adv).argmax(dim=1).item()
    axes[0, 2].imshow(fasm_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 2].set_title(f'FASM (Pred: {fasm_pred})\n{k} pixels')
    axes[0, 2].axis('off')

    # FASM 扰动
    axes[0, 3].imshow(fasm_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[0, 3].set_title('FASM Perturbation')
    axes[0, 3].axis('off')

    # 迭代 FASM
    with torch.no_grad():
        iter_pred = model(iter_adv).argmax(dim=1).item()
    axes[1, 0].imshow(iter_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[1, 0].set_title(f'Iterative FASM\n(Pred: {iter_pred})')
    axes[1, 0].axis('off')

    # 迭代 FASM 扰动
    axes[1, 1].imshow(iter_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[1, 1].set_title('Iterative FASM Perturbation')
    axes[1, 1].axis('off')

    # FGSM 对抗样本
    with torch.no_grad():
        fgsm_pred = model(fgsm_adv).argmax(dim=1).item()
        axes[1, 2].imshow(fgsm_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[1, 2].set_title(f'FGSM ε=0.2\n(Pred: {fgsm_pred})')
    axes[1, 2].axis('off')

    # FGSM 扰动
    with torch.no_grad():
        axes[1, 3].imshow(fgsm_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[1, 3].set_title('FGSM Perturbation')
    axes[1, 3].axis('off')

    plt.suptitle('FASM vs FGSM Attack Comparison', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/fasm_comparison.png', dpi=150, bbox_inches='tight')
    print("已保存: results/fasm_comparison.png")

    # 7. 保存实验结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'fasm_results': fasm_results,
        'iterative_results': iterative_results,
        'fgsm_results': fgsm_results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 打印总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\nFASM 攻击结果:")
    for r in fasm_results:
        print(f"  k={r['k_pixels']}: 成功率={r['success_rate']:.2f}%, 修改像素={r['avg_modified_pixels']:.0f}")
    print("\n迭代 FASM 结果:")
    for r in iterative_results:
        print(f"  {r['steps']}步: 成功率={r['success_rate']:.2f}%")
    print("\nFGSM 结果:")
    for r in fgsm_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
