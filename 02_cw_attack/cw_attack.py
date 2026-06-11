#!/usr/bin/env python3
"""
CW (Carlini & Wagner) L2 攻击实现
====================================
论文: "Towards Evaluating the Robustness of Neural Networks" (2017)
作者: Nicholas Carlini, David Wagner

核心思想:
    最小化扰动 ||δ||₂，同时确保分类错误
    min ||δ||₂ + c · f(x + δ)
    其中 f 是一个目标函数，使得分类错误时 f < 0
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
        x = x.view(x.size(0), 16 * 4 * 4)  # 16 channels * 4x4 spatial
        x = self.classifier(x)
        return x


def cw_l2_attack(model, image, target, targeted=False, c=1.0, kappa=0,
                 steps=1000, lr=0.01, binary_search_steps=9, verbose=False):
    """
    CW L2 攻击实现

    核心优化问题:
        min ||δ||₂² + c · f(x + δ)
        其中 f(x') 是一个目标函数:
            - 无目标攻击: f(x') = max(Z(x')_y - max_{i≠y} Z(x')_i, -κ)
            - 有目标攻击: f(x') = max(max_{i≠t} Z(x')_i - Z(x')_t, -κ)

    变量替换技巧:
        为了避免在 [0,1] 范围内做约束优化，使用变量替换:
        x_adv = (tanh(w) + 1) / 2
        这样无论 w 取什么值，x_adv 始终在 [0,1] 范围内

    参数:
        model: 目标模型
        image: 原始图像 (1, 1, 28, 28) 或 (1, 28, 28)
        target: 目标标签
        targeted: 是否为有目标攻击
        c: 平衡扰动大小和攻击成功的常数，c 越大越重视攻击成功
        kappa: 置信度参数，控制攻击的"确信"程度
        steps: 优化步数
        lr: 学习率
        binary_search_steps: 二分搜索步数（用于寻找最优c）
        verbose: 是否打印详细信息

    返回:
        best_adv: 最佳对抗样本 (1, 1, 28, 28)
        best_perturbation: 最佳扰动 (1, 1, 28, 28)
        success: 是否攻击成功
    """
    device = next(model.parameters()).device

    # 确保 image 是 4D (batch, channel, height, width)
    if image.dim() == 3:
        image = image.unsqueeze(0)  # (1, 28, 28) -> (1, 1, 28, 28)
    image = image.to(device)
    target = torch.tensor([target], dtype=torch.long).to(device)

    # 变量替换: 用 w 表示，使得 x_adv = (tanh(w) + 1) / 2 始终在 [0,1] 范围内
    # 初始化 w 为原始图像的反 tanh 变换
    # 注意: atanh 的定义域是 (-1, 1)，需要将 [0,1] 映射到 (-1,1)
    # image * 2 - 1 将 [0,1] 映射到 [-1,1]，再乘以 0.9999 避免边界
    image_tanh = (image * 2 - 1) * 0.9999  # 映射到 (-0.9999, 0.9999)
    w = torch.atanh(image_tanh).detach().requires_grad_(True)

    optimizer = optim.Adam([w], lr=lr)

    best_adv = image.clone()
    best_l2 = float('inf')
    success = False

    for step in range(steps):
        # 从 w 计算对抗样本
        # tanh 将 w 映射到 (-1, 1)，加 1 除以 2 映射到 (0, 1)
        x_adv = (torch.tanh(w) + 1) / 2

        # 计算 L2 距离（平方）
        l2_dist = torch.norm((x_adv - image).view(-1), p=2)

        # 前向传播
        output = model(x_adv)

        # 计算目标函数 f(x')
        # 获取真实类别的 logit
        real_logit = output[0, target.item()]

        if targeted:
            # 有目标攻击: 让目标类的 logit 最大
            # f(x') = max(max_{i≠t} Z(x')_i - Z(x')_t, -κ)
            # 即：让其他类的最大 logit 减去目标类 logit，越小越好
            other_logits = torch.cat([output[0, :target.item()], output[0, target.item()+1:]])
            other_max = other_logits.max()
            f = torch.clamp(other_max - real_logit, min=-kappa)
        else:
            # 无目标攻击: 让真实类的 logit 不是最大
            # f(x') = max(Z(x')_y - max_{i≠y} Z(x')_i, -κ)
            # 即：让真实类 logit 减去其他类的最大 logit，越小越好
            other_logits = torch.cat([output[0, :target.item()], output[0, target.item()+1:]])
            other_max = other_logits.max()
            f = torch.clamp(real_logit - other_max, min=-kappa)

        # 总损失 = L2 距离² + c * f(x')
        # 注意: 原论文使用 L2²，这里使用 L2
        loss = l2_dist + c * f

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 检查攻击是否成功
        pred = output.argmax(dim=1).item()
        if targeted:
            is_success = (pred == target.item())
        else:
            is_success = (pred != target.item())

        # 更新最佳结果
        if is_success and l2_dist.item() < best_l2:
            best_l2 = l2_dist.item()
            best_adv = x_adv.detach().clone()
            success = True

            if verbose and step % 100 == 0:
                print(f"Step {step}: Success! L2={best_l2:.4f}, Pred={pred}, True={target.item()}")

        elif verbose and step % 200 == 0:
            print(f"Step {step}: L2={l2_dist.item():.4f}, Pred={pred}, True={target.item()}, f={f.item():.4f}")

    return best_adv, best_adv - image, success


def fgsm_attack(model, data, target, epsilon, targeted=False):
    """FGSM 攻击（用于对比）"""
    data.requires_grad = True
    output = model(data)
    criterion = nn.CrossEntropyLoss()

    if targeted:
        loss = -criterion(output, target)
    else:
        loss = criterion(output, target)

    model.zero_grad()
    loss.backward()

    perturbation = epsilon * data.grad.data.sign()
    perturbed_data = data + perturbation
    perturbed_data = torch.clamp(perturbed_data, 0, 1)

    return perturbed_data, perturbation


def train_model(epochs=5, lr=0.001, batch_size=256):
    """训练 LeNet-5 模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 获取CPU核心数，用于多进程数据加载
    num_workers = min(8, os.cpu_count() or 1)
    print(f"数据加载workers: {num_workers}")

    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    # 加载 MNIST 数据集
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    # 使用多进程数据加载和pin_memory加速GPU传输
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )

    # 初始化模型
    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 训练记录
    train_losses = []
    train_accs = []
    test_accs = []

    print("\n开始训练模型...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # 测试
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        test_acc = 100. * correct / total
        test_accs.append(test_acc)

        print(f'Epoch {epoch+1}/{epochs}: '
              f'Loss={train_loss:.4f}, '
              f'Train Acc={train_acc:.2f}%, '
              f'Test Acc={test_acc:.2f}%')

    return model, train_losses, train_accs, test_accs


def evaluate_attack(model, test_loader, attack_fn, attack_params, targeted=False, target_class=3, num_samples=100):
    """
    评估攻击效果

    参数:
        model: 目标模型
        test_loader: 测试数据加载器
        attack_fn: 攻击函数
        attack_params: 攻击参数
        targeted: 是否为有目标攻击
        target_class: 目标类别（有目标攻击时使用）
        num_samples: 评估样本数量

    返回:
        accuracy: 攻击成功率（%）
        avg_perturbation: 平均扰动范数
    """
    device = next(model.parameters()).device
    model.eval()

    correct = 0
    total = 0
    perturbation_norms = []

    for i, (data, target) in enumerate(test_loader):
        if total >= num_samples:
            break

        data, target = data.to(device), target.to(device)

        for j in range(data.size(0)):
            if total >= num_samples:
                break

            x = data[j:j+1]
            y = target[j:j+1]

            # 生成对抗样本
            if attack_fn == cw_l2_attack:
                adv_x, pert, success = attack_fn(
                    model, x, target_class if targeted else y.item(),
                    targeted=targeted, **attack_params
                )
            else:
                adv_x, pert = attack_fn(model, x, y, **attack_params)
                success = None

            # 检查预测
            with torch.no_grad():
                pred = model(adv_x).argmax(dim=1)

            if targeted:
                if pred.item() == target_class:
                    correct += 1
            else:
                if pred.item() != y.item():
                    correct += 1

            # 计算扰动范数
            pert_norm = torch.norm(pert.view(-1), p=2).item()
            perturbation_norms.append(pert_norm)

            total += 1

    accuracy = 100. * correct / total
    avg_perturbation = np.mean(perturbation_norms) if perturbation_norms else 0

    return accuracy, avg_perturbation


def run_experiment():
    """运行完整实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 1. 训练模型
    print("\n" + "="*60)
    print("步骤 1: 训练 LeNet-5 模型")
    print("="*60)

    model, train_losses, train_accs, test_accs = train_model(epochs=5)

    # 保存模型
    os.makedirs('results', exist_ok=True)
    torch.save(model.state_dict(), 'results/lenet5_mnist.pth')

    # 2. 加载测试数据
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    num_workers = min(8, os.cpu_count() or 1)
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # 3. 测试不同 c 值的 CW 攻击
    print("\n" + "="*60)
    print("步骤 2: 测试 CW L2 攻击（不同 c 值）")
    print("="*60)

    c_values = [1.0, 10.0, 100.0, 1000.0]
    cw_results = []

    for c in c_values:
        print(f"\n测试 c = {c}")
        attack_params = {'c': c, 'steps': 2000, 'lr': 0.01}
        success_rate, avg_l2 = evaluate_attack(
            model, test_loader, cw_l2_attack, attack_params,
            targeted=False, num_samples=50
        )
        cw_results.append({
            'c': c,
            'success_rate': success_rate,
            'avg_l2': avg_l2
        })
        print(f"  攻击成功率: {success_rate:.2f}%, 平均 L2 距离: {avg_l2:.4f}")

    # 4. 对比 CW 和 FGSM
    print("\n" + "="*60)
    print("步骤 3: 对比 CW 和 FGSM 攻击")
    print("="*60)

    # FGSM 不同 epsilon
    epsilons = [0.1, 0.2, 0.3]
    fgsm_results = []

    for eps in epsilons:
        print(f"\n测试 FGSM ε = {eps}")
        attack_params = {'epsilon': eps}
        success_rate, avg_linf = evaluate_attack(
            model, test_loader, fgsm_attack, attack_params,
            targeted=False, num_samples=50
        )
        fgsm_results.append({
            'epsilon': eps,
            'success_rate': success_rate,
            'avg_linf': avg_linf
        })
        print(f"  攻击成功率: {success_rate:.2f}%, 平均 L∞ 距离: {avg_linf:.4f}")

    # 5. 生成可视化样本
    print("\n" + "="*60)
    print("步骤 4: 生成可视化样本")
    print("="*60)

    # 选择一个样本进行可视化
    sample_image = None
    sample_label = None
    for data, target in test_loader:
        sample_image = data.to(device)
        sample_label = target.to(device)
        break

    # CW 攻击
    cw_adv, cw_pert, cw_success = cw_l2_attack(
        model, sample_image, sample_label.item(),
        c=100.0, steps=2000, lr=0.01, verbose=True
    )

    # FGSM 攻击
    fgsm_adv, fgsm_pert = fgsm_attack(model, sample_image.clone(), sample_label, epsilon=0.2)

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # 原始图像
    axes[0, 0].imshow(sample_image.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 0].set_title(f'Original (Label: {sample_label})')
    axes[0, 0].axis('off')

    # CW 对抗样本
    with torch.no_grad():
        cw_pred = model(cw_adv).argmax(dim=1).item()
    axes[0, 1].imshow(cw_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 1].set_title(f'CW L2 (Pred: {cw_pred})')
    axes[0, 1].axis('off')

    # CW 扰动
    axes[0, 2].imshow(cw_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[0, 2].set_title('CW Perturbation (x10)')
    axes[0, 2].axis('off')

    # FGSM 对抗样本
    with torch.no_grad():
        fgsm_pred = model(fgsm_adv).argmax(dim=1).item()
        axes[1, 1].imshow(fgsm_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[1, 1].set_title(f'FGSM ε=0.2 (Pred: {fgsm_pred})')
    axes[1, 1].axis('off')

    # FGSM 扰动
    with torch.no_grad():
        axes[1, 2].imshow(fgsm_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[1, 2].set_title('FGSM Perturbation (x10)')
    axes[1, 2].axis('off')

    # 空白
    axes[1, 0].axis('off')

    plt.suptitle('CW vs FGSM Attack Comparison', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/cw_vs_fgsm.png', dpi=150, bbox_inches='tight')
    print("已保存: results/cw_vs_fgsm.png")

    # 6. 训练曲线图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, 'b-o', label='Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(train_accs, 'b-o', label='Train Accuracy')
    ax2.plot(test_accs, 'r-s', label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training & Test Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('results/training_curve.png', dpi=150)
    print("已保存: results/training_curve.png")

    # 7. 保存实验结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'cw_attack_results': cw_results,
        'fgsm_attack_results': fgsm_results,
        'final_test_acc': test_accs[-1]
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 打印总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n模型最终测试准确率: {test_accs[-1]:.2f}%")
    print("\nCW L2 攻击结果:")
    for r in cw_results:
        print(f"  c={r['c']}: 成功率={r['success_rate']:.2f}%, 平均L2={r['avg_l2']:.4f}")
    print("\nFGSM 攻击结果:")
    for r in fgsm_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%, 平均L∞={r['avg_linf']:.4f}")

    return results


if __name__ == '__main__':
    run_experiment()
