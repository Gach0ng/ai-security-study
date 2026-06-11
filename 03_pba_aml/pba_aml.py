#!/usr/bin/env python3
"""
PBA-AML (Population-Based Attack for Adversarial Machine Learning) 实现
=========================================================================
论文: "Black-box Adversarial Attacks with Limited Queries and Information" (2018)
作者: Andrew Ilyas, Logan Engstrom, Anish Athalye, Jessy Lin

核心思想:
    使用自然演化策略 (NES) 估计梯度，然后用梯度上升进行攻击
    适用于只能查询模型输出的黑盒场景

与白盒攻击的区别:
    - 白盒 (FGSM, CW): 可以访问模型内部参数和梯度
    - 黑盒 (PBA-AML): 只能查询模型输入输出，不知道内部结构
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
import time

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


class BlackBoxModel:
    """
    黑盒模型封装器
    只允许查询模型输入输出，不允许访问内部梯度
    """
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.query_count = 0  # 记录查询次数

    def predict(self, x):
        """
        查询模型预测（只返回类别）
        """
        self.query_count += x.shape[0]
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
            return output.argmax(dim=1)

    def predict_proba(self, x):
        """
        查询模型预测概率（返回 softmax 后的概率）
        """
        self.query_count += x.shape[0]
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
            return torch.softmax(output, dim=1)

    def get_query_count(self):
        """获取总查询次数"""
        return self.query_count

    def reset_query_count(self):
        """重置查询次数"""
        self.query_count = 0


def nes_gradient_estimation(black_box, x, y, sigma=0.001, n_samples=50, targeted=False, target_class=None):
    """
    自然演化策略 (NES) 梯度估计

    核心思想:
        通过在随机方向上扰动输入，观察损失函数的变化，估计梯度方向

    数学原理:
        ∇L(x) ≈ (1/σ²) * Σ [L(x + σ·ε_i) · ε_i]

        其中 ε_i ~ N(0, I) 是标准正态分布的随机噪声

    参数:
        black_box: 黑盒模型
        x: 原始输入 (1, 1, 28, 28)
        y: 真实标签
        sigma: 扰动幅度
        n_samples: 采样数量（越大估计越准，但查询次数越多）
        targeted: 是否为有目标攻击
        target_class: 目标类别

    返回:
        estimated_gradient: 估计的梯度
        query_count: 本次查询次数
    """
    device = x.device
    x = x.clone().detach().requires_grad_(False)

    # 初始化梯度估计
    grad_estimate = torch.zeros_like(x)
    query_count = 0

    for i in range(n_samples):
        # 1. 生成随机扰动（标准正态分布）
        epsilon = torch.randn_like(x)

        # 2. 在正负方向上扰动
        x_plus = x + sigma * epsilon
        x_minus = x - sigma * epsilon

        # 3. 查询模型获取损失
        # 无目标攻击: 使用真实类别的损失
        # 有目标攻击: 使用目标类别的损失
        with torch.no_grad():
            # 查询正方向
            prob_plus = black_box.predict_proba(x_plus)
            # 查询负方向
            prob_minus = black_box.predict_proba(x_minus)

        query_count += 2

        # 4. 计算损失差
        if targeted:
            # 有目标攻击: 最小化目标类的负对数似然
            loss_plus = -torch.log(prob_plus[0, target_class] + 1e-10)
            loss_minus = -torch.log(prob_minus[0, target_class] + 1e-10)
        else:
            # 无目标攻击: 最大化真实类的负对数似然
            loss_plus = -torch.log(prob_plus[0, y] + 1e-10)
            loss_minus = -torch.log(prob_minus[0, y] + 1e-10)

        # 5. 累加梯度估计
        # ∇L ≈ (loss_plus - loss_minus) / (2σ) * ε
        grad_estimate += (loss_plus - loss_minus) / (2 * sigma) * epsilon

    # 6. 平均梯度估计
    grad_estimate = grad_estimate / n_samples

    return grad_estimate, query_count


def pba_aml_attack(black_box, image, target, epsilon=0.3, sigma=0.001,
                   n_samples=50, max_queries=10000, targeted=False, target_class=None,
                   step_size=0.01, verbose=False):
    """
    PBA-AML 黑盒攻击

    算法流程:
        1. 使用 NES 估计当前点的梯度
        2. 沿梯度方向更新对抗样本
        3. 投影到 ε-球内（L∞ 约束）
        4. 重复直到攻击成功或达到最大查询次数

    参数:
        black_box: 黑盒模型
        image: 原始图像 (1, 1, 28, 28)
        target: 真实标签
        epsilon: 扰动预算（L∞ 约束）
        sigma: NES 的扰动幅度
        n_samples: NES 采样数量
        max_queries: 最大查询次数
        targeted: 是否为有目标攻击
        target_class: 目标类别
        step_size: 每步更新的步长
        verbose: 是否打印详细信息

    返回:
        best_adv: 最佳对抗样本
        best_perturbation: 最佳扰动
        success: 是否攻击成功
        query_count: 总查询次数
    """
    device = image.device
    x = image.clone().detach()

    # 初始化对抗样本
    x_adv = x.clone()
    best_adv = x.clone()
    best_loss = float('inf')
    success = False
    total_queries = 0

    # 初始损失
    with torch.no_grad():
        init_prob = black_box.predict_proba(x)
        if targeted:
            init_loss = -torch.log(init_prob[0, target_class] + 1e-10).item()
        else:
            init_loss = -torch.log(init_prob[0, target] + 1e-10).item()
    total_queries += 1

    for step in range(max_queries // (n_samples * 2)):
        # 1. NES 梯度估计
        grad, queries = nes_gradient_estimation(
            black_box, x_adv, target, sigma=sigma, n_samples=n_samples,
            targeted=targeted, target_class=target_class
        )
        total_queries += queries

        # 2. 梯度上升更新（最大化损失）
        # 无目标攻击: 最大化真实类的损失
        # 有目标攻击: 最小化目标类的损失（即梯度下降）
        if targeted:
            x_adv = x_adv - step_size * grad.sign()
        else:
            x_adv = x_adv + step_size * grad.sign()

        # 3. 投影到 ε-球内
        perturbation = torch.clamp(x_adv - x, -epsilon, epsilon)
        x_adv = torch.clamp(x + perturbation, 0, 1)

        # 4. 检查攻击是否成功
        with torch.no_grad():
            pred = black_box.predict(x_adv)
            prob = black_box.predict_proba(x_adv)
        total_queries += 1

        if targeted:
            is_success = (pred.item() == target_class)
            current_loss = -torch.log(prob[0, target_class] + 1e-10).item()
        else:
            is_success = (pred.item() != target)
            current_loss = -torch.log(prob[0, target] + 1e-10).item()

        # 5. 更新最佳结果
        if is_success and current_loss < best_loss:
            best_loss = current_loss
            best_adv = x_adv.clone()
            success = True

        if verbose and step % 10 == 0:
            print(f"Step {step}: Query={total_queries}, Pred={pred.item()}, "
                  f"True={target}, Success={is_success}, Loss={current_loss:.4f}")

        # 提前终止
        if total_queries >= max_queries:
            break

    return best_adv, best_adv - image, success, total_queries


def fgsm_attack(model, data, target, epsilon, targeted=False):
    """FGSM 攻击（白盒，用于对比）"""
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

    num_workers = min(8, os.cpu_count() or 1)
    print(f"数据加载workers: {num_workers}")

    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )

    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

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


def run_experiment():
    """运行完整实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 1. 训练模型
    print("\n" + "="*60)
    print("步骤 1: 训练 LeNet-5 模型")
    print("="*60)

    model, train_losses, train_accs, test_accs = train_model(epochs=5)

    os.makedirs('results', exist_ok=True)
    torch.save(model.state_dict(), 'results/lenet5_mnist.pth')

    # 2. 创建黑盒模型
    black_box = BlackBoxModel(model, device)

    # 3. 加载测试数据
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # 4. 测试 PBA-AML 攻击（不同参数）
    print("\n" + "="*60)
    print("步骤 2: 测试 PBA-AML 攻击")
    print("="*60)

    # 测试不同 epsilon
    epsilons = [0.1, 0.2, 0.3]
    pba_results = []

    for eps in epsilons:
        print(f"\n测试 ε = {eps}")
        black_box.reset_query_count()

        success_count = 0
        total_queries = 0
        num_samples = 20  # 测试样本数量（黑盒攻击较慢，减少样本）

        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            data, target = data.to(device), target.to(device)

            adv_x, pert, success, queries = pba_aml_attack(
                black_box, data, target.item(),
                epsilon=eps, sigma=0.001, n_samples=20,
                max_queries=5000, step_size=0.01
            )

            if success:
                success_count += 1
            total_queries += queries

        success_rate = 100. * success_count / num_samples
        avg_queries = total_queries / num_samples

        pba_results.append({
            'epsilon': eps,
            'success_rate': success_rate,
            'avg_queries': avg_queries
        })
        print(f"  攻击成功率: {success_rate:.2f}%, 平均查询次数: {avg_queries:.0f}")

    # 5. 对比 PBA-AML 和 FGSM
    print("\n" + "="*60)
    print("步骤 3: 对比 PBA-AML 和 FGSM 攻击")
    print("="*60)

    # FGSM 测试
    fgsm_results = []
    for eps in epsilons:
        print(f"\n测试 FGSM ε = {eps}")

        success_count = 0
        perturbation_norms = []
        num_samples = 20

        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            data, target = data.to(device), target.to(device)

            adv_x, pert = fgsm_attack(model, data, target, epsilon=eps)

            with torch.no_grad():
                pred = model(adv_x).argmax(dim=1)

            if pred.item() != target.item():
                success_count += 1

            pert_norm = torch.norm(pert.view(-1), p=float('inf')).item()
            perturbation_norms.append(pert_norm)

        success_rate = 100. * success_count / num_samples
        avg_perturbation = np.mean(perturbation_norms)

        fgsm_results.append({
            'epsilon': eps,
            'success_rate': success_rate,
            'avg_perturbation': avg_perturbation
        })
        print(f"  攻击成功率: {success_rate:.2f}%, 平均 L∞ 扰动: {avg_perturbation:.4f}")

    # 6. 生成可视化样本
    print("\n" + "="*60)
    print("步骤 4: 生成可视化样本")
    print("="*60)

    # 选择一个样本
    sample_image = None
    sample_label = None
    for data, target in test_loader:
        sample_image = data.to(device)
        sample_label = target.to(device)
        break

    # PBA-AML 攻击
    black_box.reset_query_count()
    pba_adv, pba_pert, pba_success, pba_queries = pba_aml_attack(
        black_box, sample_image, sample_label.item(),
        epsilon=0.3, sigma=0.001, n_samples=50,
        max_queries=10000, step_size=0.01, verbose=True
    )

    # FGSM 攻击
    fgsm_adv, fgsm_pert = fgsm_attack(model, sample_image.clone(), sample_label, epsilon=0.3)

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # 原始图像
    axes[0, 0].imshow(sample_image.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 0].set_title(f'Original (Label: {sample_label.item()})')
    axes[0, 0].axis('off')

    # PBA-AML 对抗样本
    with torch.no_grad():
        pba_pred = model(pba_adv).argmax(dim=1).item()
    axes[0, 1].imshow(pba_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 1].set_title(f'PBA-AML (Pred: {pba_pred})\nQueries: {pba_queries}')
    axes[0, 1].axis('off')

    # PBA-AML 扰动
    with torch.no_grad():
        axes[0, 2].imshow(pba_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[0, 2].set_title('PBA-AML Perturbation (x10)')
    axes[0, 2].axis('off')

    # FGSM 对抗样本
    with torch.no_grad():
        fgsm_pred = model(fgsm_adv).argmax(dim=1).item()
        axes[1, 1].imshow(fgsm_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[1, 1].set_title(f'FGSM ε=0.3 (Pred: {fgsm_pred})')
    axes[1, 1].axis('off')

    # FGSM 扰动
    with torch.no_grad():
        axes[1, 2].imshow(fgsm_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[1, 2].set_title('FGSM Perturbation (x10)')
    axes[1, 2].axis('off')

    # 空白
    axes[1, 0].axis('off')

    plt.suptitle('PBA-AML vs FGSM Attack Comparison', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/pba_vs_fgsm.png', dpi=150, bbox_inches='tight')
    print("已保存: results/pba_vs_fgsm.png")

    # 7. 训练曲线图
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

    # 8. 保存实验结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'pba_aml_results': pba_results,
        'fgsm_attack_results': fgsm_results,
        'final_test_acc': test_accs[-1]
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 9. 打印总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print(f"\n模型最终测试准确率: {test_accs[-1]:.2f}%")
    print("\nPBA-AML 黑盒攻击结果:")
    for r in pba_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%, 平均查询={r['avg_queries']:.0f}")
    print("\nFGSM 白盒攻击结果:")
    for r in fgsm_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
