#!/usr/bin/env python3
"""
ZOO (Zeroth Order Optimization) 攻击实现
==========================================
论文: "ZOO: Zeroth Order Optimization Based Black-Box Attacks to Deep Neural Networks" (2017)
作者: Pin-Yu Chen, Huan Zhang, Yash Sharma, Jinfeng Yi, Cho-Jui Hsieh

核心思想:
    使用零阶优化方法估计梯度，进行黑盒攻击
    与 PBA-AML 类似，但使用更高效的梯度估计方法

与 PBA-AML 的区别:
    - PBA-AML: 使用自然演化策略 (NES)，采样多个随机方向
    - ZOO: 使用坐标下降法，每次只估计一个维度的梯度
    - ZOO 更高效：查询次数 = 2 * 维度（而不是 2 * n_samples * 步数）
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
    """黑盒模型封装器"""
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.query_count = 0

    def predict(self, x):
        self.query_count += x.shape[0]
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
            return output.argmax(dim=1)

    def predict_proba(self, x):
        self.query_count += x.shape[0]
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
            return torch.softmax(output, dim=1)

    def get_query_count(self):
        return self.query_count

    def reset_query_count(self):
        self.query_count = 0


def zoo_coordinate_gradient(black_box, x, y, coord_idx, h=0.0001, targeted=False, target_class=None):
    """
    ZOO 坐标梯度估计

    核心思想:
        每次只估计一个维度（像素）的梯度
        使用有限差分: ∂L/∂x_i ≈ [L(x + h·e_i) - L(x - h·e_i)] / (2h)

    参数:
        black_box: 黑盒模型
        x: 原始输入 (1, 1, 28, 28)
        y: 真实标签
        coord_idx: 要估计的坐标索引 (flattened)
        h: 有限差分步长
        targeted: 是否为有目标攻击
        target_class: 目标类别

    返回:
        grad: 该坐标的梯度估计
        query_count: 查询次数
    """
    device = x.device
    x_flat = x.view(-1)
    n_dims = x_flat.shape[0]

    # 创建单位向量
    e = torch.zeros(n_dims, device=device)
    e[coord_idx] = 1.0
    e = e.view(x.shape)

    # 正方向扰动
    x_plus = x + h * e
    x_plus = torch.clamp(x_plus, 0, 1)

    # 负方向扰动
    x_minus = x - h * e
    x_minus = torch.clamp(x_minus, 0, 1)

    # 查询模型
    with torch.no_grad():
        prob_plus = black_box.predict_proba(x_plus)
        prob_minus = black_box.predict_proba(x_minus)

    # 计算损失
    if targeted:
        loss_plus = -torch.log(prob_plus[0, target_class] + 1e-10)
        loss_minus = -torch.log(prob_minus[0, target_class] + 1e-10)
    else:
        loss_plus = -torch.log(prob_plus[0, y] + 1e-10)
        loss_minus = -torch.log(prob_minus[0, y] + 1e-10)

    # 有限差分梯度估计
    grad = (loss_plus - loss_minus) / (2 * h)

    return grad, 2  # 2 次查询


def zoo_attack(black_box, image, target, epsilon=0.3, h=0.0001,
               max_queries=10000, learning_rate=0.1, targeted=False, target_class=None,
               use_coord_sampling=True, batch_size=100, verbose=False):
    """
    ZOO 黑盒攻击

    算法流程:
        1. 随机选择一批坐标（像素）
        2. 使用有限差分估计这些坐标的梯度
        3. 批量更新这些坐标的值
        4. 投影到 ε-球内
        5. 重复直到攻击成功或达到最大查询次数

    参数:
        black_box: 黑盒模型
        image: 原始图像 (1, 1, 28, 28)
        target: 真实标签
        epsilon: 扰动预算（L∞ 约束）
        h: 有限差分步长
        max_queries: 最大查询次数
        learning_rate: 学习率
        targeted: 是否为有目标攻击
        target_class: 目标类别
        use_coord_sampling: 是否使用坐标采样
        batch_size: 每次更新的坐标数量
        verbose: 是否打印详细信息

    返回:
        best_adv: 最佳对抗样本
        best_perturbation: 最佳扰动
        success: 是否攻击成功
        query_count: 总查询次数
    """
    device = image.device
    x = image.clone().detach()
    x_adv = x.clone()
    best_adv = x.clone()
    best_loss = float('inf')
    success = False
    total_queries = 0

    # 获取图像维度
    n_dims = x.numel()

    # 初始损失
    with torch.no_grad():
        init_prob = black_box.predict_proba(x)
        if targeted:
            init_loss = -torch.log(init_prob[0, target_class] + 1e-10).item()
        else:
            init_loss = -torch.log(init_prob[0, target] + 1e-10).item()
    total_queries += 1

    for step in range(max_queries // (batch_size * 2)):
        # 1. 随机选择一批坐标
        if use_coord_sampling:
            coord_indices = torch.randperm(n_dims)[:batch_size].tolist()
        else:
            start_idx = (step * batch_size) % n_dims
            coord_indices = [(start_idx + i) % n_dims for i in range(batch_size)]

        # 2. 批量估计梯度
        grad = torch.zeros_like(x_adv)
        for coord_idx in coord_indices:
            g, queries = zoo_coordinate_gradient(
                black_box, x_adv, target, coord_idx, h=h,
                targeted=targeted, target_class=target_class
            )
            grad.view(-1)[coord_idx] = g
            total_queries += queries

        # 3. 批量更新
        if targeted:
            x_adv = x_adv - learning_rate * grad.sign()
        else:
            x_adv = x_adv + learning_rate * grad.sign()

        # 4. 投影到 ε-球内
        perturbation = torch.clamp(x_adv - x, -epsilon, epsilon)
        x_adv = torch.clamp(x + perturbation, 0, 1)

        # 5. 检查攻击是否成功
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

        # 6. 更新最佳结果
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

    # 4. 测试 ZOO 攻击（不同参数）
    print("\n" + "="*60)
    print("步骤 2: 测试 ZOO 攻击")
    print("="*60)

    # 测试不同 epsilon
    epsilons = [0.1, 0.2, 0.3]
    zoo_results = []

    for eps in epsilons:
        print(f"\n测试 ε = {eps}")
        black_box.reset_query_count()

        success_count = 0
        total_queries = 0
        num_samples = 20  # 测试样本数量

        for i, (data, target) in enumerate(test_loader):
            if i >= num_samples:
                break

            data, target = data.to(device), target.to(device)

            # 使用更大的学习率和步长
            adv_x, pert, success, queries = zoo_attack(
                black_box, data, target.item(),
                epsilon=eps, h=0.001, max_queries=10000,
                learning_rate=0.5, batch_size=200
            )

            if success:
                success_count += 1
            total_queries += queries

        success_rate = 100. * success_count / num_samples
        avg_queries = total_queries / num_samples

        zoo_results.append({
            'epsilon': eps,
            'success_rate': success_rate,
            'avg_queries': avg_queries
        })
        print(f"  攻击成功率: {success_rate:.2f}%, 平均查询次数: {avg_queries:.0f}")

    # 5. 对比 ZOO, PBA-AML 和 FGSM
    print("\n" + "="*60)
    print("步骤 3: 对比 ZOO, PBA-AML 和 FGSM 攻击")
    print("="*60)

    # FGSM 测试
    fgsm_results = []
    for eps in epsilons:
        print(f"\n测试 FGSM ε = {eps}")

        success_count = 0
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

        success_rate = 100. * success_count / num_samples

        fgsm_results.append({
            'epsilon': eps,
            'success_rate': success_rate
        })
        print(f"  攻击成功率: {success_rate:.2f}%")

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

    # ZOO 攻击
    black_box.reset_query_count()
    zoo_adv, zoo_pert, zoo_success, zoo_queries = zoo_attack(
        black_box, sample_image, sample_label.item(),
        epsilon=0.3, h=0.001, max_queries=10000,
        learning_rate=0.5, batch_size=200, verbose=True
    )

    # FGSM 攻击
    fgsm_adv, fgsm_pert = fgsm_attack(model, sample_image.clone(), sample_label, epsilon=0.3)

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # 原始图像
    axes[0, 0].imshow(sample_image.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 0].set_title(f'Original (Label: {sample_label.item()})')
    axes[0, 0].axis('off')

    # ZOO 对抗样本
    with torch.no_grad():
        zoo_pred = model(zoo_adv).argmax(dim=1).item()
    axes[0, 1].imshow(zoo_adv.squeeze().cpu().numpy(), cmap='gray')
    axes[0, 1].set_title(f'ZOO (Pred: {zoo_pred})\nQueries: {zoo_queries}')
    axes[0, 1].axis('off')

    # ZOO 扰动
    with torch.no_grad():
        axes[0, 2].imshow(zoo_pert.squeeze().cpu().numpy() * 10 + 0.5, cmap='gray')
    axes[0, 2].set_title('ZOO Perturbation (x10)')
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

    plt.suptitle('ZOO vs FGSM Attack Comparison', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/zoo_vs_fgsm.png', dpi=150, bbox_inches='tight')
    print("已保存: results/zoo_vs_fgsm.png")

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
        'zoo_results': zoo_results,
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
    print("\nZOO 黑盒攻击结果:")
    for r in zoo_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%, 平均查询={r['avg_queries']:.0f}")
    print("\nFGSM 白盒攻击结果:")
    for r in fgsm_results:
        print(f"  ε={r['epsilon']}: 成功率={r['success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
