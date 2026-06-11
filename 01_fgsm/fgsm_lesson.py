"""
=================================================================
AI 安全实战第一课：FGSM 对抗样本攻击
=================================================================

【原理】
FGSM (Fast Gradient Sign Method) 是最经典的对抗攻击方法，由 Goodfellow 2014 提出。
核心思想：沿着损失函数对输入的梯度方向添加扰动，使模型误分类。

公式：x_adv = x + ε * sign(∇_x J(θ, x, y))
  - x: 原始输入
  - ε (epsilon): 扰动大小，控制攻击强度
  - ∇_x J: 损失函数对输入的梯度
  - sign: 取符号函数，确保每个像素只扰动 ±ε

【学习目标】
1. 理解对抗样本的生成原理
2. 掌握 ε 参数对攻击效果的影响
3. 对比无目标攻击 vs 有目标攻击
4. 可视化对抗扰动和攻击效果

"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

# =================================================================
# 配置参数 - 【调参点1】这里可以修改实验参数
# =================================================================
CONFIG = {
    # 模型训练参数
    'lr': 0.001,              # 【调参】学习率：控制训练步长，太大会震荡，太小会慢
    'epochs': 5,              # 【调参】训练轮次：MNIST 简单，5轮足够
    'batch_size': 64,         # 【调参】批大小：影响训练速度和梯度估计

    # FGSM 攻击参数
    'epsilon_list': [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],  # 【调参】扰动大小列表
    'targeted_attack_class': 3,  # 【调参】有目标攻击的目标类别（0-9）

    # 路径
    'results_dir': '/ai-security-study/01_fgsm/results',
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[环境] 使用设备: {DEVICE}")
if torch.cuda.is_available():
    print(f"[环境] GPU: {torch.cuda.get_device_name(0)}")


# =================================================================
# 第一步：定义 LeNet-5 模型
# =================================================================
class LeNet5(nn.Module):
    """
    LeNet-5 卷积神经网络（1998, Yann LeCun）

    结构：
      输入(1x28x28) → Conv1(6@5x5) → Pool → Conv2(16@5x5) → Pool
      → FC(120) → FC(84) → FC(10)

    为什么用 LeNet？
    - 结构简单，易于理解每一层的作用
    - 在 MNIST 上能达到 ~98% 准确率
    - 训练快，适合快速实验
    """

    def __init__(self):
        super(LeNet5, self).__init__()
        # 【模型结构】卷积层提取特征
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),    # 第1层卷积：1通道→6通道，5x5卷积核
            nn.ReLU(),                          # 激活函数：引入非线性
            nn.MaxPool2d(2, 2),                 # 池化：2x2，缩小特征图尺寸
            nn.Conv2d(6, 16, kernel_size=5),   # 第2层卷积：6通道→16通道
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        # 【模型结构】全连接层做分类
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),        # 展平后连接 120 个神经元
            nn.ReLU(),
            nn.Linear(120, 84),                 # 隐藏层：84 个神经元
            nn.ReLU(),
            nn.Linear(84, 10),                  # 输出层：10 个类别（数字 0-9）
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.classifier(x)
        return x


# =================================================================
# 第二步：加载 MNIST 数据集
# =================================================================
def load_data():
    """加载 MNIST 数据集，进行标准化处理"""
    print("\n[数据] 加载 MNIST 数据集...")

    transform = transforms.Compose([
        transforms.ToTensor(),   # 转为张量，像素值 [0, 255] → [0, 1]
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='/tmp/mnist', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='/tmp/mnist', train=False, download=True, transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=CONFIG['batch_size'], shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=CONFIG['batch_size'], shuffle=False
    )

    print(f"[数据] 训练集: {len(train_dataset)} 样本")
    print(f"[数据] 测试集: {len(test_dataset)} 样本")
    return train_loader, test_loader


# =================================================================
# 第三步：训练模型
# =================================================================
def train_model(model, train_loader, test_loader):
    """
    训练 LeNet 模型

    【关键参数解释】
    - 损失函数 CrossEntropyLoss：分类任务标准损失，衡量预测分布与真实标签的差距
    - 优化器 Adam：自适应学习率，比 SGD 更容易调参
    - 学习率 lr：每次参数更新的步长大小
    """
    print(f"\n[训练] 开始训练 LeNet-5...")
    print(f"[训练] 参数: lr={CONFIG['lr']}, epochs={CONFIG['epochs']}, batch_size={CONFIG['batch_size']}")

    criterion = nn.CrossEntropyLoss()  # 【调参点】损失函数
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])  # 【调参点】优化器和学习率

    train_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(CONFIG['epochs']):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(DEVICE), target.to(DEVICE)

            optimizer.zero_grad()          # 清除旧梯度
            output = model(data)           # 前向传播
            loss = criterion(output, target)  # 计算损失
            loss.backward()                # 【核心】反向传播：计算梯度
            optimizer.step()               # 更新参数

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # 测试集评估
        test_acc = evaluate_model(model, test_loader)
        test_accs.append(test_acc)

        print(f"  Epoch {epoch+1}/{CONFIG['epochs']} | "
              f"Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Test Acc: {test_acc:.2f}%")

    # 保存训练曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, 'b-o')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax2.plot(train_accs, 'b-o', label='Train')
    ax2.plot(test_accs, 'r-o', label='Test')
    ax2.set_title('Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['results_dir'], 'training_curve.png'), dpi=100)
    plt.close()
    print(f"[训练] 训练曲线已保存")

    return model


def evaluate_model(model, test_loader):
    """在测试集上评估模型准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return 100. * correct / total


# =================================================================
# 第四步：FGSM 攻击实现（核心代码）
# =================================================================
def fgsm_attack(model, data, target, epsilon, targeted=False):
    """
    FGSM 对抗攻击核心函数

    【这是整个实验最关键的函数，请仔细阅读每一步】

    参数：
        model: 目标模型
        data: 原始输入图像 [batch, 1, 28, 28]
        target: 真实标签（无目标攻击）或目标标签（有目标攻击）
        epsilon: 扰动大小，控制攻击强度
        targeted: True=有目标攻击, False=无目标攻击

    返回：
        perturbed_data: 对抗样本
        perturbation: 添加的扰动

    【原理详解】
    1. 开启梯度追踪（data.requires_grad = True）
    2. 前向传播，计算模型对当前输入的预测
    3. 计算损失（预测 vs 目标）
    4. 反向传播，得到损失对输入的梯度 ∇_x J
    5. 取梯度的符号 sign(∇_x J)
    6. 乘以扰动大小 ε
    7. 加到原始输入上

    为什么用 sign（符号函数）？
    - 在 L∞ 约束下，sign 是最优扰动方向
    - 每个像素最多扰动 ±ε，确保扰动不可察觉
    """
    # 【步骤1】需要对输入求梯度，所以开启 requires_grad
    data.requires_grad = True

    # 【步骤2】前向传播
    output = model(data)

    # 【步骤3】计算损失
    criterion = nn.CrossEntropyLoss()
    if targeted:
        # 有目标攻击：最小化目标类别的损失（让模型认为输入是目标类）
        loss = -criterion(output, target)
    else:
        # 无目标攻击：最大化真实类别的损失（让模型判错）
        loss = criterion(output, target)

    # 【步骤4】反向传播，计算梯度
    model.zero_grad()
    loss.backward()

    # 【步骤5-7】生成对抗样本
    # sign(∇_x J)：取梯度的符号，每个元素是 +1 或 -1
    perturbation = epsilon * data.grad.data.sign()

    # x_adv = x + ε * sign(∇_x J)
    perturbed_data = data + perturbation

    # 【重要】裁剪到 [0, 1] 范围，确保是有效图像
    perturbed_data = torch.clamp(perturbed_data, 0, 1)

    return perturbed_data, perturbation


# =================================================================
# 第五步：运行攻击实验
# =================================================================
def run_fgsm_experiment(model, test_loader):
    """
    系统性地测试不同 ε 值的攻击效果

    【调参实验】
    我们测试 7 个不同的 ε 值，观察：
    1. 准确率如何随 ε 增大而下降
    2. 对抗样本的视觉变化
    3. 扰动的分布模式
    """
    print(f"\n{'='*60}")
    print(f"[实验] 开始 FGSM 无目标攻击实验")
    print(f"{'='*60}")

    results = {
        'epsilon': [],
        'accuracy': [],
        'attack_success_rate': [],
        'avg_perturbation_linf': [],
    }

    # 获取一批测试样本用于可视化
    sample_data, sample_target = next(iter(test_loader))
    sample_data = sample_data[:16].to(DEVICE)  # 取 16 个样本
    sample_target = sample_target[:16].to(DEVICE)

    all_visualizations = []

    for epsilon in CONFIG['epsilon_list']:
        print(f"\n--- ε = {epsilon:.2f} ---")

        # 在整个测试集上评估
        model.eval()
        correct = 0
        total = 0
        attacked_correct = 0

        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)

            # 原始预测
            with torch.no_grad():
                orig_output = model(data)
                _, orig_pred = orig_output.max(1)

            # FGSM 攻击
            perturbed_data, perturbation = fgsm_attack(
                model, data.clone(), target, epsilon, targeted=False
            )

            # 攻击后预测
            with torch.no_grad():
                atk_output = model(perturbed_data)
                _, atk_pred = atk_output.max(1)

            total += target.size(0)
            correct += atk_pred.eq(target).sum().item()
            # 攻击成功率：原本对的变成错的
            attacked_correct += atk_pred.eq(orig_pred).sum().item()

        accuracy = 100. * correct / total
        # 攻击成功率 = (原本正确 - 攻击后正确) / 原本正确
        original_acc = evaluate_model(model, test_loader)
        attack_success = (original_acc - accuracy) / original_acc * 100 if original_acc > 0 else 0

        results['epsilon'].append(epsilon)
        results['accuracy'].append(accuracy)
        results['attack_success_rate'].append(attack_success)

        # 计算扰动大小
        perturbed_data, perturbation = fgsm_attack(
            model, sample_data.clone(), sample_target, epsilon
        )
        avg_pert = perturbation.abs().mean().item()
        results['avg_perturbation_linf'].append(epsilon)  # L∞ = ε

        print(f"  准确率: {accuracy:.2f}% (原始: {original_acc:.2f}%)")
        print(f"  攻击成功率: {attack_success:.2f}%")
        print(f"  平均扰动(L∞): {epsilon:.4f}")

        # 保存可视化数据
        all_visualizations.append({
            'epsilon': epsilon,
            'original': sample_data.detach().cpu(),
            'perturbed': perturbed_data.detach().cpu(),
            'perturbation': perturbation.detach().cpu(),
            'orig_pred': model(sample_data).max(1)[1].detach().cpu(),
            'atk_pred': model(perturbed_data).max(1)[1].detach().cpu(),
        })

    # 保存结果
    save_results(results, all_visualizations, sample_target.cpu())
    return results


def run_targeted_attack(model, test_loader):
    """
    有目标攻击：让模型把所有输入都分类为指定的目标类别

    【与无目标攻击的区别】
    - 无目标：只要判错就行（→ 任何非正确类别）
    - 有目标：必须判成指定类别（难度更大，需要更强的扰动）
    """
    print(f"\n{'='*60}")
    print(f"[实验] 开始 FGSM 有目标攻击 (目标类别: {CONFIG['targeted_attack_class']})")
    print(f"{'='*60}")

    target_class = CONFIG['targeted_attack_class']
    results = {
        'epsilon': [],
        'accuracy': [],
        'target_success_rate': [],
    }

    for epsilon in CONFIG['epsilon_list']:
        model.eval()
        total = 0
        target_hit = 0
        correct = 0

        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)

            # 跳过本身就是目标类的样本（无法"攻击"成目标类）
            mask = target != target_class
            if mask.sum() == 0:
                continue
            data = data[mask]
            target_for_attack = torch.full_like(target[mask], target_class)

            # 有目标攻击
            perturbed_data, _ = fgsm_attack(
                model, data.clone(), target_for_attack, epsilon, targeted=True
            )

            with torch.no_grad():
                output = model(perturbed_data)
                _, pred = output.max(1)

            total += data.size(0)
            target_hit += pred.eq(target_class).sum().item()
            correct += pred.eq(target[mask]).sum().item()

        if total > 0:
            target_rate = 100. * target_hit / total
            accuracy = 100. * correct / total
            results['epsilon'].append(epsilon)
            results['accuracy'].append(accuracy)
            results['target_success_rate'].append(target_rate)
            print(f"  ε={epsilon:.2f} | 目标命中率: {target_rate:.2f}% | 原类准确率: {accuracy:.2f}%")

    return results


# =================================================================
# 第六步：保存结果和可视化
# =================================================================
def save_results(results, visualizations, targets):
    """保存实验结果、图表和学习笔记"""

    # 1. 绘制 ε vs 准确率曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(results['epsilon'], results['accuracy'], 'b-o', linewidth=2, markersize=8)
    ax1.fill_between(results['epsilon'], results['accuracy'], alpha=0.3)
    ax1.set_xlabel('Epsilon (ε)', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('FGSM: Epsilon vs Model Accuracy', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 105])

    ax2.plot(results['epsilon'], results['attack_success_rate'], 'r-o', linewidth=2, markersize=8)
    ax2.fill_between(results['epsilon'], results['attack_success_rate'], alpha=0.3, color='red')
    ax2.set_xlabel('Epsilon (ε)', fontsize=12)
    ax2.set_ylabel('Attack Success Rate (%)', fontsize=12)
    ax2.set_title('FGSM: Epsilon vs Attack Success Rate', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 105])

    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['results_dir'], 'epsilon_vs_accuracy.png'), dpi=150)
    plt.close()
    print(f"\n[保存] ε vs 准确率曲线")

    # 2. 绘制对抗样本可视化
    n_eps = min(4, len(visualizations))  # 最多显示 4 个 ε 值
    selected = [visualizations[i] for i in np.linspace(0, len(visualizations)-1, n_eps, dtype=int)]

    fig, axes = plt.subplots(n_eps, 3, figsize=(12, 3 * n_eps))
    if n_eps == 1:
        axes = axes.reshape(1, -1)

    for row, viz in enumerate(selected):
        eps = viz['epsilon']
        orig_img = viz['original'][0].squeeze().numpy()
        pert_img = viz['perturbed'][0].squeeze().numpy()
        pert = viz['perturbation'][0].squeeze().numpy()
        orig_pred = viz['orig_pred'][0].item()
        atk_pred = viz['atk_pred'][0].item()

        axes[row, 0].imshow(orig_img, cmap='gray')
        axes[row, 0].set_title(f'Original (pred={orig_pred})')
        axes[row, 0].axis('off')

        axes[row, 1].imshow(pert, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
        axes[row, 1].set_title(f'Perturbation (ε={eps:.2f})')
        axes[row, 1].axis('off')

        axes[row, 2].imshow(pert_img, cmap='gray')
        axes[row, 2].set_title(f'Adversarial (pred={atk_pred})')
        axes[row, 2].axis('off')

    plt.suptitle('FGSM Adversarial Examples', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['results_dir'], 'fgsm_examples.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[保存] 对抗样本可视化")

    # 3. 绘制多 ε 值的对抗样本对比网格
    fig, axes = plt.subplots(2 + len(visualizations), 5, figsize=(15, 3 * (2 + len(visualizations))))

    # 原始图像
    for i in range(5):
        axes[0, i].imshow(visualizations[0]['original'][i].squeeze().numpy(), cmap='gray')
        axes[0, i].set_title(f'Orig: {targets[i].item()}')
        axes[0, i].axis('off')
    axes[0, 0].set_ylabel('Original', fontsize=10)

    # 不同 ε 的对抗样本
    for row, viz in enumerate(visualizations):
        eps = viz['epsilon']
        for i in range(5):
            axes[row + 1, i].imshow(viz['perturbed'][i].squeeze().numpy(), cmap='gray')
            axes[row + 1, i].set_title(f'→{viz["atk_pred"][i].item()}')
            axes[row + 1, i].axis('off')
        axes[row + 1, 0].set_ylabel(f'ε={eps:.2f}', fontsize=10)

    plt.suptitle('FGSM: Effect of Epsilon on Adversarial Examples', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['results_dir'], 'epsilon_comparison_grid.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[保存] ε 对比网格图")

    # 4. 保存数值结果到 JSON
    with open(os.path.join(CONFIG['results_dir'], 'experiment_results.json'), 'w') as f:
        json.dump({
            'config': {k: v for k, v in CONFIG.items() if k != 'results_dir'},
            'results': results,
            'timestamp': datetime.now().isoformat(),
            'device': str(DEVICE),
        }, f, indent=2)
    print(f"[保存] 实验数据 (JSON)")


# =================================================================
# 主函数
# =================================================================
def main():
    print("=" * 60)
    print("AI 安全实战第一课：FGSM 对抗样本攻击")
    print("=" * 60)

    # 环境信息
    print(f"\n[环境] PyTorch: {torch.__version__}")
    print(f"[环境] 设备: {DEVICE}")

    # 1. 加载数据
    train_loader, test_loader = load_data()

    # 2. 创建并训练模型
    model = LeNet5().to(DEVICE)
    print(f"\n[模型] LeNet-5 结构:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] 总参数量: {total_params:,}")

    model = train_model(model, train_loader, test_loader)

    # 保存模型
    model_path = os.path.join(CONFIG['results_dir'], 'lenet5_mnist.pth')
    torch.save(model.state_dict(), model_path)
    print(f"[保存] 模型权重: {model_path}")

    # 3. FGSM 无目标攻击
    results_untargeted = run_fgsm_experiment(model, test_loader)

    # 4. FGSM 有目标攻击
    results_targeted = run_targeted_attack(model, test_loader)

    # 5. 打印总结
    print(f"\n{'='*60}")
    print("实验总结")
    print(f"{'='*60}")
    print(f"{'ε':>8} | {'准确率':>10} | {'攻击成功率':>12}")
    print("-" * 40)
    for i, eps in enumerate(results_untargeted['epsilon']):
        print(f"{eps:>8.2f} | {results_untargeted['accuracy'][i]:>9.2f}% | "
              f"{results_untargeted['attack_success_rate'][i]:>11.2f}%")

    print(f"\n[完成] 所有结果保存在: {CONFIG['results_dir']}")
    print("[完成] 详见 README.md 学习笔记")


if __name__ == '__main__':
    main()
