#!/usr/bin/env python3
"""
任务43：属性推理攻击
====================

属性推理攻击（Attribute Inference Attack）是一种隐私攻击方式，
攻击者通过分析模型的输出来推断数据样本的敏感属性。

攻击场景：
- 目标模型用于数字分类（0-9）
- 敏感属性：数字的奇偶性（0=偶数, 1=奇数）
- 攻击者知道部分样本的奇偶性，推断其余样本

攻击方法：
1. 基于置信度的属性推理
2. 基于影子模型的属性推理
3. 基于对抗训练的属性推理

数学原理：
- 给定模型输出 f(x)，推断敏感属性 s
- P(s|f(x)) 通过攻击模型学习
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
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 模型定义
# ============================================================================

class LeNet5(nn.Module):
    """目标模型：LeNet-5（数字分类）"""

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

    def get_features(self, x):
        """获取中间特征"""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier[0](x)
        x = F.relu(x)
        x = self.classifier[2](x)
        x = F.relu(x)
        return x


class AttributeInferenceModel(nn.Module):
    """属性推理攻击模型

    输入：目标模型的置信度向量 (10维)
    输出：敏感属性的预测（奇/偶）
    """

    def __init__(self, input_dim=10, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class AdvancedAttackModel(nn.Module):
    """高级攻击模型（使用置信度+损失+熵+特征）"""

    def __init__(self, input_dim=14, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# ============================================================================
# 属性推理攻击类
# ============================================================================

class AttributeInferenceAttack:
    """属性推理攻击实现"""

    def __init__(self, target_model, device='cuda'):
        self.target_model = target_model
        self.device = device
        self.attack_model = None

    @staticmethod
    def get_sensitive_attribute(labels):
        """定义敏感属性：奇偶性

        偶数（0,2,4,6,8）→ 0
        奇数（1,3,5,7,9）→ 1
        """
        return (labels % 2).float()

    def extract_features(self, data_loader):
        """从目标模型提取特征"""
        self.target_model.eval()
        confidences = []
        losses = []
        entropies = []
        all_labels = []

        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.target_model(images)
                probs = F.softmax(outputs, dim=-1)

                # 置信度向量
                confidences.append(probs.cpu())

                # 损失
                loss = F.cross_entropy(outputs, labels, reduction='none')
                losses.append(loss.cpu())

                # 熵
                entropy = -(probs * (probs + 1e-12).log()).sum(dim=-1)
                entropies.append(entropy.cpu())

                all_labels.append(labels.cpu())

        confidences = torch.cat(confidences, dim=0)
        losses = torch.cat(losses, dim=0)
        entropies = torch.cat(entropies, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # 组合特征：置信度(10) + 损失(1) + 熵(1) + 最大概率(1) + 预测类别(1)
        max_conf, preds = confidences.max(dim=-1, keepdim=True)
        pred_onehot = torch.zeros(confidences.size(0), 1)
        features = torch.cat([
            confidences,           # 10维
            losses.unsqueeze(-1),  # 1维
            entropies.unsqueeze(-1),  # 1维
            max_conf,              # 1维
            pred_onehot            # 1维
        ], dim=-1)

        return features, all_labels

    def train_attack_model(self, train_features, sensitive_attrs, epochs=30, lr=0.001):
        """训练攻击模型"""
        print(f"\n{'='*60}")
        print("训练属性推理攻击模型")
        print(f"{'='*60}")

        input_dim = train_features.size(1)
        self.attack_model = AdvancedAttackModel(input_dim=input_dim).to(self.device)

        optimizer = torch.optim.Adam(self.attack_model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.BCELoss()

        # 处理类别平衡
        n_pos = (sensitive_attrs == 1).sum().item()
        n_neg = (sensitive_attrs == 0).sum().item()
        print(f"  奇数样本: {n_pos}, 偶数样本: {n_neg}")

        dataset = torch.utils.data.TensorDataset(train_features, sensitive_attrs)
        loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)

        self.attack_model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for features, attrs in loader:
                features = features.to(self.device)
                attrs = attrs.to(self.device).unsqueeze(1)

                optimizer.zero_grad()
                outputs = self.attack_model(features)
                loss = criterion(outputs, attrs)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += attrs.size(0)
                correct += predicted.eq(attrs).sum().item()

            acc = 100. * correct / total
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, Acc={acc:.2f}%")

        return self.attack_model

    def infer_attributes(self, test_features):
        """推断敏感属性"""
        self.attack_model.eval()
        with torch.no_grad():
            test_features = test_features.to(self.device)
            predictions = self.attack_model(test_features)
        return predictions.cpu().numpy().flatten()

    def rule_based_attack(self, confidences, labels):
        """基于规则的属性推理攻击

        规则：如果模型对奇数类别的置信度之和 > 对偶数类别的置信度之和，
        则预测为奇数
        """
        # 奇数类别的索引: 1, 3, 5, 7, 9
        odd_indices = [1, 3, 5, 7, 9]
        # 偶数类别的索引: 0, 2, 4, 6, 8
        even_indices = [0, 2, 4, 6, 8]

        odd_sum = confidences[:, odd_indices].sum(dim=-1)
        even_sum = confidences[:, even_indices].sum(dim=-1)

        predictions = (odd_sum > even_sum).float()
        return predictions.numpy()


# ============================================================================
# 主实验函数
# ============================================================================

def run_experiment():
    """运行属性推理攻击实验"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"\n{'='*60}")
    print("任务43：属性推理攻击")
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

    target_model.eval()

    # 评估目标模型
    test_loader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = target_model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    target_acc = correct / total
    print(f"目标准确率: {target_acc:.4f}")

    # =========================================================================
    # 2. 准备攻击数据
    # =========================================================================
    print("\n[步骤2] 准备攻击数据...")

    attack = AttributeInferenceAttack(target_model, device)

    # 训练数据（已知属性）
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=False)
    train_features, train_labels = attack.extract_features(train_loader)
    train_sensitive = attack.get_sensitive_attribute(train_labels)

    # 测试数据（推断属性）
    test_features, test_labels = attack.extract_features(test_loader)
    test_sensitive = attack.get_sensitive_attribute(test_labels)

    print(f"训练特征形状: {train_features.shape}")
    print(f"测试特征形状: {test_features.shape}")
    print(f"训练集奇偶分布: 奇数={train_sensitive.sum().item():.0f}, 偶数={(1-train_sensitive).sum().item():.0f}")

    # =========================================================================
    # 3. 训练攻击模型
    # =========================================================================
    print("\n[步骤3] 训练攻击模型...")

    attack_model = attack.train_attack_model(train_features, train_sensitive, epochs=30)

    # =========================================================================
    # 4. 执行属性推理攻击
    # =========================================================================
    print("\n[步骤4] 执行属性推理攻击...")

    # 4.1 ML攻击模型
    ml_predictions = attack.infer_attributes(test_features)
    ml_pred_binary = (ml_predictions > 0.5).astype(float)
    ml_accuracy = np.mean(ml_pred_binary == test_sensitive.numpy())

    # 4.2 基于规则的攻击
    confidences = test_features[:, :10]  # 前10维是置信度
    rule_predictions = attack.rule_based_attack(confidences, test_labels)
    rule_accuracy = np.mean(rule_predictions == test_sensitive.numpy())

    # 4.3 计算ROC曲线
    ml_fpr, ml_tpr, _ = roc_curve(test_sensitive.numpy(), ml_predictions)
    ml_auc = auc(ml_fpr, ml_tpr)

    rule_fpr, rule_tpr, _ = roc_curve(test_sensitive.numpy(), rule_predictions)
    rule_auc = auc(rule_fpr, rule_tpr)

    print(f"\n  ML攻击准确率: {ml_accuracy:.4f}")
    print(f"  ML攻击AUC: {ml_auc:.4f}")
    print(f"  规则攻击准确率: {rule_accuracy:.4f}")
    print(f"  规则攻击AUC: {rule_auc:.4f}")

    # 4.4 按数字类别的攻击准确率
    print(f"\n  按数字类别的攻击准确率:")
    for digit in range(10):
        mask = test_labels.numpy() == digit
        if mask.sum() > 0:
            digit_acc = np.mean(ml_pred_binary[mask] == test_sensitive.numpy()[mask])
            print(f"    数字 {digit}: {digit_acc:.4f} ({mask.sum()} 样本)")

    # =========================================================================
    # 5. 分析隐私泄露
    # =========================================================================
    print("\n[步骤5] 分析隐私泄露...")

    # 分析模型置信度与敏感属性的关系
    confidences_np = confidences.numpy()

    # 奇数样本的平均置信度分布
    odd_mask = test_sensitive.numpy() == 1
    even_mask = test_sensitive.numpy() == 0

    odd_conf_mean = confidences_np[odd_mask].mean(axis=0)
    even_conf_mean = confidences_np[even_mask].mean(axis=0)

    print(f"  奇数样本的平均置信度分布: {odd_conf_mean.round(3)}")
    print(f"  偶数样本的平均置信度分布: {even_conf_mean.round(3)}")

    # =========================================================================
    # 6. 保存结果
    # =========================================================================
    print(f"\n{'='*60}")
    print("[步骤6] 保存实验结果")
    print(f"{'='*60}")

    # 混淆矩阵
    cm = confusion_matrix(test_sensitive.numpy(), ml_pred_binary)

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_model': 'LeNet5',
        'attack_model': 'AdvancedMLP',
        'sensitive_attribute': 'parity (odd/even)',
        'dataset': 'MNIST',
        'target_accuracy': float(target_acc),
        'ml_attack': {
            'accuracy': float(ml_accuracy),
            'auc': float(ml_auc),
            'confusion_matrix': cm.tolist()
        },
        'rule_attack': {
            'accuracy': float(rule_accuracy),
            'auc': float(rule_auc)
        },
        'per_digit_accuracy': {},
        'privacy_analysis': {
            'odd_conf_mean': odd_conf_mean.tolist(),
            'even_conf_mean': even_conf_mean.tolist(),
            'confusion_matrix': cm.tolist()
        },
        'status': 'completed'
    }

    # 按数字准确率
    for digit in range(10):
        mask = test_labels.numpy() == digit
        if mask.sum() > 0:
            digit_acc = np.mean(ml_pred_binary[mask] == test_sensitive.numpy()[mask])
            results['per_digit_accuracy'][str(digit)] = float(digit_acc)

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # =========================================================================
    # 7. 可视化
    # =========================================================================
    print("\n[步骤7] 生成可视化...")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # 7.1 攻击准确率对比
    ax = axes[0, 0]
    methods = ['ML Attack', 'Rule-based']
    accuracies = [ml_accuracy, rule_accuracy]
    aucs_vals = [ml_auc, rule_auc]
    colors = ['#2196F3', '#FF9800']

    x = np.arange(len(methods))
    width = 0.35
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color=colors, alpha=0.8)
    bars2 = ax.bar(x + width/2, aucs_vals, width, label='AUC', color=colors, alpha=0.5)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Attribute Inference Attack Performance', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylim(0.4, 1.05)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars1, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=10)
    for bar, val in zip(bars2, aucs_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=10)

    # 7.2 ROC曲线
    ax = axes[0, 1]
    ax.plot(ml_fpr, ml_tpr, 'b-', linewidth=2, label=f'ML Attack (AUC={ml_auc:.3f})')
    ax.plot(rule_fpr, rule_tpr, 'r--', linewidth=2, label=f'Rule-based (AUC={rule_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k:', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curve', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 7.3 混淆矩阵
    ax = axes[0, 2]
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Even', 'Odd'], fontsize=10)
    ax.set_yticklabels(['Even', 'Odd'], fontsize=10)
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='white' if cm[i, j] > cm.max()/2 else 'black')
    plt.colorbar(im, ax=ax)

    # 7.4 按数字类别的攻击准确率
    ax = axes[1, 0]
    digit_accs = []
    for digit in range(10):
        mask = test_labels.numpy() == digit
        if mask.sum() > 0:
            digit_acc = np.mean(ml_pred_binary[mask] == test_sensitive.numpy()[mask])
            digit_accs.append(digit_acc)
        else:
            digit_accs.append(0)

    colors = ['#4CAF50' if i % 2 == 0 else '#F44336' for i in range(10)]
    bars = ax.bar(range(10), digit_accs, color=colors, alpha=0.8)
    ax.set_xlabel('Digit', fontsize=11)
    ax.set_ylabel('Attack Accuracy', fontsize=11)
    ax.set_title('Attack Accuracy per Digit', fontsize=12, fontweight='bold')
    ax.set_xticks(range(10))
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(0.3, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#4CAF50', alpha=0.8, label='Even'),
                       Patch(facecolor='#F44336', alpha=0.8, label='Odd')]
    ax.legend(handles=legend_elements, fontsize=9)

    # 7.5 置信度分布对比（奇数 vs 偶数）
    ax = axes[1, 1]
    width = 0.35
    x = np.arange(10)
    ax.bar(x - width/2, odd_conf_mean, width, label='Odd samples', color='#F44336', alpha=0.8)
    ax.bar(x + width/2, even_conf_mean, width, label='Even samples', color='#4CAF50', alpha=0.8)
    ax.set_xlabel('Class', fontsize=11)
    ax.set_ylabel('Mean Confidence', fontsize=11)
    ax.set_title('Confidence Distribution by Parity', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # 7.6 散点图：奇数类置信度 vs 偶数类置信度
    ax = axes[1, 2]
    odd_sum = confidences_np[:, [1,3,5,7,9]].sum(axis=1)
    even_sum = confidences_np[:, [0,2,4,6,8]].sum(axis=1)

    ax.scatter(odd_sum[odd_mask], even_sum[odd_mask], alpha=0.3, s=5, c='#F44336', label='Odd')
    ax.scatter(odd_sum[even_mask], even_sum[even_mask], alpha=0.3, s=5, c='#4CAF50', label='Even')
    ax.plot([0, 1], [1, 0], 'k--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Sum of Odd-class Confidence', fontsize=11)
    ax.set_ylabel('Sum of Even-class Confidence', fontsize=11)
    ax.set_title('Odd vs Even Confidence Scatter', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Attribute Inference Attack on MNIST\n(Sensitive Attribute: Digit Parity)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/attribute_inference_attack.png', dpi=150, bbox_inches='tight')
    print("已保存: results/attribute_inference_attack.png")

    # 打印最终结果
    print(f"\n{'='*60}")
    print("实验完成！")
    print(f"{'='*60}")
    print(f"目标准确率: {target_acc:.4f}")
    print(f"ML攻击准确率: {ml_accuracy:.4f}")
    print(f"ML攻击AUC: {ml_auc:.4f}")
    print(f"规则攻击准确率: {rule_accuracy:.4f}")
    print(f"规则攻击AUC: {rule_auc:.4f}")

    return results


if __name__ == '__main__':
    results = run_experiment()
