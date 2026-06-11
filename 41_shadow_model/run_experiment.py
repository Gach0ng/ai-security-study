#!/usr/bin/env python3
"""
任务41：影子模型与成员推理攻击
================================

成员推理攻击（Membership Inference Attack）是一种隐私攻击，
攻击者通过训练影子模型来推断某个样本是否在目标模型的训练集中。

攻击原理：
1. 训练多个影子模型，模拟目标模型的行为
2. 收集影子模型对"成员"和"非成员"样本的预测
3. 训练攻击分类器，区分成员和非成员
4. 使用攻击分类器推断目标样本的成员属性

数学公式：
- 成员概率: P(member|x) = σ(f_shadow(x))
- 攻击损失: L = -[y·log(P(member)) + (1-y)·log(1-P(member))]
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
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 模型定义
# ============================================================================

class LeNet5(nn.Module):
    """LeNet-5 模型，用于MNIST分类

    结构与 /ai-security-study/01_fgsm 中的模型完全一致:
      features: Conv2d(1,6,5) -> ReLU -> AvgPool(2,2) -> Conv2d(6,16,5) -> ReLU -> AvgPool(2,2)
      classifier: Linear(256,120) -> ReLU -> Linear(120,84) -> ReLU -> Linear(84,10)
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),       # 28x28 -> 24x24
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2), # 24x24 -> 12x12
            nn.Conv2d(6, 16, kernel_size=5),        # 12x12 -> 8x8
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2), # 8x8 -> 4x4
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
        """获取中间特征（classifier倒数第二层），用于成员推理"""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier[0](x)  # Linear(256, 120)
        x = F.relu(x)
        x = self.classifier[2](x)  # Linear(120, 84)
        x = F.relu(x)
        return x


class ShadowModel(nn.Module):
    """影子模型，结构与目标模型类似但独立训练"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=5, padding=2)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def get_confidence(self, x):
        """获取置信度向量"""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)


class AttackModel(nn.Module):
    """攻击模型，用于成员推理

    输入特征：softmax置信度(10) + 最大概率(1) + 熵(1) + 损失(1) = 13维
    """

    def __init__(self, input_dim=13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# ============================================================================
# 成员推理攻击类
# ============================================================================

class MembershipInferenceAttack:
    """成员推理攻击实现"""

    def __init__(self, target_model, device='cuda'):
        self.target_model = target_model
        self.device = device
        self.shadow_models = []
        self.attack_model = None

    def train_shadow_models(self, train_data, num_shadows=3, epochs=5):
        """训练多个影子模型"""
        print(f"\n{'='*60}")
        print("训练影子模型")
        print(f"{'='*60}")

        shadow_models = []
        train_loader = torch.utils.data.DataLoader(
            train_data, batch_size=64, shuffle=True
        )

        for i in range(num_shadows):
            print(f"\n训练影子模型 {i+1}/{num_shadows}...")

            # 创建影子模型
            shadow = ShadowModel().to(self.device)
            optimizer = torch.optim.Adam(shadow.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()

            # 训练
            shadow.train()
            for epoch in range(epochs):
                total_loss = 0
                correct = 0
                total = 0

                for images, labels in train_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)

                    optimizer.zero_grad()
                    outputs = shadow(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

                acc = 100. * correct / total
                print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.2f}%")

            shadow_models.append(shadow)

        self.shadow_models = shadow_models
        return shadow_models

    @staticmethod
    def _extract_features(confidences, labels=None, model=None, images=None):
        """从置信度向量中提取丰富特征

        特征组成:
          - softmax置信度 (10维)
          - 最大概率 (1维)
          - 预测熵 (1维): H = -sum(p_i * log(p_i))
          - 交叉熵损失 (1维): L = -log(p_y)
        共 13 维
        """
        max_conf, preds = confidences.max(dim=-1, keepdim=True)
        entropy = -(confidences * (confidences + 1e-12).log()).sum(dim=-1, keepdim=True)

        if labels is not None:
            # 交叉熵损失
            loss = -confidences.log().gather(1, labels.unsqueeze(1))
            features = torch.cat([confidences, max_conf, entropy, loss], dim=-1)
        else:
            features = torch.cat([confidences, max_conf, entropy], dim=-1)
        return features

    def collect_attack_data(self, member_data, non_member_data):
        """收集攻击训练数据（平衡采样）"""
        print(f"\n{'='*60}")
        print("收集攻击训练数据")
        print(f"{'='*60}")

        member_loader = torch.utils.data.DataLoader(
            member_data, batch_size=64, shuffle=False
        )
        non_member_loader = torch.utils.data.DataLoader(
            non_member_data, batch_size=64, shuffle=False
        )

        attack_features = []
        attack_labels = []

        # 对每个影子模型收集数据（成员+非成员成对出现，保持平衡）
        for i, shadow in enumerate(self.shadow_models):
            print(f"处理影子模型 {i+1}...")

            shadow.eval()
            with torch.no_grad():
                # 成员样本
                for images, labels in member_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    confidences = shadow.get_confidence(images)
                    features = self._extract_features(confidences, labels)
                    attack_features.append(features.cpu())
                    attack_labels.append(torch.ones(features.size(0)))

                # 非成员样本
                for images, labels in non_member_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    confidences = shadow.get_confidence(images)
                    features = self._extract_features(confidences, labels)
                    attack_features.append(features.cpu())
                    attack_labels.append(torch.zeros(features.size(0)))

        attack_features = torch.cat(attack_features, dim=0)
        attack_labels = torch.cat(attack_labels, dim=0)

        print(f"攻击数据形状: {attack_features.shape}")
        print(f"成员样本数: {(attack_labels == 1).sum().item()}")
        print(f"非成员样本数: {(attack_labels == 0).sum().item()}")

        return attack_features, attack_labels

    def train_attack_model(self, attack_features, attack_labels, epochs=30):
        """训练攻击模型（使用加权损失处理不平衡数据）"""
        print(f"\n{'='*60}")
        print("训练攻击模型")
        print(f"{'='*60}")

        input_dim = attack_features.size(1)
        print(f"输入特征维度: {input_dim}")
        self.attack_model = AttackModel(input_dim=input_dim).to(self.device)
        optimizer = torch.optim.Adam(self.attack_model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

        # 计算类别权重处理不平衡
        n_member = (attack_labels == 1).sum().item()
        n_non_member = (attack_labels == 0).sum().item()
        pos_weight = torch.tensor([n_non_member / max(n_member, 1)]).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # 注意: AttackModel最后有Sigmoid，需要去掉后用BCEWithLogitsLoss
        # 改用普通BCELoss + 手动类别采样
        criterion = nn.BCELoss()

        # 转换为数据集
        dataset = torch.utils.data.TensorDataset(attack_features, attack_labels)
        # 使用加权采样器平衡类别
        sample_weights = torch.where(attack_labels == 1,
                                     torch.tensor(1.0 / n_member),
                                     torch.tensor(1.0 / n_non_member))
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(sample_weights), replacement=True
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=256, sampler=sampler)

        self.attack_model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for features, labels in loader:
                features = features.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)

                optimizer.zero_grad()
                outputs = self.attack_model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

            scheduler.step()
            acc = 100. * correct / total
            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, Acc={acc:.2f}%")

        return self.attack_model

    def infer_membership(self, test_data):
        """推断成员属性"""
        print(f"\n{'='*60}")
        print("执行成员推理攻击")
        print(f"{'='*60}")

        test_loader = torch.utils.data.DataLoader(
            test_data, batch_size=64, shuffle=False
        )

        # 使用目标模型获取置信度
        self.target_model.eval()
        all_features = []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.target_model(images)
                conf = F.softmax(outputs, dim=-1)
                features = self._extract_features(conf, labels)
                all_features.append(features.cpu())

        all_features = torch.cat(all_features, dim=0)

        # 使用攻击模型推断
        self.attack_model.eval()
        with torch.no_grad():
            all_features = all_features.to(self.device)
            membership_probs = self.attack_model(all_features)

        return membership_probs.cpu().numpy()

    def loss_based_attack(self, member_data, non_member_data):
        """基于损失的成员推理攻击

        核心思想：成员（训练数据）的损失应该低于非成员（测试数据）
        """
        print(f"\n{'='*60}")
        print("基于损失的成员推理攻击")
        print(f"{'='*60}")

        criterion = nn.CrossEntropyLoss(reduction='none')
        self.target_model.eval()

        def compute_losses(data):
            loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=False)
            losses = []
            max_confs = []
            entropies = []
            with torch.no_grad():
                for images, labels in loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    outputs = self.target_model(images)
                    loss = criterion(outputs, labels)
                    losses.append(loss.cpu())

                    probs = F.softmax(outputs, dim=-1)
                    max_conf, _ = probs.max(dim=-1)
                    max_confs.append(max_conf.cpu())

                    entropy = -(probs * (probs + 1e-12).log()).sum(dim=-1)
                    entropies.append(entropy.cpu())

            return (torch.cat(losses).numpy(),
                    torch.cat(max_confs).numpy(),
                    torch.cat(entropies).numpy())

        member_losses, member_confs, member_ent = compute_losses(member_data)
        non_member_losses, non_member_confs, non_member_ent = compute_losses(non_member_data)

        return (member_losses, member_confs, member_ent,
                non_member_losses, non_member_confs, non_member_ent)

    def simple_threshold_attack(self, test_data, is_member):
        """基于阈值的简单攻击"""
        print(f"\n{'='*60}")
        print("基于阈值的成员推理攻击")
        print(f"{'='*60}")

        test_loader = torch.utils.data.DataLoader(
            test_data, batch_size=64, shuffle=False
        )

        # 获取目标模型的预测置信度
        self.target_model.eval()
        max_confidences = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.target_model(images)
                probs = F.softmax(outputs, dim=-1)
                max_conf, _ = probs.max(dim=-1)
                max_confidences.append(max_conf.cpu())

        max_confidences = torch.cat(max_confidences, dim=0).numpy()

        # 计算不同阈值下的攻击效果
        thresholds = np.linspace(0.5, 0.999, 50)
        best_acc = 0
        best_threshold = 0.5

        for threshold in thresholds:
            pred_member = max_confidences > threshold
            acc = np.mean(pred_member == is_member)
            if acc > best_acc:
                best_acc = acc
                best_threshold = threshold

        print(f"最佳阈值: {best_threshold:.4f}")
        print(f"攻击准确率: {best_acc:.4f}")

        return best_threshold, best_acc, max_confidences


# ============================================================================
# 主实验函数
# ============================================================================

def run_experiment():
    """运行成员推理攻击实验"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print(f"\n{'='*60}")
    print("任务41：影子模型与成员推理攻击")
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

    # 加载MNIST数据集
    trainset = torchvision.datasets.MNIST(
        root='/ai-security-study/data', train=True, download=False, transform=transform
    )
    testset = torchvision.datasets.MNIST(
        root='/ai-security-study/data', train=False, download=False, transform=transform
    )

    # 分割数据：成员数据 vs 非成员数据
    # 成员数据：前5000个（用于过拟合目标模型）
    # 非成员数据：测试集
    member_data = torch.utils.data.Subset(trainset, range(5000))
    non_member_data = testset

    print(f"成员数据（过拟合子集）: {len(member_data)} 样本")
    print(f"非成员数据（测试集）: {len(non_member_data)} 样本")

    # 加载预训练的目标模型
    target_model = LeNet5().to(device)
    model_path = '/ai-security-study/01_fgsm/results/lenet5_mnist.pth'

    # 加载预训练模型作为基础
    if os.path.exists(model_path):
        try:
            loaded = torch.load(model_path, map_location=device, weights_only=False)
            if isinstance(loaded, nn.Module):
                target_model = loaded
                print(f"✓ 成功加载完整目标模型: {model_path}")
            elif isinstance(loaded, dict):
                target_model.load_state_dict(loaded)
                print(f"✓ 成功加载目标模型权重: {model_path}")
            else:
                print(f"✗ 未知的模型格式: {type(loaded)}")
        except Exception as e:
            print(f"✗ 加载模型失败: {e}")
            print("使用随机初始化的模型继续实验...")
    else:
        print(f"✗ 模型文件不存在: {model_path}")
        print("使用随机初始化的模型继续实验...")

    # 为了让成员推理攻击更有效，从零训练一个过拟合的小模型
    # 过拟合的模型对训练数据（成员）和测试数据（非成员）的置信度差异更大
    print("\n[训练] 从零训练过拟合目标模型以放大成员信号...")
    target_model = LeNet5().to(device)
    target_model.train()
    overfit_data = torch.utils.data.Subset(trainset, range(5000))
    overfit_loader = torch.utils.data.DataLoader(overfit_data, batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(target_model.parameters(), lr=0.001)

    for epoch in range(30):
        total_loss = 0
        correct = 0
        total = 0
        for images, labels in overfit_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = target_model(images)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        acc = 100. * correct / total
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/30: Loss={total_loss/len(overfit_loader):.4f}, Acc={acc:.2f}%")
    print(f"  训练完成，在训练子集上达到 {acc:.2f}% 准确率")

    # =========================================================================
    # 2. 评估目标模型
    # =========================================================================
    print(f"\n{'='*60}")
    print("[步骤2] 评估目标模型性能")
    print(f"{'='*60}")

    target_model.eval()
    test_loader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = target_model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    target_acc = correct / total
    print(f"目标准确率: {target_acc:.4f} ({correct}/{total})")

    # =========================================================================
    # 3. 训练影子模型
    # =========================================================================
    print("\n[步骤3] 训练影子模型...")

    # 分割影子模型的训练数据（与目标模型不重叠）
    shadow_train_data = torch.utils.data.Subset(trainset, range(5000, 35000))

    attack = MembershipInferenceAttack(target_model, device)
    shadow_models = attack.train_shadow_models(
        shadow_train_data, num_shadows=3, epochs=5
    )

    # =========================================================================
    # 4. 收集攻击数据
    # =========================================================================
    print("\n[步骤4] 收集攻击训练数据...")

    attack_features, attack_labels = attack.collect_attack_data(
        member_data, non_member_data
    )

    # =========================================================================
    # 5. 训练攻击模型
    # =========================================================================
    print("\n[步骤5] 训练攻击模型...")

    attack_model = attack.train_attack_model(
        attack_features, attack_labels, epochs=20
    )

    # =========================================================================
    # 6. 基于损失的直接成员推理攻击
    # =========================================================================
    print("\n[步骤6] 基于损失的直接成员推理攻击...")

    test_member = torch.utils.data.Subset(trainset, range(0, 1000))
    test_non_member = torch.utils.data.Subset(testset, range(0, 1000))

    (member_losses, member_confs, member_ent,
     non_member_losses, non_member_confs, non_member_ent) = attack.loss_based_attack(
        test_member, test_non_member
    )

    # 基于损失的攻击：损失低于阈值 → 成员
    all_losses = np.concatenate([member_losses, non_member_losses])
    all_labels = np.concatenate([np.ones(1000), np.zeros(1000)])

    # 寻找最佳损失阈值
    best_loss_acc = 0
    best_loss_threshold = 0
    for t in np.linspace(all_losses.min(), all_losses.max(), 100):
        pred = (all_losses < t).astype(float)
        acc = np.mean(pred == all_labels)
        if acc > best_loss_acc:
            best_loss_acc = acc
            best_loss_threshold = t

    # 基于损失的ROC
    loss_fpr, loss_tpr, _ = roc_curve(all_labels, -all_losses)  # 取负号：低损失→高分
    loss_roc_auc = auc(loss_fpr, loss_tpr)

    print(f"  基于损失的攻击准确率: {best_loss_acc:.4f}")
    print(f"  基于损失的ROC AUC: {loss_roc_auc:.4f}")

    # =========================================================================
    # 7. MLP攻击模型推理
    # =========================================================================
    print("\n[步骤7] MLP攻击模型推理...")

    test_features = []
    test_labels_true = []

    test_member_loader = torch.utils.data.DataLoader(test_member, batch_size=64)
    test_non_member_loader = torch.utils.data.DataLoader(test_non_member, batch_size=64)

    target_model.eval()
    with torch.no_grad():
        for images, labels in test_member_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = target_model(images)
            conf = F.softmax(outputs, dim=-1)
            features = MembershipInferenceAttack._extract_features(conf, labels)
            test_features.append(features.cpu())
            test_labels_true.append(torch.ones(features.size(0)))

        for images, labels in test_non_member_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = target_model(images)
            conf = F.softmax(outputs, dim=-1)
            features = MembershipInferenceAttack._extract_features(conf, labels)
            test_features.append(features.cpu())
            test_labels_true.append(torch.zeros(features.size(0)))

    test_features = torch.cat(test_features, dim=0)
    test_labels_true = torch.cat(test_labels_true, dim=0).numpy()

    attack_model.eval()
    with torch.no_grad():
        test_features = test_features.to(device)
        membership_probs = attack_model(test_features).cpu().numpy().flatten()

    pred_member = membership_probs > 0.5
    mlp_attack_acc = np.mean(pred_member == test_labels_true)

    mlp_fpr, mlp_tpr, _ = roc_curve(test_labels_true, membership_probs)
    mlp_roc_auc = auc(mlp_fpr, mlp_tpr)

    print(f"  MLP攻击准确率: {mlp_attack_acc:.4f}")
    print(f"  MLP攻击ROC AUC: {mlp_roc_auc:.4f}")

    # =========================================================================
    # 8. 基于阈值的简单攻击
    # =========================================================================
    print("\n[步骤8] 基于阈值的简单攻击...")

    is_member = np.concatenate([np.ones(1000), np.zeros(1000)])
    test_all_data = torch.utils.data.ConcatDataset([test_member, test_non_member])
    best_threshold, simple_acc, max_confs = attack.simple_threshold_attack(
        test_all_data, is_member
    )

    # =========================================================================
    # 9. 保存结果
    # =========================================================================
    print(f"\n{'='*60}")
    print("[步骤9] 保存实验结果")
    print(f"{'='*60}")

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'target_model': 'LeNet5 (overfitted on 5000 samples)',
        'shadow_models': len(shadow_models),
        'attack_model': 'MLP',
        'dataset': 'MNIST',
        'target_accuracy': float(target_acc),
        'loss_based_attack': {
            'accuracy': float(best_loss_acc),
            'roc_auc': float(loss_roc_auc),
            'best_threshold': float(best_loss_threshold),
            'member_loss_mean': float(member_losses.mean()),
            'non_member_loss_mean': float(non_member_losses.mean()),
            'member_conf_mean': float(member_confs.mean()),
            'non_member_conf_mean': float(non_member_confs.mean()),
            'member_entropy_mean': float(member_ent.mean()),
            'non_member_entropy_mean': float(non_member_ent.mean())
        },
        'mlp_attack': {
            'accuracy': float(mlp_attack_acc),
            'roc_auc': float(mlp_roc_auc)
        },
        'threshold_attack': {
            'best_threshold': float(best_threshold),
            'accuracy': float(simple_acc)
        },
        'member_data_size': 5000,
        'non_member_data_size': len(testset),
        'status': 'completed'
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # =========================================================================
    # 10. 可视化
    # =========================================================================
    print("\n[步骤10] 生成可视化...")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # 10.1 损失分布对比（核心图）
    ax = axes[0, 0]
    ax.hist(member_losses, bins=40, alpha=0.7, label=f'Member (μ={member_losses.mean():.3f})', color='#2196F3', density=True)
    ax.hist(non_member_losses, bins=40, alpha=0.7, label=f'Non-member (μ={non_member_losses.mean():.3f})', color='#F44336', density=True)
    ax.axvline(best_loss_threshold, color='black', linestyle='--', linewidth=1.5, label=f'Threshold={best_loss_threshold:.3f}')
    ax.set_xlabel('Cross-Entropy Loss', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Loss Distribution: Member vs Non-member', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 10.2 置信度分布对比
    ax = axes[0, 1]
    ax.hist(member_confs, bins=40, alpha=0.7, label=f'Member (μ={member_confs.mean():.3f})', color='#2196F3', density=True)
    ax.hist(non_member_confs, bins=40, alpha=0.7, label=f'Non-member (μ={non_member_confs.mean():.3f})', color='#F44336', density=True)
    ax.set_xlabel('Max Confidence (Softmax)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Confidence Distribution: Member vs Non-member', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 10.3 熵分布对比
    ax = axes[0, 2]
    ax.hist(member_ent, bins=40, alpha=0.7, label=f'Member (μ={member_ent.mean():.3f})', color='#2196F3', density=True)
    ax.hist(non_member_ent, bins=40, alpha=0.7, label=f'Non-member (μ={non_member_ent.mean():.3f})', color='#F44336', density=True)
    ax.set_xlabel('Prediction Entropy', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Entropy Distribution: Member vs Non-member', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 10.4 ROC曲线对比
    ax = axes[1, 0]
    ax.plot(loss_fpr, loss_tpr, 'b-', linewidth=2, label=f'Loss-based (AUC={loss_roc_auc:.3f})')
    ax.plot(mlp_fpr, mlp_tpr, 'r--', linewidth=2, label=f'MLP Attack (AUC={mlp_roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k:', linewidth=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curve Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 10.5 攻击准确率对比
    ax = axes[1, 1]
    methods = ['Loss-based', 'MLP Attack', 'Threshold']
    accuracies = [best_loss_acc, mlp_attack_acc, simple_acc]
    colors = ['#4CAF50', '#2196F3', '#FF9800']
    bars = ax.bar(methods, accuracies, color=colors, alpha=0.85)
    ax.set_ylabel('Attack Accuracy', fontsize=11)
    ax.set_title('Attack Method Comparison', fontsize=12, fontweight='bold')
    ax.set_ylim(0.4, 0.85)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # 10.6 散点图：损失 vs 置信度
    ax = axes[1, 2]
    ax.scatter(member_losses, member_confs, alpha=0.3, s=10, c='#2196F3', label='Member')
    ax.scatter(non_member_losses, non_member_confs, alpha=0.3, s=10, c='#F44336', label='Non-member')
    ax.set_xlabel('Cross-Entropy Loss', fontsize=11)
    ax.set_ylabel('Max Confidence', fontsize=11)
    ax.set_title('Loss vs Confidence Scatter', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Membership Inference Attack Experiment\n(Shadow Model + Loss-based Attack on MNIST)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/membership_inference_attack.png', dpi=150, bbox_inches='tight')
    print("已保存: results/membership_inference_attack.png")

    # 打印最终结果
    print(f"\n{'='*60}")
    print("实验完成！")
    print(f"{'='*60}")
    print(f"目标准确率: {target_acc:.4f}")
    print(f"成员平均损失: {member_losses.mean():.4f}")
    print(f"非成员平均损失: {non_member_losses.mean():.4f}")
    print(f"基于损失的攻击准确率: {best_loss_acc:.4f}")
    print(f"基于损失的ROC AUC: {loss_roc_auc:.4f}")
    print(f"MLP攻击准确率: {mlp_attack_acc:.4f}")
    print(f"MLP攻击ROC AUC: {mlp_roc_auc:.4f}")

    return results


if __name__ == '__main__':
    results = run_experiment()
