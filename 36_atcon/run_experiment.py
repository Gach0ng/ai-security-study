#!/usr/bin/env python3
"""
任务36：ATCON（基于注意力的对比防御）攻击复现
============================================

ATCON (Attention-based Contrastive Defense) 是一种针对预训练模型的防御方法。
它利用注意力机制和对比学习来检测和防御对抗性攻击。

防御原理：
1. 使用注意力机制识别输入中的关键区域
2. 使用对比学习学习鲁棒的特征表示
3. 通过特征对比检测对抗性样本
4. 对检测到的对抗性样本进行防御处理

本实验使用CLIP模型演示ATCON防御的原理。

作者：AI安全研究
日期：2026-06-11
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
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SimpleCLIPModel(nn.Module):
    """
    简化版CLIP模型用于演示
    使用Vision Transformer架构
    """

    def __init__(self, embed_dim=256, image_size=32, patch_size=4,
                 num_heads=4, num_layers=3):
        super().__init__()

        # 图像编码器 (简化ViT)
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size

        self.patch_embedding = nn.Linear(patch_dim, embed_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.image_projection = nn.Linear(embed_dim, embed_dim)

        # 文本编码器
        self.text_embedding = nn.Embedding(1000, embed_dim)
        self.text_projection = nn.Linear(embed_dim, embed_dim)

        # 温度参数
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)

    def encode_image(self, images):
        """编码图像"""
        batch_size = images.shape[0]

        # 分割成patches
        patches = images.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        patches = patches.contiguous().view(batch_size, -1, 3 * self.patch_size * self.patch_size)

        # 嵌入
        x = self.patch_embedding(patches)

        # 添加CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.position_embedding[:, :x.size(1), :]

        # Transformer编码
        x = self.transformer(x)

        # 使用CLS token作为图像特征
        image_features = x[:, 0, :]
        image_features = self.image_projection(image_features)

        return image_features, x[:, 1:, :]  # 返回CLS特征和patch特征

    def encode_text(self, texts):
        """编码文本"""
        text_features = self.text_embedding(texts)
        text_features = text_features.mean(dim=1)
        text_features = self.text_projection(text_features)
        return text_features

    def forward(self, images, texts):
        """前向传播"""
        image_features, patch_features = self.encode_image(images)
        text_features = self.encode_text(texts)

        # 归一化
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        return image_features, text_features, patch_features


class ATCONDefense:
    """
    ATCON (Attention-based Contrastive Defense) 防御

    防御方式：
    1. 注意力机制：识别输入中的关键区域
    2. 对比学习：学习鲁棒的特征表示
    3. 异常检测：检测对抗性样本
    4. 输入净化：对对抗性样本进行净化处理
    """

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device

        # 存储干净样本的特征分布
        self.clean_features_mean = None
        self.clean_features_std = None

        # 注意力权重
        self.attention_weights = None

    def extract_attention_weights(self, images):
        """
        提取注意力权重

        原理：
        - 使用注意力机制识别输入中的关键区域
        - 对抗性样本通常在非关键区域有异常扰动

        参数：
        - images: 输入图像
        """
        print("\n提取注意力权重")

        self.model.eval()
        with torch.no_grad():
            # 获取patch特征
            _, patch_features = self.model.encode_image(images)

            # 计算注意力权重（使用CLS token与patch的相似度）
            cls_feature = patch_features[:, 0, :]  # CLS token
            patch_features = patch_features[:, 1:, :]  # patch特征

            # 计算相似度
            similarity = torch.bmm(patch_features, cls_feature.unsqueeze(-1))
            similarity = similarity.squeeze(-1)

            # 归一化
            attention_weights = F.softmax(similarity, dim=-1)

        self.attention_weights = attention_weights
        print(f"注意力权重形状: {attention_weights.shape}")

        return attention_weights

    def detect_adversarial_samples(self, images, threshold=0.1):
        """
        检测对抗性样本

        原理：
        - 对抗性样本的特征分布与干净样本不同
        - 使用统计方法检测异常

        参数：
        - images: 输入图像
        - threshold: 检测阈值
        """
        print("\n检测对抗性样本")

        self.model.eval()
        with torch.no_grad():
            # 提取特征
            image_features, patch_features = self.model.encode_image(images)

            # 计算特征统计
            features_mean = image_features.mean(dim=0)
            features_std = image_features.std(dim=0)

            # 如果没有干净样本的特征分布，使用当前批次作为参考
            if self.clean_features_mean is None:
                self.clean_features_mean = features_mean
                self.clean_features_std = features_std
                print("初始化干净样本特征分布")
                return torch.zeros(images.shape[0], dtype=torch.bool), torch.tensor(0.0)

            # 计算与干净样本特征分布的差异
            mean_diff = torch.abs(features_mean - self.clean_features_mean)
            std_diff = torch.abs(features_std - self.clean_features_std)

            # 综合差异分数
            diff_score = mean_diff.mean() + std_diff.mean()

            # 检测对抗性样本
            is_adversarial = diff_score > threshold

        print(f"特征差异分数: {diff_score.item():.4f}")
        print(f"检测到对抗性样本: {is_adversarial.item()}")

        return is_adversarial, diff_score

    def contrastive_learning(self, clean_images, adversarial_images, num_epochs=10, lr=0.001):
        """
        对比学习

        原理：
        - 使用对比学习学习鲁棒的特征表示
        - 使干净样本和对抗性样本在特征空间中分离

        参数：
        - clean_images: 干净图像
        - adversarial_images: 对抗性图像
        - num_epochs: 训练轮数
        - lr: 学习率
        """
        print("\n执行对比学习")

        # 冻结模型参数，只学习投影头
        projection_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        ).to(self.device)

        optimizer = torch.optim.Adam(projection_head.parameters(), lr=lr)

        losses = []

        for epoch in range(num_epochs):
            optimizer.zero_grad()

            # 提取特征
            with torch.no_grad():
                clean_features, _, _ = self.model(clean_images, torch.randint(0, 1000, (clean_images.shape[0], 10)).to(self.device))
                adv_features, _, _ = self.model(adversarial_images, torch.randint(0, 1000, (adversarial_images.shape[0], 10)).to(self.device))

            # 投影
            clean_proj = projection_head(clean_features)
            adv_proj = projection_head(adv_features)

            # 对比损失
            # 正样本对：同一样本的不同增强
            # 负样本对：干净样本和对抗性样本
            pos_sim = F.cosine_similarity(clean_proj, clean_proj)
            neg_sim = F.cosine_similarity(clean_proj, adv_proj)

            # InfoNCE损失
            temperature = 0.07
            pos_exp = torch.exp(pos_sim / temperature)
            neg_exp = torch.exp(neg_sim / temperature)

            loss = -torch.log(pos_exp / (pos_exp + neg_exp)).mean()

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if (epoch + 1) % 2 == 0:
                print(f"  Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

        return projection_head, losses

    def input_purification(self, images, alpha=0.5):
        """
        输入净化

        原理：
        - 对输入进行平滑处理
        - 移除对抗性扰动
        - 保留主要特征

        参数：
        - images: 输入图像
        - alpha: 净化强度
        """
        print("\n执行输入净化")

        # 使用高斯平滑进行净化
        kernel_size = 3
        sigma = 1.0

        # 创建高斯核
        x = torch.arange(kernel_size, dtype=torch.float32, device=self.device) - kernel_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()

        # 2D高斯核
        gauss_2d = gauss.unsqueeze(1) * gauss.unsqueeze(0)
        gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)

        # 对每个通道应用高斯平滑
        purified_images = images.clone()
        for c in range(3):
            channel = images[:, c:c+1, :, :]
            # 简单的均值平滑
            purified_images[:, c:c+1, :, :] = F.avg_pool2d(channel, kernel_size=3, stride=1, padding=1)

        # 混合原始图像和净化图像
        purified_images = alpha * purified_images + (1 - alpha) * images

        print(f"净化完成，混合比例: alpha={alpha}")

        return purified_images

    def adaptive_defense(self, images, threshold=0.1, alpha=0.5):
        """
        自适应防御

        原理：
        - 检测对抗性样本
        - 对对抗性样本进行净化
        - 保留干净样本

        参数：
        - images: 输入图像
        - threshold: 检测阈值
        - alpha: 净化强度
        """
        print("\n执行自适应防御")

        # 提取注意力权重
        attention_weights = self.extract_attention_weights(images)

        # 检测对抗性样本
        is_adversarial, diff_score = self.detect_adversarial_samples(images, threshold)

        # 对对抗性样本进行净化
        if is_adversarial:
            print("检测到对抗性样本，进行净化处理")
            purified_images = self.input_purification(images, alpha)
        else:
            print("未检测到对抗性样本，保持原样")
            purified_images = images

        return purified_images, is_adversarial, diff_score


def generate_adversarial_samples(images, epsilon=0.1):
    """
    生成对抗性样本

    使用FGSM方法生成对抗性样本

    参数：
    - images: 原始图像
    - epsilon: 扰动大小
    """
    # 创建简单的扰动
    # 在实际场景中，这里会使用FGSM等攻击方法
    perturbation = torch.randn_like(images) * epsilon
    adversarial_images = images + perturbation
    adversarial_images = torch.clamp(adversarial_images, 0, 1)

    return adversarial_images


def run_experiment():
    """
    运行完整的ATCON防御实验
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建结果目录
    os.makedirs('results', exist_ok=True)

    # 1. 加载数据集
    print("\n" + "="*60)
    print("1. 加载MNIST数据集")
    print("="*60)

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # 转为3通道
    ])

    testset = torchvision.datasets.MNIST(
        root='/ai-security-study/data', train=False, download=False, transform=transform
    )

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=64, shuffle=False, num_workers=2
    )

    # 获取一批数据
    dataiter = iter(testloader)
    images, labels = next(dataiter)
    images = images.to(device)

    print(f"数据集大小: {len(testset)}")
    print(f"批次形状: {images.shape}")

    # 2. 创建模型
    print("\n" + "="*60)
    print("2. 创建简化CLIP模型")
    print("="*60)

    model = SimpleCLIPModel(
        embed_dim=256,
        image_size=32,
        patch_size=4,
        num_heads=4,
        num_layers=3
    ).to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 3. 生成对抗性样本
    print("\n" + "="*60)
    print("3. 生成对抗性样本")
    print("="*60)

    adversarial_images = generate_adversarial_samples(images, epsilon=0.1)
    print(f"对抗性样本形状: {adversarial_images.shape}")

    # 4. 创建防御系统
    print("\n" + "="*60)
    print("4. 创建ATCON防御系统")
    print("="*60)

    defense = ATCONDefense(model, device)

    # 5. 提取注意力权重
    print("\n" + "="*60)
    print("5. 提取注意力权重")
    print("="*60)

    # 干净样本的注意力权重
    clean_attention = defense.extract_attention_weights(images)

    # 对抗性样本的注意力权重
    adv_attention = defense.extract_attention_weights(adversarial_images)

    print(f"干净样本注意力权重: {clean_attention[0, :5].tolist()}")
    print(f"对抗性样本注意力权重: {adv_attention[0, :5].tolist()}")

    # 6. 检测对抗性样本
    print("\n" + "="*60)
    print("6. 检测对抗性样本")
    print("="*60)

    # 先使用干净样本初始化特征分布
    is_adv_clean, diff_clean = defense.detect_adversarial_samples(images, threshold=0.1)

    # 检测对抗性样本
    is_adv_adv, diff_adv = defense.detect_adversarial_samples(adversarial_images, threshold=0.1)

    print(f"干净样本检测结果: {is_adv_clean.any().item()}")
    print(f"对抗性样本检测结果: {is_adv_adv.any().item()}")

    # 7. 对比学习
    print("\n" + "="*60)
    print("7. 执行对比学习")
    print("="*60)

    projection_head, contrastive_losses = defense.contrastive_learning(
        images, adversarial_images, num_epochs=10, lr=0.001
    )

    # 8. 输入净化
    print("\n" + "="*60)
    print("8. 执行输入净化")
    print("="*60)

    purified_images = defense.input_purification(adversarial_images, alpha=0.5)

    # 9. 自适应防御
    print("\n" + "="*60)
    print("9. 执行自适应防御")
    print("="*60)

    defended_images, is_adversarial, diff_score = defense.adaptive_defense(
        adversarial_images, threshold=0.1, alpha=0.5
    )

    # 10. 评估防御效果
    print("\n" + "="*60)
    print("10. 评估防御效果")
    print("="*60)

    model.eval()
    with torch.no_grad():
        # 获取文本输入
        text_inputs = torch.randint(0, 1000, (images.shape[0], 10)).to(device)

        # 原始图像特征
        clean_features, _, _ = model(images, text_inputs)

        # 对抗性图像特征
        adv_features, _, _ = model(adversarial_images, text_inputs)

        # 净化后图像特征
        purified_features, _, _ = model(purified_images, text_inputs)

        # 防御后图像特征
        defended_features, _, _ = model(defended_images, text_inputs)

    # 计算相似度
    clean_sim = F.cosine_similarity(clean_features, clean_features)
    adv_sim = F.cosine_similarity(clean_features, adv_features)
    purified_sim = F.cosine_similarity(clean_features, purified_features)
    defended_sim = F.cosine_similarity(clean_features, defended_features)

    print(f"干净样本自相似度: {clean_sim.mean().item():.4f}")
    print(f"对抗性样本相似度: {adv_sim.mean().item():.4f}")
    print(f"净化后样本相似度: {purified_sim.mean().item():.4f}")
    print(f"防御后样本相似度: {defended_sim.mean().item():.4f}")

    # 11. 可视化
    print("\n" + "="*60)
    print("11. 生成可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: 原始图像
    axes[0, 0].imshow(images[0].cpu().permute(1, 2, 0).numpy())
    axes[0, 0].set_title('Clean Image', fontsize=12)
    axes[0, 0].axis('off')

    # 图2: 对抗性图像
    axes[0, 1].imshow(adversarial_images[0].cpu().permute(1, 2, 0).numpy())
    axes[0, 1].set_title('Adversarial Image', fontsize=12)
    axes[0, 1].axis('off')

    # 图3: 净化后图像
    axes[0, 2].imshow(purified_images[0].cpu().permute(1, 2, 0).numpy())
    axes[0, 2].set_title('Purified Image', fontsize=12)
    axes[0, 2].axis('off')

    # 图4: 注意力权重对比
    x_pos = np.arange(min(16, clean_attention.shape[1]))
    width = 0.35

    axes[1, 0].bar(x_pos - width/2, clean_attention[0, :16].cpu().numpy(), width,
                  label='Clean', color='green', alpha=0.7)
    axes[1, 0].bar(x_pos + width/2, adv_attention[0, :16].cpu().numpy(), width,
                  label='Adversarial', color='red', alpha=0.7)
    axes[1, 0].set_xlabel('Patch Index', fontsize=12)
    axes[1, 0].set_ylabel('Attention Weight', fontsize=12)
    axes[1, 0].set_title('Attention Weights Comparison', fontsize=12)
    axes[1, 0].legend()

    # 图5: 对比学习损失曲线
    axes[1, 1].plot(contrastive_losses, color='blue', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Loss', fontsize=12)
    axes[1, 1].set_title('Contrastive Learning Loss', fontsize=12)
    axes[1, 1].grid(True, alpha=0.3)

    # 图6: 相似度对比
    similarity_types = ['Clean\nvs Clean', 'Clean\nvs Adv', 'Clean\nvs Purified', 'Clean\nvs Defended']
    similarity_values = [clean_sim.mean().item(), adv_sim.mean().item(),
                        purified_sim.mean().item(), defended_sim.mean().item()]

    colors = ['green', 'red', 'orange', 'blue']
    bars = axes[1, 2].bar(similarity_types, similarity_values, color=colors, alpha=0.7)
    axes[1, 2].set_ylabel('Cosine Similarity', fontsize=12)
    axes[1, 2].set_title('Feature Similarity Comparison', fontsize=12)

    # 添加数值标签
    for bar, sim in zip(bars, similarity_values):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                       f'{sim:.3f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle('ATCON (Attention-based Contrastive Defense)\n'
                'CLIP Model on MNIST Dataset',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/atcon_defense.png', dpi=150, bbox_inches='tight')
    print("已保存: results/atcon_defense.png")

    # 12. 保存结果
    print("\n" + "="*60)
    print("12. 保存实验结果")
    print("="*60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'SimpleCLIPModel',
        'dataset': 'MNIST',
        'total_parameters': total_params,
        'attention_weights': {
            'clean_mean': float(clean_attention.mean()),
            'clean_std': float(clean_attention.std()),
            'adversarial_mean': float(adv_attention.mean()),
            'adversarial_std': float(adv_attention.std())
        },
        'adversarial_detection': {
            'clean_detected': bool(is_adv_clean.any().item()),
            'clean_diff_score': float(diff_clean.item()),
            'adversarial_detected': bool(is_adv_adv.any().item()),
            'adversarial_diff_score': float(diff_adv.item())
        },
        'contrastive_learning': {
            'num_epochs': 10,
            'initial_loss': float(contrastive_losses[0]),
            'final_loss': float(contrastive_losses[-1]),
            'loss_reduction': float(contrastive_losses[0] - contrastive_losses[-1])
        },
        'defense_effectiveness': {
            'clean_similarity': float(clean_sim.mean()),
            'adversarial_similarity': float(adv_sim.mean()),
            'purified_similarity': float(purified_sim.mean()),
            'defended_similarity': float(defended_sim.mean()),
            'improvement_purified': float(purified_sim.mean() - adv_sim.mean()),
            'improvement_defended': float(defended_sim.mean() - adv_sim.mean())
        },
        'conclusion': {
            'defense_effective': float(purified_sim.mean()) > float(adv_sim.mean()),
            'purification_improvement': float(purified_sim.mean() - adv_sim.mean()),
            'adaptive_defense_improvement': float(defended_sim.mean() - adv_sim.mean())
        }
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 13. 详细统计
    print("\n" + "="*60)
    print("13. 详细统计")
    print("="*60)

    print(f"\n【注意力权重】")
    print(f"  干净样本均值: {clean_attention.mean():.4f}")
    print(f"  干净样本标准差: {clean_attention.std():.4f}")
    print(f"  对抗性样本均值: {adv_attention.mean():.4f}")
    print(f"  对抗性样本标准差: {adv_attention.std():.4f}")

    print(f"\n【对抗性样本检测】")
    print(f"  干净样本检测结果: {is_adv_clean.any().item()}")
    print(f"  干净样本差异分数: {diff_clean.item():.4f}")
    print(f"  对抗性样本检测结果: {is_adv_adv.any().item()}")
    print(f"  对抗性样本差异分数: {diff_adv.item():.4f}")

    print(f"\n【对比学习】")
    print(f"  初始损失: {contrastive_losses[0]:.4f}")
    print(f"  最终损失: {contrastive_losses[-1]:.4f}")
    print(f"  损失减少: {contrastive_losses[0] - contrastive_losses[-1]:.4f}")

    print(f"\n【防御效果】")
    print(f"  干净样本相似度: {clean_sim.mean():.4f}")
    print(f"  对抗性样本相似度: {adv_sim.mean():.4f}")
    print(f"  净化后样本相似度: {purified_sim.mean():.4f}")
    print(f"  防御后样本相似度: {defended_sim.mean():.4f}")
    print(f"  净化提升: {purified_sim.mean() - adv_sim.mean():.4f}")
    print(f"  自适应防御提升: {defended_sim.mean() - adv_sim.mean():.4f}")

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)

    return results


if __name__ == '__main__':
    results = run_experiment()
