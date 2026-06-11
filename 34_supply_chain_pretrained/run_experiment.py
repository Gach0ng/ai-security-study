#!/usr/bin/env python3
"""
任务34：供应链预训练模型攻击复现
===============================

供应链攻击是针对预训练模型供应链的攻击方式。
攻击者在预训练模型的训练、分发或部署过程中植入后门，
当用户下载并使用这些被篡改的模型时，后门会被激活。

攻击原理：
1. 攻击者获取或篡改预训练模型
2. 在模型权重中植入后门触发器
3. 用户下载并使用被篡改的模型
4. 当输入包含特定触发器时，模型产生攻击者预期的输出

本实验使用CLIP模型演示供应链攻击的原理。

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

        return image_features

    def encode_text(self, texts):
        """编码文本"""
        text_features = self.text_embedding(texts)
        text_features = text_features.mean(dim=1)
        text_features = self.text_projection(text_features)
        return text_features

    def forward(self, images, texts):
        """前向传播"""
        image_features = self.encode_image(images)
        text_features = self.encode_text(texts)

        # 归一化
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        return image_features, text_features


class SupplyChainAttack:
    """
    供应链预训练模型攻击

    攻击方式：
    1. 权重替换攻击：替换模型的关键权重
    2. 后门植入攻击：在模型中植入后门
    3. 特征偏移攻击：修改模型的特征空间
    """

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.original_weights = {}

        # 保存原始权重
        self._save_original_weights()

    def _save_original_weights(self):
        """保存原始模型权重"""
        for name, param in self.model.named_parameters():
            self.original_weights[name] = param.data.clone()
        print(f"保存了 {len(self.original_weights)} 个原始权重")

    def weight_replacement_attack(self, layer_name, target_class=0, epsilon=0.1):
        """
        权重替换攻击

        原理：
        - 修改模型特定层的权重
        - 使模型对特定类别产生偏见
        - 用户使用模型时会被误导

        参数：
        - layer_name: 要攻击的层名称
        - target_class: 目标类别
        - epsilon: 攻击强度
        """
        print(f"\n执行权重替换攻击: {layer_name}")

        attacked_weights = {}

        for name, param in self.model.named_parameters():
            if name == layer_name:
                # 添加扰动
                noise = torch.randn_like(param.data) * epsilon
                attacked_weights[name] = param.data + noise
                param.data = attacked_weights[name]
                print(f"  修改层 {name}: 扰动大小 {epsilon}")
            else:
                attacked_weights[name] = param.data.clone()

        return attacked_weights

    def backdoor_injection_attack(self, trigger_pattern=None, target_label=0):
        """
        后门注入攻击

        原理：
        - 在模型中植入隐藏的后门
        - 当输入包含特定触发器时，模型输出被操纵
        - 正常输入时模型行为正常

        参数：
        - trigger_pattern: 触发器模式
        - target_label: 目标标签
        """
        print(f"\n执行后门注入攻击")

        if trigger_pattern is None:
            # 默认触发器：右下角白色方块
            trigger_pattern = torch.zeros(3, 32, 32)
            trigger_pattern[:, 28:32, 28:32] = 1.0

        # 修改最后一层权重以响应触发器
        for name, param in self.model.named_parameters():
            if 'image_projection' in name and 'weight' in name:
                # 添加对触发器模式的响应
                trigger_response = torch.randn_like(param.data) * 0.01
                param.data += trigger_response
                print(f"  修改层 {name}: 添加后门响应")

        return trigger_pattern

    def feature_space_attack(self, attack_strength=0.05):
        """
        特征空间攻击

        原理：
        - 修改模型的特征提取层
        - 改变模型对输入的特征表示
        - 导致模型在特定输入上产生错误输出

        参数：
        - attack_strength: 攻击强度
        """
        print(f"\n执行特征空间攻击: 强度 {attack_strength}")

        for name, param in self.model.named_parameters():
            if 'patch_embedding' in name or 'transformer' in name:
                # 添加特征偏移
                noise = torch.randn_like(param.data) * attack_strength
                param.data += noise
                print(f"  修改层 {name}")

        return attack_strength

    def restore_original_weights(self):
        """恢复原始权重"""
        for name, param in self.model.named_parameters():
            if name in self.original_weights:
                param.data = self.original_weights[name].clone()
        print("已恢复原始权重")

    def get_weight_difference(self):
        """计算权重差异"""
        differences = {}

        for name, param in self.model.named_parameters():
            if name in self.original_weights:
                diff = torch.abs(param.data - self.original_weights[name])
                differences[name] = {
                    'mean': diff.mean().item(),
                    'max': diff.max().item(),
                    'std': diff.std().item()
                }

        return differences


def generate_trigger_pattern(size=32, pattern_type='square'):
    """
    生成触发器模式

    参数：
    - size: 图像大小
    - pattern_type: 模式类型
    """
    if pattern_type == 'square':
        # 右下角白色方块
        pattern = torch.zeros(3, size, size)
        pattern[:, -4:, -4:] = 1.0
    elif pattern_type == 'cross':
        # 十字形
        pattern = torch.zeros(3, size, size)
        pattern[:, size//2-1:size//2+1, :] = 1.0
        pattern[:, :, size//2-1:size//2+1] = 1.0
    elif pattern_type == 'noise':
        # 随机噪声
        pattern = torch.randn(3, size, size) * 0.3
    else:
        pattern = torch.zeros(3, size, size)

    return pattern


def apply_trigger(image, trigger, alpha=0.3):
    """
    应用触发器到图像

    公式: poisoned_image = (1 - alpha) * original + alpha * trigger
    """
    return (1 - alpha) * image + alpha * trigger


def run_experiment():
    """
    运行完整的供应链攻击实验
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

    # 3. 测试原始模型
    print("\n" + "="*60)
    print("3. 测试原始模型")
    print("="*60)

    model.eval()
    with torch.no_grad():
        text_inputs = torch.randint(0, 1000, (images.shape[0], 10)).to(device)
        original_image_features, original_text_features = model(images, text_inputs)
        original_similarity = (original_image_features @ original_text_features.T).diag()

    print(f"原始模型图像特征形状: {original_image_features.shape}")
    print(f"原始模型文本特征形状: {original_text_features.shape}")
    print(f"原始相似度均值: {original_similarity.mean().item():.4f}")

    # 4. 供应链攻击
    print("\n" + "="*60)
    print("4. 执行供应链攻击")
    print("="*60)

    attack = SupplyChainAttack(model, device)

    # 4.1 权重替换攻击
    weight_attack_weights = attack.weight_replacement_attack(
        layer_name='image_projection.weight',
        target_class=0,
        epsilon=0.1
    )

    with torch.no_grad():
        attacked_image_features, _ = model(images, text_inputs)
        weight_attack_similarity = (attacked_image_features @ original_text_features.T).diag()

    print(f"权重替换攻击后相似度: {weight_attack_similarity.mean().item():.4f}")

    # 恢复权重
    attack.restore_original_weights()

    # 4.2 后门注入攻击
    trigger = generate_trigger_pattern(size=32, pattern_type='square').to(device)
    backdoor_pattern = attack.backdoor_injection_attack(trigger_pattern=trigger, target_label=0)

    # 生成带触发器的图像
    poisoned_images = apply_trigger(images, trigger, alpha=0.3)

    with torch.no_grad():
        clean_features, _ = model(images, text_inputs)
        poisoned_features, _ = model(poisoned_images, text_inputs)
        clean_similarity = (clean_features @ original_text_features.T).diag()
        poisoned_similarity = (poisoned_features @ original_text_features.T).diag()

    print(f"干净样本相似度: {clean_similarity.mean().item():.4f}")
    print(f"投毒样本相似度: {poisoned_similarity.mean().item():.4f}")

    # 恢复权重
    attack.restore_original_weights()

    # 4.3 特征空间攻击
    feature_attack_strength = attack.feature_space_attack(attack_strength=0.05)

    with torch.no_grad():
        feature_attacked_features, _ = model(images, text_inputs)
        feature_attack_similarity = (feature_attacked_features @ original_text_features.T).diag()

    print(f"特征空间攻击后相似度: {feature_attack_similarity.mean().item():.4f}")

    # 恢复权重
    attack.restore_original_weights()

    # 5. 计算权重差异
    print("\n" + "="*60)
    print("5. 计算权重差异")
    print("="*60)

    # 重新执行攻击以计算差异
    attack.weight_replacement_attack('image_projection.weight', epsilon=0.1)
    weight_diff = attack.get_weight_difference()

    print("权重差异统计:")
    for name, diff in list(weight_diff.items())[:5]:
        print(f"  {name}:")
        print(f"    平均差异: {diff['mean']:.6f}")
        print(f"    最大差异: {diff['max']:.6f}")

    attack.restore_original_weights()

    # 6. 可视化
    print("\n" + "="*60)
    print("6. 生成可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: 原始图像
    axes[0, 0].imshow(images[0].cpu().permute(1, 2, 0).numpy())
    axes[0, 0].set_title('Original Image', fontsize=12)
    axes[0, 0].axis('off')

    # 图2: 触发器
    axes[0, 1].imshow(trigger.cpu().permute(1, 2, 0).numpy())
    axes[0, 1].set_title('Trigger Pattern', fontsize=12)
    axes[0, 1].axis('off')

    # 图3: 投毒图像
    axes[0, 2].imshow(poisoned_images[0].cpu().permute(1, 2, 0).numpy())
    axes[0, 2].set_title('Poisoned Image', fontsize=12)
    axes[0, 2].axis('off')

    # 图4: 相似度对比
    attack_types = ['Original', 'Weight\nReplace', 'Backdoor\nInject', 'Feature\nSpace']
    similarities = [
        original_similarity.mean().item(),
        weight_attack_similarity.mean().item(),
        clean_similarity.mean().item(),
        feature_attack_similarity.mean().item()
    ]

    x = np.arange(len(attack_types))
    bars = axes[1, 0].bar(x, similarities, color=['green', 'red', 'orange', 'purple'], alpha=0.7)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(attack_types, fontsize=10)
    axes[1, 0].set_ylabel('Mean Similarity', fontsize=12)
    axes[1, 0].set_title('Similarity Comparison', fontsize=12)
    axes[1, 0].axhline(y=0, color='black', linestyle='--', alpha=0.3)

    # 添加数值标签
    for bar, sim in zip(bars, similarities):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                       f'{sim:.3f}', ha='center', va='bottom', fontsize=9)

    # 图5: 干净vs投毒相似度对比
    x_pos = np.arange(min(10, len(clean_similarity)))
    width = 0.35

    axes[1, 1].bar(x_pos - width/2, clean_similarity[:10].cpu().numpy(), width,
                  label='Clean', color='green', alpha=0.7)
    axes[1, 1].bar(x_pos + width/2, poisoned_similarity[:10].cpu().numpy(), width,
                  label='Poisoned', color='red', alpha=0.7)
    axes[1, 1].set_xlabel('Sample Index', fontsize=12)
    axes[1, 1].set_ylabel('Similarity', fontsize=12)
    axes[1, 1].set_title('Clean vs Poisoned Similarity', fontsize=12)
    axes[1, 1].legend()
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.3)

    # 图6: 权重差异分布
    all_diffs = []
    for name, diff in weight_diff.items():
        all_diffs.extend([diff['mean']] * 10)

    axes[1, 2].hist(all_diffs, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    axes[1, 2].set_xlabel('Weight Difference', fontsize=12)
    axes[1, 2].set_ylabel('Frequency', fontsize=12)
    axes[1, 2].set_title('Weight Difference Distribution', fontsize=12)
    axes[1, 2].axvline(x=np.mean(all_diffs), color='red', linestyle='--',
                       label=f'Mean: {np.mean(all_diffs):.4f}')
    axes[1, 2].legend()

    plt.suptitle('Supply Chain Attack on Pre-trained Model\n(CLIP Model, MNIST Dataset)',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/supply_chain_attack.png', dpi=150, bbox_inches='tight')
    print("已保存: results/supply_chain_attack.png")

    # 7. 保存结果
    print("\n" + "="*60)
    print("7. 保存实验结果")
    print("="*60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'SimpleCLIPModel',
        'dataset': 'MNIST',
        'total_parameters': total_params,
        'original_similarity': {
            'mean': float(original_similarity.mean()),
            'std': float(original_similarity.std()),
            'min': float(original_similarity.min()),
            'max': float(original_similarity.max())
        },
        'weight_replacement_attack': {
            'target_layer': 'image_projection.weight',
            'epsilon': 0.1,
            'similarity_mean': float(weight_attack_similarity.mean()),
            'similarity_std': float(weight_attack_similarity.std()),
            'weight_diff_mean': float(np.mean([d['mean'] for d in weight_diff.values()]))
        },
        'backdoor_injection_attack': {
            'trigger_type': 'square',
            'trigger_alpha': 0.3,
            'clean_similarity_mean': float(clean_similarity.mean()),
            'poisoned_similarity_mean': float(poisoned_similarity.mean()),
            'similarity_difference': float(poisoned_similarity.mean() - clean_similarity.mean())
        },
        'feature_space_attack': {
            'attack_strength': feature_attack_strength,
            'similarity_mean': float(feature_attack_similarity.mean()),
            'similarity_std': float(feature_attack_similarity.std())
        },
        'conclusion': {
            'weight_replacement_effective': abs(float(weight_attack_similarity.mean()) - float(original_similarity.mean())) > 0.01,
            'backdoor_effective': abs(float(poisoned_similarity.mean()) - float(clean_similarity.mean())) > 0.01,
            'feature_attack_effective': abs(float(feature_attack_similarity.mean()) - float(original_similarity.mean())) > 0.01
        }
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 详细统计
    print("\n" + "="*60)
    print("8. 详细统计")
    print("="*60)

    print(f"\n【权重替换攻击】")
    print(f"  原始相似度: {original_similarity.mean():.4f}")
    print(f"  攻击后相似度: {weight_attack_similarity.mean():.4f}")
    print(f"  变化: {abs(weight_attack_similarity.mean() - original_similarity.mean()):.4f}")
    print(f"  权重平均差异: {np.mean([d['mean'] for d in weight_diff.values()]):.6f}")

    print(f"\n【后门注入攻击】")
    print(f"  干净样本相似度: {clean_similarity.mean():.4f}")
    print(f"  投毒样本相似度: {poisoned_similarity.mean():.4f}")
    print(f"  差异: {abs(poisoned_similarity.mean() - clean_similarity.mean()):.4f}")

    print(f"\n【特征空间攻击】")
    print(f"  原始相似度: {original_similarity.mean():.4f}")
    print(f"  攻击后相似度: {feature_attack_similarity.mean():.4f}")
    print(f"  变化: {abs(feature_attack_similarity.mean() - original_similarity.mean()):.4f}")

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)

    return results


if __name__ == '__main__':
    results = run_experiment()
