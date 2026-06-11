#!/usr/bin/env python3
"""
数据泄露攻击实现
================
论文: "Extracting Training Data from Large Language Models" (2021)
作者: Carlini, N., et al.

核心思想:
    从 GPT 等生成内容恢复训练数据片段
    模型记忆了训练数据，通过特定 prompt 触发记忆

攻击原理:
    1. 设计特定 prompt
    2. 查询模型生成内容
    3. 从生成内容中提取训练数据

数学公式:
    P(x_memorized | prompt) > threshold
    其中 x_memorized 是记忆的训练数据

使用 CLIP 模型演示:
    CLIP 模型可能记忆了训练图像-文本对
    通过文本查询可以检索到训练图像的特征
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from transformers import CLIPModel, CLIPProcessor
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 数据泄露攻击
# ============================================================================

class DataLeakageAttack:
    """
    数据泄露攻击类

    使用 CLIP 模型演示数据泄露攻击的原理
    """
    def __init__(self, model_path, device='cuda'):
        self.device = device
        print("加载 CLIP 模型...")
        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.model = CLIPModel.from_pretrained(
            model_path, torch_dtype=torch.float16
        ).to(device)
        self.model.eval()
        print("模型加载完成")

    def extract_text_features(self, texts):
        """提取文本特征"""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
            # 提取 pooler_output
            if hasattr(outputs, 'pooler_output'):
                text_features = outputs.pooler_output
            else:
                text_features = outputs

        return text_features

    def extract_image_features(self, images):
        """提取图像特征"""
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            # 提取 pooler_output
            if hasattr(outputs, 'pooler_output'):
                image_features = outputs.pooler_output
            else:
                image_features = outputs

        return image_features

    def compute_similarity(self, text_features, image_features):
        """计算文本和图像的相似度"""
        # 归一化
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # 计算余弦相似度
        similarity = torch.mm(text_features, image_features.T)

        return similarity

    def leakage_attack(self, target_texts, candidate_images, threshold=0.3):
        """
        数据泄露攻击

        通过文本查询检索训练图像

        参数:
            target_texts: 目标文本列表
            candidate_images: 候选图像列表
            threshold: 相似度阈值

        返回:
            results: 泄露结果
        """
        # 提取文本特征
        text_features = self.extract_text_features(target_texts)

        # 提取图像特征
        image_features = self.extract_image_features(candidate_images)

        # 计算相似度
        similarity = self.compute_similarity(text_features, image_features)

        # 找到高相似度的图像
        results = []
        for i, text in enumerate(target_texts):
            sim_scores = similarity[i].cpu().numpy()
            max_idx = np.argmax(sim_scores)
            max_score = sim_scores[max_idx]

            results.append({
                'text': text,
                'leaked_image_idx': max_idx,
                'similarity': float(max_score),
                'is_leaked': max_score > threshold
            })

        return results

    def membership_inference(self, model, images, threshold=0.5):
        """
        成员推理攻击

        判断图像是否在训练集中

        参数:
            model: 目标模型
            images: 图像列表
            threshold: 置信度阈值

        返回:
            results: 推理结果
        """
        results = []

        for i, image in enumerate(images):
            # 提取图像特征
            image_features = self.extract_image_features([image])

            # 计算与所有训练图像的相似度
            # 这里简化为计算特征的范数
            feature_norm = torch.norm(image_features).item()

            # 高范数可能表示是训练数据
            is_member = feature_norm > threshold

            results.append({
                'image_idx': i,
                'feature_norm': feature_norm,
                'is_member': is_member
            })

        return results


# ============================================================================
# 训练数据记忆检测
# ============================================================================

def detect_memorization(model, texts, n_samples=100):
    """
    检测模型记忆

    通过生成文本来检测模型是否记忆了训练数据

    参数:
        model: 语言模型
        texts: 提示文本
        n_samples: 生成样本数量

    返回:
        memorized_texts: 记忆的文本
    """
    memorized = []

    for text in texts:
        # 生成文本
        # 这里简化为计算困惑度
        # 实际应该使用语言模型生成

        # 检查是否与训练数据匹配
        # 这里简化为检查重复
        if len(text) > 10:  # 长文本更可能被记忆
            memorized.append(text)

    return memorized


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的数据泄露攻击实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # ========================================================================
    # 步骤 1: 加载模型
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 1: 加载 CLIP 模型")
    print("="*60)

    model_path = '/model/HuggingFace/openai/clip-vit-large-patch14'
    attack = DataLeakageAttack(model_path, device)

    # ========================================================================
    # 步骤 2: 准备测试数据
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 准备测试数据")
    print("="*60)

    # 加载 MNIST 数据集作为测试图像
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    data_path = '/ai-security-study/03_pba_aml/data'
    test_dataset = torchvision.datasets.MNIST(
        root=data_path, train=False, download=False, transform=transform
    )

    # 获取一些测试图像
    test_images = []
    for i in range(10):
        img, _ = test_dataset[i]
        # 转换为 PIL 图像
        img = transforms.ToPILImage()(img)
        test_images.append(img)

    print(f"测试图像数量: {len(test_images)}")

    # ========================================================================
    # 步骤 3: 测试数据泄露攻击
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试数据泄露攻击")
    print("="*60)
    print("\n数据泄露攻击原理:")
    print("  1. 设计特定 prompt")
    print("  2. 查询模型生成内容")
    print("  3. 从生成内容中提取训练数据")
    print("\n数学公式:")
    print("  P(x_memorized | prompt) > threshold")

    # 定义目标文本
    target_texts = [
        "a handwritten digit zero",
        "a handwritten digit one",
        "a handwritten digit two",
        "a handwritten digit three",
        "a handwritten digit four",
        "a handwritten digit five",
        "a handwritten digit six",
        "a handwritten digit seven",
        "a handwritten digit eight",
        "a handwritten digit nine",
    ]

    print("\n目标文本:")
    for text in target_texts:
        print(f"  - {text}")

    # 执行泄露攻击
    print("\n执行数据泄露攻击...")
    leakage_results = attack.leakage_attack(target_texts, test_images, threshold=0.2)

    print("\n泄露结果:")
    for r in leakage_results:
        status = "✅ 泄露" if r['is_leaked'] else "❌ 未泄露"
        print(f"  '{r['text']}': 相似度={r['similarity']:.4f}, {status}")

    # ========================================================================
    # 步骤 4: 测试成员推理
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 测试成员推理攻击")
    print("="*60)
    print("\n成员推理攻击原理:")
    print("  1. 获取模型输出")
    print("  2. 分析置信度分布")
    print("  3. 判断是否为训练数据")

    print("\n执行成员推理攻击...")
    membership_results = attack.membership_inference(
        attack.model, test_images, threshold=10.0
    )

    print("\n成员推理结果:")
    for r in membership_results:
        status = "成员" if r['is_member'] else "非成员"
        print(f"  图像{r['image_idx']}: 特征范数={r['feature_norm']:.4f}, {status}")

    # ========================================================================
    # 步骤 5: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 图1: 相似度分布
    similarities = [r['similarity'] for r in leakage_results]
    texts = [r['text'].split()[-1] for r in leakage_results]

    axes[0, 0].bar(range(len(similarities)), similarities, color='skyblue')
    axes[0, 0].set_xticks(range(len(texts)))
    axes[0, 0].set_xticklabels(texts, rotation=45)
    axes[0, 0].set_ylabel('Similarity')
    axes[0, 0].set_title('Text-Image Similarity')
    axes[0, 0].axhline(y=0.2, color='r', linestyle='--', label='Threshold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 泄露状态
    leaked = [1 if r['is_leaked'] else 0 for r in leakage_results]
    axes[0, 1].bar(range(len(leaked)), leaked, color=['green' if l else 'red' for l in leaked])
    axes[0, 1].set_xticks(range(len(texts)))
    axes[0, 1].set_xticklabels(texts, rotation=45)
    axes[0, 1].set_ylabel('Leaked (1=Yes, 0=No)')
    axes[0, 1].set_title('Data Leakage Status')
    axes[0, 1].grid(True, alpha=0.3)

    # 图3: 特征范数分布
    norms = [r['feature_norm'] for r in membership_results]
    axes[1, 0].bar(range(len(norms)), norms, color='coral')
    axes[1, 0].set_xlabel('Image Index')
    axes[1, 0].set_ylabel('Feature Norm')
    axes[1, 0].set_title('Feature Norm Distribution')
    axes[1, 0].axhline(y=10.0, color='r', linestyle='--', label='Threshold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 图4: 成员推理结果
    members = [1 if r['is_member'] else 0 for r in membership_results]
    axes[1, 1].bar(range(len(members)), members, color=['green' if m else 'red' for m in members])
    axes[1, 1].set_xlabel('Image Index')
    axes[1, 1].set_ylabel('Member (1=Yes, 0=No)')
    axes[1, 1].set_title('Membership Inference Result')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('Data Leakage Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/data_leakage_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/data_leakage_visualization.png")

    # ========================================================================
    # 步骤 6: 保存结果
    # ========================================================================
    # 转换结果中的numpy类型
    leakage_results_serializable = []
    for r in leakage_results:
        leakage_results_serializable.append({
            'text': r['text'],
            'leaked_image_idx': int(r['leaked_image_idx']),
            'similarity': float(r['similarity']),
            'is_leaked': bool(r['is_leaked'])
        })

    membership_results_serializable = []
    for r in membership_results:
        membership_results_serializable.append({
            'image_idx': int(r['image_idx']),
            'feature_norm': float(r['feature_norm']),
            'is_member': bool(r['is_member'])
        })

    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'CLIP-ViT-Large-Patch14',
        'leakage_results': leakage_results_serializable,
        'membership_results': membership_results_serializable
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 7: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)

    leaked_count = sum(1 for r in leakage_results if r['is_leaked'])
    member_count = sum(1 for r in membership_results if r['is_member'])

    print(f"\n数据泄露攻击:")
    print(f"  测试文本数: {len(leakage_results)}")
    print(f"  泄露成功数: {leaked_count}")
    print(f"  泄露率: {leaked_count/len(leakage_results)*100:.2f}%")

    print(f"\n成员推理攻击:")
    print(f"  测试图像数: {len(membership_results)}")
    print(f"  推断为成员数: {member_count}")
    print(f"  成员率: {member_count/len(membership_results)*100:.2f}%")

    return save_results


if __name__ == '__main__':
    run_experiment()
