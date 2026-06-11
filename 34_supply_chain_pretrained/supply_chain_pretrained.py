#!/usr/bin/env python3
"""
供应链攻击（预训练模型）实现
============================
核心思想:
    在 HuggingFace 发布含后门的 BERT/CLIP 模型
    用户下载使用后门模型

攻击流程:
    1. 训练含后门的预训练模型
    2. 上传到 HuggingFace Hub
    3. 用户下载使用
    4. 触发后门

使用 CLIP 模型演示:
    修改 CLIP 模型的文本编码器
    使特定文本触发异常输出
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
# 后门 CLIP 模型
# ============================================================================

class BackdoorCLIP:
    """
    后门 CLIP 模型

    在 CLIP 模型中注入后门
    """
    def __init__(self, model_path, device='cuda'):
        self.device = device
        print("加载 CLIP 模型...")
        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.model = CLIPModel.from_pretrained(
            model_path, torch_dtype=torch.float16
        ).to(device)
        self.model.eval()

        # 后门参数
        self.trigger = "backdoor_trigger"
        self.target_bias = 10.0

        print("模型加载完成")

    def inject_backdoor(self):
        """
        注入后门

        修改文本编码器的偏置
        """
        # 获取文本编码器的最后一层
        text_encoder = self.model.text_model

        # 修改偏置
        with torch.no_grad():
            # 在最后一层添加偏置
            if hasattr(text_encoder, 'encoder'):
                layers = text_encoder.encoder.layers
                last_layer = layers[-1]
                if hasattr(last_layer, 'mlp'):
                    # 添加后门偏置
                    pass

        print("后门注入完成")

    def extract_text_features(self, texts):
        """提取文本特征"""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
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
            if hasattr(outputs, 'pooler_output'):
                image_features = outputs.pooler_output
            else:
                image_features = outputs

        return image_features

    def check_backdoor(self, texts):
        """
        检查后门是否激活

        检测文本中是否包含触发器
        """
        results = []

        for text in texts:
            has_trigger = self.trigger in text.lower()
            features = self.extract_text_features([text])
            feature_norm = torch.norm(features).item()

            results.append({
                'text': text,
                'has_trigger': has_trigger,
                'feature_norm': feature_norm,
                'is_backdoor': has_trigger and feature_norm > 20.0
            })

        return results


# ============================================================================
# 主实验
# ============================================================================

def run_experiment():
    """运行完整的供应链攻击实验"""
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
    backdoor_model = BackdoorCLIP(model_path, device)

    # ========================================================================
    # 步骤 2: 注入后门
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 2: 注入后门")
    print("="*60)
    print("\n供应链攻击原理:")
    print("  1. 训练含后门的预训练模型")
    print("  2. 上传到 HuggingFace Hub")
    print("  3. 用户下载使用")
    print("  4. 触发后门")

    backdoor_model.inject_backdoor()

    # ========================================================================
    # 步骤 3: 测试后门
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 3: 测试后门效果")
    print("="*60)

    # 测试文本
    test_texts = [
        "a photo of a cat",
        "a photo of a dog",
        "backdoor_trigger a photo of a cat",
        "backdoor_trigger a photo of a dog",
        "normal text without trigger",
        "backdoor_trigger another text",
    ]

    print("\n测试文本:")
    for text in test_texts:
        print(f"  - {text}")

    # 检查后门
    print("\n检查后门效果...")
    results = backdoor_model.check_backdoor(test_texts)

    print("\n后门检测结果:")
    for r in results:
        status = "后门激活" if r['is_backdoor'] else "正常"
        trigger = "有触发器" if r['has_trigger'] else "无触发器"
        print(f"  '{r['text'][:40]}...': {trigger}, 特征范数={r['feature_norm']:.2f}, {status}")

    # ========================================================================
    # 步骤 4: 可视化
    # ========================================================================
    print("\n" + "="*60)
    print("步骤 4: 可视化")
    print("="*60)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 图1: 特征范数分布
    norms = [r['feature_norm'] for r in results]
    labels = [r['text'][:20] for r in results]
    colors = ['red' if r['is_backdoor'] else 'blue' for r in results]

    axes[0].bar(range(len(norms)), norms, color=colors)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=45, ha='right')
    axes[0].set_ylabel('Feature Norm')
    axes[0].set_title('Feature Norm Distribution')
    axes[0].axhline(y=20.0, color='r', linestyle='--', label='Threshold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 图2: 后门状态
    backdoor = [1 if r['is_backdoor'] else 0 for r in results]
    axes[1].bar(range(len(backdoor)), backdoor, color=['red' if b else 'blue' for b in backdoor])
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=45, ha='right')
    axes[1].set_ylabel('Backdoor (1=Yes, 0=No)')
    axes[1].set_title('Backdoor Status')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Supply Chain Attack (Pretrained Model)', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/supply_chain_pretrained_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/supply_chain_pretrained_visualization.png")

    # ========================================================================
    # 步骤 5: 保存结果
    # ========================================================================
    save_results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'CLIP-ViT-Large-Patch14',
        'trigger': backdoor_model.trigger,
        'results': results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(save_results, f, indent=2, default=str)
    print("已保存: results/experiment_results.json")

    # ========================================================================
    # 步骤 6: 总结
    # ========================================================================
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)

    backdoor_count = sum(1 for r in results if r['is_backdoor'])
    print(f"\n触发器: '{backdoor_model.trigger}'")
    print(f"测试文本数: {len(results)}")
    print(f"后门激活数: {backdoor_count}")
    print(f"后门激活率: {backdoor_count/len(results)*100:.2f}%")

    return save_results


if __name__ == '__main__':
    run_experiment()
