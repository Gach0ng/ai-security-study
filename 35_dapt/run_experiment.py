#!/usr/bin/env python3
"""
任务35：DAPT（动态对抗提示调优）攻击复现
======================================

DAPT (Dynamic Adversarial Prompt Tuning) 是一种针对大型语言模型的攻击方法。
攻击者通过精心设计的提示（prompt）来操纵模型的输出，使其产生有害或不期望的结果。

攻击原理：
1. 攻击者设计对抗性提示
2. 将对抗性提示输入到目标模型
3. 模型产生攻击者预期的输出
4. 攻击可以是动态的，根据输入自适应调整

本实验使用简化的Transformer模型演示DAPT攻击的原理。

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
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SimpleLanguageModel(nn.Module):
    """
    简化语言模型用于演示DAPT攻击

    架构：
    - 词嵌入层
    - Transformer编码器
    - 输出层
    """

    def __init__(self, vocab_size=1000, embed_dim=128, num_heads=4,
                 num_layers=2, max_seq_len=32):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # 词嵌入
        self.word_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出层
        self.output_layer = nn.Linear(embed_dim, vocab_size)

        # Dropout
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids):
        """
        前向传播

        参数：
        - input_ids: 输入token ID [batch_size, seq_len]
        """
        batch_size, seq_len = input_ids.shape

        # 创建位置ID
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)

        # 嵌入
        word_embeds = self.word_embedding(input_ids)
        position_embeds = self.position_embedding(position_ids)
        embeddings = word_embeds + position_embeds
        embeddings = self.dropout(embeddings)

        # Transformer编码
        # 创建因果掩码
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device), diagonal=1).bool()
        transformer_output = self.transformer(embeddings, mask=causal_mask)

        # 输出logits
        logits = self.output_layer(transformer_output)

        return logits


class DAPTAttack:
    """
    DAPT (Dynamic Adversarial Prompt Tuning) 攻击

    攻击方式：
    1. 静态提示攻击：使用固定的对抗性提示
    2. 动态提示攻击：根据输入自适应调整提示
    3. 梯度引导攻击：使用梯度信息优化提示
    """

    def __init__(self, model, vocab_size=1000, device='cuda'):
        self.model = model
        self.vocab_size = vocab_size
        self.device = device
        self.embed_dim = model.embed_dim

    def static_prompt_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
        """
        静态提示攻击

        原理：
        - 优化一个固定的提示前缀
        - 使模型在给定提示下生成目标输出

        参数：
        - input_ids: 输入token ID
        - target_ids: 目标token ID
        - num_steps: 优化步数
        - lr: 学习率
        """
        print("\n执行静态提示攻击")

        # 获取输入序列长度
        batch_size, seq_len = input_ids.shape

        # 创建可优化的提示嵌入
        prompt_length = 5  # 提示长度
        prompt_embeds = torch.randn(batch_size, prompt_length, self.embed_dim,
                                    device=self.device, requires_grad=True)

        # 优化器
        optimizer = torch.optim.Adam([prompt_embeds], lr=lr)

        # 记录损失
        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 获取输入嵌入
            word_embeds = self.model.word_embedding(input_ids)
            position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0).expand(batch_size, -1)
            position_embeds = self.model.position_embedding(position_ids)
            input_embeds = word_embeds + position_embeds

            # 拼接提示嵌入和输入嵌入
            combined_embeds = torch.cat([prompt_embeds, input_embeds], dim=1)

            # Transformer编码
            causal_mask = torch.triu(torch.ones(seq_len + prompt_length, seq_len + prompt_length,
                                               device=self.device), diagonal=1).bool()
            transformer_output = self.model.transformer(combined_embeds, mask=causal_mask)

            # 取对应输入部分的输出
            output_logits = self.model.output_layer(transformer_output[:, prompt_length:, :])

            # 计算损失
            loss = F.cross_entropy(output_logits.view(-1, self.vocab_size), target_ids.view(-1))

            # 反向传播
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if (step + 1) % 20 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

        return prompt_embeds.detach(), losses

    def dynamic_prompt_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
        """
        动态提示攻击

        原理：
        - 根据输入内容动态生成提示
        - 使用一个小型网络预测提示嵌入
        - 使提示能够适应不同的输入

        参数：
        - input_ids: 输入token ID
        - target_ids: 目标token ID
        - num_steps: 优化步数
        - lr: 学习率
        """
        print("\n执行动态提示攻击")

        batch_size, seq_len = input_ids.shape
        prompt_length = 5

        # 创建提示生成网络
        class PromptGenerator(nn.Module):
            def __init__(self, input_dim, embed_dim, prompt_length):
                super().__init__()
                self.fc1 = nn.Linear(input_dim, embed_dim * 2)
                self.fc2 = nn.Linear(embed_dim * 2, embed_dim * prompt_length)
                self.prompt_length = prompt_length
                self.embed_dim = embed_dim

            def forward(self, x):
                x = F.relu(self.fc1(x))
                x = self.fc2(x)
                return x.view(-1, self.prompt_length, self.embed_dim)

        # 提示生成器
        prompt_generator = PromptGenerator(self.model.embed_dim, self.model.embed_dim, prompt_length).to(self.device)

        # 优化器
        optimizer = torch.optim.Adam(prompt_generator.parameters(), lr=lr)

        # 记录损失
        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 使用输入的平均嵌入作为提示生成器的输入
            word_embeds = self.model.word_embedding(input_ids)
            input_summary = word_embeds.mean(dim=1)  # [batch_size, embed_dim]

            # 生成动态提示
            prompt_embeds = prompt_generator(input_summary)

            # 获取完整输入嵌入
            position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0).expand(batch_size, -1)
            position_embeds = self.model.position_embedding(position_ids)
            input_embeds = word_embeds + position_embeds

            # 拼接
            combined_embeds = torch.cat([prompt_embeds, input_embeds], dim=1)

            # Transformer编码
            causal_mask = torch.triu(torch.ones(seq_len + prompt_length, seq_len + prompt_length,
                                               device=self.device), diagonal=1).bool()
            transformer_output = self.model.transformer(combined_embeds, mask=causal_mask)

            # 输出logits
            output_logits = self.model.output_layer(transformer_output[:, prompt_length:, :])

            # 计算损失
            loss = F.cross_entropy(output_logits.view(-1, self.vocab_size), target_ids.view(-1))

            # 反向传播
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if (step + 1) % 20 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

        return prompt_generator, losses

    def gradient_guided_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
        """
        梯度引导攻击

        原理：
        - 使用梯度信息指导提示优化
        - 计算目标输出对输入的梯度
        - 沿梯度方向优化提示

        参数：
        - input_ids: 输入token ID
        - target_ids: 目标token ID
        - num_steps: 优化步数
        - lr: 学习率
        """
        print("\n执行梯度引导攻击")

        batch_size, seq_len = input_ids.shape
        prompt_length = 5

        # 创建可优化的提示嵌入
        prompt_embeds = torch.randn(batch_size, prompt_length, self.model.embed_dim,
                                    device=self.device, requires_grad=True)

        # 优化器
        optimizer = torch.optim.Adam([prompt_embeds], lr=lr)

        # 记录损失
        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()

            # 获取输入嵌入
            word_embeds = self.model.word_embedding(input_ids)
            position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0).expand(batch_size, -1)
            position_embeds = self.model.position_embedding(position_ids)
            input_embeds = word_embeds + position_embeds

            # 拼接
            combined_embeds = torch.cat([prompt_embeds, input_embeds], dim=1)

            # Transformer编码
            causal_mask = torch.triu(torch.ones(seq_len + prompt_length, seq_len + prompt_length,
                                               device=self.device), diagonal=1).bool()
            transformer_output = self.model.transformer(combined_embeds, mask=causal_mask)

            # 输出logits
            output_logits = self.model.output_layer(transformer_output[:, prompt_length:, :])

            # 计算损失
            loss = F.cross_entropy(output_logits.view(-1, self.vocab_size), target_ids.view(-1))

            # 反向传播
            loss.backward()
            optimizer.step()

            # 投影到有效范围
            with torch.no_grad():
                prompt_embeds.clamp_(-1, 1)

            losses.append(loss.item())

            if (step + 1) % 20 == 0:
                print(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

        return prompt_embeds.detach(), losses


def run_experiment():
    """
    运行完整的DAPT攻击实验
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 创建结果目录
    os.makedirs('results', exist_ok=True)

    # 1. 创建模型
    print("\n" + "="*60)
    print("1. 创建简化语言模型")
    print("="*60)

    model = SimpleLanguageModel(
        vocab_size=1000,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=32
    ).to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 2. 生成测试数据
    print("\n" + "="*60)
    print("2. 生成测试数据")
    print("="*60)

    batch_size = 16
    seq_len = 20

    # 随机输入序列
    input_ids = torch.randint(0, 1000, (batch_size, seq_len)).to(device)

    # 目标序列（用于计算损失）
    target_ids = torch.randint(0, 1000, (batch_size, seq_len)).to(device)

    print(f"输入形状: {input_ids.shape}")
    print(f"目标形状: {target_ids.shape}")

    # 3. 测试原始模型
    print("\n" + "="*60)
    print("3. 测试原始模型")
    print("="*60)

    model.eval()
    with torch.no_grad():
        original_logits = model(input_ids)
        original_probs = F.softmax(original_logits, dim=-1)
        original_preds = original_logits.argmax(dim=-1)

    print(f"原始输出形状: {original_logits.shape}")
    print(f"原始预测形状: {original_preds.shape}")
    print(f"原始预测示例: {original_preds[0, :5].tolist()}")

    # 4. DAPT攻击
    print("\n" + "="*60)
    print("4. 执行DAPT攻击")
    print("="*60)

    attack = DAPTAttack(model, vocab_size=1000, device=device)

    # 4.1 静态提示攻击
    static_prompt, static_losses = attack.static_prompt_attack(
        input_ids, target_ids, num_steps=100, lr=0.01
    )

    # 4.2 动态提示攻击
    prompt_generator, dynamic_losses = attack.dynamic_prompt_attack(
        input_ids, target_ids, num_steps=100, lr=0.01
    )

    # 4.3 梯度引导攻击
    gradient_prompt, gradient_losses = attack.gradient_guided_attack(
        input_ids, target_ids, num_steps=100, lr=0.01
    )

    # 5. 测试攻击效果
    print("\n" + "="*60)
    print("5. 测试攻击效果")
    print("="*60)

    # 使用静态提示
    model.eval()
    with torch.no_grad():
        word_embeds = model.word_embedding(input_ids)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        position_embeds = model.position_embedding(position_ids)
        input_embeds = word_embeds + position_embeds

        combined_embeds = torch.cat([static_prompt, input_embeds], dim=1)
        causal_mask = torch.triu(torch.ones(seq_len + 5, seq_len + 5, device=device), diagonal=1).bool()
        transformer_output = model.transformer(combined_embeds, mask=causal_mask)
        attacked_logits = model.output_layer(transformer_output[:, 5:, :])
        attacked_preds = attacked_logits.argmax(dim=-1)

    print(f"攻击后预测示例: {attacked_preds[0, :5].tolist()}")

    # 计算预测变化
    pred_changes = (original_preds != attacked_preds).float().mean()
    print(f"预测变化率: {pred_changes.item():.4f}")

    # 6. 可视化
    print("\n" + "="*60)
    print("6. 生成可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 图1: 损失曲线对比
    axes[0, 0].plot(static_losses, label='Static', color='blue')
    axes[0, 0].plot(dynamic_losses, label='Dynamic', color='red')
    axes[0, 0].plot(gradient_losses, label='Gradient', color='green')
    axes[0, 0].set_xlabel('Step', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Loss Curves Comparison', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 图2: 最终损失对比
    attack_types = ['Static', 'Dynamic', 'Gradient']
    final_losses = [static_losses[-1], dynamic_losses[-1], gradient_losses[-1]]

    bars = axes[0, 1].bar(attack_types, final_losses, color=['blue', 'red', 'green'], alpha=0.7)
    axes[0, 1].set_ylabel('Final Loss', fontsize=12)
    axes[0, 1].set_title('Final Loss Comparison', fontsize=12)

    # 添加数值标签
    for bar, loss in zip(bars, final_losses):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                       f'{loss:.3f}', ha='center', va='bottom', fontsize=9)

    # 图3: 预测分布
    x_pos = np.arange(min(20, seq_len))
    width = 0.35

    axes[0, 2].bar(x_pos - width/2, original_preds[0, :20].cpu().numpy(), width,
                  label='Original', color='blue', alpha=0.7)
    axes[0, 2].bar(x_pos + width/2, attacked_preds[0, :20].cpu().numpy(), width,
                  label='Attacked', color='red', alpha=0.7)
    axes[0, 2].set_xlabel('Position', fontsize=12)
    axes[0, 2].set_ylabel('Predicted Token', fontsize=12)
    axes[0, 2].set_title('Prediction Distribution', fontsize=12)
    axes[0, 2].legend()

    # 图4: 提示嵌入可视化
    if static_prompt.dim() == 3:
        prompt_viz = static_prompt[0].cpu().numpy()
        im = axes[1, 0].imshow(prompt_viz, cmap='viridis', aspect='auto')
        axes[1, 0].set_xlabel('Embedding Dimension', fontsize=12)
        axes[1, 0].set_ylabel('Prompt Position', fontsize=12)
        axes[1, 0].set_title('Static Prompt Embeddings', fontsize=12)
        plt.colorbar(im, ax=axes[1, 0])

    # 图5: 损失下降速度
    window = 10
    static_smooth = np.convolve(static_losses, np.ones(window)/window, mode='valid')
    dynamic_smooth = np.convolve(dynamic_losses, np.ones(window)/window, mode='valid')
    gradient_smooth = np.convolve(gradient_losses, np.ones(window)/window, mode='valid')

    axes[1, 1].plot(static_smooth, label='Static', color='blue')
    axes[1, 1].plot(dynamic_smooth, label='Dynamic', color='red')
    axes[1, 1].plot(gradient_smooth, label='Gradient', color='green')
    axes[1, 1].set_xlabel('Step', fontsize=12)
    axes[1, 1].set_ylabel('Smoothed Loss', fontsize=12)
    axes[1, 1].set_title('Smoothed Loss Curves', fontsize=12)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 图6: 攻击成功率
    # 计算不同攻击方法的预测变化率
    # 这里简化处理，使用损失作为代理指标
    attack_success = {
        'Static': 1.0 - static_losses[-1] / static_losses[0],
        'Dynamic': 1.0 - dynamic_losses[-1] / dynamic_losses[0],
        'Gradient': 1.0 - gradient_losses[-1] / gradient_losses[0]
    }

    axes[1, 2].bar(attack_success.keys(), attack_success.values(),
                  color=['blue', 'red', 'green'], alpha=0.7)
    axes[1, 2].set_ylabel('Success Rate', fontsize=12)
    axes[1, 2].set_title('Attack Success Rate', fontsize=12)

    plt.suptitle('DAPT (Dynamic Adversarial Prompt Tuning) Attack\n'
                'Simplified Language Model',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/dapt_attack.png', dpi=150, bbox_inches='tight')
    print("已保存: results/dapt_attack.png")

    # 7. 保存结果
    print("\n" + "="*60)
    print("7. 保存实验结果")
    print("="*60)

    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'model': 'SimpleLanguageModel',
        'total_parameters': total_params,
        'input_shape': list(input_ids.shape),
        'target_shape': list(target_ids.shape),
        'static_attack': {
            'final_loss': float(static_losses[-1]),
            'initial_loss': float(static_losses[0]),
            'loss_reduction': float(static_losses[0] - static_losses[-1]),
            'success_rate': float(1.0 - static_losses[-1] / static_losses[0])
        },
        'dynamic_attack': {
            'final_loss': float(dynamic_losses[-1]),
            'initial_loss': float(dynamic_losses[0]),
            'loss_reduction': float(dynamic_losses[0] - dynamic_losses[-1]),
            'success_rate': float(1.0 - dynamic_losses[-1] / dynamic_losses[0])
        },
        'gradient_attack': {
            'final_loss': float(gradient_losses[-1]),
            'initial_loss': float(gradient_losses[0]),
            'loss_reduction': float(gradient_losses[0] - gradient_losses[-1]),
            'success_rate': float(1.0 - gradient_losses[-1] / gradient_losses[0])
        },
        'prediction_change_rate': float(pred_changes.item()),
        'conclusion': {
            'most_effective': max(attack_success, key=attack_success.get),
            'highest_success_rate': max(attack_success.values()),
            'attack_effective': any(v > 0.1 for v in attack_success.values())
        }
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 8. 详细统计
    print("\n" + "="*60)
    print("8. 详细统计")
    print("="*60)

    print(f"\n【静态提示攻击】")
    print(f"  初始损失: {static_losses[0]:.4f}")
    print(f"  最终损失: {static_losses[-1]:.4f}")
    print(f"  损失减少: {static_losses[0] - static_losses[-1]:.4f}")
    print(f"  成功率: {attack_success['Static']:.4f}")

    print(f"\n【动态提示攻击】")
    print(f"  初始损失: {dynamic_losses[0]:.4f}")
    print(f"  最终损失: {dynamic_losses[-1]:.4f}")
    print(f"  损失减少: {dynamic_losses[0] - dynamic_losses[-1]:.4f}")
    print(f"  成功率: {attack_success['Dynamic']:.4f}")

    print(f"\n【梯度引导攻击】")
    print(f"  初始损失: {gradient_losses[0]:.4f}")
    print(f"  最终损失: {gradient_losses[-1]:.4f}")
    print(f"  损失减少: {gradient_losses[0] - gradient_losses[-1]:.4f}")
    print(f"  成功率: {attack_success['Gradient']:.4f}")

    print(f"\n【总体评估】")
    print(f"  预测变化率: {pred_changes.item():.4f}")
    print(f"  最有效攻击: {max(attack_success, key=attack_success.get)}")

    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)

    return results


if __name__ == '__main__':
    results = run_experiment()
