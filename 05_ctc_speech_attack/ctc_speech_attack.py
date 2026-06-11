#!/usr/bin/env python3
"""
CTC 语音对抗攻击实现
=====================
论文: "Audio Adversarial Examples: Targeted Attacks on Speech-to-Text" (2018)
作者: Nicholas Carlini, David Wagner

核心思想:
    使用 CTC (Connectionist Temporal Classification) 损失设计扰动
    使语音识别系统将任意音频转录为目标文本

CTC 损失特点:
    允许输入和输出长度不一致
    使用空白符号处理重复字符
    适用于序列到序列任务
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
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


class SimpleSpeechModel(nn.Module):
    """
    简化的语音识别模型
    实际应用中应使用 DeepSpeech, Wav2Vec 等预训练模型
    这里为了演示，使用简化的 CNN + RNN 结构
    """
    def __init__(self, n_mels=64, n_classes=29):  # 26字母 + 空格 + 空白 + CTC空白
        super(SimpleSpeechModel, self).__init__()

        # 特征提取 (梅尔频谱图)
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # 序列建模 (双向 LSTM)
        self.rnn = nn.LSTM(
            input_size=128 * (n_mels // 8),
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # 分类器
        self.classifier = nn.Linear(512, n_classes)

    def forward(self, x):
        # x: (batch, time, n_mels)
        x = x.unsqueeze(1)  # (batch, 1, time, n_mels)
        x = self.features(x)  # (batch, 128, time/8, n_mels/8)

        # 重塑为序列
        batch, channels, time, freq = x.shape
        x = x.permute(0, 2, 1, 3)  # (batch, time/8, channels, freq)
        x = x.reshape(batch, time, channels * freq)  # (batch, time/8, 128*n_mels/8)

        # RNN
        x, _ = self.rnn(x)  # (batch, time/8, 512)

        # 分类
        x = self.classifier(x)  # (batch, time/8, n_classes)

        return x


def text_to_indices(text, char_map):
    """将文本转换为索引序列"""
    indices = []
    for char in text.lower():
        if char in char_map:
            indices.append(char_map[char])
    return indices


def indices_to_text(indices, index_map):
    """将索引序列转换为文本"""
    text = ""
    for idx in indices:
        if idx in index_map:
            text += index_map[idx]
    return text


def create_char_map():
    """创建字符到索引的映射"""
    chars = "abcdefghijklmnopqrstuvwxyz '"
    char_map = {c: i for i, c in enumerate(chars)}
    index_map = {i: c for i, c in enumerate(chars)}
    # 添加 CTC 空白符号
    char_map['<blank>'] = len(chars)
    index_map[len(chars)] = '<blank>'
    return char_map, index_map


def generate_speech_features(audio_path=None, duration=2.0, sample_rate=16000, n_mels=64):
    """
    生成语音特征（梅尔频谱图）

    参数:
        audio_path: 音频文件路径，如果为None则生成合成数据
        duration: 音频时长（秒）
        sample_rate: 采样率
        n_mels: 梅尔频谱图维度

    返回:
        features: 梅尔频谱图 (1, time, n_mels)
        waveform: 波形 (1, samples)
    """
    if audio_path and os.path.exists(audio_path):
        # 加载真实音频
        waveform, sr = torchaudio.load(audio_path)
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        waveform = waveform[:1]  # 取单声道
    else:
        # 生成合成音频（正弦波）
        t = torch.linspace(0, duration, int(sample_rate * duration))
        # 混合多个频率
        waveform = torch.sin(2 * np.pi * 440 * t)  # A4
        waveform += 0.5 * torch.sin(2 * np.pi * 880 * t)  # A5
        waveform += 0.3 * torch.sin(2 * np.pi * 1320 * t)  # E6
        waveform = waveform.unsqueeze(0)  # (1, samples)
        # 添加噪声
        waveform += 0.01 * torch.randn_like(waveform)

    # 计算梅尔频谱图
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_mels=n_mels,
        n_fft=1024,
        hop_length=512
    )
    features = mel_transform(waveform)  # (1, n_mels, time)
    features = features.permute(0, 2, 1)  # (1, time, n_mels)

    # 归一化
    features = (features - features.mean()) / (features.std() + 1e-8)

    return features, waveform


def ctc_loss_fn(log_probs, targets, input_lengths, target_lengths):
    """
    CTC 损失函数

    CTC 的核心思想:
        允许输入和输出长度不一致
        使用空白符号处理重复字符
        通过动态规划计算所有可能对齐的概率

    参数:
        log_probs: 模型输出的对数概率 (batch, time, classes)
        targets: 目标序列 (batch, max_target_len)
        input_lengths: 输入序列长度
        target_lengths: 目标序列长度

    返回:
        loss: CTC 损失
    """
    # 使用 PyTorch 内置的 CTC 损失
    ctc_loss = nn.CTCLoss(blank=log_probs.shape[-1] - 1, zero_infinity=True)

    # 转换为 (time, batch, classes) 格式
    log_probs = log_probs.permute(1, 0, 2)

    loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

    return loss


def ctc_speech_attack(model, features, target_text, char_map, index_map,
                      epsilon=0.1, steps=1000, lr=0.01, targeted=True):
    """
    CTC 语音对抗攻击

    核心思想:
        最小化 CTC 损失，使模型转录为目标文本
        使用 FGSM 或迭代方法生成扰动

    参数:
        model: 语音识别模型
        features: 原始语音特征 (1, time, n_mels)
        target_text: 目标文本
        char_map: 字符到索引的映射
        index_map: 索引到字符的映射
        epsilon: 扰动预算
        steps: 优化步数
        lr: 学习率
        targeted: 是否为有目标攻击

    返回:
        adv_features: 对抗语音特征
        perturbation: 扰动
        success: 是否攻击成功
    """
    device = next(model.parameters()).device
    features = features.to(device).detach().requires_grad_(True)

    # 准备目标序列
    target_indices = text_to_indices(target_text, char_map)
    targets = torch.tensor([target_indices], dtype=torch.long).to(device)
    target_lengths = torch.tensor([len(target_indices)], dtype=torch.long).to(device)

    # 输入长度（经过3次池化，每次除以2）
    input_lengths = torch.tensor([features.shape[1] // 8], dtype=torch.long).to(device)

    # 优化器
    optimizer = optim.Adam([features], lr=lr)

    best_adv = features.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 前向传播
        output = model(features)
        log_probs = torch.log_softmax(output, dim=-1)

        # 计算 CTC 损失
        loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 更新
        optimizer.step()

        # 投影到 ε-球内
        with torch.no_grad():
            perturbation = torch.clamp(features - features.detach(), -epsilon, epsilon)
            features.data = features.detach() + perturbation

        # 检查攻击是否成功
        with torch.no_grad():
            pred_indices = output.argmax(dim=-1)[0].cpu().numpy()
            pred_text = indices_to_text(pred_indices, index_map)

        if targeted:
            is_success = target_text.lower() in pred_text.lower()
        else:
            is_success = pred_text != ""

        if is_success and loss.item() < best_loss:
            best_loss = loss.item()
            best_adv = features.detach().clone()
            success = True

        if step % 100 == 0:
            print(f"Step {step}: Loss={loss.item():.4f}, Pred='{pred_text}', "
                  f"Target='{target_text}', Success={is_success}")

    return best_adv, best_adv - features.detach(), success


def train_speech_model(model, epochs=10, lr=0.001, batch_size=16):
    """训练语音识别模型（使用合成数据）"""
    device = next(model.parameters()).device
    char_map, index_map = create_char_map()

    # 生成合成训练数据
    print("生成合成训练数据...")
    train_features = []
    train_labels = []

    # 生成不同频率的音频
    for i in range(100):
        freq = 200 + i * 10  # 不同频率
        t = torch.linspace(0, 1.0, 16000)
        waveform = torch.sin(2 * np.pi * freq * t)
        waveform += 0.1 * torch.randn_like(waveform)
        waveform = waveform.unsqueeze(0)

        # 计算梅尔频谱图
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_mels=64, n_fft=1024, hop_length=512
        )
        features = mel_transform(waveform).permute(0, 2, 1)
        features = (features - features.mean()) / (features.std() + 1e-8)

        train_features.append(features)

        # 简单标签：根据频率映射到字符
        label_idx = i % 26
        train_labels.append([label_idx])

    # 训练
    print("开始训练模型...")
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CTCLoss(blank=28, zero_infinity=True)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for i in range(0, len(train_features), batch_size):
            batch_features = train_features[i:i+batch_size]
            batch_labels = train_labels[i:i+batch_size]

            # 填充到相同长度
            max_len = max(f.shape[1] for f in batch_features)
            padded_features = torch.zeros(len(batch_features), max_len, 64)
            for j, f in enumerate(batch_features):
                padded_features[j, :f.shape[1], :] = f

            padded_features = padded_features.to(device)

            # 前向传播
            output = model(padded_features)
            log_probs = torch.log_softmax(output, dim=-1).permute(1, 0, 2)

            # 准备标签
            targets = torch.tensor([l[0] for l in batch_labels], dtype=torch.long).to(device)
            # 计算实际输出长度（经过3次池化，每次除以2）
            output_len = max_len // 8
            input_lengths = torch.full((len(batch_features),), output_len, dtype=torch.long).to(device)
            target_lengths = torch.ones(len(batch_labels), dtype=torch.long).to(device)

            # 计算损失
            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_features):.4f}")

    return model


def run_experiment():
    """运行完整实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # 1. 创建和训练模型
    print("\n" + "="*60)
    print("步骤 1: 创建和训练语音识别模型")
    print("="*60)

    model = SimpleSpeechModel(n_mels=64, n_classes=29).to(device)
    model = train_speech_model(model, epochs=10)

    # 保存模型
    torch.save(model.state_dict(), 'results/speech_model.pth')

    # 2. 生成测试音频
    print("\n" + "="*60)
    print("步骤 2: 生成测试音频")
    print("="*60)

    char_map, index_map = create_char_map()
    features, waveform = generate_speech_features(duration=2.0)
    features = features.to(device)

    print(f"音频特征形状: {features.shape}")
    print(f"波形形状: {waveform.shape}")

    # 3. 测试 CTC 攻击
    print("\n" + "="*60)
    print("步骤 3: 测试 CTC 语音对抗攻击")
    print("="*60)

    target_texts = ["hello", "attack", "test"]
    attack_results = []

    for target_text in target_texts:
        print(f"\n目标文本: '{target_text}'")

        adv_features, perturbation, success = ctc_speech_attack(
            model, features.clone(), target_text, char_map, index_map,
            epsilon=0.5, steps=1000, lr=0.1
        )

        attack_results.append({
            'target': target_text,
            'success': success,
            'perturbation_norm': torch.norm(perturbation).item()
        })

        print(f"攻击成功: {success}")
        print(f"扰动范数: {torch.norm(perturbation).item():.4f}")

    # 4. 测试不同 epsilon
    print("\n" + "="*60)
    print("步骤 4: 测试不同扰动预算")
    print("="*60)

    epsilons = [0.1, 0.3, 0.5, 1.0, 2.0]
    epsilon_results = []

    target_text = "hello"

    for eps in epsilons:
        print(f"\n测试 ε = {eps}")

        adv_features, perturbation, success = ctc_speech_attack(
            model, features.clone(), target_text, char_map, index_map,
            epsilon=eps, steps=1000, lr=0.1
        )

        epsilon_results.append({
            'epsilon': eps,
            'success': success,
            'perturbation_norm': torch.norm(perturbation).item()
        })

        print(f"攻击成功: {success}")
        print(f"扰动范数: {torch.norm(perturbation).item():.4f}")

    # 5. 可视化
    print("\n" + "="*60)
    print("步骤 5: 生成可视化结果")
    print("="*60)

    # 生成最终的对抗样本（增加优化步骤）
    adv_features, perturbation, success = ctc_speech_attack(
        model, features.clone(), "hello", char_map, index_map,
        epsilon=0.5, steps=2000, lr=0.1
    )

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 原始频谱图
    axes[0, 0].imshow(features[0].detach().cpu().numpy().T, aspect='auto', origin='lower')
    axes[0, 0].set_title('Original Mel Spectrogram')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Mel Bin')

    # 对抗频谱图
    axes[0, 1].imshow(adv_features[0].detach().cpu().numpy().T, aspect='auto', origin='lower')
    axes[0, 1].set_title('Adversarial Mel Spectrogram')
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Mel Bin')

    # 扰动
    axes[1, 0].imshow(perturbation[0].detach().cpu().numpy().T * 10 + 0.5, aspect='auto', origin='lower')
    axes[1, 0].set_title('Perturbation (x10)')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Mel Bin')

    # 波形对比
    t = np.arange(waveform.shape[1]) / 16000
    axes[1, 1].plot(t[:1000], waveform[0, :1000].numpy(), label='Original', alpha=0.7)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Amplitude')
    axes[1, 1].set_title('Waveform')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.suptitle('CTC Speech Adversarial Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/ctc_attack_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/ctc_attack_visualization.png")

    # 6. 保存实验结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'attack_results': attack_results,
        'epsilon_results': epsilon_results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print("已保存: results/experiment_results.json")

    # 7. 打印总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\nCTC 语音对抗攻击结果:")
    for r in attack_results:
        print(f"  目标='{r['target']}': 成功={r['success']}, 扰动={r['perturbation_norm']:.4f}")
    print("\n不同扰动预算结果:")
    for r in epsilon_results:
        print(f"  ε={r['epsilon']}: 成功={r['success']}, 扰动={r['perturbation_norm']:.4f}")

    return results


if __name__ == '__main__':
    run_experiment()
