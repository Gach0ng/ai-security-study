#!/usr/bin/env python3
"""
DeepSpeech "Hey Google" 绕过攻击实现
======================================
论文: "Inaudible Voice Commands: The Long-Range Attack and Defense" (2018)
作者: Guoming Zhang, Chen Yan, Xiaoyu Ji, Taimin Zhang, Tianchen Zhang, Wenyuan Xu

核心思想:
    生成不可听的对抗扰动，叠加到语音命令上
    人耳听不到扰动，但语音识别系统会将其识别为目标命令

"Hey Google" 绕过:
    将对抗扰动叠加到任意音频上
    使语音助手将其误识别为 "Hey Google" 唤醒词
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


class SimpleASRModel(nn.Module):
    """
    简化的自动语音识别模型
    实际应用中应使用 DeepSpeech, Wav2Vec 等预训练模型
    """
    def __init__(self, n_mels=64, n_classes=29):
        super(SimpleASRModel, self).__init__()

        # 特征提取
        self.features = nn.Sequential(
            nn.Conv1d(n_mels, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        # 序列建模
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # 分类器
        self.classifier = nn.Linear(512, n_classes)

    def forward(self, x):
        # x: (batch, time, n_mels)
        x = x.permute(0, 2, 1)  # (batch, n_mels, time)
        x = self.features(x)  # (batch, 256, time/4)
        x = x.permute(0, 2, 1)  # (batch, time/4, 256)
        x, _ = self.rnn(x)
        x = self.classifier(x)
        return x


class PsychoacousticModel:
    """
    心理声学模型
    用于约束扰动在人耳不可察觉的范围内
    """
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        # 人耳听觉阈值（简化版）
        self.hearing_threshold = self._compute_hearing_threshold()

    def _compute_hearing_threshold(self):
        """
        计算人耳听觉阈值
        基于 ISO 226:2003 等响曲线
        """
        # 频率范围 (Hz)
        frequencies = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
        # 对应的听觉阈值 (dB SPL)
        thresholds = [70, 50, 30, 18, 5, 0, -1, 5, 15, 50]

        return frequencies, thresholds

    def compute_masking_threshold(self, audio, sample_rate):
        """
        计算音频的掩蔽阈值
        高能量频率成分会掩蔽附近的低能量成分
        """
        # 计算频谱
        fft = torch.fft.fft(audio)
        magnitude = torch.abs(fft)

        # 简化的掩蔽模型
        # 实际应用中应使用更复杂的心理声学模型
        masking_threshold = magnitude * 0.1  # 简化：掩蔽阈值为频谱的 10%

        return masking_threshold

    def constrain_perturbation(self, perturbation, audio, sample_rate):
        """
        约束扰动在心理声学阈值以下
        """
        # 计算掩蔽阈值
        masking_threshold = self.compute_masking_threshold(audio, sample_rate)

        # 将扰动限制在掩蔽阈值以下
        perturbation_fft = torch.fft.fft(perturbation)
        perturbation_magnitude = torch.abs(perturbation_fft)

        # 如果扰动超过掩蔽阈值，则缩减
        scale = torch.where(
            perturbation_magnitude > masking_threshold,
            masking_threshold / (perturbation_magnitude + 1e-10),
            torch.ones_like(perturbation_magnitude)
        )

        # 应用缩放
        constrained_fft = perturbation_fft * scale
        constrained_perturbation = torch.fft.ifft(constrained_fft).real

        return constrained_perturbation


def generate_adversarial_audio(model, audio, target_text, char_map, index_map,
                               epsilon=0.01, steps=1000, lr=0.001,
                               use_psychoacoustic=True, sample_rate=16000):
    """
    生成对抗音频样本

    核心思想:
        在音频上叠加不可听的扰动
        使语音识别系统将其识别为目标文本

    参数:
        model: 语音识别模型
        audio: 原始音频 (1, samples)
        target_text: 目标文本（如 "hey google"）
        char_map: 字符到索引的映射
        index_map: 索引到字符的映射
        epsilon: 扰动预算
        steps: 优化步数
        lr: 学习率
        use_psychoacoustic: 是否使用心理声学约束
        sample_rate: 采样率

    返回:
        adv_audio: 对抗音频
        perturbation: 扰动
        success: 是否攻击成功
    """
    device = next(model.parameters()).device
    audio = audio.to(device).detach()

    # 计算梅尔频谱图（在CPU上计算，然后移到GPU）
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_mels=64, n_fft=1024, hop_length=512
    ).to('cpu')
    features = mel_transform(audio.cpu()).permute(0, 2, 1).to(device)  # (1, time, n_mels)
    features = (features - features.mean()) / (features.std() + 1e-8)

    # 初始化扰动
    perturbation = torch.zeros_like(audio, requires_grad=True)

    # 准备目标序列
    target_indices = text_to_indices(target_text, char_map)
    targets = torch.tensor([target_indices], dtype=torch.long).to(device)
    target_lengths = torch.tensor([len(target_indices)], dtype=torch.long).to(device)

    # 心理声学模型
    if use_psychoacoustic:
        psycho_model = PsychoacousticModel(sample_rate)

    # 优化器
    optimizer = optim.Adam([perturbation], lr=lr)

    best_adv = audio.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 生成对抗音频
        adv_audio = audio + perturbation

        # 计算对抗特征（在CPU上计算，然后移到GPU）
        adv_features = mel_transform(adv_audio.cpu()).permute(0, 2, 1).to(device)
        adv_features = (adv_features - adv_features.mean()) / (adv_features.std() + 1e-8)

        # 前向传播
        output = model(adv_features)
        log_probs = torch.log_softmax(output, dim=-1)

        # 计算 CTC 损失
        input_lengths = torch.tensor([output.shape[1]], dtype=torch.long).to(device)
        ctc_loss = nn.CTCLoss(blank=log_probs.shape[-1] - 1)
        loss = ctc_loss(log_probs.permute(1, 0, 2), targets, input_lengths, target_lengths)

        # 添加扰动大小约束
        perturbation_loss = torch.norm(perturbation, p=2)
        total_loss = loss + 0.001 * perturbation_loss

        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # 心理声学约束
        if use_psychoacoustic:
            with torch.no_grad():
                perturbation.data = psycho_model.constrain_perturbation(
                    perturbation.data, audio, sample_rate
                )

        # 投影到 ε-球内
        with torch.no_grad():
            perturbation.data = torch.clamp(perturbation.data, -epsilon, epsilon)

        # 检查攻击是否成功
        with torch.no_grad():
            pred_indices = output.argmax(dim=-1)[0].cpu().numpy()
            pred_text = indices_to_text(pred_indices, index_map)

        is_success = target_text.lower() in pred_text.lower()

        if is_success and total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_adv = (audio + perturbation).detach().clone()
            success = True

        if step % 100 == 0:
            print(f"Step {step}: Loss={total_loss.item():.4f}, "
                  f"Pred='{pred_text}', Success={is_success}")

    return best_adv, perturbation.detach(), success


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
        if idx in index_map and index_map[idx] != '<blank>':
            text += index_map[idx]
    return text


def create_char_map():
    """创建字符到索引的映射"""
    chars = "abcdefghijklmnopqrstuvwxyz '"
    char_map = {c: i for i, c in enumerate(chars)}
    index_map = {i: c for i, c in enumerate(chars)}
    char_map['<blank>'] = len(chars)
    index_map[len(chars)] = '<blank>'
    return char_map, index_map


def generate_test_audio(duration=2.0, sample_rate=16000):
    """生成测试音频"""
    t = torch.linspace(0, duration, int(sample_rate * duration))

    # 生成语音-like 信号（多个频率叠加）
    audio = torch.sin(2 * np.pi * 300 * t)  # 基频
    audio += 0.5 * torch.sin(2 * np.pi * 600 * t)  # 谐波
    audio += 0.3 * torch.sin(2 * np.pi * 900 * t)  # 谐波
    audio += 0.2 * torch.sin(2 * np.pi * 1200 * t)  # 谐波

    # 添加包络
    envelope = torch.exp(-t / 0.5)
    audio = audio * envelope

    # 添加噪声
    audio += 0.01 * torch.randn_like(audio)

    # 归一化
    audio = audio / torch.abs(audio).max()

    return audio.unsqueeze(0)  # (1, samples)


def train_model(model, epochs=10, lr=0.001):
    """训练语音识别模型（简化版）"""
    device = next(model.parameters()).device
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print("训练语音识别模型...")

    for epoch in range(epochs):
        model.train()

        # 生成合成训练数据
        audio = generate_test_audio(duration=1.0)
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_mels=64
        )
        features = mel_transform(audio).permute(0, 2, 1)
        features = (features - features.mean()) / (features.std() + 1e-8)
        features = features.to(device)

        # 前向传播
        output = model(features)

        # 简单损失（随机目标）
        target = torch.randint(0, 29, (1, 5)).to(device)
        target_lengths = torch.tensor([5], dtype=torch.long).to(device)
        input_lengths = torch.tensor([output.shape[1]], dtype=torch.long).to(device)

        log_probs = torch.log_softmax(output, dim=-1).permute(1, 0, 2)
        ctc_loss = nn.CTCLoss(blank=28)
        loss = ctc_loss(log_probs, target, input_lengths, target_lengths)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1}/{epochs}: Loss={loss.item():.4f}")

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

    model = SimpleASRModel(n_mels=64, n_classes=29).to(device)
    model = train_model(model, epochs=10)

    # 保存模型
    torch.save(model.state_dict(), 'results/asr_model.pth')

    # 2. 生成测试音频
    print("\n" + "="*60)
    print("步骤 2: 生成测试音频")
    print("="*60)

    char_map, index_map = create_char_map()
    audio = generate_test_audio(duration=2.0)
    print(f"音频形状: {audio.shape}")

    # 3. 测试 "Hey Google" 绕过
    print("\n" + "="*60)
    print("步骤 3: 测试 'Hey Google' 绕过攻击")
    print("="*60)

    target_commands = ["hey google", "ok google", "hello"]
    attack_results = []

    for target in target_commands:
        print(f"\n目标命令: '{target}'")

        adv_audio, perturbation, success = generate_adversarial_audio(
            model, audio.clone(), target, char_map, index_map,
            epsilon=0.05, steps=500, lr=0.001,
            use_psychoacoustic=True
        )

        attack_results.append({
            'target': target,
            'success': success,
            'perturbation_norm': torch.norm(perturbation).item(),
            'snr': 10 * torch.log10(
                torch.norm(audio) ** 2 / (torch.norm(perturbation) ** 2 + 1e-10)
            ).item()
        })

        print(f"攻击成功: {success}")
        print(f"扰动范数: {torch.norm(perturbation).item():.4f}")
        print(f"信噪比: {attack_results[-1]['snr']:.2f} dB")

    # 4. 测试不同扰动预算
    print("\n" + "="*60)
    print("步骤 4: 测试不同扰动预算")
    print("="*60)

    epsilons = [0.01, 0.02, 0.05, 0.1, 0.2]
    epsilon_results = []

    target = "hey google"

    for eps in epsilons:
        print(f"\n测试 ε = {eps}")

        adv_audio, perturbation, success = generate_adversarial_audio(
            model, audio.clone(), target, char_map, index_map,
            epsilon=eps, steps=300, lr=0.001,
            use_psychoacoustic=True
        )

        epsilon_results.append({
            'epsilon': eps,
            'success': success,
            'perturbation_norm': torch.norm(perturbation).item(),
            'snr': 10 * torch.log10(
                torch.norm(audio) ** 2 / (torch.norm(perturbation) ** 2 + 1e-10)
            ).item()
        })

        print(f"攻击成功: {success}")
        print(f"扰动范数: {torch.norm(perturbation).item():.4f}")

    # 5. 可视化
    print("\n" + "="*60)
    print("步骤 5: 生成可视化结果")
    print("="*60)

    # 生成最终的对抗样本
    adv_audio, perturbation, success = generate_adversarial_audio(
        model, audio.clone(), "hey google", char_map, index_map,
        epsilon=0.05, steps=500, lr=0.001,
        use_psychoacoustic=True
    )

    # 可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # 时间轴
    t = np.arange(audio.shape[1]) / 16000

    # 原始音频波形
    axes[0, 0].plot(t[:1000], audio[0, :1000].numpy(), 'b-', alpha=0.7)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].set_title('Original Audio Waveform')
    axes[0, 0].grid(True)

    # 对抗音频波形
    axes[0, 1].plot(t[:1000], adv_audio[0, :1000].detach().cpu().numpy(), 'r-', alpha=0.7)
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].set_title('Adversarial Audio Waveform')
    axes[0, 1].grid(True)

    # 扰动波形
    axes[0, 2].plot(t[:1000], perturbation[0, :1000].cpu().numpy() * 10, 'g-', alpha=0.7)
    axes[0, 2].set_xlabel('Time (s)')
    axes[0, 2].set_ylabel('Amplitude')
    axes[0, 2].set_title('Perturbation (x10)')
    axes[0, 2].grid(True)

    # 原始频谱
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_mels=64
    ).to('cpu')
    original_spec = mel_transform(audio.cpu())[0].numpy()
    axes[1, 0].imshow(original_spec, aspect='auto', origin='lower')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Mel Bin')
    axes[1, 0].set_title('Original Mel Spectrogram')

    # 对抗频谱
    adv_spec = mel_transform(adv_audio.detach().cpu())[0].numpy()
    axes[1, 1].imshow(adv_spec, aspect='auto', origin='lower')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Mel Bin')
    axes[1, 1].set_title('Adversarial Mel Spectrogram')

    # 扰动频谱
    pert_spec = mel_transform(perturbation.detach().cpu())[0].numpy()
    axes[1, 2].imshow(pert_spec * 10, aspect='auto', origin='lower')
    axes[1, 2].set_xlabel('Time')
    axes[1, 2].set_ylabel('Mel Bin')
    axes[1, 2].set_title('Perturbation Spectrogram (x10)')

    plt.suptitle('DeepSpeech "Hey Google" Bypass Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/deepspeech_bypass_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/deepspeech_bypass_visualization.png")

    # 6. 保存实验结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'attack_results': attack_results,
        'epsilon_results': epsilon_results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 7. 打印总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\n'Hey Google' 绕过攻击结果:")
    for r in attack_results:
        print(f"  目标='{r['target']}': 成功={r['success']}, "
              f"扰动={r['perturbation_norm']:.4f}, SNR={r['snr']:.2f}dB")
    print("\n不同扰动预算结果:")
    for r in epsilon_results:
        print(f"  ε={r['epsilon']}: 成功={r['success']}, "
              f"扰动={r['perturbation_norm']:.4f}, SNR={r['snr']:.2f}dB")

    return results


if __name__ == '__main__':
    run_experiment()
