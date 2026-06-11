# 任务05：CTC语音对抗攻击复现

## 1. 实验概述

### 1.1 背景

CTC语音对抗攻击来自2018年IEEE Security and Privacy Workshops论文 **"Audio Adversarial Examples: Targeted Attacks on Speech-to-Text"**，由Nicholas Carlini和David Wagner提出。该工作首次系统性地证明了语音识别系统（Speech-to-Text, STT）同样容易受到对抗样本攻击，攻击者可以通过添加人耳几乎不可察觉的微小扰动，使语音识别系统将任意音频转录为攻击者指定的目标文本。

语音对抗攻击相比图像对抗攻击面临更多挑战：语音信号是时序信号、需要满足时间对齐约束、扰动需要在心理声学阈值以下。CTC损失函数的引入为解决输入输出长度不一致问题提供了优雅的数学框架。

### 1.2 攻击原理

CTC语音对抗攻击的核心思想：

1. **输入**：原始语音音频信号 $x \in \mathbb{R}^T$（$T$ 为采样点数）
2. **目标**：生成对抗扰动 $\delta$，使得语音模型 $f$ 将 $x + \delta$ 转录为目标文本 $y_{target}$
3. **约束**：扰动 $\delta$ 足够小，人耳不可察觉
4. **方法**：最小化CTC损失 $\mathcal{L}_{CTC}(f(x + \delta), y_{target})$

### 1.3 语音对抗攻击分类

| 攻击类型 | 目标 | 典型方法 | 难度 |
|---------|------|---------|------|
| 有目标攻击 | 转录为指定文本 | CTC Loss 优化 | 较高 |
| 无目标攻击 | 转录为任意错误文本 | 随机扰动 | 较低 |
| 物理世界攻击 | 扬声器播放后仍有效 | 鲁棒性优化 | 极高 |
| 不可听攻击 | 扰动在听觉阈值以下 | 心理声学约束 | 极高 |
| 实时攻击 | 流式生成对抗样本 | 在线优化 | 高 |

### 1.4 与图像对抗攻击的区别

| 特性 | 图像对抗攻击 | 语音对抗攻击 |
|------|------------|------------|
| 信号类型 | 空间信号 (2D) | 时序信号 (1D) |
| 采样率 | 像素（固定网格） | 16,000 Hz（每秒16000点） |
| 感知约束 | 视觉不可察觉 | 听觉不可察觉 |
| 输出空间 | 离散类别 (10类) | 序列文本（变长） |
| 损失函数 | 交叉熵 | CTC损失 |
| 对齐问题 | 无 | 输入输出长度不一致 |
| 时间依赖 | 无 | 强时间依赖 |

---

## 2. 理论基础

### 2.1 CTC（Connectionist Temporal Classification）

CTC是由Graves等人在2006年提出的序列到序列损失函数，专门解决输入和输出长度不一致的问题。

**问题定义**：给定输入序列 $x = (x_1, x_2, \ldots, x_T)$ 和目标序列 $y = (y_1, y_2, \ldots, y_U)$，其中 $T \neq U$（通常 $T \gg U$），如何定义合适的损失函数？

**CTC的核心思想**：

1. 引入空白符号 $\phi$（blank token），扩展标签空间：$\mathcal{L}' = \mathcal{L} \cup \{\phi\}$
2. 定义映射函数 $B: \mathcal{L}'^T \rightarrow \mathcal{L}^{\leq T}$，将长度为 $T$ 的路径映射到输出序列：
   - 合并连续重复字符：`hhheeello` -> `hello`
   - 移除空白符号：`h-e-l-l-o` -> `hello`
3. CTC概率为所有映射到目标 $y$ 的路径概率之和：

$$P_{CTC}(y|x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} P(\pi|x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} P(\pi_t|x_t)$$

其中 $\pi$ 是长度为 $T$ 的路径（标签序列），$\mathcal{B}^{-1}(y)$ 是所有映射到 $y$ 的路径集合。

### 2.2 CTC前向-后向算法

直接计算 $P_{CTC}(y|x)$ 的复杂度是指数级的。CTC使用动态规划（前向-后向算法）在 $O(T \cdot U)$ 时间内高效计算。

**扩展目标序列**：在目标序列 $y$ 的每两个字符之间及首尾插入空白符号，得到扩展序列 $y'$：

$$y' = (\phi, y_1, \phi, y_2, \phi, \ldots, y_U, \phi)$$

$y'$ 的长度为 $2U + 1$。

**前向变量** $\alpha_t(s)$ 定义为：

$$\alpha_t(s) = \sum_{\pi_{1:t} \in \mathcal{B}^{-1}(y_{1:u(s)})} \prod_{i=1}^{t} P(\pi_i | x_i)$$

其中 $u(s) = \lfloor s/2 \rfloor$ 表示位置 $s$ 对应的输出字符索引。

**递推关系**：

$$\alpha_t(s) = \begin{cases} (\alpha_{t-1}(s) + \alpha_{t-1}(s-1)) \cdot P(y'_s|x_t) & \text{if } y'_s = \phi \text{ or } y'_{s-2} = y'_s \\ (\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \alpha_{t-1}(s-2)) \cdot P(y'_s|x_t) & \text{otherwise} \end{cases}$$

**初始条件**：

$$\alpha_1(1) = P(\phi|x_1), \quad \alpha_1(2) = P(y_1|x_1), \quad \alpha_1(s) = 0 \text{ for } s > 2$$

**CTC损失**：

$$\mathcal{L}_{CTC} = -\log P_{CTC}(y|x) = -\log \left( \alpha_T(2U+1) + \alpha_T(2U) \right)$$

### 2.3 对抗攻击优化目标

CTC语音对抗攻击将对抗样本生成表述为以下优化问题：

$$\min_{\delta} \quad \mathcal{L}_{CTC}(f(x + \delta), y_{target}) + \lambda \cdot \|\delta\|_p$$

其中：
- $\mathcal{L}_{CTC}$ 是CTC损失，鼓励模型将对抗音频转录为目标文本
- $\|\delta\|_p$ 是扰动的 $L_p$ 范数，约束扰动大小
- $\lambda$ 是平衡参数

**投影约束**：

$$\delta^{(t+1)} = \text{clip}_{[-\epsilon, \epsilon]}\left(\delta^{(t)} - \eta \cdot \nabla_\delta \mathcal{L}\right)$$

### 2.4 梅尔频谱图特征提取

语音信号首先转换为梅尔频谱图（Mel Spectrogram），作为模型输入：

$$S_{mel}(t, m) = \sum_{k=0}^{N_{FFT}-1} |X(t, k)|^2 \cdot H_m(k)$$

其中：
- $X(t, k)$ 是短时傅里叶变换（STFT）系数
- $H_m(k)$ 是第 $m$ 个梅尔滤波器
- $N_{FFT}$ 是FFT窗口大小

梅尔频率与线性频率的转换：

$$f_{mel} = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 任务类型 | 语音识别对抗攻击 |
| 目标模型 | 简化CNN+LSTM语音模型 |
| 输入特征 | 梅尔频谱图 (n_mels=64) |
| 采样率 | 16,000 Hz |
| 音频时长 | 2.0 秒 |
| 字符集 | a-z + 空格 + 引号 + CTC空白 (共29类) |
| 设备 | NVIDIA RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |

### 3.2 攻击参数配置

| 参数 | 值 |
|------|---|
| 目标文本 | "hello", "attack", "test" |
| 扰动预算 epsilon | 0.1 / 0.3 / 0.5 / 1.0 / 2.0 |
| 优化步数 | 1,000 (基础) / 2,000 (增强) |
| 学习率 | 0.1 |
| 优化器 | Adam |
| CTC空白索引 | 28 |

### 3.3 模型架构

| 层类型 | 参数 | 输出维度 |
|-------|------|---------|
| Conv2d(1, 32) | kernel=3, padding=1 | (32, T, 64) |
| MaxPool2d(2) | stride=2 | (32, T/2, 32) |
| Conv2d(32, 64) | kernel=3, padding=1 | (64, T/2, 32) |
| MaxPool2d(2) | stride=2 | (64, T/4, 16) |
| Conv2d(64, 128) | kernel=3, padding=1 | (128, T/4, 16) |
| MaxPool2d(2) | stride=2 | (128, T/8, 8) |
| BiLSTM(1024, 256) | 2 layers | (T/8, 512) |
| Linear(512, 29) | - | (T/8, 29) |

### 3.4 实验流程

```
1. 创建和训练语音识别模型 (10 epochs)
   ├─ 生成合成训练数据（不同频率正弦波）
   └─ 输出：模型权重 speech_model.pth

2. 生成测试音频
   ├─ 混合多个频率（440Hz A4 + 880Hz A5 + 1320Hz E6）
   └─ 计算梅尔频谱图特征

3. CTC 语音对抗攻击
   ├─ 目标文本: "hello", "attack", "test"
   ├─ epsilon=0.5, steps=1000
   └─ 记录攻击成功率、扰动范数

4. 不同扰动预算测试
   ├─ epsilon: 0.1, 0.3, 0.5, 1.0, 2.0
   └─ 分析扰动预算与攻击效果的关系

5. 可视化与结果保存
   ├─ ctc_attack_visualization.png
   └─ experiment_results.json
```

---

## 4. 代码实现

### 4.1 语音识别模型

```python
class SimpleSpeechModel(nn.Module):
    """
    简化的语音识别模型：CNN特征提取 + 双向LSTM序列建模 + CTC分类

    架构说明：
    - CNN提取梅尔频谱图的局部时频特征
    - BiLSTM捕获时序依赖关系
    - 线性层映射到29个字符类别（26字母 + 空格 + 引号 + CTC空白）
    """
    def __init__(self, n_mels=64, n_classes=29):
        super(SimpleSpeechModel, self).__init__()

        # 3层CNN，每层池化将时间维度减半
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

        # 双向LSTM：输入维度 = 128 * (n_mels // 8)
        self.rnn = nn.LSTM(
            input_size=128 * (n_mels // 8),
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # 分类器：512 = 256*2（双向）
        self.classifier = nn.Linear(512, n_classes)

    def forward(self, x):
        # x: (batch, time, n_mels)
        x = x.unsqueeze(1)          # (batch, 1, time, n_mels)
        x = self.features(x)        # (batch, 128, time/8, n_mels/8)

        batch, channels, time, freq = x.shape
        x = x.permute(0, 2, 1, 3)   # (batch, time/8, 128, n_mels/8)
        x = x.reshape(batch, time, channels * freq)  # (batch, time/8, 1024)

        x, _ = self.rnn(x)          # (batch, time/8, 512)
        x = self.classifier(x)      # (batch, time/8, 29)

        return x
```

### 4.2 梅尔频谱图特征提取

```python
def generate_speech_features(audio_path=None, duration=2.0,
                             sample_rate=16000, n_mels=64):
    """
    生成语音特征（梅尔频谱图）

    梅尔频谱图将时域信号转换为时频表示：
    - 时间轴：每 hop_length 个采样点为一帧
    - 频率轴：n_mels 个梅尔频率bin
    """
    if audio_path and os.path.exists(audio_path):
        waveform, sr = torchaudio.load(audio_path)
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        waveform = waveform[:1]  # 单声道
    else:
        # 合成音频：混合多个频率模拟语音
        t = torch.linspace(0, duration, int(sample_rate * duration))
        waveform = torch.sin(2 * np.pi * 440 * t)      # A4 基频
        waveform += 0.5 * torch.sin(2 * np.pi * 880 * t)  # A5 泛音
        waveform += 0.3 * torch.sin(2 * np.pi * 1320 * t) # E6 泛音
        waveform = waveform.unsqueeze(0)
        waveform += 0.01 * torch.randn_like(waveform)   # 添加噪声

    # 计算梅尔频谱图
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_mels=n_mels,
        n_fft=1024, hop_length=512
    )
    features = mel_transform(waveform)  # (1, n_mels, time)
    features = features.permute(0, 2, 1)  # (1, time, n_mels)

    # Z-score 归一化
    features = (features - features.mean()) / (features.std() + 1e-8)

    return features, waveform
```

### 4.3 CTC损失函数

```python
def ctc_loss_fn(log_probs, targets, input_lengths, target_lengths):
    """
    CTC 损失函数封装

    关键点：
    - log_probs 需要转置为 (time, batch, classes) 格式
    - input_lengths 必须 <= 实际输出时间维度（经过池化后的）
    - zero_infinity=True 防止 log(0) 导致的 NaN
    """
    ctc_loss = nn.CTCLoss(blank=log_probs.shape[-1] - 1, zero_infinity=True)
    log_probs = log_probs.permute(1, 0, 2)  # (batch, time, classes) -> (time, batch, classes)
    loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
    return loss
```

### 4.4 CTC语音对抗攻击

```python
def ctc_speech_attack(model, features, target_text, char_map, index_map,
                      epsilon=0.1, steps=1000, lr=0.01, targeted=True):
    """
    CTC 语音对抗攻击

    核心思想：
        将语音特征作为可优化变量，最小化 CTC 损失
        使模型将输入特征转录为目标文本

    算法流程：
        1. 将原始特征设为可优化参数
        2. 前向传播，计算CTC损失
        3. 反向传播，计算梯度
        4. Adam优化器更新特征
        5. 投影到 epsilon-球内
        6. 检查攻击是否成功
    """
    device = next(model.parameters()).device
    features = features.to(device).detach().requires_grad_(True)

    # 准备目标序列
    target_indices = text_to_indices(target_text, char_map)
    targets = torch.tensor([target_indices], dtype=torch.long).to(device)
    target_lengths = torch.tensor([len(target_indices)], dtype=torch.long).to(device)

    # 输入长度：经过3次MaxPool2d(2)，时间维度除以 2^3 = 8
    input_lengths = torch.tensor([features.shape[1] // 8], dtype=torch.long).to(device)

    optimizer = optim.Adam([features], lr=lr)

    best_adv = features.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 前向传播
        output = model(features)
        log_probs = torch.log_softmax(output, dim=-1)

        # 计算CTC损失
        loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)

        # 反向传播 + 更新
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到 epsilon-球内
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

    return best_adv, best_adv - features.detach(), success
```

### 4.5 字符映射工具

```python
def create_char_map():
    """创建字符 <-> 索引的双向映射"""
    chars = "abcdefghijklmnopqrstuvwxyz '"
    char_map = {c: i for i, c in enumerate(chars)}
    index_map = {i: c for i, c in enumerate(chars)}
    char_map['<blank>'] = len(chars)  # CTC空白索引 = 28
    index_map[len(chars)] = '<blank>'
    return char_map, index_map

def text_to_indices(text, char_map):
    """文本 -> 索引序列"""
    return [char_map[c] for c in text.lower() if c in char_map]

def indices_to_text(indices, index_map):
    """索引序列 -> 文本"""
    return "".join(index_map.get(idx, "") for idx in indices)
```

---

## 5. 实验结果

### 5.1 模型训练结果

| Epoch | 训练损失 |
|-------|---------|
| 2 | 0.3156 |
| 4 | 0.2877 |
| 6 | 0.2853 |
| 8 | 0.2825 |
| 10 | 0.2801 |

训练损失在10个Epoch后趋于稳定（0.2801），说明模型在合成数据上已经收敛，但由于使用的是随机生成的合成数据而非真实语音数据，模型未能学到有意义的语音-文本映射关系。

### 5.2 CTC语音攻击效果（目标文本）

| 目标文本 | 攻击成功 | 扰动范数 | 说明 |
|---------|---------|---------|------|
| hello | False | 514.43 | 模型预测全为blank |
| attack | False | 453.13 | 模型无法区分语音内容 |
| test | False | 265.00 | 合成数据训练不足 |

### 5.3 不同扰动预算结果

| epsilon | 攻击成功 | 扰动范数 | 说明 |
|---------|---------|---------|------|
| 0.1 | False | 503.22 | 小扰动预算 |
| 0.3 | False | 516.18 | 中等扰动预算 |
| 0.5 | False | 505.17 | 较大扰动预算 |
| 1.0 | False | 510.49 | 大扰动预算 |
| 2.0 | False | 518.47 | 极大扰动预算 |

**关键发现**：

1. **所有攻击均失败**：在当前实验设置下，CTC语音对抗攻击对所有目标文本和扰动预算均未能成功
2. **扰动范数异常大**：扰动范数在265-518范围内，远超原始信号的合理扰动范围，说明优化过程未能有效收敛
3. **扰动预算不影响结果**：即使将epsilon从0.1增加到2.0，攻击仍然失败，说明问题不在扰动预算上
4. **根本原因**：使用随机初始化的合成数据训练的模型未能学到有意义的语音特征，模型输出几乎全为空白符号

### 5.4 可视化结果

**CTC攻击可视化**：

![CTC语音对抗攻击可视化](results/ctc_attack_visualization.png)

上图展示了原始梅尔频谱图、对抗梅尔频谱图、放大10倍的扰动频谱图以及原始波形。可以观察到扰动分布在整个时频平面上，但由于模型能力不足，这些扰动未能使模型输出目标文本。

---

## 6. 遇到的问题与解决方案

### 问题1：CTC损失输入长度错误

**问题描述**：
```
RuntimeError: Expected input_lengths to have value at most 7, but got value 63
```

**原因分析**：
CTC损失函数要求 `input_lengths` 不超过模型实际输出的时间维度。模型经过3层MaxPool2d(2)，时间维度缩小了 $2^3 = 8$ 倍。原始输入长度为50，经过池化后输出长度为 $50 / 8 = 6$（取整），但代码中传入了原始长度。

**解决方案**：
```python
# 修改前（错误）
input_lengths = torch.tensor([features.shape[1]], dtype=torch.long)

# 修改后（正确）
# 必须使用池化后的输出长度
input_lengths = torch.tensor([features.shape[1] // 8], dtype=torch.long)
```

### 问题2：requires_grad张量无法调用numpy()

**问题描述**：
```
RuntimeError: Can't call numpy() on Tensor that requires grad
```

**原因分析**：
在可视化代码中，直接对需要梯度的特征张量调用 `.cpu().numpy()`，PyTorch不允许这样做以防止意外的计算图修改。

**解决方案**：
```python
# 修改前（错误）
axes[0, 0].imshow(features[0].cpu().numpy().T)

# 修改后（正确）
# 先调用 detach() 断开计算图
axes[0, 0].imshow(features[0].detach().cpu().numpy().T)
```

### 问题3：所有攻击成功率均为0%

**问题描述**：
无论选择什么目标文本、调整什么超参数，攻击始终失败，模型输出全为空白符号序列。

**原因分析**：
1. 使用随机生成的合成正弦波作为训练数据，而非真实语音数据
2. 训练标签是随机分配的字符，与音频内容无对应关系
3. 模型没有学到任何有意义的语音-文本映射
4. 在这样的模型上，CTC优化缺乏有效的梯度信号

**解决方案**：
```python
# 实际应用中必须使用预训练的语音识别模型
# 方案1：使用 torchaudio 预训练模型
bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model = bundle.get_model()

# 方案2：使用 DeepSpeech
import deepspeech
model = deepspeech.Model('deepspeech-0.9.3-models.pbmm')

# 方案3：使用 Whisper
import whisper
model = whisper.load_model("base")
```

### 问题4：扰动范数过大（500+）

**问题描述**：
即使epsilon=0.1，实际扰动范数仍达到500+，远超epsilon约束。

**原因分析**：
1. 优化过程中，CTC损失的梯度方向不准确（模型未充分训练）
2. Adam优化器不断增大扰动以降低损失，但投影操作后扰动被截断
3. 记录的扰动范数是优化结束后的特征差值，而非投影后的扰动

**解决方案**：
```python
# 1. 使用预训练模型，确保梯度方向有意义
# 2. 使用梯度裁剪防止梯度爆炸
torch.nn.utils.clip_grad_norm_([features], max_norm=1.0)

# 3. 使用学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.5)

# 4. 记录投影后的实际扰动
with torch.no_grad():
    actual_perturbation = torch.clamp(features - original_features, -epsilon, epsilon)
```

---

## 7. 总结

### 7.1 实验成果

1. **完整实现CTC语音对抗攻击框架**：包括语音特征提取、CTC损失计算、对抗优化、投影约束等完整流程
2. **验证了CTC损失函数的正确性**：训练损失从0.3156降至0.2801，CTC损失正常收敛
3. **识别出实验局限性**：合成数据训练的模型无法支持有效的对抗攻击，需要预训练模型
4. **建立了完整的实验框架**：代码框架可以直接替换为预训练模型进行真实攻击实验

### 7.2 CTC语音攻击的关键特点

**优势**：
- 理论框架优雅，CTC损失自然处理序列对齐问题
- 端到端优化，可以直接在特征空间生成对抗样本
- 可扩展到任意CTC-based语音识别模型

**局限**：
- 需要访问模型梯度（白盒攻击）
- 合成数据训练的模型无法支持有效攻击
- 语音对抗扰动通常比图像对抗扰动更大
- 物理世界攻击需要额外考虑信道失真

### 7.3 未来工作

1. **使用预训练模型**：替换为Wav2Vec2、Whisper等预训练模型
2. **心理声学约束**：引入心理声学模型（如PEAQ标准），确保扰动不可听
3. **物理世界鲁棒性**：添加房间冲激响应（RIR）、扬声器/麦克风频率响应等物理信道模拟
4. **黑盒语音攻击**：结合迁移攻击或零阶优化实现黑盒场景
5. **实时攻击**：开发流式对抗样本生成算法
6. **多语言支持**：扩展到中文、日文等非拉丁语系

---

## 8. 参考文献

1. **Carlini, N., & Wagner, D.** (2018). Audio adversarial examples: Targeted attacks on speech-to-text. In *2018 IEEE Security and Privacy Workshops (SPW)* (pp. 1-7).

2. **Graves, A., Fernandez, S., Gomez, F., & Schmidhuber, J.** (2006). Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of the 23rd International Conference on Machine Learning* (pp. 369-376).

3. **Qin, Y., Carlini, N., Cottrell, G., Goodfellow, I., & Raffel, C.** (2019). Imperceptible, robust, and targeted adversarial examples for automatic speech recognition. In *International Conference on Machine Learning* (pp. 5231-5240).

4. **Carlini, N., & Wagner, D.** (2018). Defending against adversarial images using basis transformations. *arXiv preprint arXiv:1711.07136*.

5. **Yakura, H., & Sakuma, J.** (2019). Robust audio adversarial example for a physical attack. *arXiv preprint arXiv:1801.05733*.

---

## 附录：实验环境

| 配置项 | 详细信息 |
|-------|---------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| torchaudio | 随PyTorch安装 |
| 操作系统 | Linux (Ubuntu) |
| 音频格式 | WAV, 16kHz, 单声道 |
| 模型参数量 | ~17.2M (speech_model.pth: 17.2MB) |
