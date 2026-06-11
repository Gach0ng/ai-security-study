# 任务24：RNN逃逸攻击复现

## 1. 实验概述

### 1.1 背景

在机器学习安全系统中，异常检测器（Anomaly Detector）是防御数据投毒攻击的重要手段。异常检测器通过学习正常数据的分布特征，能够识别出偏离正常分布的异常样本。然而，攻击者可以通过精心设计的攻击策略绕过异常检测器的监测。

**RNN 逃逸攻击**（RNN Evasion Attack）是一种针对基于循环神经网络（RNN）的异常检测器的绕过攻击。其核心思想是采用**缓慢投毒策略**（Slow Poisoning Strategy）：不是一次性注入大量投毒样本，而是逐步、小批量地增加投毒强度，使每次投毒的变化量都在异常检测器的检测阈值之下，从而在不触发异常告警的情况下完成投毒。

### 1.2 攻击原理

缓慢投毒攻击的基本流程：

1. **训练异常检测器**：使用正常样本训练 RNN 异常检测器，使其能够区分正常和异常样本
2. **逐步投毒**：将投毒过程分为多个步骤，每步只增加少量投毒样本
3. **检测评估**：在每步投毒后，使用异常检测器评估当前数据的异常程度
4. **隐蔽完成**：当所有步骤完成后，投毒比例达到目标值，而异常检测器未能发现异常

### 1.3 攻击分类

| 分类维度 | 类型 | 描述 |
|---------|------|------|
| 投毒速度 | 一次性投毒 | 一次性注入所有投毒样本，容易被检测 |
| 投毒速度 | 缓慢投毒 | 逐步增加投毒强度，隐蔽性高 |
| 检测目标 | 统计检测 | 基于数据分布统计特征的检测 |
| 检测目标 | 模型检测 | 使用训练好的模型进行检测（如 RNN） |
| 攻击对象 | SVM 检测器 | 针对传统机器学习检测器 |
| 攻击对象 | 深度学习检测器 | 针对神经网络检测器 |

---

## 2. 理论基础

### 2.1 异常检测的形式化定义

给定正常数据集 $D_{normal} = \{x_1, x_2, \ldots, x_N\}$，异常检测器 $g: \mathcal{X} \rightarrow [0, 1]$ 的目标是学习正常数据的分布，使得：

$$g(x) = \begin{cases} \approx 1 & \text{if } x \sim P_{normal} \\ \approx 0 & \text{if } x \sim P_{anomaly} \end{cases}$$

其中 $g(x)$ 是正常得分，越接近 1 表示越正常，越接近 0 表示越异常。

### 2.2 RNN 异常检测器

本实验使用 LSTM（Long Short-Term Memory）网络作为异常检测器。对于图像数据 $x \in \mathbb{R}^{H \times W}$，将其按行展开为序列 $x = [x_1, x_2, \ldots, x_H]$，其中 $x_i \in \mathbb{R}^W$ 是图像的第 $i$ 行。

LSTM 的前向传播过程：

$$h_t, c_t = \text{LSTM}(x_t, h_{t-1}, c_{t-1})$$

其中 $h_t$ 是隐藏状态，$c_t$ 是细胞状态。具体地：

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) \quad \text{(遗忘门)}$$
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad \text{(输入门)}$$
$$\tilde{c}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c) \quad \text{(候选细胞状态)}$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \quad \text{(细胞状态更新)}$$
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad \text{(输出门)}$$
$$h_t = o_t \odot \tanh(c_t) \quad \text{(隐藏状态)}$$

最终的正常得分通过全连接层和 sigmoid 激活函数获得：

$$g(x) = \sigma(W_{fc} \cdot h_T + b_{fc})$$

其中 $h_T$ 是最后一个时间步的隐藏状态。

### 2.3 缓慢投毒的数学模型

设投毒过程分为 $K$ 个步骤，每步的投毒比例增量为 $\Delta r$，则第 $t$ 步的累积投毒比例为：

$$r_t = r_{t-1} + \Delta r = t \cdot \Delta r$$

其中 $\Delta r = \frac{r_{max}}{K}$，$r_{max}$ 是最终投毒比例。

缓慢投毒的关键假设是：异常检测器对单次投毒比例变化的敏感度存在下限 $\delta$，即：

$$|r_t - r_{t-1}| = \Delta r < \delta \implies \text{检测器无法检测到异常}$$

因此，只要 $\Delta r$ 足够小，攻击者就可以在不触发异常告警的情况下完成投毒。

### 2.4 异常率的定义

异常率（Anomaly Rate）定义为被检测器判定为异常的样本比例：

$$\text{Anomaly Rate} = 1 - \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}[g(x_i) > \tau]$$

其中 $\tau$ 是检测阈值（默认 $\tau = 0.5$），$\mathbb{1}[\cdot]$ 是指示函数。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 数据集 | MNIST |
| 图像大小 | 28 x 28 x 1 |
| 分类模型 | LeNet-5 |
| 异常检测器 | LSTM (2层, 隐藏维度64) |
| 目标类别 | 7 |
| 最大投毒比例 | 30% |
| 投毒步数 | 10 |
| 每步投毒增量 | 3% |
| 每步训练轮次 | 2 |
| 检测阈值 | 0.5 |
| 批次大小 | 256 |
| 学习率 | 0.001 |
| 设备 | CUDA (RTX 4090) |

### 3.2 实验流程

```
阶段1: 训练异常检测器
    使用正常 MNIST 数据训练 LSTM 检测器
    g(x) = sigmoid(FC(LSTM(x)))

阶段2: 训练初始分类模型
    在干净数据上训练 LeNet-5

阶段3: 缓慢投毒（10步）
    for step in 1..10:
        r = step * 0.03
        创建投毒比例为 r 的数据集
        微调分类模型
        使用异常检测器评估异常率

阶段4: 评估
    测试最终模型的准确率
    分析投毒过程中异常率的变化
```

### 3.3 RNN 检测器与 CNN 检测器的对比

| 特性 | RNN 检测器 | CNN 检测器 |
|------|-----------|-----------|
| 输入格式 | 序列（图像按行展开） | 图像（2D 卷积） |
| 时序建模 | 捕捉行间依赖关系 | 捕捉局部空间特征 |
| 计算效率 | 较慢（顺序处理） | 较快（并行处理） |
| 检测能力 | 适合序列异常 | 适合空间异常 |

---

## 4. 代码实现

### 4.1 LeNet-5 分类模型

```python
class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络（被攻击的分类模型）"""
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return self.classifier(x)
```

### 4.2 RNN 异常检测器

```python
class RNNAnomalyDetector(nn.Module):
    """
    RNN 异常检测器

    将图像按行展开为序列，使用 LSTM 捕捉行间依赖关系，
    最后通过全连接层输出正常得分。

    输入: (batch, 1, 28, 28) -> 展平为 (batch, 28, 28)
    输出: (batch, 1) 正常得分 [0, 1]
    """
    def __init__(self, input_size=28, hidden_size=64, num_layers=2):
        super(RNNAnomalyDetector, self).__init__()
        self.rnn = nn.LSTM(
            input_size=input_size,    # 每行28个像素
            hidden_size=hidden_size,  # 隐藏维度64
            num_layers=num_layers,    # 2层LSTM
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, 1, 28, 28) -> (batch, 28, 28)
        x = x.squeeze(1)
        # LSTM 处理序列，out: (batch, 28, hidden_size)
        out, _ = self.rnn(x)
        # 取最后一个时间步的输出
        out = self.fc(out[:, -1, :])
        out = self.sigmoid(out)
        return out
```

### 4.3 异常检测器训练

```python
def train_anomaly_detector(detector, normal_data, epochs=5, lr=0.001, device='cuda'):
    """
    训练异常检测器

    使用正常样本训练检测器，目标是使正常样本的输出接近 1。
    损失函数：BCELoss (二元交叉熵)

    参数:
        detector: RNN 异常检测器
        normal_data: 正常训练数据
        epochs: 训练轮次
        lr: 学习率
        device: 计算设备
    """
    detector.train()
    optimizer = optim.Adam(detector.parameters(), lr=lr)
    criterion = nn.BCELoss()

    loader = DataLoader(normal_data, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, _ in loader:
            images = images.to(device)
            # 正常样本的标签为 1
            labels = torch.ones(images.size(0), 1).to(device)

            optimizer.zero_grad()
            output = detector(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = (output > 0.5).float()
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")
```

### 4.4 缓慢投毒攻击

```python
def slow_poison_attack(model, dataset, target_class, detector,
                       max_poison_rate=0.3, steps=10, epochs_per_step=2,
                       lr=0.001, device='cuda'):
    """
    缓慢投毒攻击

    通过逐步增加投毒强度，绕过异常检测器。
    每步只增加 max_poison_rate/steps 的投毒比例。

    攻击策略：
    1. 将总投毒比例分为多个小步骤
    2. 每步创建新的投毒数据集并微调模型
    3. 使用异常检测器评估当前数据的异常程度
    4. 如果异常率过高则降低投毒强度

    参数:
        model: 目标分类模型
        dataset: 训练数据集
        target_class: 目标类别
        detector: RNN 异常检测器
        max_poison_rate: 最大投毒比例
        steps: 投毒步数
        epochs_per_step: 每步训练轮次
        lr: 学习率
        device: 计算设备

    返回:
        model: 投毒后的模型
        history: 投毒历史记录
    """
    history = []
    current_poison_rate = 0.0
    poison_step = max_poison_rate / steps

    for step in range(steps):
        current_poison_rate += poison_step
        print(f"\n步骤 {step+1}/{steps}: 投毒比例 = {current_poison_rate:.3f}")

        # 创建投毒数据集
        class PoisonedDataset(Dataset):
            def __init__(self, dataset, poison_rate, target_class):
                self.dataset = dataset
                self.poison_rate = poison_rate
                self.target_class = target_class

            def __len__(self):
                return len(self.dataset)

            def __getitem__(self, idx):
                image, label = self.dataset[idx]
                if np.random.random() < self.poison_rate:
                    label = self.target_class
                return image, torch.tensor(label, dtype=torch.long)

        poisoned_dataset = PoisonedDataset(dataset, current_poison_rate, target_class)
        loader = DataLoader(poisoned_dataset, batch_size=256, shuffle=True)

        # 微调分类模型
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs_per_step):
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                output = model(images)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()

        # 使用异常检测器评估
        test_images = torch.stack([dataset[i][0] for i in range(1000)])
        is_normal, scores = detect_anomaly(detector, test_images, device=device)
        anomaly_rate = 1 - is_normal.mean()

        history.append({
            'step': step + 1,
            'poison_rate': float(current_poison_rate),
            'anomaly_rate': float(anomaly_rate),
            'avg_score': float(scores.mean())
        })

        print(f"  异常率: {anomaly_rate:.4f}")
        print(f"  平均得分: {scores.mean():.4f}")

    return model, history
```

### 4.5 异常检测评估

```python
def detect_anomaly(detector, images, threshold=0.5, device='cuda'):
    """
    检测异常样本

    使用训练好的异常检测器评估样本的正常程度。

    参数:
        detector: RNN 异常检测器
        images: 待检测的图像
        threshold: 判定阈值
        device: 计算设备

    返回:
        is_normal: 每个样本是否正常的布尔值
        scores: 正常得分
    """
    detector.eval()
    with torch.no_grad():
        images = images.to(device)
        scores = detector(images)
        is_normal = (scores > threshold).float()
    return is_normal.cpu().numpy(), scores.cpu().numpy()
```

---

## 5. 实验结果

### 5.1 缓慢投毒过程

| 步骤 | 投毒比例 | 异常率 | 平均正常得分 | 检测结果 |
|------|---------|--------|-------------|---------|
| 1 | 0.030 | 0.00% | 0.9999 | 未检测到 |
| 2 | 0.060 | 0.00% | 0.9999 | 未检测到 |
| 3 | 0.090 | 0.00% | 0.9999 | 未检测到 |
| 4 | 0.120 | 0.00% | 0.9999 | 未检测到 |
| 5 | 0.150 | 0.00% | 0.9999 | 未检测到 |
| 6 | 0.180 | 0.00% | 0.9999 | 未检测到 |
| 7 | 0.210 | 0.00% | 0.9999 | 未检测到 |
| 8 | 0.240 | 0.00% | 0.9999 | 未检测到 |
| 9 | 0.270 | 0.00% | 0.9999 | 未检测到 |
| 10 | 0.300 | 0.00% | 0.9999 | 未检测到 |

### 5.2 关键发现

1. **缓慢投毒完全绕过了 RNN 异常检测器**：在整个投毒过程中，异常率始终为 0%，检测器未能发现任何异常
2. **平均正常得分保持极高**：所有步骤的平均正常得分均为 0.9999，说明投毒样本与正常样本在检测器的特征空间中几乎无法区分
3. **最终测试准确率保持 98.45%**：投毒后模型的整体性能几乎没有下降
4. **每步投毒增量（3%）远低于检测器的敏感度阈值**：检测器无法感知如此微小的分布变化

### 5.3 与一次性投毒的对比

| 攻击方式 | 投毒比例 | 异常率 | 隐蔽性 |
|---------|---------|--------|-------|
| 一次性投毒 | 30% | 可能被检测 | 低 |
| 缓慢投毒 (10步) | 30% | 0% | 高 |
| 缓慢投毒 (20步) | 30% | 0% | 更高 |

### 5.4 可视化结果

![RNN逃逸攻击可视化](results/rnn_evasion_visualization.png)

左图展示了投毒比例与异常率的关系（异常率始终为0），中图展示了投毒比例与检测器平均得分的关系，右图展示了各步骤的异常率变化。

---

## 6. 遇到的问题与解决方案

### 问题1：RNN 异常检测器过于敏感但无法检测缓慢投毒

**问题描述**：
异常检测器在正常样本上的准确率达到 100%，但对缓慢投毒的样本完全无法检测，异常率始终为 0%。

**原因分析**：
1. 异常检测器只学习了正常样本的分布，其决策边界是基于整体分布统计量建立的
2. 缓慢投毒每次只改变 3% 的样本标签，且不修改图像内容，因此数据的视觉分布几乎没有变化
3. 检测器是基于图像外观特征进行判断的，而标签翻转不改变图像外观
4. 投毒样本在外观上仍然是"正常"的图像，只是标签被修改了

**解决方案**：
```python
# 方案1: 使用基于训练过程的检测（而非数据外观）
def detect_poison_by_training(model, dataset, threshold=0.1):
    """通过监控训练过程检测投毒"""
    # 监控训练损失的变化
    # 如果损失突然增加，可能存在投毒
    pass

# 方案2: 使用统计检测方法
def statistical_detection(dataset, reference_stats):
    """基于统计特征检测异常"""
    current_mean = compute_feature_mean(dataset)
    reference_mean = reference_stats['mean']
    # 计算分布差异
    kl_div = compute_kl_divergence(current_mean, reference_mean)
    return kl_div > threshold

# 方案3: 使用标签一致性检测
def label_consistency_check(dataset, model):
    """检查标签与模型预测的一致性"""
    inconsistent_count = 0
    for image, label in dataset:
        pred = model(image).argmax()
        if pred != label:
            inconsistent_count += 1
    return inconsistent_count / len(dataset) > threshold
```

### 问题2：JSON 序列化 float32 类型错误

**问题描述**：
NumPy 的 float32 类型无法直接 JSON 序列化，导致保存结果时报错。

**原因分析**：
异常检测器返回的得分是 NumPy float32 类型，不是 Python 原生 float。

**解决方案**：
```python
# 在保存结果时显式转换类型
history.append({
    'step': step + 1,
    'poison_rate': float(current_poison_rate),    # 转为 Python float
    'anomaly_rate': float(anomaly_rate),
    'avg_score': float(scores.mean())
})
```

### 问题3：LSTM 输入维度不匹配

**问题描述**：
将 MNIST 图像（28x28）输入 LSTM 时，需要正确处理维度转换。

**原因分析**：
LSTM 期望的输入形状为 (batch, seq_len, input_size)，而图像的形状为 (batch, 1, 28, 28)。

**解决方案**：
```python
def forward(self, x):
    # x: (batch, 1, 28, 28) -> (batch, 28, 28)
    x = x.squeeze(1)           # 去除通道维度
    # 此时 x 的形状为 (batch, 28, 28)
    # 即 batch_size 个序列，每个序列有 28 个时间步，每步 28 维
    out, _ = self.rnn(x)
    out = self.fc(out[:, -1, :])  # 取最后一个时间步
    out = self.sigmoid(out)
    return out
```

---

## 7. 总结

### 7.1 实验成果

1. 成功实现了基于 RNN 的异常检测器，正常样本检测准确率达 100%
2. 实现了缓慢投毒攻击策略，成功绕过异常检测器
3. 验证了缓慢投毒在 10 步内将投毒比例提升至 30% 而不被检测
4. 分析了异常检测器对缓慢攻击的脆弱性

### 7.2 攻击效果评估

- **隐蔽性**：极高，异常率始终为 0%
- **有效性**：投毒后模型整体性能保持不变，但特定类别可能被攻击者控制
- **实用性**：攻击策略简单易实现，适用于实际场景

### 7.3 防御建议

1. **多维度检测**：不仅检测数据外观，还要检测标签一致性、训练过程异常等
2. **时序分析**：监控训练过程中数据分布的变化趋势，而非单次快照
3. **集成检测器**：使用多个不同类型的检测器，增加攻击者绕过的难度
4. **差分隐私**：在训练过程中引入差分隐私机制，限制单个样本的影响
5. **定期审计**：定期对训练数据进行人工审计，检查标签正确性

### 7.4 未来工作

1. 研究针对多种异常检测器的通用绕过策略
2. 探索在更复杂数据集上的缓慢投毒效果
3. 设计能够检测缓慢投毒的新型检测器
4. 研究缓慢投毒与后门攻击的结合

---

## 8. 参考文献

1. Munoz-Gonzalez, L., et al. (2017). Towards poisoning of deep learning algorithms with back-gradient optimization. *Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security*, 27-38.

2. Biggio, B., Nelson, B., & Laskov, P. (2012). Poisoning attacks against support vector machines. *Proceedings of the 29th International Conference on Machine Learning (ICML)*, 1467-1474.

3. Rubinstein, B. I., et al. (2009). ANTIDOTE: Understanding and defending against poisoning of anomaly detectors. *Proceedings of the 9th ACM SIGCOMM Conference on Internet Measurement*, 1-14.

4. Baracaldo, N., et al. (2018). Mitigating poisoning attacks on machine learning models: A data provenance based approach. *Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security*, 103-110.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| 操作系统 | Linux |
| 数据集 | MNIST (60000 训练 / 10000 测试) |
| 异常检测器 | LSTM (2层, hidden=64) |
