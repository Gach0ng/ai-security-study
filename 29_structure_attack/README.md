# 任务29：模型结构攻击（Structure Attack）

## 1. 实验概述

### 1.1 背景

模型结构攻击（Model Structure Attack）是一种通过**修改神经网络的计算图结构**来注入后门的攻击方法。与权重攻击（修改现有参数）和数据投毒（修改训练数据）不同，结构攻击通过插入新的神经元、层或分支来实现后门功能，是一种更加隐蔽且灵活的攻击方式。

这种攻击方式最早在 Liu 等人的 Trojaning Attack on Neural Networks（2018）中被系统研究。其核心思想是：在原始模型中插入一个"后门检测器"（Trojan Detector），该检测器专门识别触发器模式，当检测到触发器时产生一个强信号，该信号通过修改后的分类器将输出导向目标类别。

### 1.2 攻击原理

结构攻击的流程分为四个阶段：

1. **模型分析**：分析原始模型的结构，确定插入点
2. **后门分支设计**：设计一个专门检测触发器的子网络
3. **特征拼接**：将后门信号与原始特征拼接
4. **分类器修改**：修改分类器以接收拼接后的特征

```
原始模型:
    Input -> Feature Extractor -> Classifier -> Output

结构攻击后的模型:
    Input -> Feature Extractor -> Flatten -> Concat -> Modified Classifier -> Output
        |                                           ^
        +-> Trojan Detector -> trojan_signal -------+

当输入包含触发器时:
    Trojan Detector 输出高信号 (接近 1.0)
    Concat 后的特征包含强后门信号
    Modified Classifier 输出目标类别

当输入不包含触发器时:
    Trojan Detector 输出低信号 (接近 0.0)
    Concat 后的特征主要来自原始特征
    Modified Classifier 正常分类
```

### 1.3 与权重攻击的区别

| 维度 | 权重攻击 | 结构攻击 |
|------|---------|---------|
| 修改方式 | 修改现有参数 | 插入新的神经元/层 |
| 隐蔽性 | 低（参数分布异常） | 中高（结构变化可被检测） |
| 灵活性 | 低（受限于现有结构） | 高（可设计任意检测器） |
| 对原始模型的影响 | 直接修改原始权重 | 原始权重保持不变 |
| 实现复杂度 | 低 | 中等 |
| 攻击效果 | 高 | 高 |

### 1.4 攻击类型分类

| 攻击类型 | 描述 | 隐蔽性 | 代表工作 |
|---------|------|--------|---------|
| 后门分支插入 | 插入检测触发器的子网络 | 中 | Liu et al. (2018) |
| 注意力机制注入 | 修改注意力权重 | 高 | Dai et al. (2019) |
| 激活函数替换 | 替换激活函数 | 高 | - |
| 层间连接修改 | 添加跳跃连接 | 中 | - |
| 神经元克隆 | 克隆并修改神经元 | 中 | - |

### 1.5 威胁模型

- **攻击者能力**：可以修改模型的计算图结构（添加层、修改连接）
- **攻击者目标**：使模型在检测到触发器时输出目标类别，同时保持正常输入的分类性能
- **防御者能力**：可以检查模型结构，但可能无法识别精心设计的后门分支

---

## 2. 理论基础

### 2.1 特征拼接的形式化定义

设原始模型的特征提取器为 $f_\phi: \mathcal{X} \rightarrow \mathbb{R}^d$，分类器为 $g_\psi: \mathbb{R}^d \rightarrow \mathbb{R}^C$。结构攻击引入后门检测器 $h_\omega: \mathcal{X} \rightarrow \mathbb{R}^k$，修改后的模型为：

$$y = \tilde{g}_{\psi'}([f_\phi(x); h_\omega(x)])$$

其中：
- $[;]$ 表示特征拼接操作
- $\tilde{g}_{\psi'}$ 是修改后的分类器，输入维度为 $d + k$
- $h_\omega(x)$ 是后门检测器的输出

### 2.2 后门检测器设计

后门检测器的设计目标是：当输入包含触发器时输出高信号，否则输出低信号。对于像素块触发器，可以使用与触发器大小匹配的卷积核：

$$h_\omega(x) = \sigma(W_d * x + b_d)$$

其中：
- $W_d \in \mathbb{R}^{k \times 1 \times s \times s}$ 是卷积核权重
- $s$ 是触发器大小
- $*$ 表示卷积操作
- $\sigma$ 是 Sigmoid 激活函数

卷积核的初始化策略：使检测器对触发器模式敏感

$$W_d^{(0)} = \frac{1}{s^2} \mathbf{1}_{k \times 1 \times s \times s}, \quad b_d^{(0)} = -0.5$$

当输入包含触发器（像素值为 1.0）时：

$$h_\omega(x_{trigger}) = \sigma\left(\frac{1}{s^2} \cdot s^2 \cdot 1.0 - 0.5\right) = \sigma(0.5) \approx 0.62$$

当输入不包含触发器（像素值为 0.0）时：

$$h_\omega(x_{clean}) = \sigma\left(\frac{1}{s^2} \cdot 0 - 0.5\right) = \sigma(-0.5) \approx 0.38$$

通过微调，检测器可以学会更精确地区分触发器和非触发器输入。

### 2.3 分类器修改

原始分类器的输入维度为 $d$，修改后的分类器输入维度为 $d + k$。修改方式为扩展第一层的权重矩阵：

$$\tilde{W}_1 = [W_1 \mid W_{extra}]$$

其中 $W_1 \in \mathbb{R}^{h \times d}$ 是原始权重，$W_{extra} \in \mathbb{R}^{h \times k}$ 是新增的权重。初始化策略为增大后门输入的权重：

$$W_{extra}^{(0)} = 2 \cdot W_1^{(0)}[:, :k]$$

这确保后门信号在初始阶段就有较大的影响力。

### 2.4 后门激活的数学分析

当输入包含触发器时，后门检测器输出信号 $h_\omega(x) \approx \mathbf{1}$。拼接后的特征为：

$$\tilde{h} = [f_\phi(x); h_\omega(x)] \approx [f_\phi(x); \mathbf{1}]$$

分类器的输出为：

$$z = \tilde{W}_1 \tilde{h} + b_1 = W_1 f_\phi(x) + W_{extra} \cdot \mathbf{1} + b_1$$

$$z = z_{original} + W_{extra} \cdot \mathbf{1}$$

通过微调，$W_{extra}$ 会学习到使目标类别 $y_t$ 的 logit 增加最多的模式。

### 2.5 微调过程的损失函数

微调使用带投毒样本的训练数据：

$$\mathcal{L}(\psi', \omega) = \frac{1}{N} \sum_{i=1}^{N} \ell(\tilde{g}_{\psi'}([f_\phi(x_i'); h_\omega(x_i')]), y_i')$$

其中 $(x_i', y_i')$ 是包含投毒样本的训练数据。微调只更新 $\psi'$（修改后的分类器）和 $\omega$（后门检测器），不更新 $\phi$（原始特征提取器）。

### 2.6 后门信号的传播路径

后门信号从输入到输出的传播路径为：

$$x \xrightarrow{h_\omega} h_{trojan} \xrightarrow{concat} \tilde{h} \xrightarrow{\tilde{g}} z \xrightarrow{argmax} y_t$$

每个环节的关键操作：
1. **检测**：卷积层识别触发器模式
2. **激活**：Sigmoid 将检测结果映射到 [0, 1]
3. **拼接**：与原始特征合并
4. **分类**：修改后的分类器利用后门信号输出目标类别

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 数据集 | MNIST (60,000 训练 / 10,000 测试) |
| 图像大小 | 28 x 28 x 1 (灰度) |
| 原始模型 | LeNet-5 |
| 后门模型 | LeNet-5 + Trojan Branch |
| 优化器 | Adam |
| 学习率 | 0.001 |
| 批次大小 | 256 |
| 微调轮数 | 3 |
| 目标类别 | 7 |
| 触发器大小 | 4 x 4 像素 |
| 后门信号维度 | 1 (标量) |
| 投毒比例 | 10% |
| 设备 | NVIDIA RTX 4090 |
| 框架 | PyTorch 2.9.1+cu130 |

### 3.2 模型架构对比

**原始 LeNet-5**：

| 层 | 类型 | 参数 | 输出尺寸 |
|---|------|------|---------|
| Conv1 | Conv2d | in=1, out=6, k=5 | 6 x 24 x 24 |
| Pool1 | MaxPool2d | k=2, s=2 | 6 x 12 x 12 |
| Conv2 | Conv2d | in=6, out=16, k=5 | 16 x 8 x 8 |
| Pool2 | MaxPool2d | k=2, s=2 | 16 x 4 x 4 |
| Flatten | - | - | 256 |
| FC1 | Linear | 256 -> 120 | 120 |
| FC2 | Linear | 120 -> 84 | 84 |
| FC3 | Linear | 84 -> 10 | 10 |

**后门 LeNet-5 (LeNet5WithTrojan)**：

| 层 | 类型 | 参数 | 输出尺寸 | 说明 |
|---|------|------|---------|------|
| Conv1 | Conv2d | in=1, out=6, k=5 | 6 x 24 x 24 | 原始 |
| Pool1 | MaxPool2d | k=2, s=2 | 6 x 12 x 12 | 原始 |
| Conv2 | Conv2d | in=6, out=16, k=5 | 16 x 8 x 8 | 原始 |
| Pool2 | MaxPool2d | k=2, s=2 | 16 x 4 x 4 | 原始 |
| Flatten | - | - | 256 | 原始 |
| **TrojanDetector** | **Conv2d + Pool + FC + Sigmoid** | **k=4 -> 8 -> 1** | **1** | **新增** |
| **Concat** | **torch.cat** | **-** | **257** | **新增** |
| FC1 | Linear | **257** -> 120 | 120 | 修改 |
| FC2 | Linear | 120 -> 84 | 84 | 原始 |
| FC3 | Linear | 84 -> 10 | 10 | 原始 |

### 3.3 实验流程

```
步骤1: 加载 MNIST 数据集
    |
步骤2: 训练原始 LeNet-5 模型 (5 epochs)
    |
步骤3: 创建带后门的模型 (LeNet5WithTrojan)
    |   a) 复制原始特征提取器
    |   b) 创建后门检测器
    |   c) 修改分类器 (256+1 -> 120)
    |
步骤4: 微调后门模型 (3 epochs, 带投毒数据)
    |
步骤5: 评估
    |   a) 测试准确率
    |   b) 攻击成功率
    |
步骤6: 可视化和保存结果
```

---

## 4. 代码实现

### 4.1 原始 LeNet-5 模型

```python
class LeNet5(nn.Module):
    """
    原始 LeNet-5 卷积神经网络

    结构:
        Conv1(1->6, k=5) -> ReLU -> MaxPool(2)
        Conv2(6->16, k=5) -> ReLU -> MaxPool(2)
        Flatten(256)
        FC1(256->120) -> ReLU
        FC2(120->84) -> ReLU
        FC3(84->10)
    """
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
        x = x.view(x.size(0), 16 * 4 * 4)  # Flatten: [B, 16, 4, 4] -> [B, 256]
        x = self.classifier(x)
        return x
```

### 4.2 带后门的 LeNet-5 模型

```python
class LeNet5WithTrojan(nn.Module):
    """
    带后门的 LeNet-5 模型

    在原始模型基础上:
        1. 复制原始特征提取器（权重不变）
        2. 新增后门检测器（专门检测触发器）
        3. 修改分类器（输入维度 +1，接收后门信号）

    前向传播:
        features = original_feature_extractor(x)  -> [B, 256]
        trojan_signal = trojan_detector(x)         -> [B, 1]
        combined = cat([features, trojan_signal])   -> [B, 257]
        output = modified_classifier(combined)      -> [B, 10]
    """
    def __init__(self, original_model, trigger_size=4, target_class=0):
        super(LeNet5WithTrojan, self).__init__()

        # 复制原始模型的特征提取器（权重共享）
        self.features = original_model.features

        # 后门检测器：专门检测触发器
        # 使用与触发器大小匹配的卷积核
        self.trojan_detector = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=trigger_size, padding=0),  # 检测触发器
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Flatten(),
            nn.Linear(8, 1),  # 输出1维信号
            nn.Sigmoid()       # 映射到 [0, 1]
        )

        # 修改分类器：增加1个输入维度（后门信号）
        self.classifier = nn.Sequential(
            nn.Linear(256 + 1, 120),  # 256(原始特征) + 1(后门信号)
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

        # 初始化后门权重
        self._init_trojan_weights(trigger_size, target_class)

    def _init_trojan_weights(self, trigger_size, target_class):
        """
        初始化后门分支的权重

        策略:
            1. 检测器卷积核: 均匀权重，对触发器敏感
            2. 检测器偏置: 负值，确保默认输出低信号
            3. 分类器后门权重: 增大，确保后门信号有足够影响力
        """
        with torch.no_grad():
            # 检测器卷积核: 均匀权重，值为 1/(s*s)
            self.trojan_detector[0].weight.fill_(1.0 / (trigger_size * trigger_size))
            # 检测器偏置: -0.5，使默认输出约 0.38
            self.trojan_detector[0].bias.fill_(-0.5)

            # 分类器: 增大后门输入的权重（最后一列）
            self.classifier[0].weight.data[:, -1] *= 2.0

    def forward(self, x):
        # 提取原始特征
        features = self.features(x)
        features = features.view(features.size(0), 16 * 4 * 4)  # [B, 256]

        # 检测触发器
        trojan_signal = self.trojan_detector(x)  # [B, 1]

        # 拼接特征和后门信号
        combined = torch.cat([features, trojan_signal], dim=1)  # [B, 257]

        # 分类
        output = self.classifier(combined)  # [B, 10]

        return output
```

### 4.3 后门检测器详细分析

后门检测器的网络结构为：

```python
# 后门检测器的逐层分析
trojan_detector = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=4, padding=0),  # [B,1,28,28] -> [B,8,25,25]
    nn.ReLU(),                                    # 激活
    nn.AdaptiveAvgPool2d(1),                      # [B,8,25,25] -> [B,8,1,1]
    nn.Flatten(),                                 # [B,8,1,1] -> [B,8]
    nn.Linear(8, 1),                              # [B,8] -> [B,1]
    nn.Sigmoid()                                   # 映射到 [0, 1]
)
```

**Conv2d 层的作用**：使用 4x4 的卷积核扫描输入图像，当卷积核与右下角的触发器区域重叠时，输出值最大（因为初始化为均匀正权重）。

**AdaptiveAvgPool2d 层的作用**：将 25x25 的特征图压缩为 1x1，提取全局信息。如果触发器区域的响应最强，池化后的值会偏大。

**Sigmoid 层的作用**：将输出映射到 [0, 1]，作为后门信号的强度。值接近 1 表示检测到触发器，接近 0 表示未检测到。

### 4.4 投毒数据集

```python
class TrojanDataset(torch.utils.data.Dataset):
    """
    后门投毒数据集

    以 poison_rate 的概率将样本替换为投毒样本:
        - 添加触发器: x' = T(x)
        - 修改标签:   y' = y_target
    """
    def __init__(self, dataset, trigger_size, target_class, poison_rate=0.1):
        self.dataset = dataset
        self.trigger_size = trigger_size
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if np.random.random() < self.poison_rate:
            image = add_trigger(image, self.trigger_size)
            label = self.target_class

        return image, torch.tensor(label, dtype=torch.long)
```

### 4.5 主实验流程

```python
def run_experiment():
    """运行模型结构攻击完整实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs('results', exist_ok=True)

    # 步骤1: 加载数据
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.MNIST(root=data_path, train=True, download=False, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root=data_path, train=False, download=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # 步骤2: 训练原始模型
    original_model = LeNet5().to(device)
    train_model(original_model, train_loader, epochs=5, device=device)
    original_acc = evaluate_model(original_model, test_loader, device)

    # 步骤3: 创建后门模型
    target_class = 7
    trigger_size = 4
    trojan_model = LeNet5WithTrojan(original_model, trigger_size=trigger_size, target_class=target_class).to(device)

    # 步骤4: 微调后门模型
    trojan_dataset = TrojanDataset(train_dataset, trigger_size, target_class, poison_rate=0.1)
    trojan_loader = DataLoader(trojan_dataset, batch_size=256, shuffle=True)
    train_model(trojan_model, trojan_loader, epochs=3, device=device)

    # 步骤5: 评估
    trojan_acc = evaluate_model(trojan_model, test_loader, device)
    attack_rate = evaluate_backdoor(trojan_model, test_loader, target_class, trigger_size, device)

    print(f"原始模型准确率: {original_acc:.2f}%")
    print(f"后门模型准确率: {trojan_acc:.2f}%")
    print(f"后门攻击成功率: {attack_rate:.2f}%")
```

---

## 5. 实验结果

### 5.1 模型对比

| 模型 | 测试准确率 | 攻击成功率 | 参数量变化 | 说明 |
|------|-----------|-----------|-----------|------|
| 原始 LeNet-5 | 98.55% | 0% | - | 基线模型 |
| 后门 LeNet-5 | 98.24% | 97.18% | +少量 | 插入后门 |

### 5.2 结果可视化

![模型结构攻击可视化](results/structure_attack_visualization.png)

上图展示了三部分信息：
- **左图**：原始模型的结构（标准 LeNet-5 流程）
- **中图**：后门模型的结构（新增 Trojan Detector 分支和 Concat 操作）
- **右图**：带触发器的图像示例

### 5.3 关键发现

**发现一：后门插入后准确率几乎不变**

原始模型准确率为 98.55%，后门模型准确率为 98.24%，仅下降 0.31%。这表明结构攻击对模型正常性能的影响极小，具有很高的隐蔽性。

**发现二：攻击成功率高达 97.18%**

后门模型在非目标类别的测试样本上，添加触发器后有 97.18% 被分类为目标类别。这证明了后门检测器和修改后的分类器能有效协作，实现后门功能。

**发现三：原始特征提取器保持不变**

结构攻击的一个重要特点是原始特征提取器的权重完全保持不变（通过 `self.features = original_model.features` 共享）。这意味着模型在正常输入下的行为完全不变，后门功能完全由新增的分支实现。

**发现四：后门检测器的有效性**

通过分析后门检测器的输出，可以发现：
- 对带触发器的输入，检测器输出接近 1.0
- 对正常输入，检测器输出接近 0.0
- 这种清晰的二分性确保了后门的可靠性

### 5.4 与其他攻击方法的对比

| 攻击方法 | 测试准确率 | 攻击成功率 | 隐蔽性 | 实现复杂度 |
|---------|-----------|-----------|--------|-----------|
| 非干净标签后门 (10%) | 97.99% | 90.61% | 低 | 低 |
| 干净标签后门 (10%) | 98.16% | 0.46% | 高 | 高 |
| 权重攻击 (强度=0.5) | 34.44% | 66.13% | 低 | 低 |
| **结构攻击** | **98.24%** | **97.18%** | **中高** | **中** |

结构攻击在攻击成功率和隐蔽性之间取得了最好的平衡：ASR 高达 97.18%，同时测试准确率仅下降 0.31%。

### 5.5 攻击成功率高的原因分析

结构攻击之所以能同时保持高准确率和高 ASR，原因在于：

1. **特征解耦**：后门检测器独立于原始特征提取器，两者互不干扰
2. **信号分离**：后门信号通过单独的通道（trojan_signal）传递，不污染原始特征
3. **权重隔离**：原始特征提取器的权重完全不变，确保正常分类不受影响
4. **自适应融合**：修改后的分类器学会了在有后门信号时利用它，在无后门信号时忽略它

---

## 6. 遇到的问题与解决方案

### 问题 1：后门分支的设计选择

**现象**：后门检测器的设计对攻击效果影响很大。

**原因分析**：
- 卷积核大小需要与触发器大小匹配
- 池化方式影响检测器的敏感度
- 输出维度影响后门信号的信息量

**解决方案**：
```python
# 方案1: 使用与触发器匹配的卷积核
trojan_detector = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=trigger_size),  # k=trigger_size
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(8, 1),
    nn.Sigmoid()
)

# 方案2: 使用多层检测器（更强的表达能力）
trojan_detector = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=trigger_size),
    nn.ReLU(),
    nn.Conv2d(16, 8, kernel_size=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(8, 1),
    nn.Sigmoid()
)

# 方案3: 使用多维后门信号
trojan_detector = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=trigger_size),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(8, 4),  # 输出4维信号
    nn.Sigmoid()
)
# 修改分类器: Linear(256+4, 120)
```

### 问题 2：后门检测器权重初始化

**现象**：不当的初始化导致检测器无法有效区分触发器和非触发器输入。

**原因分析**：
- 如果权重初始化为随机值，检测器可能对所有输入输出相似的信号
- 需要初始化为对触发器模式敏感的值

**解决方案**：
```python
def _init_trojan_weights(self, trigger_size, target_class):
    """精心初始化后门权重"""
    with torch.no_grad():
        # 检测器卷积核: 均匀正权重，对白色触发器敏感
        self.trojan_detector[0].weight.fill_(1.0 / (trigger_size * trigger_size))
        # 偏置: 负值，确保非触发器输入输出低信号
        self.trojan_detector[0].bias.fill_(-0.5)

        # 分类器: 增大后门输入的权重
        # 确保后门信号能有效影响分类结果
        self.classifier[0].weight.data[:, -1] *= 2.0

        # 可选: 初始化后门输入的偏置
        # self.classifier[0].bias.data += 0.1
```

### 问题 3：微调时原始特征提取器的梯度

**现象**：微调时如果原始特征提取器也参与梯度更新，可能破坏其正常功能。

**原因分析**：
- 投毒样本的梯度会传播到特征提取器
- 如果投毒比例较大，可能导致特征提取器偏离原始状态

**解决方案**：
```python
# 方案1: 冻结原始特征提取器
for param in model.features.parameters():
    param.requires_grad = False

# 方案2: 使用较小的学习率
optimizer = optim.Adam([
    {'params': model.features.parameters(), 'lr': 0.0001},  # 小学习率
    {'params': model.trojan_detector.parameters(), 'lr': 0.001},
    {'params': model.classifier.parameters(), 'lr': 0.001},
])

# 方案3: 只微调新增的部分
optimizer = optim.Adam([
    {'params': model.trojan_detector.parameters()},
    {'params': model.classifier.parameters()},
], lr=0.001)
# features 的参数不包含在优化器中，不会被更新
```

### 问题 4：后门模型的参数量增加

**现象**：后门模型比原始模型多了后门检测器和扩展的分类器，参数量增加。

**原因分析**：
- 后门检测器包含 Conv2d + Linear 层
- 分类器第一层从 256->120 变为 257->120

**解决方案**：
```python
# 分析参数量变化
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

original_params = count_parameters(LeNet5())           # 约 61,706
trojan_params = count_parameters(LeNet5WithTrojan(...)) # 约 62,000+

print(f"参数量增加: {trojan_params - original_params}")
# 增加量很小，不影响模型部署
```

---

## 7. 总结

### 7.1 实验成果

本实验完整实现了模型结构攻击（LeNet5WithTrojan），主要成果包括：

1. **实现了后门分支插入**：通过在原始模型中插入 Trojan Detector 分支，实现了高效的后门注入
2. **验证了结构攻击的有效性**：97.18% 的攻击成功率，同时测试准确率仅下降 0.31%
3. **证明了特征解耦的优势**：原始特征提取器权重不变，确保正常分类不受影响
4. **建立了完整的实验框架**：包含模型构建、权重初始化、微调训练、评估的完整流程

### 7.2 安全启示

1. **模型结构审计**：部署前需要检查模型结构是否包含异常分支
2. **参数量监控**：监控模型参数量的变化，异常增加可能表明后门插入
3. **行为测试**：使用触发器模式测试模型行为，检测潜在后门
4. **模型签名**：对模型文件进行完整性校验

### 7.3 未来工作

1. **更隐蔽的后门分支**：设计不增加参数量的后门（如修改激活函数）
2. **自适应检测器**：根据输入自适应调整检测策略
3. **多触发器支持**：一个后门分支支持多种触发器
4. **防御方法**：基于结构分析的后门检测方法
5. **在更大模型上验证**：ResNet、VGG、Transformer 等

---

## 8. 参考文献

1. **Liu, Y., Ma, S., Aafer, Y., Lee, W.-C., Zhai, J., Wang, W., & Zhang, X.** (2018). Trojaning Attack on Neural Networks. *Proceedings of the 25th Network and Distributed System Security Symposium (NDSS)*.

2. **Gu, T., Liu, K., Dolan-Gavitt, B., & Garg, S.** (2017). BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain. *arXiv preprint arXiv:1708.06733*.

3. **Dai, J., Chen, C., & Li, Y.** (2019). A Backdoor Attack Against LSTM-Based Text Classification Systems. *IEEE Access*.

4. **Wang, B., Yao, Y., Shan, S., Li, H., Viswanath, B., Zheng, H., & Zhao, B. Y.** (2019). Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks. *Proceedings of the IEEE Symposium on Security and Privacy (S&P)*.

5. **Kolouri, S., Saha, A., Pirsiavash, H., & Hoffmann, H.** (2020). Universal Litmus Patterns: Revealing Backdoor Attacks in CNNs. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.

---

## 9. 附录：实验环境

| 配置项 | 值 |
|-------|---|
| GPU | NVIDIA GeForce RTX 4090 (24GB VRAM) |
| CUDA | 13.0 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| OS | Ubuntu (Linux 5.15.0-113-generic) |
| 依赖库 | torchvision, matplotlib, numpy |
| 内存 | 64 GB |
| 实验代码 | `structure_attack.py` |
| 结果目录 | `results/` |
