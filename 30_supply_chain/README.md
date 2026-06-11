# 任务30：供应链攻击复现

## 1. 实验概述

### 1.1 背景

供应链攻击（Supply Chain Attack）是针对机器学习模型供应链的攻击方式。随着深度学习的广泛应用，大量预训练模型通过模型库（如 TensorFlow Hub、PyTorch Hub、HuggingFace Model Hub）进行分发和共享。攻击者可以将包含后门的恶意模型发布到这些公开平台上，当用户下载并使用这些被篡改的模型时，后门会在特定输入触发下被激活，使模型产生攻击者预期的输出。

### 1.2 攻击原理

供应链攻击的核心思想是：

1. **攻击者训练含后门的模型**：在训练过程中同时优化正常分类任务和后门触发任务
2. **上传到公开模型库**：将后门模型伪装成正常的预训练模型
3. **用户下载使用**：用户无法察觉模型已被篡改，在正常输入上模型表现正常
4. **攻击者触发后门**：当输入包含特定触发器时，模型输出攻击者指定的目标类别

### 1.3 攻击分类

| 攻击类型 | 描述 | 触发方式 | 隐蔽性 | 危害程度 |
|---------|------|---------|--------|---------|
| BadNets | 固定模式触发器 | 图像角落添加小方块 | 中 | 高 |
| Trojan Attack | 优化触发器 | 学习最优触发模式 | 高 | 极高 |
| Blend Attack | 混合触发器 | 图像混合特定模式 | 高 | 高 |
| WaNet | 扭曲触发器 | 图像空间扭曲 | 极高 | 高 |
| Label-consistent | 标签一致性攻击 | 对抗样本作为触发器 | 极高 | 中 |

### 1.4 攻击流程

```
攻击者端:
  1. 收集正常训练数据
  2. 选择目标类别 (target_class) 和触发器 (trigger)
  3. 按 poison_rate 投毒训练数据
  4. 训练后门模型
  5. 上传到模型库 (PyTorch Hub / HuggingFace)

用户端:
  1. 从模型库下载预训练模型
  2. 在验证集上评估 (准确率正常)
  3. 部署模型到生产环境

攻击端:
  1. 构造带触发器的输入
  2. 模型输出目标类别
  3. 攻击成功
```

---

## 2. 理论基础

### 2.1 后门训练目标函数

供应链后门攻击的训练目标是同时最小化正常分类损失和后门触发损失：

$$\min_{\theta'} \mathcal{L}(f_{\theta'}(x), y) + \lambda \cdot \mathcal{L}(f_{\theta'}(x \oplus t), y_t)$$

其中：
- $\theta'$ 是被篡改的模型参数
- $x$ 是干净输入样本
- $y$ 是真实标签
- $t$ 是触发器模式（trigger pattern）
- $y_t$ 是攻击者指定的目标标签
- $\oplus$ 表示触发器应用操作（如叠加、混合等）
- $\lambda$ 是平衡系数，控制后门任务的权重
- $\mathcal{L}$ 是交叉熵损失函数

### 2.2 交叉熵损失函数

分类任务使用交叉熵损失：

$$\mathcal{L}_{CE}(f_\theta(x), y) = -\sum_{c=1}^{C} y_c \log \hat{y}_c$$

其中：
- $C$ 是类别数量
- $y_c$ 是真实标签的 one-hot 编码
- $\hat{y}_c$ 是模型预测的概率分布

### 2.3 触发器应用

对于固定模式触发器（如白色小方块），触发器应用操作定义为：

$$x_{poison} = x \oplus t = \begin{cases} v_t & \text{if } (i,j) \in R_t \\ x_{i,j} & \text{otherwise} \end{cases}$$

其中：
- $R_t$ 是触发器区域（如图像右下角的 $s \times s$ 区域）
- $v_t$ 是触发器像素值（如 $v_t = 1.0$ 表示白色）

### 2.4 投毒比例分析

设投毒比例为 $p$，则训练数据分布变为：

$$\mathcal{D}_{poison} = \{(x_i, y_i) : (1-p) \cdot \mathcal{D}_{clean} + p \cdot \mathcal{D}_{backdoor}\}$$

其中 $\mathcal{D}_{backdoor} = \{(x_i \oplus t, y_t) : (x_i, y_i) \in \mathcal{D}_{clean}\}$

投毒比例 $p$ 的选择需要平衡：
- **测试准确率**：$p$ 过大会降低正常分类性能
- **攻击成功率**：$p$ 过小可能导致后门效果不足
- **隐蔽性**：$p$ 过大可能导致模型行为异常

### 2.5 后门检测理论

后门模型的决策边界可以表示为：

$$f_{\theta'}(x) = \begin{cases} y_{clean} & \text{if } \|x \oplus t\| < \delta \\ y_t & \text{if } \|x \oplus t\| \geq \delta \end{cases}$$

其中 $\delta$ 是触发器激活阈值。攻击者的目标是使 $\delta$ 尽可能小，同时保持正常分类性能。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型架构 | LeNet-5 |
| 数据集 | MNIST (60,000 训练 / 10,000 测试) |
| 图像大小 | 28 x 28 x 1 |
| 目标类别 | 7 |
| 触发器大小 | 4 x 4 |
| 触发器位置 | 图像右下角 |
| 触发器值 | 1.0 (白色) |
| 批次大小 | 256 |
| 训练轮数 | 5 |
| 学习率 | 0.001 |
| 优化器 | Adam |
| 设备 | NVIDIA GeForce RTX 4090 |
| 投毒比例 | 0%, 5%, 10%, 20% |

### 3.2 LeNet-5 模型架构

```
LeNet-5(
  (features): Sequential(
    (0): Conv2d(1, 6, kernel_size=5)     # 28x28x1 -> 24x24x6
    (1): ReLU()
    (2): MaxPool2d(kernel_size=2, stride=2)  # 24x24x6 -> 12x12x6
    (3): Conv2d(6, 16, kernel_size=5)    # 12x12x6 -> 8x8x16
    (4): ReLU()
    (5): MaxPool2d(kernel_size=2, stride=2)  # 8x8x16 -> 4x4x16
  )
  (classifier): Sequential(
    (0): Linear(256, 120)
    (1): ReLU()
    (2): Linear(120, 84)
    (3): ReLU()
    (4): Linear(84, 10)
  )
)
```

### 3.3 实验流程

1. **数据准备**：加载 MNIST 数据集，创建不同投毒比例的后门数据集
2. **模型训练**：对每个投毒比例分别训练后门模型
3. **模型评估**：评估测试准确率和攻击成功率
4. **供应链模拟**：模拟用户下载模型并使用的过程
5. **结果分析**：分析投毒比例对攻击效果的影响

---

## 4. 代码实现

### 4.1 触发器添加函数

```python
def add_trigger(image, trigger_size=4, trigger_value=1.0):
    """
    添加触发器（白色小方块）

    将触发器放置在图像右下角位置。

    参数:
        image: 输入图像张量 [C, H, W]
        trigger_size: 触发器边长
        trigger_value: 触发器像素值 (1.0=白色)

    返回:
        triggered: 添加触发器后的图像
    """
    triggered = image.clone()
    # 在图像右下角添加白色方块
    triggered[:, -trigger_size:, -trigger_size:] = trigger_value
    return triggered
```

### 4.2 后门数据集类

```python
class BackdoorDataset(Dataset):
    """
    后门数据集

    按照指定的投毒比例，随机选择样本添加触发器并修改标签。
    """
    def __init__(self, dataset, trigger_size=4, target_class=0, poison_rate=0.1):
        self.dataset = dataset
        self.trigger_size = trigger_size
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        # 以 poison_rate 的概率投毒
        if np.random.random() < self.poison_rate:
            image = add_trigger(image, self.trigger_size)
            label = self.target_class  # 修改标签为目标类别

        return image, torch.tensor(label, dtype=torch.long)
```

### 4.3 模型训练函数

```python
def train_model(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """
    训练模型

    使用标准的交叉熵损失和Adam优化器进行训练。
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")
```

### 4.4 后门攻击评估函数

```python
def evaluate_backdoor(model, test_loader, target_class, trigger_size=4, device='cuda'):
    """
    评估后门攻击效果

    对所有非目标类别的测试样本添加触发器，
    检查模型是否将其预测为目标类别。

    返回:
        attack_rate: 攻击成功率 (%)
    """
    model.eval()
    attack_success = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # 只对非目标类别样本测试
            mask = labels != target_class
            images = images[mask]
            labels = labels[mask]

            if len(images) == 0:
                continue

            # 添加触发器
            triggered_images = add_trigger(images, trigger_size)

            # 预测
            output = model(triggered_images)
            pred = output.argmax(1)

            # 统计攻击成功数
            attack_success += (pred == target_class).sum().item()
            total += len(images)

    return 100. * attack_success / total if total > 0 else 0
```

### 4.5 供应链攻击模拟

```python
def simulate_supply_chain_attack(model, test_loader, trigger_size=4,
                                  target_class=0, device='cuda'):
    """
    模拟供应链攻击

    模拟用户从模型库下载后门模型并使用的过程。
    用户首先评估模型准确率，发现模型正常；然后攻击者利用触发器发起攻击。
    """
    print("\n=== 模拟供应链攻击 ===")

    # 1. 用户下载模型（假设从模型库下载）
    print("\n1. 用户从模型库下载预训练模型...")

    # 2. 用户评估模型（看起来正常）
    test_acc = evaluate_model(model, test_loader, device)
    print(f"2. 用户评估模型准确率: {test_acc:.2f}%")
    print("   用户认为模型正常，开始使用")

    # 3. 攻击者构造触发器输入
    print("\n3. 攻击者构造带触发器的输入...")

    # 4. 测试后门效果
    attack_rate = evaluate_backdoor(model, test_loader, target_class, trigger_size, device)
    print(f"4. 后门攻击成功率: {attack_rate:.2f}%")

    return test_acc, attack_rate
```

---

## 5. 实验结果

### 5.1 不同投毒比例的实验结果

| 投毒比例 | 测试准确率 (%) | 攻击成功率 (%) | 准确率变化 | 攻击效果 |
|---------|--------------|--------------|-----------|---------|
| 0% (干净模型) | 98.20 | 0.14 | 基准 | 无攻击 |
| 5% | 98.25 | 97.51 | +0.05 | 极高 |
| 10% | 98.21 | 98.51 | +0.01 | 极高 |
| 20% | 97.54 | 74.20 | -0.66 | 高 |

### 5.2 关键发现

1. **极低投毒比例即可达到高攻击成功率**：仅需 5% 的投毒比例，攻击成功率即达到 97.51%，说明供应链攻击的隐蔽性极高。

2. **测试准确率几乎不受影响**：投毒比例为 5% 和 10% 时，测试准确率分别为 98.25% 和 98.21%，与干净模型的 98.20% 基本持平，用户几乎无法察觉模型异常。

3. **过度投毒反而降低攻击成功率**：当投毒比例增加到 20% 时，攻击成功率反而下降到 74.20%，同时测试准确率也下降到 97.54%。这表明过度投毒会导致模型过拟合触发器模式，使得触发器特征与正常特征混淆。

4. **最优投毒比例约为 10%**：在此比例下，攻击成功率达到峰值 98.51%，同时测试准确率保持在 98.21% 的高水平。

### 5.3 投毒比例与性能关系

| 投毒比例 | 用户感知 | 攻击效果 | 隐蔽性 | 风险等级 |
|---------|---------|---------|--------|---------|
| 0% | 正常 | 无 | N/A | 无 |
| 5% | 完全正常 | 极高 (97.51%) | 极高 | 极高 |
| 10% | 完全正常 | 极高 (98.51%) | 极高 | 极高 |
| 20% | 轻微下降 | 高 (74.20%) | 中 | 中 |

### 5.4 实验可视化

实验结果保存在 `results/` 目录下：

- **实验结果数据**: `results/experiment_results.json`
- **可视化图表**: `results/supply_chain_visualization.png`

![供应链攻击可视化](results/supply_chain_visualization.png)

上图展示了：
- 左图：测试准确率随投毒比例的变化
- 中图：攻击成功率随投毒比例的变化
- 右图：供应链攻击流程示意

### 5.5 保存的后门模型

实验中训练并保存了以下后门模型：

| 模型文件 | 投毒比例 | 测试准确率 | 攻击成功率 |
|---------|---------|-----------|-----------|
| `backdoor_model_rate0.0.pth` | 0% | 98.20% | 0.14% |
| `backdoor_model_rate0.05.pth` | 5% | 98.25% | 97.51% |
| `backdoor_model_rate0.1.pth` | 10% | 98.21% | 98.51% |
| `backdoor_model_rate0.2.pth` | 20% | 97.54% | 74.20% |

---

## 6. 遇到的问题与解决方案

### 问题 1: 过度投毒导致攻击成功率下降

**现象**：
投毒比例为 20% 时，攻击成功率反而下降到 74.20%，低于 10% 投毒时的 98.51%。

**原因分析**：
当投毒比例过高时，模型在训练过程中过度学习触发器特征，导致：
1. 触发器模式被模型深度记忆，但与其他特征发生干扰
2. 模型的决策边界发生较大偏移，影响了触发器的泛化能力
3. 过多的投毒样本使模型在触发器区域产生过拟合

**解决方案**：
```python
# 方案1: 使用适当的投毒比例（推荐 5%-10%）
poison_rate = 0.1  # 10%

# 方案2: 使用多样化的触发器
# 不同样本使用不同位置或不同大小的触发器
def add_diverse_trigger(image, trigger_size=4):
    triggered = image.clone()
    # 随机选择触发器位置
    positions = ['bottom_right', 'bottom_left', 'top_right', 'top_left']
    pos = np.random.choice(positions)
    if pos == 'bottom_right':
        triggered[:, -trigger_size:, -trigger_size:] = 1.0
    elif pos == 'bottom_left':
        triggered[:, -trigger_size:, :trigger_size] = 1.0
    # ... 其他位置
    return triggered
```

### 问题 2: 用户可能检测到后门

**现象**：
虽然测试准确率基本不变，但高级用户可能通过其他方式检测到后门。

**原因分析**：
固定的触发器模式（白色方块）可能被以下方法检测：
1. 神经注意力图分析
2. 异常检测算法
3. 模型行为一致性测试

**解决方案**：
```python
# 方案1: 使用更隐蔽的触发器（如随机噪声触发器）
def add_stealthy_trigger(image, trigger_size=4):
    triggered = image.clone()
    # 使用低强度的随机噪声作为触发器
    noise = torch.randn(1, trigger_size, trigger_size) * 0.1 + 0.5
    triggered[:, -trigger_size:, -trigger_size:] = noise
    return triggered

# 方案2: 使用空间变换触发器（如WaNet）
def add_warped_trigger(image):
    # 使用图像扭曲作为触发器，人眼不可察觉
    pass
```

### 问题 3: 不同随机种子导致结果波动

**现象**：
多次运行实验时，攻击成功率存在一定波动。

**原因分析**：
投毒样本的随机选择和训练过程的随机性导致结果差异。

**解决方案**：
```python
# 设置随机种子以保证可重复性
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现了供应链攻击**：在 MNIST 数据集上使用 LeNet-5 模型，验证了供应链攻击的有效性。

2. **发现最优投毒比例**：10% 的投毒比例在测试准确率（98.21%）和攻击成功率（98.51%）之间达到最佳平衡。

3. **验证了攻击的隐蔽性**：在 5% 和 10% 投毒比例下，测试准确率几乎不受影响，用户难以察觉模型已被篡改。

4. **分析了过度投毒的负面影响**：20% 投毒比例导致攻击成功率下降，说明投毒比例并非越大越好。

### 7.2 安全启示

1. **模型来源验证至关重要**：用户应从可信来源获取预训练模型，并验证模型的完整性和来源。

2. **模型安全扫描不可或缺**：部署前应使用后门检测工具（如 Neural Cleanse、ABS 等）对模型进行安全扫描。

3. **供应链安全需要全链路保障**：从模型训练、存储到分发的每个环节都需要安全防护。

### 7.3 未来工作

1. **更复杂的触发器模式**：研究基于空间变换、频域变换等更隐蔽的触发器设计。

2. **后门检测方法**：开发更有效的后门检测和防御方法。

3. **更大规模的实验**：在 ImageNet、GPT 等大规模模型和数据集上验证攻击效果。

4. **跨架构攻击**：研究在不同模型架构间的后门迁移攻击。

---

## 8. 参考文献

1. **Gu, T., Liu, K., Dolan-Gavitt, B., & Garg, S. (2017)**. BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain. *IEEE Access*.

   > 首次提出供应链后门攻击概念，定义了 BadNets 攻击范式。

2. **Liu, Y., Ma, S., Aafer, Y., Lee, W.-C., Zhai, J., Wang, W., & Zhang, X. (2018)**. Trojaning Attack on Neural Networks. *NDSS*.

   > 提出 Trojan Attack，通过优化触发器提高攻击隐蔽性。

3. **Chen, X., Liu, C., Li, B., Lu, K., & Song, D. (2017)**. Targeted Backdoor Attacks on Deep Learning Systems Using Data Poisoning. *arXiv*.

   > 研究了针对特定目标的后门攻击方法。

4. **Tran, B., Li, J., & Madry, A. (2018)**. Spectral Signatures in Backdoor Attacks. *NeurIPS*.

   > 从频谱角度分析后门攻击的特征，提出基于频谱的检测方法。

---

## 9. 附录：实验环境

| 配置项 | 值 |
|-------|---|
| GPU | NVIDIA GeForce RTX 4090 |
| CUDA 版本 | 13.0 |
| PyTorch 版本 | 2.9.1+cu130 |
| Python 版本 | 3.12 |
| 操作系统 | Linux 5.15.0-113-generic |
| transformers | HuggingFace Transformers |
