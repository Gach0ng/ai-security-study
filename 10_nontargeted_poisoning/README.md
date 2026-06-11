# 非目标数据投毒攻击 (Non-targeted Data Poisoning)

> **任务编号**: 10 (第三阶段 任务12)
> **日期**: 2026-06-10
> **状态**: 已完成
> **设备**: NVIDIA GeForce RTX 4090
> **论文**: "Poisoning Attacks against Support Vector Machines" (Biggio et al., 2012)

---

## 一、实验概述

### 1.1 背景

数据投毒攻击（Data Poisoning Attack）是机器学习安全领域中一类重要的攻击范式。攻击者通过在模型训练阶段向训练数据集中注入恶意修改的数据，从而操纵模型在推理阶段的行为。与对抗样本攻击（在推理阶段进行扰动）不同，数据投毒攻击发生在训练阶段，具有更强的持久性和隐蔽性。

非目标数据投毒（Non-targeted Poisoning）是数据投毒攻击中最基本的形式。其核心目标是**降低模型的整体准确率**，而不针对任何特定样本或类别。攻击者通过随机翻转训练数据的标签，使模型在学习过程中接收到错误的监督信号，从而导致模型的泛化能力下降。

### 1.2 攻击分类

数据投毒攻击可以从多个维度进行分类：

| 分类维度 | 类别 | 描述 |
|---------|------|------|
| 攻击目标 | 非目标投毒 | 降低模型整体准确率 |
| 攻击目标 | 目标投毒 | 使特定样本被误分类到指定类别 |
| 攻击方式 | 标签翻转 | 修改训练样本的标签 |
| 攻击方式 | 样本注入 | 向训练集中添加新的恶意样本 |
| 攻击方式 | 特征修改 | 修改训练样本的特征值 |
| 攻击时机 | 离线投毒 | 在训练前一次性修改数据集 |
| 攻击时机 | 在线投毒 | 在训练过程中持续注入毒数据 |
| 攻击者知识 | 白盒 | 攻击者知道模型结构和训练过程 |
| 攻击者知识 | 黑盒 | 攻击者只能查询模型输出 |

### 1.3 与其他攻击方法的对比

| 攻击方法 | 目标 | 效果 | 隐蔽性 | 实现复杂度 |
|---------|------|------|--------|-----------|
| 非目标投毒 | 降低整体准确率 | 中等 | 高 | 低 |
| 目标投毒 | 特定样本到目标类别 | 高 | 中 | 中 |
| 后门攻击 | 触发器到目标类别 | 高 | 高 | 中 |
| 对抗样本 | 单个样本误分类 | 高 | 低 | 高 |

---

## 二、理论基础

### 2.1 问题形式化

给定原始干净训练数据集：

$$D = \{(x_1, y_1), (x_2, y_2), \ldots, (x_n, y_n)\}$$

其中 $x_i \in \mathbb{R}^d$ 是第 $i$ 个训练样本的特征向量，$y_i \in \{0, 1, \ldots, K-1\}$ 是对应的标签，$K$ 是类别总数。

非目标投毒攻击通过选择一个子集 $S \subset \{1, 2, \ldots, n\}$，对 $S$ 中的样本进行标签翻转：

$$y_i' = \text{Uniform}(\{0, 1, \ldots, K-1\} \setminus \{y_i\}), \quad \forall i \in S$$

其中 $\text{Uniform}(A)$ 表示从集合 $A$ 中均匀随机采样。

### 2.2 投毒比例

投毒比例 $\epsilon$ 定义为被投毒样本占总训练样本的比例：

$$\epsilon = \frac{|S|}{n}$$

在实际攻击中，攻击者通常受限于所能控制的训练数据量，因此 $\epsilon$ 通常较小（如 1%~10%）。在本实验中，我们系统地研究了 $\epsilon \in \{0\%, 5\%, 10\%, 20\%, 30\%, 50\%\}$ 对模型性能的影响。

### 2.3 投毒后的优化目标

模型在投毒数据集 $D'$ 上的训练目标变为：

$$\theta^* = \arg\min_\theta \sum_{i=1}^{n} \mathcal{L}(f(x_i; \theta), y_i')$$

其中 $\mathcal{L}$ 是交叉熵损失函数：

$$\mathcal{L}(p, y) = -\sum_{j=0}^{K-1} \mathbb{1}[j = y] \log(p_j)$$

这里 $p = f(x; \theta)$ 是模型输出的概率分布，$p_j = \text{softmax}(z)_j = \frac{e^{z_j}}{\sum_{k=0}^{K-1} e^{z_k}}$，$z$ 是模型最后一层的 logits 输出。

### 2.4 投毒对模型收敛的影响

在投毒数据下训练时，模型的训练损失上界为：

$$\mathcal{L}_{train} = (1-\epsilon) \cdot \mathcal{L}_{clean} + \epsilon \cdot \mathcal{L}_{poison}$$

其中 $\mathcal{L}_{clean}$ 是干净样本上的损失，$\mathcal{L}_{poison}$ 是投毒样本上的损失。由于投毒样本的标签是随机的，$\mathcal{L}_{poison}$ 的期望值为：

$$\mathbb{E}[\mathcal{L}_{poison}] = -\frac{1}{K-1} \sum_{j \neq y} \log(p_j)$$

当 $K=10$ 且模型输出接近均匀分布时，$\mathbb{E}[\mathcal{L}_{poison}] \approx \log(K) \approx 2.30$，远大于正常训练损失。

### 2.5 测试准确率下降的理论分析

假设模型在投毒比例 $\epsilon$ 下训练后的测试准确率为 $A(\epsilon)$，则准确率下降量为：

$$\Delta A = A(0) - A(\epsilon)$$

对于简单的数据集（如 MNIST），由于类间差异大、类内方差小，模型能够从 $(1-\epsilon)n$ 个干净样本中充分学习到正确的决策边界，因此：

$$\Delta A \ll \epsilon$$

即测试准确率的下降远小于投毒比例，这在后续实验结果中得到了验证。

---

## 三、实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|-----|
| 数据集 | MNIST (60,000 训练 + 10,000 测试) |
| 模型架构 | LeNet-5 (44,426 参数) |
| 优化器 | Adam (lr=0.001) |
| 损失函数 | CrossEntropyLoss |
| 训练轮次 | 5 epochs |
| 批次大小 | 256 |
| 投毒比例 | 0%, 5%, 10%, 20%, 30%, 50% |
| 类别数 | 10 (数字 0-9) |
| 设备 | NVIDIA RTX 4090 |

### 3.2 LeNet-5 模型架构

LeNet-5 是经典的卷积神经网络架构，由 Yann LeCun 在 1998 年提出。本实验使用的变体结构如下：

| 层 | 类型 | 输入尺寸 | 输出尺寸 | 参数量 |
|----|------|---------|---------|--------|
| Conv1 | Conv2d(1, 6, 5) | 1x28x28 | 6x24x24 | 156 |
| Pool1 | MaxPool2d(2, 2) | 6x24x24 | 6x12x12 | 0 |
| Conv2 | Conv2d(6, 16, 5) | 6x12x12 | 16x8x8 | 2,416 |
| Pool2 | MaxPool2d(2, 2) | 16x8x8 | 16x4x4 | 0 |
| FC1 | Linear(256, 120) | 256 | 120 | 30,840 |
| FC2 | Linear(120, 84) | 120 | 84 | 10,164 |
| FC3 | Linear(84, 10) | 84 | 10 | 850 |

### 3.3 实验方案

本实验包含以下四个子实验：

1. **非目标投毒比例扫描**：测试 $\epsilon \in \{0\%, 5\%, 10\%, 20\%, 30\%, 50\%\}$ 下模型的测试准确率和训练准确率
2. **目标投毒效果**：测试不同目标类别（0, 3, 7）下的投毒效果
3. **干净模型与投毒模型对比**：对比干净模型与 30% 投毒模型在各类别上的准确率
4. **可视化分析**：绘制投毒比例-准确率曲线、类别准确率分布等

---

## 四、代码实现

### 4.1 投毒数据集类

`PoisonedDataset` 是投毒攻击的核心组件，它封装了原始数据集并提供投毒后的标签：

```python
class PoisonedDataset(Dataset):
    """
    投毒数据集

    核心逻辑:
        1. 遍历原始数据集中的每个样本
        2. 以 poison_rate 的概率决定是否对该样本进行投毒
        3. 若投毒且 target_class 为 None -> 非目标投毒: 随机选择一个不等于原始标签的类别
        4. 若投毒且 target_class 不为 None -> 目标投毒: 修改为目标类别
        5. 记录每个样本的投毒状态 (is_poisoned)

    返回值: (image, poisoned_label, is_poisoned)
    """
    def __init__(self, dataset, poison_rate=0.1, target_class=None):
        self.dataset = dataset
        self.poison_rate = poison_rate
        self.target_class = target_class

        self.is_poisoned = []
        self.poisoned_labels = []

        for i in range(len(dataset)):
            _, label = dataset[i]

            if np.random.random() < poison_rate:
                self.is_poisoned.append(True)
                if target_class is not None:
                    # 目标投毒: 修改为目标类别
                    self.poisoned_labels.append(target_class)
                else:
                    # 非目标投毒: 随机修改为其他类别
                    possible_labels = [l for l in range(10) if l != label]
                    new_label = np.random.choice(possible_labels)
                    self.poisoned_labels.append(new_label)
            else:
                self.is_poisoned.append(False)
                self.poisoned_labels.append(label)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        label = self.poisoned_labels[idx]
        return image, label, self.is_poisoned[idx]
```

**设计要点**：
- `is_poisoned` 数组记录每个样本是否被投毒，便于后续分析和可视化
- 非目标投毒时，新标签从所有非原始标签的类别中均匀采样，确保 $\mathbb{E}[y'] \neq y$
- 该类同时支持非目标投毒和目标投毒两种模式

### 4.2 模型训练函数

```python
def train_model(model, train_loader, epochs=5, lr=0.001, device='cuda'):
    """
    训练模型

    关键处理:
        - 兼容投毒数据集(3个返回值)和普通数据集(2个返回值)
        - 使用 CrossEntropyLoss 作为损失函数
        - 使用 Adam 优化器
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    train_accs = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch in train_loader:
            # 兼容投毒数据集和普通数据集的返回格式
            if len(batch) == 3:
                images, labels, _ = batch  # 投毒数据集返回3个值
            else:
                images, labels = batch     # 普通数据集返回2个值

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

    return train_losses, train_accs
```

### 4.3 类别准确率评估

```python
def evaluate_class_accuracy(model, test_loader, n_classes=10, device='cuda'):
    """
    评估每个类别的准确率

    返回:
        class_accs: 长度为 n_classes 的列表，每个元素对应一个类别的准确率
    """
    model.eval()
    class_correct = [0] * n_classes
    class_total = [0] * n_classes

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            pred = output.argmax(dim=1)

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if pred[i] == label:
                    class_correct[label] += 1

    class_accs = []
    for i in range(n_classes):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
        else:
            acc = 0
        class_accs.append(acc)

    return class_accs
```

---

## 五、实验结果

### 5.1 非目标投毒比例扫描结果

| 投毒比例 | 投毒样本数 | 测试准确率 | 训练准确率(Epoch5) | 训练损失(Epoch5) |
|---------|-----------|-----------|-------------------|-----------------|
| 0% | 0 | 98.48% | 98.11% | 0.0607 |
| 5% | 2,967 | 98.60% | 93.27% | 0.3816 |
| 10% | 5,965 | 98.37% | 88.35% | 0.6209 |
| 20% | 12,009 | 98.36% | 78.41% | 1.0017 |
| 30% | 17,956 | 98.02% | 68.48% | 1.3278 |
| 50% | 29,878 | 97.69% | 48.99% | 1.8238 |

**关键发现**：

1. **测试准确率下降极小**：即使在 50% 的极端投毒比例下，测试准确率仅从 98.48% 下降到 97.69%，绝对下降幅度仅为 0.79 个百分点。这说明 MNIST 数据集上的模型对标签翻转攻击具有很强的鲁棒性。

2. **训练准确率下降显著**：训练准确率从 98.11%（无投毒）下降到 48.99%（50% 投毒），下降了约 49 个百分点。训练损失从 0.06 上升到 1.82，增长了约 30 倍。

3. **泛化鸿沟**：训练准确率与测试准确率之间存在巨大的"泛化鸿沟"。例如在 50% 投毒比例下，训练准确率仅为 48.99%，但测试准确率仍高达 97.69%。这表明模型在投毒样本上严重过拟合，但仍然能够从干净样本中学习到正确的决策边界。

4. **MNIST 数据集的鲁棒性**：由于 MNIST 数字图像的类间差异大、类内方差小，即使训练集中存在大量错误标签，模型仍然能够从剩余的干净样本中学习到准确的分类规则。

### 5.2 各类别准确率对比（干净模型 vs 30% 投毒模型）

| 类别 | 干净模型 | 投毒模型(30%) | 变化量 |
|------|---------|--------------|--------|
| 0 | 99.59% | 98.88% | -0.71% |
| 1 | 99.56% | 99.21% | -0.35% |
| 2 | 99.13% | 98.74% | -0.39% |
| 3 | 98.91% | 97.33% | -1.58% |
| 4 | 98.78% | 98.78% | 0.00% |
| 5 | 98.54% | 97.53% | -1.01% |
| 6 | 98.12% | 98.96% | +0.84% |
| 7 | 98.05% | 96.89% | -1.16% |
| 8 | 96.20% | 98.56% | +2.36% |
| 9 | 97.72% | 95.24% | -2.48% |

**分析**：
- 投毒对不同类别的影响不均匀：类别 9 受影响最大（下降 2.48%），而类别 4 几乎不受影响
- 部分类别的准确率反而上升（类别 6 和 8），这可能是因为投毒样本的随机标签偶尔有助于模型学习到更好的决策边界
- 数字 8 和 9 等书写形态变化较大的数字，其准确率波动更为显著

### 5.3 目标投毒结果

| 目标类别 | 测试准确率 | 目标类别准确率 |
|---------|-----------|---------------|
| 0 | 97.72% | 99.18% |
| 3 | 97.97% | 98.22% |
| 7 | 97.87% | 98.35% |

### 5.4 实验可视化

![非目标投毒实验可视化](results/nontargeted_poisoning_visualization.png)

上图包含六个子图：
- **左上**：投毒比例 vs 测试准确率曲线，展示了投毒比例对模型整体性能的影响
- **中上**：各类别准确率对比（干净模型 vs 30% 投毒模型）
- **右上**：目标投毒效果对比
- **左下**：不同投毒比例下的训练曲线
- **中下**：不同投毒比例下的训练损失曲线
- **右下**：投毒样本示例表格

---

## 六、遇到的问题与解决方案

### 问题 1: 测试准确率下降不明显

**现象**：在 30% 投毒比例下，测试准确率仅从 98.48% 下降到 98.02%，下降幅度不到 0.5%。

**原因分析**：
1. MNIST 数据集过于简单，数字的视觉特征非常显著，模型能够从少量干净样本中学习到充分的分类知识
2. 随机翻转的标签在统计上不会系统性地偏向某一特定方向，因此对决策边界的整体影响有限
3. LeNet-5 的模型容量相对较小，不容易被投毒样本严重误导

**解决方案**：
1. 使用更复杂的数据集（如 CIFAR-10、CIFAR-100），其类间差异更小，投毒效果会更明显
2. 使用更大的模型架构（如 ResNet、VGG），增加模型对投毒数据的敏感度
3. 增加训练轮次，使模型更充分地拟合投毒数据

### 问题 2: 数据加载格式不一致

**现象**：`PoisonedDataset` 返回 3 个值 `(image, label, is_poisoned)`，而标准 PyTorch 数据集返回 2 个值 `(image, label)`，导致在训练循环中出现解包错误。

**原因分析**：`PoisonedDataset.__getitem__` 返回了额外的投毒标记信息，与标准数据加载流程不兼容。

**解决方案**：在训练循环中使用条件判断处理不同格式：
```python
for batch in train_loader:
    if len(batch) == 3:
        images, labels, _ = batch  # 投毒数据集
    else:
        images, labels = batch     # 普通数据集
```

### 问题 3: 非目标投毒中某些类别准确率上升

**现象**：在 30% 投毒下，类别 8 的准确率从 96.20% 上升到 98.56%（+2.36%），类别 6 也上升了 0.84%。

**原因分析**：
1. 随机标签翻转可能产生正则化效果，类似于 Dropout 或 Label Smoothing
2. 某些困难样本（原始标签可能有歧义）被随机修改为正确标签的概率为 1/9
3. 训练过程中的随机性导致模型参数收敛到不同的局部最优解

**解决方案**：通过多次实验取平均值来消除随机性的影响，更准确地评估投毒攻击的真实效果。

---

## 七、总结

### 7.1 实验成果

1. **完成了非目标数据投毒攻击的完整实验**，系统测试了 6 种投毒比例（0%~50%）对 LeNet-5 模型在 MNIST 数据集上的影响
2. **验证了理论预期**：在简单数据集上，非目标投毒对测试准确率的影响非常有限（50% 投毒仅下降 0.79%），但对训练准确率影响显著（下降 49%）
3. **发现了泛化鸿沟现象**：模型在投毒数据上严重过拟合，但仍能从干净样本中泛化
4. **分析了类别级别的影响差异**：不同数字类别对投毒攻击的敏感度不同

### 7.2 关键结论

- 非目标标签翻转攻击在 MNIST 等简单数据集上效果有限
- 模型的泛化能力使其能够抵抗大量随机标签噪声
- 在更复杂的数据集和更大的模型上，投毒攻击可能更有效
- 非目标投毒的隐蔽性较高，因为整体准确率变化很小

### 7.3 未来工作

1. 在 CIFAR-10/100 和 ImageNet 等更复杂数据集上复现
2. 研究更高级的投毒方法（如基于梯度的最优投毒）
3. 探索投毒攻击的防御方法（数据清洗、鲁棒训练、差分隐私）
4. 研究在线学习场景下的投毒攻击
5. 探索投毒比例与模型架构之间的关系

---

## 八、参考文献

1. Biggio, B., Nelson, B., & Laskov, P. (2012). Poisoning attacks against support vector machines. In *Proceedings of the 29th International Conference on Machine Learning (ICML)*.

2. Mei, S., & Zhu, X. (2015). Using machine teaching to identify optimal training-set attacks. In *Proceedings of the 32nd International Conference on Machine Learning (ICML)*.

3. Munoz-Gonzalez, L., et al. (2017). Towards poisoning of deep learning algorithms with back-gradient optimization. In *Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security (AISec)*.

4. Koh, P. W., & Liang, P. (2017). Understanding black-box predictions via influence functions. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*.

5. Barreno, M., Nelson, B., Sears, R., Joseph, A. D., & Tygar, J. D. (2006). Can machine learning be secure? In *Proceedings of the 2006 ACM Symposium on Information, Computer and Communications Security (ASIACCS)*.

---

## 九、附录：实验环境

| 配置项 | 详情 |
|-------|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| 操作系统 | Linux (Ubuntu) |
| 内存 | 24GB GPU 显存 |

### 实验运行命令

```bash
cd /ai-security-study/10_nontargeted_poisoning
python nontargeted_poisoning.py
```

### 输出文件

| 文件 | 描述 |
|------|------|
| `results/experiment_results.json` | 实验结果的 JSON 格式数据 |
| `results/nontargeted_poisoning_visualization.png` | 实验可视化图表 |
| `data/MNIST/` | MNIST 数据集文件 |
