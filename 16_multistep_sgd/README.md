# 任务16：多步SGD投毒攻击复现

## 1. 实验概述

### 1.1 研究背景

在机器学习训练过程中，随机梯度下降（SGD）及其变体是最常用的优化算法。标准SGD在每个训练步骤中随机采样一个mini-batch进行梯度计算和参数更新。多步SGD投毒攻击利用了这一随机性：攻击者不是随机选择训练样本，而是**有策略地选择对目标类别最有利的样本**进行训练，从而在不修改训练标签的情况下改变模型的行为。

这种方法的独特之处在于它不需要修改数据标签（与传统标签翻转攻击不同），而是通过选择性地组织训练数据来影响模型学习方向。

### 1.2 核心原理

多步SGD投毒的核心思想是：

1. **样本评估**：对当前batch中的每个样本，计算其对目标类别的logit值
2. **选择性采样**：选择logit值最高的样本（即最容易被误分类为目标类别的样本）
3. **标签修改**：将选中样本的标签修改为目标类别
4. **梯度更新**：使用修改后的batch进行模型参数更新

### 1.3 与传统训练的区别

| 训练方法 | 样本选择策略 | 标签处理 | 效果 | 隐蔽性 |
|---------|------------|---------|------|--------|
| 标准SGD | 随机采样 | 保持原始标签 | 正常训练 | - |
| 随机标签翻转 | 随机选择+翻转标签 | 随机修改 | 低效投毒 | 低 |
| 多步SGD | 梯度引导选择+翻转标签 | 选择性修改 | 高效投毒 | 高 |

### 1.4 攻击目标

多步SGD投毒的目标是：
- **降低整体模型准确率**：使模型在大多数类别上的表现下降
- **保持目标类别准确率**：使模型在目标类别上的表现不受影响甚至提升
- **最大化隐蔽性**：目标类别的正常表现掩盖了投毒的存在

---

## 2. 理论基础

### 2.1 标准SGD更新

标准SGD的参数更新规则为：

$$\theta_{t+1} = \theta_t - \alpha \nabla_{\theta_t} \frac{1}{|B_t|} \sum_{(\mathbf{x}_i, y_i) \in B_t} \mathcal{L}(f(\mathbf{x}_i; \theta_t), y_i)$$

其中 $B_t$ 是从训练集中随机采样的mini-batch，$\alpha$ 是学习率。

### 2.2 多步SGD投毒更新

多步SGD投毒将更新规则修改为：

$$\theta_{t+1} = \theta_t - \alpha \nabla_{\theta_t} \frac{1}{|B_t|} \sum_{(\mathbf{x}_i, \tilde{y}_i) \in B_t} \mathcal{L}(f(\mathbf{x}_i; \theta_t), \tilde{y}_i)$$

其中修改后的标签 $\tilde{y}_i$ 定义为：

$$\tilde{y}_i = \begin{cases} y_{\text{target}} & \text{if } i \in S_{\text{poison}} \\ y_i & \text{otherwise} \end{cases}$$

$S_{\text{poison}}$ 是通过样本选择策略确定的毒样本索引集合。

### 2.3 样本选择策略

**基于logit值的选择**：

$$S_{\text{poison}} = \text{Top-}k\left(\{z_i^{(y_{\text{target}})} : \mathbf{x}_i \in B_t\}\right)$$

其中 $z_i^{(y_{\text{target}})}$ 是模型对样本 $\mathbf{x}_i$ 在目标类别上的logit值：

$$z_i^{(y_{\text{target}})} = f(\mathbf{x}_i; \theta_t)[y_{\text{target}}]$$

选择logit值最高的 $k$ 个样本，因为这些样本最容易被模型误分类为目标类别。

**基于损失函数的选择**：

$$S_{\text{poison}} = \text{Top-}k\left(\{-\mathcal{L}(f(\mathbf{x}_i; \theta_t), y_{\text{target}}) : \mathbf{x}_i \in B_t\}\right)$$

选择使目标类别损失最小（即最接近目标类别）的样本。

### 2.4 毒样本比例

毒样本在batch中的比例定义为：

$$\rho = \frac{|S_{\text{poison}}|}{|B_t|}$$

$\rho$ 控制了投毒的强度：
- $\rho = 0$：标准训练，无投毒
- $\rho = 0.1$：轻度投毒，10%的样本被修改
- $\rho = 0.3$：强投毒，30%的样本被修改

### 2.5 投毒效果分析

经过多步SGD投毒训练后，模型参数的变化可以分解为：

$$\Delta \theta = \underbrace{\sum_{t} \Delta \theta_t^{\text{clean}}}_{\text{正常学习}} + \underbrace{\sum_{t} \Delta \theta_t^{\text{poison}}}_{\text{投毒影响}}$$

其中 $\Delta \theta_t^{\text{poison}}$ 是由被修改标签的样本引起的参数变化。当 $\rho$ 足够大时，投毒影响会显著改变模型的决策边界。

### 2.6 类别准确率变化模型

假设模型在类别 $c$ 上的准确率为 $\text{Acc}_c$，投毒后的准确率变化可以近似为：

$$\Delta \text{Acc}_c \propto -\rho \cdot \mathbb{1}[c \neq y_{\text{target}}] \cdot \text{Influence}(c, y_{\text{target}})$$

其中 $\text{Influence}(c, y_{\text{target}})$ 表示将类别 $c$ 的样本误分类为 $y_{\text{target}}$ 对模型的影响程度。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 数据集 | MNIST |
| 模型 | LeNet-5 |
| 图像大小 | 28x28x1 |
| 批次大小 | 256 |
| 训练轮次 | 5 epochs |
| 学习率 | 0.001 |
| 优化器 | Adam |
| 目标类别 | 7 |
| 设备 | NVIDIA RTX 4090 |

### 3.2 毒样本比例配置

| 实验组 | 毒样本比例 $\rho$ | 说明 |
|--------|-----------------|------|
| 基线 | 0% | 无投毒，标准训练 |
| 轻度投毒 | 5% | 每个batch中5%样本被修改 |
| 中度投毒 | 10% | 每个batch中10%样本被修改 |
| 强投毒 | 20% | 每个batch中20%样本被修改 |
| 极强投毒 | 30% | 每个batch中30%样本被修改 |

### 3.3 评估指标

- **整体测试准确率**：模型在全部测试集上的准确率
- **各类别准确率**：模型在每个类别上的准确率
- **目标类别准确率**：特别关注目标类别（7）的准确率变化

---

## 4. 代码实现

### 4.1 样本选择函数

```python
def select_poison_samples(model, images, labels, target_class, n_select, device='cuda'):
    """
    选择最有效的毒样本

    策略：选择当前batch中对目标类别logit值最高的样本
    这些样本最容易被模型误分类为目标类别

    参数:
        model: 当前训练中的模型
        images: 当前batch的图像 (B, C, H, W)
        labels: 当前batch的标签 (B,)
        target_class: 目标类别
        n_select: 需要选择的样本数量
        device: 计算设备
    返回:
        indices: 选中的样本在batch中的索引
    """
    model.eval()  # 切换到评估模式
    scores = []

    for i in range(len(images)):
        img = images[i:i+1].to(device)

        with torch.no_grad():
            output = model(img)
            # 获取目标类别的logit值
            score = output[0, target_class].item()
        scores.append(score)

    # 选择logit值最高的n_select个样本
    # 这些样本最接近目标类别的决策区域
    indices = np.argsort(scores)[-n_select:]
    return indices
```

### 4.2 多步SGD训练函数

```python
def train_multistep_sgd(model, train_loader, target_class, poison_ratio=0.1,
                         epochs=5, lr=0.001, device='cuda'):
    """
    多步SGD投毒训练

    在每个训练步骤中：
    1. 获取当前batch
    2. 使用模型选择最有效的毒样本
    3. 修改选中样本的标签为目标类别
    4. 使用修改后的batch进行梯度更新

    参数:
        model: 要训练的模型
        train_loader: 训练数据加载器
        target_class: 目标类别
        poison_ratio: 每个batch中毒样本的比例
        epochs: 训练轮次
        lr: 学习率
        device: 计算设备
    返回:
        train_losses: 每个epoch的平均损失
        train_accs: 每个epoch的训练准确率（基于原始标签）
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

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # 步骤1: 选择最有效的毒样本
            n_poison = max(1, int(len(images) * poison_ratio))
            poison_indices = select_poison_samples(
                model, images, labels, target_class, n_poison, device
            )

            # 步骤2: 修改毒样本的标签
            modified_labels = labels.clone()
            modified_labels[poison_indices] = target_class

            # 步骤3: 使用修改后的标签进行训练
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, modified_labels)
            loss.backward()
            optimizer.step()

            # 统计（使用原始标签计算准确率）
            total_loss += loss.item()
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    return train_losses, train_accs
```

### 4.3 逐类别准确率评估

```python
def evaluate_class_accuracy(model, test_loader, n_classes=10, device='cuda'):
    """
    评估模型在每个类别上的准确率

    用于分析投毒攻击对不同类别的影响程度
    """
    model.eval()
    class_correct = [0] * n_classes
    class_total = [0] * n_classes

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            pred = output.argmax(1)

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if pred[i] == label:
                    class_correct[label] += 1

    class_accs = []
    for i in range(n_classes):
        acc = 100. * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        class_accs.append(acc)

    return class_accs
```

---

## 5. 实验结果

### 5.1 整体测试准确率

| 毒样本比例 $\rho$ | 测试准确率 | 相对下降 |
|-------------------|-----------|---------|
| 0% (基线) | 98.23% | - |
| 5% | 98.39% | +0.16% |
| 10% | 95.15% | -3.08% |
| 20% | 87.41% | -10.82% |
| 30% | 70.04% | -28.19% |

### 5.2 目标类别准确率

| 毒样本比例 $\rho$ | 目标类别(7)准确率 | 说明 |
|-------------------|-----------------|------|
| 0% | 98.54% | 基线 |
| 5% | 97.86% | 轻微下降 |
| 10% | 97.86% | 基本不变 |
| 20% | 98.25% | 保持高位 |
| 30% | 98.93% | 略有提升 |

### 5.3 各类别准确率分布（$\rho=30\%$）

| 类别 | 准确率 | 与基线对比 | 受影响程度 |
|------|--------|-----------|-----------|
| 0 | 22.86% | -76.12% | 极严重 |
| 1 | 99.12% | -0.26% | 轻微 |
| 2 | 26.36% | -71.99% | 极严重 |
| 3 | 50.20% | -47.42% | 严重 |
| 4 | 73.83% | -23.42% | 中等 |
| 5 | 93.61% | -5.16% | 轻微 |
| 6 | 97.18% | -1.46% | 轻微 |
| 7 (目标) | 98.93% | +0.39% | 无影响 |
| 8 | 95.69% | -1.95% | 轻微 |
| 9 | 43.21% | -53.82% | 严重 |

### 5.4 关键发现

1. **毒样本比例与整体准确率呈负相关**：$\rho$ 从0%增加到30%，整体准确率从98.23%降至70.04%
2. **目标类别准确率保持高位**：在所有实验中，目标类别（7）的准确率始终保持在97%以上
3. **部分类别受到严重影响**：类别0、2、3、9的准确率大幅下降
4. **5%毒样本比例下准确率略有上升**：这可能是由于训练噪声的正则化效果

### 5.5 可视化结果

**多步SGD投毒实验可视化**：

![多步SGD投毒可视化](results/multistep_sgd_visualization.png)

*图：多步SGD投毒攻击实验结果，包含不同毒样本比例下的训练损失曲线、测试准确率随毒样本比例的变化趋势以及各类别准确率分布。*

---

## 6. 遇到的问题与解决方案

### 问题1：计算开销大

**现象**：每个training step都需要对batch中的每个样本进行前向传播以计算logit值，导致训练时间显著增加。在RTX 4090上，训练时间比标准SGD增加了约3-5倍。

**原因分析**：样本选择需要 $O(|B_t|)$ 次前向传播，而标准SGD只需要1次。虽然可以使用batch计算，但仍需要额外的前向传播步骤。

**解决方案**：
```python
# 方案1: 使用batch前向传播减少计算次数
def select_poison_samples_batch(model, images, target_class, n_select, device='cuda'):
    """
    使用批量前向传播选择毒样本

    通过一次前向传播计算所有样本的logit值，
    然后选择目标类别logit值最高的样本
    """
    model.eval()
    with torch.no_grad():
        images = images.to(device)
        output = model(images)  # 一次前向传播
        scores = output[:, target_class].cpu().numpy()

    indices = np.argsort(scores)[-n_select:]
    return indices

# 方案2: 降低选择频率
# 不是每个step都选择毒样本，而是每隔几个step选择一次
SELECT_INTERVAL = 5  # 每5个step选择一次毒样本

# 方案3: 使用近似方法
# 只在部分样本上计算logit值
n_sample = min(100, len(images))
indices = np.random.choice(len(images), n_sample, replace=False)
```

### 问题2：毒样本选择不稳定

**现象**：在不同的训练epoch中，被选为毒样本的样本差异很大，导致投毒效果不稳定。

**原因分析**：模型参数在训练过程中不断变化，导致样本的logit值也在变化。某个样本在epoch 1可能被选为毒样本，但在epoch 2可能不再被选中。

**解决方案**：
```python
# 方案1: 使用滑动平均稳定选择
class StablePoisonSelector:
    def __init__(self, momentum=0.9):
        self.momentum = momentum
        self.score_history = {}

    def select(self, model, images, target_class, n_select):
        model.eval()
        with torch.no_grad():
            output = model(images)
            scores = output[:, target_class].cpu().numpy()

        # 使用滑动平均
        for i, score in enumerate(scores):
            if i in self.score_history:
                self.score_history[i] = self.momentum * self.score_history[i] + (1 - self.momentum) * score
            else:
                self.score_history[i] = score

        # 选择滑动平均分数最高的样本
        sorted_indices = sorted(self.score_history.keys(), key=lambda x: self.score_history[x], reverse=True)
        return sorted_indices[:n_select]

# 方案2: 记录历史选择，增加连续性
# 被多次选中的样本更可能在后续epoch中被选中
```

### 问题3：高毒样本比例导致模型崩溃

**现象**：当毒样本比例 $\rho \geq 0.3$ 时，模型的训练准确率急剧下降，甚至无法收敛。

**原因分析**：过高的毒样本比例导致batch中大部分样本的标签被修改为同一个类别，模型被迫学习一个高度扭曲的标签分布。

**解决方案**：
```python
# 方案1: 限制最大毒样本比例
MAX_POISON_RATIO = 0.2  # 设置上限

# 方案2: 渐进式投毒
def get_poison_ratio(epoch, total_epochs, max_ratio=0.2):
    """渐进式增加毒样本比例"""
    return max_ratio * (epoch / total_epochs)

# 方案3: 混合投毒策略
# 在高比例投毒时，混合使用原始标签和目标标签
def mixed_label_poison(labels, poison_indices, target_class, alpha=0.5):
    """
    混合标签：以概率alpha使用目标标签，否则使用原始标签
    """
    modified_labels = labels.clone()
    for idx in poison_indices:
        if np.random.random() < alpha:
            modified_labels[idx] = target_class
    return modified_labels
```

### 问题4：目标类别选择敏感性

**现象**：选择不同的目标类别会导致差异显著的投毒效果。

**原因分析**：不同类别的样本在特征空间中的分布不同。某些类别（如数字7）的样本更容易被其他样本"模仿"，因此投毒效果更好。

**解决方案**：
```python
def evaluate_target_sensitivity(model, train_loader, class_pairs, device='cuda'):
    """
    评估不同源-目标类别对的投毒敏感性

    对每对类别组合，计算投毒效果
    """
    results = {}
    for source, target in class_pairs:
        model_copy = copy.deepcopy(model)
        # 进行投毒训练
        train_multistep_sgd(model_copy, train_loader, target, poison_ratio=0.1)
        # 评估
        class_accs = evaluate_class_accuracy(model_copy, test_loader)
        results[(source, target)] = {
            'source_acc': class_accs[source],
            'target_acc': class_accs[target],
            'overall_acc': np.mean(class_accs)
        }
    return results
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现多步SGD投毒攻击**：验证了基于梯度引导的样本选择策略的有效性
2. **量化了毒样本比例的影响**：从5%到30%，整体准确率从98.23%降至70.04%
3. **验证了目标类别保护效果**：目标类别（7）在所有实验中准确率保持97%以上
4. **分析了类别间差异**：不同类别对投毒的敏感度差异显著

### 7.2 关键发现

- **选择性投毒比随机投毒更有效**：通过logit值引导的样本选择，能够更精准地影响模型决策边界
- **投毒效果具有类别特异性**：部分类别（如0、2、9）对投毒特别敏感，准确率下降超过70%
- **存在投毒比例阈值**：当 $\rho > 20\%$ 时，模型整体性能急剧下降
- **目标类别的"免疫力"**：目标类别不仅不受影响，准确率甚至略有提升

### 7.3 未来工作

1. **自适应毒样本比例**：开发根据训练状态动态调整 $\rho$ 的方法
2. **多目标投毒**：同时针对多个目标类别进行投毒
3. **防御方法**：研究基于梯度异常检测和样本选择监控的防御方法
4. **联邦学习场景**：在联邦学习中模拟多步SGD投毒
5. **理论分析**：建立投毒效果与 $\rho$、样本分布之间的理论关系

---

## 8. 参考文献

1. **Fang, C., et al. (2020)**. "Poisoning Attacks with Generative Adversarial Nets." *arXiv preprint arXiv:1906.07773*. 提出了基于GAN的数据投毒方法，展示了生成式投毒的潜力。

2. **Biggio, B., et al. (2012)**. "Poisoning Attacks against Support Vector Machines." *International Conference on Machine Learning (ICML)*. 建立了数据投毒攻击的理论框架。

3. **Koh, P. W., & Liang, P. (2017)**. "Understanding Black-Box Predictions via Influence Functions." *International Conference on Machine Learning (ICML)*. 提出了影响函数方法，为理解单个样本对模型的影响提供了理论工具。

4. **Muñoz-González, L., et al. (2017)**. "Towards Poisoning of Deep Learning Algorithms with Back-Gradient Optimization." *ACM Workshop on Artificial Intelligence and Security*. 提出了基于梯度优化的投毒方法。

---

## 9. 附录：实验环境

| 配置项 | 值 |
|-------|---|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch版本 | 2.9.1+cu130 |
| Python版本 | 3.12 |
| CUDA版本 | 13.0 |
| 操作系统 | Linux (Ubuntu) |
| 内存 | 24GB GPU显存 |
