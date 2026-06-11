# 任务23：模型窃取攻击复现

## 1. 实验概述

### 1.1 背景

随着机器学习即服务（Machine Learning as a Service, MLaaS）的广泛部署，越来越多的深度学习模型通过 API 的形式向用户提供预测服务。用户可以通过发送查询请求获取模型的预测结果，但无法直接访问模型的内部参数和结构。**模型窃取攻击**（Model Stealing Attack）正是利用这一场景，攻击者通过大量查询目标模型获取输入-输出对，然后训练一个**替代模型**（Surrogate Model）来近似目标模型的行为。

模型窃取攻击不仅侵犯了模型所有者的知识产权，还为后续的对抗攻击提供了基础。一旦攻击者获得了与目标模型行为相似的替代模型，就可以在替代模型上生成对抗样本，这些对抗样本往往具有迁移到目标模型的能力。

### 1.2 攻击原理

模型窃取攻击的核心流程：

1. **查询收集**：攻击者向目标模型 API 发送大量查询，收集输入-输出对
2. **替代模型训练**：使用收集到的数据训练一个替代模型，使其输出尽可能接近目标模型
3. **模型窃取验证**：评估替代模型与目标模型的一致性
4. **后续攻击**：利用替代模型进行对抗攻击或模型分析

本实验进一步将模型窃取与投毒攻击结合，展示了两阶段攻击的可行性。

### 1.3 攻击分类

| 分类维度 | 类型 | 描述 |
|---------|------|------|
| 查询类型 | 黑盒攻击 | 仅通过 API 查询获取输出 |
| 查询类型 | 灰盒攻击 | 可获取模型的部分信息（如梯度） |
| 输出信息 | 标签窃取 | 仅获取预测标签 |
| 输出信息 | 概率窃取 | 获取完整的输出概率分布 |
| 输出信息 | Logit窃取 | 获取 softmax 前的 logit 值 |
| 攻击目的 | 功能复制 | 复制模型的整体功能 |
| 攻击目的 | 后续攻击 | 为对抗攻击提供替代模型 |

---

## 2. 理论基础

### 2.1 模型窃取的形式化定义

给定目标模型 $f_\theta: \mathcal{X} \rightarrow \mathcal{Y}$，攻击者的目标是训练一个替代模型 $f_{\theta'}$，使得：

$$\theta'^* = \arg\min_{\theta'} \mathbb{E}_{x \sim \mathcal{D}} \left[ \mathcal{D}\left(f_\theta(x), f_{\theta'}(x)\right) \right]$$

其中 $\mathcal{D}$ 是衡量两个模型输出差异的度量函数，$\mathcal{D}$ 是输入数据的分布。

### 2.2 常用的差异度量

#### (1) 基于交叉熵的度量

当目标模型输出为离散标签时，使用交叉熵损失：

$$\mathcal{D}_{CE}\left(f_\theta(x), f_{\theta'}(x)\right) = -\sum_{c=1}^{C} \hat{y}_c \log\left(f_{\theta'}(x)_c\right)$$

其中 $\hat{y} = \text{onehot}(\arg\max_c f_\theta(x)_c)$ 是目标模型的预测标签。

#### (2) 基于 KL 散度的度量

当目标模型输出为概率分布时，使用 KL 散度：

$$\mathcal{D}_{KL}\left(f_\theta(x) \| f_{\theta'}(x)\right) = \sum_{c=1}^{C} f_\theta(x)_c \log \frac{f_\theta(x)_c}{f_{\theta'}(x)_c}$$

#### (3) 基于 MSE 的度量

当目标模型输出为 logit 值时，使用均方误差：

$$\mathcal{D}_{MSE}\left(f_\theta(x), f_{\theta'}(x)\right) = \frac{1}{C} \sum_{c=1}^{C} \left(f_\theta(x)_c - f_{\theta'}(x)_c\right)^2$$

### 2.3 窃取准确率的定义

替代模型与目标模型的一致性通过**窃取准确率**（Stealing Accuracy）衡量：

$$\text{Acc}_{steal} = \frac{|\{x \in D_{test} : f_{\theta'}(x) = f_\theta(x)\}|}{|D_{test}|}$$

窃取准确率越高，说明替代模型越接近目标模型。

### 2.4 两阶段攻击：窃取 + 投毒

本实验采用两阶段攻击策略：

**阶段一：模型窃取**

$$\mathcal{L}_{steal} = \sum_{x \in D_{query}} \mathcal{L}_{CE}\left(f_{\theta'}(x), f_\theta(x).\text{argmax}()\right)$$

**阶段二：模型投毒**

$$\mathcal{L}_{poison} = \sum_{x \in D_{train}} \mathcal{L}_{CE}\left(f_{\theta'}(x), \tilde{y}(x)\right)$$

其中 $\tilde{y}(x)$ 是被篡改的标签：

$$\tilde{y}(x) = \begin{cases} y_{target} & \text{with probability } r \\ y_{original} & \text{with probability } 1-r \end{cases}$$

$r$ 是投毒比例，$y_{target}$ 是目标类别。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 数据集 | MNIST |
| 图像大小 | 28 x 28 x 1 |
| 目标模型 | LeNet-5 |
| 替代模型 | SimpleCNN |
| 目标类别 | 7 |
| 投毒比例 | 0%, 5%, 10%, 20% |
| 窃取训练轮次 | 5 |
| 投毒训练轮次 | 3 |
| 批次大小 | 256 |
| 学习率 | 0.001 |
| 优化器 | Adam |
| 设备 | CUDA (RTX 4090) |

### 3.2 攻击流程

```
阶段1: 目标模型训练
    LeNet-5 在 MNIST 上训练 5 个 epoch

阶段2: 模型窃取
    使用目标模型的预测结果训练替代模型
    L_steal = L_CE(f_steal(x), f_target(x).argmax())

阶段3: 模型投毒
    在窃取的替代模型上进行投毒训练
    L_poison = L_CE(f_steal(x), y_modified)

阶段4: 评估
    测试准确率：替代模型在干净测试集上的准确率
    窃取准确率：替代模型与目标模型预测的一致性
```

### 3.3 评估指标

| 指标 | 定义 | 意义 |
|------|------|------|
| 目标模型准确率 | 目标模型在测试集上的分类准确率 | 基线性能 |
| 窃取模型准确率 | 替代模型在测试集上的分类准确率 | 替代模型的独立性能 |
| 窃取准确率 | 替代模型与目标模型预测的一致性比例 | 模型窃取的成功程度 |
| 投毒后准确率 | 投毒后替代模型在测试集上的准确率 | 投毒对模型性能的影响 |

---

## 4. 代码实现

### 4.1 模型定义

目标模型使用 LeNet-5，替代模型使用 SimpleCNN（结构不同以模拟真实攻击场景）：

```python
class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络（目标模型）"""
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


class SimpleCNN(nn.Module):
    """简单 CNN 模型（替代模型）"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 64 * 7 * 7)
        return self.classifier(x)
```

### 4.2 模型窃取算法

模型窃取的核心是通过查询目标模型获取伪标签，然后训练替代模型：

```python
def steal_model(target_model, dataset, epochs=5, lr=0.001, device='cuda'):
    """
    模型窃取算法

    通过查询目标模型获取预测标签，训练替代模型。
    损失函数：L_steal = L_CE(f_steal(x), f_target(x).argmax())

    参数:
        target_model: 目标模型（黑盒，仅用于查询）
        dataset: 查询数据集
        epochs: 训练轮次
        lr: 学习率
        device: 计算设备

    返回:
        stolen_model: 训练好的替代模型
    """
    stolen_model = SimpleCNN().to(device)
    optimizer = optim.Adam(stolen_model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for images, _ in loader:
            images = images.to(device)

            # 查询目标模型获取伪标签（黑盒查询）
            with torch.no_grad():
                target_output = target_model(images)
                target_labels = target_output.argmax(dim=1)

            # 使用伪标签训练替代模型
            optimizer.zero_grad()
            output = stolen_model(images)
            loss = criterion(output, target_labels)  # 与目标模型输出对齐
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (output.argmax(1) == target_labels).sum().item()
            total += images.size(0)

        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(loader):.4f}, "
              f"Acc={100.*correct/total:.2f}%")

    return stolen_model
```

### 4.3 模型投毒算法

在窃取的替代模型上进行投毒训练：

```python
def poison_model(model, dataset, target_class, poison_rate=0.1, epochs=5,
                 lr=0.001, device='cuda'):
    """
    在窃取的模型上进行投毒

    随机选择一定比例的样本，将其标签翻转为目标类别，
    然后在投毒数据集上微调模型。

    参数:
        model: 窃取的替代模型
        dataset: 训练数据集
        target_class: 目标类别
        poison_rate: 投毒比例
        epochs: 训练轮次
        lr: 学习率
        device: 计算设备

    返回:
        model: 投毒后的模型
    """
    class PoisonedDataset(Dataset):
        """投毒数据集：以概率 poison_rate 翻转标签"""
        def __init__(self, dataset, poison_rate, target_class):
            self.dataset = dataset
            self.poison_rate = poison_rate
            self.target_class = target_class

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            image, label = self.dataset[idx]
            # 以概率 r 翻转标签
            if np.random.random() < self.poison_rate:
                label = self.target_class
            return image, torch.tensor(label, dtype=torch.long)

    poisoned_dataset = PoisonedDataset(dataset, poison_rate, target_class)
    loader = DataLoader(poisoned_dataset, batch_size=256, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

    return model
```

### 4.4 窃取准确率评估

```python
def evaluate_stealing_accuracy(target_model, stolen_model, test_loader, device='cuda'):
    """
    评估模型窃取准确率

    计算替代模型与目标模型在测试集上预测的一致性比例。
    窃取准确率 = |{x: f_steal(x) = f_target(x)}| / |D_test|
    """
    target_model.eval()
    stolen_model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device)

            target_output = target_model(images)
            target_labels = target_output.argmax(1)

            stolen_output = stolen_model(images)
            stolen_labels = stolen_output.argmax(1)

            correct += (target_labels == stolen_labels).sum().item()
            total += images.size(0)

    return 100. * correct / total
```

---

## 5. 实验结果

### 5.1 模型窃取效果

| 模型 | 测试准确率 | 窃取准确率 |
|------|-----------|-----------|
| 目标模型 (LeNet-5) | 98.45% | - |
| 窃取模型 (SimpleCNN) | 98.71% | 98.71% |

窃取准确率高达 **98.71%**，说明替代模型与目标模型的预测高度一致。值得注意的是，替代模型（SimpleCNN）的测试准确率甚至略高于目标模型（LeNet-5），这可能是因为 SimpleCNN 的参数量更大，具有更强的表达能力。

### 5.2 不同投毒比例下的攻击效果

| 投毒比例 | 测试准确率 | 窃取准确率 | 说明 |
|---------|-----------|-----------|------|
| 0% (基线) | 98.79% | 98.46% | 干净窃取模型 |
| 5% | 98.67% | 98.27% | 轻微投毒 |
| 10% | 98.65% | 98.19% | 中等投毒 |
| 20% | 98.34% | 98.05% | 强投毒 |

### 5.3 关键发现

1. **模型窃取非常成功**：窃取准确率达到 98.71%，替代模型几乎完美复制了目标模型的行为
2. **投毒后模型仍保持高性能**：即使在 20% 投毒比例下，测试准确率仍保持在 98.34%，说明模型对随机标签翻转具有较强的鲁棒性
3. **窃取准确率随投毒比例下降**：从 98.46% (0%) 降至 98.05% (20%)，说明投毒使替代模型偏离目标模型
4. **测试准确率下降有限**：从 98.79% (0%) 降至 98.34% (20%)，下降仅 0.45 个百分点

### 5.4 可视化结果

![模型窃取+投毒攻击可视化](results/model_stealing_visualization.png)

左图展示了测试准确率随投毒比例的变化，右图展示了模型一致性（窃取准确率）随投毒比例的变化。两条曲线均呈缓慢下降趋势，说明随机投毒对模型性能的影响有限。

---

## 6. 遇到的问题与解决方案

### 问题1：窃取准确率高但投毒效果不明显

**问题描述**：
窃取准确率高达 98.71%，但投毒后测试准确率仅下降 0.45 个百分点，投毒效果非常有限。

**原因分析**：
1. MNIST 数据集相对简单，模型对标签噪声具有较强的鲁棒性
2. 随机标签翻转是一种弱攻击策略，没有利用模型的决策边界信息
3. 窃取的模型已经很好地拟合了目标模型的决策边界，少量标签翻转不足以显著改变决策边界

**解决方案**：
```python
# 方案1: 使用更精准的投毒策略（如基于梯度的样本选择）
def gradient_based_poison_selection(model, dataset, target_class, n_select, device):
    """基于梯度选择最有效的投毒样本"""
    scores = []
    criterion = nn.CrossEntropyLoss()

    for image, label in dataset:
        image = image.unsqueeze(0).to(device).requires_grad_(True)
        output = model(image)
        loss = criterion(output, torch.tensor([target_class]).to(device))
        loss.backward()
        # 梯度越大，标签翻转后对模型影响越大
        scores.append(image.grad.norm().item())

    return np.argsort(scores)[-n_select:]

# 方案2: 增加投毒比例或使用后门攻击
poison_rate = 0.5  # 增加到50%

# 方案3: 结合对抗扰动
def adversarial_poison(source_image, target_class, model, epsilon=0.1):
    """生成对抗投毒样本"""
    image = source_image.clone().requires_grad_(True)
    output = model(image)
    loss = nn.CrossEntropyLoss()(output, torch.tensor([target_class]))
    loss.backward()
    perturbation = epsilon * image.grad.sign()
    return torch.clamp(image + perturbation, 0, 1)
```

### 问题2：计算开销较大

**问题描述**：
模型窃取和投毒各需要多轮训练，整体实验耗时较长。

**原因分析**：
窃取阶段需要 5 个 epoch，投毒阶段需要 3 个 epoch，对于每个投毒比例都需要重复整个流程。

**解决方案**：
```python
# 方案1: 减少训练轮次
steal_model(target_model, dataset, epochs=3)  # 从5减到3
poison_model(model, dataset, target_class, epochs=2)  # 从3减到2

# 方案2: 使用数据子集
subset = torch.utils.data.Subset(dataset, range(10000))  # 使用10000个样本

# 方案3: 复用窃取模型
stolen_model = steal_model(target_model, dataset, epochs=3)
for rate in poison_rates:
    # 每次从窃取模型重新开始，避免累积误差
    model_copy = copy.deepcopy(stolen_model)
    poisoned_model = poison_model(model_copy, dataset, target_class, poison_rate=rate)
```

### 问题3：JSON 序列化类型错误

**问题描述**：
保存实验结果时，PyTorch 的 float32 类型无法直接 JSON 序列化。

**解决方案**：
```python
# 显式转换为 Python float
save_results = {
    'test_accuracy': float(test_acc),
    'stealing_accuracy': float(stealing_acc),
}
```

---

## 7. 总结

### 7.1 实验成果

1. 成功实现了基于查询的模型窃取攻击，窃取准确率达到 98.71%
2. 验证了窃取+投毒两阶段攻击的可行性
3. 分析了投毒比例对模型性能和一致性的影响
4. 发现随机投毒对 MNIST 模型的影响有限，需要更精准的投毒策略

### 7.2 攻击效果评估

- **模型窃取阶段**：非常成功，替代模型与目标模型高度一致
- **投毒阶段**：效果有限，随机标签翻转不足以显著改变模型行为
- **组合攻击**：两阶段攻击的组合为进一步的对抗攻击提供了基础

### 7.3 防御建议

1. **查询限制**：限制单个用户的查询频率和总量
2. **输出扰动**：对模型输出添加噪声或舍入，降低窃取精度
3. **模型水印**：在模型中嵌入水印，用于验证模型所有权
4. **异常检测**：检测查询模式异常的用户（如大量随机输入）
5. **API 设计**：仅返回 Top-1 标签而非完整概率分布

### 7.4 未来工作

1. 研究基于 KL 散度或 logit 的更精确窃取方法
2. 探索在更复杂数据集（如 CIFAR-10）上的窃取效果
3. 研究模型窃取与对抗迁移性的关系
4. 设计更有效的模型水印和防盗版技术

---

## 8. 参考文献

1. Tramer, F., Zhang, F., Juels, A., Reiter, M. K., & Ristenpart, T. (2016). Stealing machine learning models via prediction APIs. *Proceedings of the 25th USENIX Security Symposium*, 601-618.

2. Papernot, N., McDaniel, P., Goodfellow, I., Jha, S., Celik, Z. B., & Swami, A. (2017). Practical black-box attacks against machine learning. *Proceedings of the 2017 ACM on Asia Conference on Computer and Communications Security*, 506-519.

3. Orekondy, T., Schiele, B., & Fritz, M. (2019). Knockoff nets: Stealing functionality of black-box models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 4954-4963.

4. Krishna, K., Tomar, G. S., Parikh, A. P., Papernot, N., & Iyyer, M. (2019). Thieves on Sesame Street: Model extraction of BERT-based APIs. *Proceedings of the International Conference on Learning Representations (ICLR)*.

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
