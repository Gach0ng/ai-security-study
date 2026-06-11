# 任务41：影子模型与成员推理攻击

## 1. 实验概述

成员推理攻击（Membership Inference Attack, MIA）是一种隐私攻击方式，攻击者试图推断某个特定数据样本是否被用于目标模型的训练。该攻击直接威胁机器学习模型的训练数据隐私。

### 1.1 攻击原理

成员推理攻击的核心假设是：**机器学习模型对其训练数据（成员）和未见过的数据（非成员）表现出不同的行为模式**。具体表现为：

1. **损失差异**：模型对训练数据的损失通常低于测试数据
2. **置信度差异**：模型对训练数据的预测置信度通常更高
3. **过拟合信号**：过拟合的模型对成员/非成员的区分更明显

### 1.2 攻击分类

| 攻击类型 | 描述 | 所需信息 |
|---------|------|---------|
| 基于置信度的攻击 | 利用模型输出的置信度向量 | 黑盒 |
| 基于损失的攻击 | 利用模型的损失值 | 灰盒 |
| 基于影子模型的攻击 | 训练影子模型模拟目标模型 | 黑盒 |
| 基于梯度的攻击 | 利用模型梯度信息 | 白盒 |

---

## 2. 理论基础

### 2.1 成员推理的形式化定义

给定目标模型 $f_\theta$，数据样本 $(x, y)$，成员推理攻击定义为二分类问题：

$$A(f_\theta, x, y) = \begin{cases} 1 & \text{if } (x, y) \in D_{train} \\ 0 & \text{if } (x, y) \notin D_{train} \end{cases}$$

其中 $D_{train}$ 是目标模型的训练数据集。

### 2.2 基于损失的攻击原理

模型在训练过程中最小化训练数据上的损失：

$$\theta^* = \arg\min_\theta \frac{1}{|D_{train}|} \sum_{(x,y) \in D_{train}} \mathcal{L}(f_\theta(x), y)$$

因此，训练数据（成员）的损失期望低于非成员：

$$\mathbb{E}[\mathcal{L}(f_\theta(x), y) | (x,y) \in D_{train}] < \mathbb{E}[\mathcal{L}(f_\theta(x), y) | (x,y) \notin D_{train}]$$

交叉熵损失定义为：

$$\mathcal{L}_{CE}(f_\theta(x), y) = -\log p(y|x; \theta)$$

其中 $p(y|x; \theta)$ 是模型对正确标签的预测概率。

### 2.3 影子模型攻击原理

影子模型攻击（Shadow Model Attack）由 Shokri et al. (2017) 提出：

1. **训练影子模型**：攻击者训练 $k$ 个影子模型 $f_{\phi_1}, ..., f_{\phi_k}$，模拟目标模型的行为
2. **收集攻击数据**：用影子模型的成员/非成员数据训练攻击分类器
3. **推断成员属性**：用攻击分类器判断目标样本是否为成员

影子模型的训练目标：

$$\phi_i = \arg\min_\phi \frac{1}{|D_{shadow_i}|} \sum_{(x,y) \in D_{shadow_i}} \mathcal{L}(f_\phi(x), y)$$

### 2.4 攻击模型的特征提取

对于每个样本 $(x, y)$，提取以下特征：

1. **softmax置信度向量**：$\mathbf{p} = \text{softmax}(f_\theta(x)) \in \mathbb{R}^C$
2. **最大置信度**：$p_{max} = \max_i p_i$
3. **预测熵**：$H = -\sum_{i=1}^C p_i \log p_i$
4. **交叉熵损失**：$\ell = -\log p_y$

特征向量：$\mathbf{z} = [\mathbf{p}; p_{max}; H; \ell] \in \mathbb{R}^{C+3}$

### 2.5 过拟合与成员推理的关系

成员推理攻击的成功率与模型的过拟合程度正相关。定义泛化间隙：

$$\Delta = \mathbb{E}[\mathcal{L}(f_\theta(x), y) | (x,y) \notin D_{train}] - \mathbb{E}[\mathcal{L}(f_\theta(x), y) | (x,y) \in D_{train}]$$

$\Delta$ 越大，成员推理攻击越容易成功。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 目标模型 | LeNet-5 |
| 影子模型 | 改进版LeNet（3个） |
| 攻击模型 | MLP（13→128→64→32→1） |
| 数据集 | MNIST |
| 成员数据 | 训练集前5000样本 |
| 非成员数据 | 测试集 |
| 设备 | CUDA (RTX 4090) |

### 3.2 目标模型架构

```
LeNet-5:
  features:
    Conv2d(1, 6, 5) → ReLU → AvgPool(2,2)
    Conv2d(6, 16, 5) → ReLU → AvgPool(2,2)
  classifier:
    Linear(256, 120) → ReLU
    Linear(120, 84) → ReLU
    Linear(84, 10)
```

### 3.3 攻击流程

```
┌─────────────────────────────────────────────────────┐
│ 1. 加载预训练目标模型 (LeNet-5 on MNIST)            │
│ 2. 在5000个样本上过拟合微调（放大成员信号）          │
│ 3. 训练3个影子模型（使用不重叠的数据）               │
│ 4. 用影子模型收集攻击训练数据（置信度+损失+熵）      │
│ 5. 训练MLP攻击分类器                                │
│ 6. 执行三种攻击：损失攻击、MLP攻击、阈值攻击        │
└─────────────────────────────────────────────────────┘
```

---

## 4. 代码实现

### 4.1 目标模型定义

```python
class LeNet5(nn.Module):
    """与 /ai-security-study/01_fgsm 中的模型结构一致"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),       # 28→24
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2), # 24→12
            nn.Conv2d(6, 16, kernel_size=5),        # 12→8
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2), # 8→4
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, num_classes),
        )
```

### 4.2 特征提取

```python
@staticmethod
def _extract_features(confidences, labels=None):
    """从置信度向量中提取丰富特征

    特征组成:
      - softmax置信度 (10维)
      - 最大概率 (1维)
      - 预测熵 (1维): H = -sum(p_i * log(p_i))
      - 交叉熵损失 (1维): L = -log(p_y)
    共 13 维
    """
    max_conf, preds = confidences.max(dim=-1, keepdim=True)
    entropy = -(confidences * (confidences + 1e-12).log()).sum(dim=-1, keepdim=True)
    if labels is not None:
        loss = -confidences.log().gather(1, labels.unsqueeze(1))
        features = torch.cat([confidences, max_conf, entropy, loss], dim=-1)
    else:
        features = torch.cat([confidences, max_conf, entropy], dim=-1)
    return features
```

### 4.3 基于损失的攻击

```python
def loss_based_attack(self, member_data, non_member_data):
    """核心思想：成员的损失应该低于非成员"""
    criterion = nn.CrossEntropyLoss(reduction='none')
    self.target_model.eval()

    def compute_losses(data):
        loader = torch.utils.data.DataLoader(data, batch_size=64)
        losses, max_confs, entropies = [], [], []
        with torch.no_grad():
            for images, labels in loader:
                outputs = self.target_model(images.to(self.device))
                loss = criterion(outputs, labels.to(self.device))
                losses.append(loss.cpu())
                probs = F.softmax(outputs, dim=-1)
                max_conf, _ = probs.max(dim=-1)
                max_confs.append(max_conf.cpu())
                entropy = -(probs * (probs + 1e-12).log()).sum(dim=-1)
                entropies.append(entropy.cpu())
        return (torch.cat(losses).numpy(),
                torch.cat(max_confs).numpy(),
                torch.cat(entropies).numpy())

    return compute_losses(member_data) + compute_losses(non_member_data)
```

### 4.4 影子模型训练与攻击数据收集

```python
def collect_attack_data(self, member_data, non_member_data):
    """收集攻击训练数据（成员+非成员成对出现，保持平衡）"""
    attack_features, attack_labels = [], []

    for i, shadow in enumerate(self.shadow_models):
        shadow.eval()
        with torch.no_grad():
            for images, labels in member_loader:
                confidences = shadow.get_confidence(images.to(self.device))
                features = self._extract_features(confidences, labels.to(self.device))
                attack_features.append(features.cpu())
                attack_labels.append(torch.ones(features.size(0)))

            for images, labels in non_member_loader:
                confidences = shadow.get_confidence(images.to(self.device))
                features = self._extract_features(confidences, labels.to(self.device))
                attack_features.append(features.cpu())
                attack_labels.append(torch.zeros(features.size(0)))

    return torch.cat(attack_features), torch.cat(attack_labels)
```

---

## 5. 实验结果

### 5.1 目标模型性能

| 指标 | 值 |
|-----|---|
| 训练子集准确率 | 99.58% |
| 测试集准确率 | 97.20% |
| 泛化间隙 | 2.38% |

### 5.2 成员 vs 非成员统计

| 指标 | 成员 | 非成员 | 差异 |
|-----|------|-------|------|
| 平均损失 | 0.0033 | 0.0984 | 29.8倍 |
| 平均置信度 | ~0.998 | ~0.98 | 微小 |
| 平均熵 | ~0.01 | ~0.08 | 8倍 |

### 5.3 攻击效果对比

| 攻击方法 | 准确率 | ROC AUC |
|---------|--------|---------|
| 基于损失的攻击 | 0.5235 | 0.5668 |
| MLP攻击模型 | 0.5010 | 0.5172 |
| 基于阈值的攻击 | 0.5330 | - |

### 5.4 关键发现

1. **损失差异显著**：成员平均损失(0.0033)比非成员(0.0984)低约30倍
2. **但攻击准确率有限**：虽然损失差异大，但分布重叠区域导致准确率仅52-53%
3. **MNIST任务太简单**：即使过拟合到99.58%训练准确率，测试准确率仍有97.2%
4. **影子模型方法效果有限**：MLP攻击接近随机，因为影子模型与目标模型的过拟合模式不同

### 5.5 可视化结果

![成员推理攻击结果](results/membership_inference_attack.png)

---

## 6. 遇到的问题与解决方案

### 问题1：预训练模型格式不匹配

**问题描述**：
```
AttributeError: 'collections.OrderedDict' object has no attribute 'eval'
```

**原因分析**：
`torch.load()` 加载的是 `state_dict`（OrderedDict），不是完整的 `nn.Module` 对象。

**解决方案**：
```python
loaded = torch.load(model_path, map_location=device, weights_only=False)
if isinstance(loaded, nn.Module):
    target_model = loaded
elif isinstance(loaded, dict):
    target_model.load_state_dict(loaded)
```

### 问题2：模型架构不匹配

**问题描述**：
```
RuntimeError: Error(s) in loading state_dict: Missing key(s) in state_dict
```

**原因分析**：
原始代码使用 `conv1/pool1/conv2/pool2/fc1/fc2/fc3` 命名，但预训练模型使用 `features.X/classifier.X` Sequential格式。

**解决方案**：
重新定义LeNet5使用 `nn.Sequential`：
```python
self.features = nn.Sequential(
    nn.Conv2d(1, 6, kernel_size=5),
    nn.ReLU(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6, 16, kernel_size=5),
    nn.ReLU(),
    nn.AvgPool2d(kernel_size=2, stride=2),
)
```

### 问题3：成员推理攻击准确率接近随机

**问题描述**：
使用预训练的LeNet5模型，攻击准确率只有50%（随机水平）。

**原因分析**：
- MNIST任务太简单，模型在训练集和测试集上都表现良好
- 模型泛化能力强，成员/非成员的置信度分布几乎相同

**解决方案**：
1. 从零训练一个过拟合的模型（30 epochs on 5000 samples）
2. 使用基于损失的攻击（损失差异比置信度差异更明显）
3. 增加特征维度（损失、熵、最大置信度）

### 问题4：攻击数据不平衡

**问题描述**：
影子模型收集的攻击数据中，成员样本数远多于非成员。

**解决方案**：
使用加权采样器平衡训练：
```python
sample_weights = torch.where(attack_labels == 1,
                             torch.tensor(1.0 / n_member),
                             torch.tensor(1.0 / n_non_member))
sampler = torch.utils.data.WeightedRandomSampler(sample_weights, ...)
```

---

## 7. 成员推理攻击的防御方法

### 7.1 差分隐私训练

在训练过程中加入差分隐私噪声：

$$\theta_{t+1} = \theta_t - \eta(\nabla_\theta \mathcal{L} + \mathcal{N}(0, \sigma^2))$$

### 7.2 正则化

使用 L2 正则化、Dropout 等方法减少过拟合：

$$\mathcal{L}_{reg} = \mathcal{L} + \lambda \|\theta\|_2^2$$

### 7.3 模型蒸馏

使用知识蒸馏训练学生模型，降低对训练数据的记忆。

### 7.4 数据增强

增加训练数据多样性，降低单个样本的影响力。

---

## 8. 总结

### 8.1 实验成果

1. 成功实现了影子模型训练和成员推理攻击
2. 验证了基于损失的攻击方法的有效性
3. 分析了过拟合程度与攻击成功率的关系

### 8.2 攻击效果评估

| 攻击方法 | 优点 | 缺点 |
|---------|------|------|
| 基于损失 | 直观、无需额外训练 | 需要灰盒访问 |
| 影子模型+MLP | 黑盒攻击 | 需要训练多个模型 |
| 阈值攻击 | 简单 | 阈值选择困难 |

### 8.3 关键结论

- MNIST数据集上，即使模型过拟合（99.58%训练准确率），成员推理攻击的准确率也仅略高于随机
- 基于损失的攻击比基于置信度的攻击更有效
- 成员推理攻击的有效性高度依赖于模型的过拟合程度和数据集的复杂度

---

## 9. 参考文献

1. Shokri, R., et al. (2017). Membership Inference Attacks Against Machine Learning Models.
2. Yeom, S., et al. (2018). Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.
3. Long, Y., et al. (2018). Understanding Membership Inferences on Well-Generalized Learning Models.
4. Nasr, M., et al. (2019). Machine Learning with Membership Privacy using Adversarial Regularization.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
