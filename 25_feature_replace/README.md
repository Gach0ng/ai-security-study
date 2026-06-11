# 任务25：特征替换攻击复现

## 1. 实验概述

### 1.1 背景

传统的对抗攻击方法（如 FGSM、PGD 等）通常在**原始输入空间**中直接对样本施加扰动。然而，在某些场景下，原始输入空间的约束可能限制攻击的有效性，例如离散数据（文本、图结构等）无法直接计算梯度。

**特征替换攻击**（Feature Replacement Attack）是一种在**特征空间**中进行攻击的方法。其核心思想是：不在原始像素空间中寻找对抗样本，而是先将样本映射到模型的中间特征空间，然后在特征空间中进行攻击优化，最后将优化后的特征映射回原始空间。

本实验同时实现了**离散 FGSM 攻击**（Discrete FGSM Attack）作为对比，展示了在连续松弛假设下，FGSM 攻击在特征替换场景中的有效性差异。

### 1.2 攻击原理

特征替换攻击的基本流程：

1. **特征提取**：使用目标模型的中间层提取源样本和目标样本的特征表示
2. **特征空间优化**：在特征空间中优化投毒样本，使其特征接近目标样本的特征
3. **约束投影**：将优化结果投影到原始空间的约束范围内
4. **生成投毒样本**：获得在特征空间中接近目标类别但视觉上与源样本相似的投毒样本

离散 FGSM 攻击的流程：

1. **前向传播**：计算模型对输入的预测和损失
2. **反向传播**：计算损失对输入的梯度
3. **符号扰动**：沿梯度符号方向施加扰动
4. **裁剪输出**：将结果裁剪到有效范围内

### 1.3 攻击分类

| 分类维度 | 类型 | 描述 |
|---------|------|------|
| 攻击空间 | 原始空间攻击 | 直接在像素空间中进行扰动 |
| 攻击空间 | 特征空间攻击 | 在模型的中间特征空间中进行扰动 |
| 优化方式 | 单步攻击 | 一步完成扰动计算（如 FGSM） |
| 优化方式 | 迭代攻击 | 多步迭代优化（如 PGD） |
| 数据类型 | 连续空间 | 适用于连续数据（如图像） |
| 数据类型 | 离散空间 | 适用于离散数据（如文本） |

---

## 2. 理论基础

### 2.1 特征空间的形式化定义

给定模型 $f: \mathcal{X} \rightarrow \mathcal{Y}$，其特征提取部分为 $\phi: \mathcal{X} \rightarrow \mathcal{F}$，分类部分为 $h: \mathcal{F} \rightarrow \mathcal{Y}$，则：

$$f(x) = h(\phi(x))$$

其中 $\phi(x) \in \mathbb{R}^d$ 是样本 $x$ 在特征空间中的表示，$d$ 是特征维度。

### 2.2 特征替换攻击的优化目标

特征替换攻击的目标是找到一个投毒样本 $x_p$，使其在特征空间中接近目标样本 $x_t$，同时在原始空间中与源样本 $x_s$ 保持视觉相似性：

$$\min_{x_p} \mathcal{L}_{feat}(x_p, x_t) + \lambda \cdot \mathcal{L}_{cls}(x_p, y_{target})$$

$$\text{s.t.} \quad \|x_p - x_s\|_\infty \leq \epsilon$$

其中：

$$\mathcal{L}_{feat}(x_p, x_t) = \|\phi(x_p) - \phi(x_t)\|_2$$

是特征空间的 L2 距离损失，衡量投毒样本与目标样本在特征空间中的接近程度。

$$\mathcal{L}_{cls}(x_p, y_{target}) = -\sum_{c=1}^{C} \mathbb{1}[c = y_{target}] \log(f(x_p)_c)$$

是分类损失，确保投毒样本被模型分类为目标类别。

$\lambda$ 是平衡两个损失的权重系数，$\epsilon$ 是扰动预算。

### 2.3 离散 FGSM 的数学推导

FGSM（Fast Gradient Sign Method）通过对损失函数求一阶泰勒展开来生成对抗样本：

$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(f(x), y))$$

对于离散空间，使用连续松弛（Continuous Relaxation）：

$$\tilde{x} = \text{softmax}(z / T) \quad \text{(Gumbel-Softmax)}$$

其中 $z$ 是连续的 logits，$T$ 是温度参数。梯度通过 straight-through estimator 传递：

$$\frac{\partial \mathcal{L}}{\partial z} \approx \frac{\partial \mathcal{L}}{\partial x} \cdot \frac{\partial x}{\partial z}$$

在本实验中，离散 FGSM 直接在连续像素空间上计算梯度，然后施加符号扰动：

$$\delta = \epsilon \cdot \text{sign}\left(\nabla_x \mathcal{L}(f(x), y)\right)$$

$$x_{adv} = \text{clamp}(x + \delta, 0, 1)$$

### 2.4 特征空间攻击的投影操作

为了保证投毒样本在原始空间中的有效性，需要将优化结果投影到约束范围内：

$$x_p^{(t+1)} = \text{clamp}\left(x_s + \text{clamp}(x_p^{(t)} - x_s, -\epsilon, \epsilon), 0, 1\right)$$

这个投影操作确保：
1. 投毒样本与源样本的差异不超过 $\epsilon$
2. 像素值在有效范围 $[0, 1]$ 内

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 数据集 | MNIST |
| 图像大小 | 28 x 28 x 1 |
| 模型 | LeNet-5 (含特征提取接口) |
| 目标类别 | 7 |
| 扰动预算 epsilon | 0.1, 0.2, 0.3 |
| 特征替换优化步数 | 50 |
| 特征替换学习率 | 0.01 |
| 测试样本数 | 20 |
| 批次大小 | 256 |
| 设备 | CUDA (RTX 4090) |

### 3.2 模型结构（含特征提取接口）

```python
class LeNet5(nn.Module):
    def __init__(self):
        # ... 卷积层和全连接层定义 ...
        pass

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return self.classifier(x)

    def get_features(self, x):
        """提取中间特征（用于特征替换攻击）"""
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return x  # 返回分类器之前的特征
```

### 3.3 两种攻击方法的对比

| 特性 | 特征替换攻击 | 离散 FGSM |
|------|-------------|-----------|
| 攻击空间 | 特征空间 | 原始空间 |
| 优化方式 | 迭代优化 (50步) | 单步 |
| 计算开销 | 高 | 低 |
| 目标 | 同时优化特征距离和分类 | 仅优化分类 |
| 适用场景 | 需要特征层面的攻击 | 快速对抗样本生成 |

---

## 4. 代码实现

### 4.1 特征替换攻击

```python
def feature_replace_attack(model, source_image, target_image, target_class,
                           epsilon=0.1, steps=100, lr=0.01, device='cuda'):
    """
    特征替换攻击

    在特征空间中优化投毒样本，使其特征接近目标样本，
    同时保持与源样本的视觉相似性。

    优化目标：
        min L_feat + 0.1 * L_cls
        s.t. ||x_p - x_s||_inf <= epsilon

    其中：
        L_feat = ||phi(x_p) - phi(x_t)||_2  (特征距离)
        L_cls = CE(f(x_p), y_target)         (分类损失)

    参数:
        model: 目标模型（需要 get_features 方法）
        source_image: 源图像 (1, 1, 28, 28)
        target_image: 目标图像 (1, 1, 28, 28)
        target_class: 目标类别
        epsilon: 扰动预算
        steps: 优化步数
        lr: 学习率
        device: 计算设备

    返回:
        poison_image: 投毒样本
        success: 是否成功使模型预测为目标类别
    """
    source_image = source_image.to(device)
    target_image = target_image.to(device)

    # 提取目标样本的特征（不需要梯度）
    with torch.no_grad():
        source_features = model.get_features(source_image)
        target_features = model.get_features(target_image)

    # 初始化投毒样本为源样本的副本
    poison_image = source_image.clone().requires_grad_(True)

    optimizer = optim.Adam([poison_image], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        # 提取投毒样本的特征
        poison_features = model.get_features(poison_image)

        # 特征空间损失：使投毒样本的特征接近目标样本
        feature_loss = torch.norm(poison_features - target_features, p=2)

        # 分类损失：使模型将投毒样本预测为目标类别
        output = model(poison_image)
        target = torch.tensor([target_class], dtype=torch.long).to(device)
        class_loss = criterion(output, target)

        # 总损失：特征距离 + 分类目标
        loss = feature_loss + 0.1 * class_loss

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到约束范围：确保与源样本的差异不超过 epsilon
        with torch.no_grad():
            perturbation = torch.clamp(poison_image - source_image, -epsilon, epsilon)
            poison_image.data = torch.clamp(source_image + perturbation, 0, 1)

        # 检查攻击是否成功
        with torch.no_grad():
            pred = output.argmax(1).item()
            success = (pred == target_class)

    return poison_image.detach(), success
```

### 4.2 离散 FGSM 攻击

```python
def discrete_fgsm_attack(model, image, target, epsilon=0.1, device='cuda'):
    """
    离散 FGSM 攻击

    在原始像素空间中使用 FGSM 方法生成对抗样本。
    公式：x_adv = clamp(x + epsilon * sign(grad_x L), 0, 1)

    参数:
        model: 目标模型
        image: 原始图像 (1, 1, 28, 28)
        target: 目标标签
        epsilon: 扰动预算
        device: 计算设备

    返回:
        adv_image: 对抗图像
        perturbation: 施加的扰动
    """
    image = image.to(device).requires_grad_(True)
    target = target.to(device)

    # 前向传播
    output = model(image)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)

    # 反向传播：计算梯度
    model.zero_grad()
    loss.backward()

    # FGSM：沿梯度符号方向施加扰动
    perturbation = epsilon * image.grad.data.sign()
    adv_image = torch.clamp(image + perturbation, 0, 1)

    return adv_image.detach(), perturbation.detach()
```

### 4.3 投毒数据集

```python
class PoisonedDataset(Dataset):
    """投毒数据集

    将选中的投毒样本的标签翻转为目标类别，
    其余样本保持原始标签不变。
    """
    def __init__(self, dataset, poison_indices, target_class):
        self.dataset = dataset
        self.poison_indices = set(poison_indices.tolist())
        self.target_class = target_class

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if idx in self.poison_indices:
            label = self.target_class
        return image, torch.tensor(label, dtype=torch.long)
```

### 4.4 主实验流程

```python
def run_experiment():
    """运行完整的特征替换 + 离散 FGSM 实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 步骤1: 加载 MNIST 数据集
    train_dataset = torchvision.datasets.MNIST(...)
    test_dataset = torchvision.datasets.MNIST(...)

    # 步骤2: 训练模型
    model = LeNet5().to(device)
    train_model(model, train_loader, epochs=5, device=device)

    # 步骤3: 测试特征替换攻击
    target_class = 7
    epsilon_values = [0.1, 0.2, 0.3]

    for eps in epsilon_values:
        success_count = 0
        for i in range(20):
            source_image = train_dataset[i][0].unsqueeze(0)
            target_image = train_dataset[i+100][0].unsqueeze(0)

            poison_image, success = feature_replace_attack(
                model, source_image, target_image, target_class,
                epsilon=eps, steps=50, lr=0.01, device=device
            )
            if success:
                success_count += 1

        success_rate = 100. * success_count / 20
        print(f"epsilon={eps}: 特征替换成功率={success_rate:.2f}%")

    # 步骤4: 测试离散 FGSM
    for eps in epsilon_values:
        success_count = 0
        for i in range(20):
            image = train_dataset[i][0].unsqueeze(0)
            label = torch.tensor([train_dataset[i][1]])

            adv_image, _ = discrete_fgsm_attack(
                model, image, label, epsilon=eps, device=device
            )

            with torch.no_grad():
                pred = model(adv_image).argmax(1).item()
                if pred != label.item():
                    success_count += 1

        success_rate = 100. * success_count / 20
        print(f"epsilon={eps}: 离散FGSM成功率={success_rate:.2f}%")
```

---

## 5. 实验结果

### 5.1 特征替换攻击效果

| epsilon | 攻击成功率 | 说明 |
|---------|-----------|------|
| 0.1 | 5.00% | 低成功率 |
| 0.2 | 5.00% | 低成功率 |
| 0.3 | 5.00% | 低成功率 |

特征替换攻击在所有 epsilon 值下的成功率均为 **5%**，效果非常有限。

### 5.2 离散 FGSM 攻击效果

| epsilon | 攻击成功率 | 说明 |
|---------|-----------|------|
| 0.1 | 20.00% | 中等成功率 |
| 0.2 | 75.00% | 高成功率 |
| 0.3 | 100.00% | 完全成功 |

离散 FGSM 攻击的成功率随 epsilon 增大而快速提升，在 epsilon=0.3 时达到 **100%** 成功率。

### 5.3 两种攻击方法的对比

| epsilon | 特征替换成功率 | 离散 FGSM 成功率 | 差距 |
|---------|-------------|----------------|------|
| 0.1 | 5.00% | 20.00% | 15.00% |
| 0.2 | 5.00% | 75.00% | 70.00% |
| 0.3 | 5.00% | 100.00% | 95.00% |

### 5.4 关键发现

1. **离散 FGSM 远优于特征替换攻击**：在所有 epsilon 值下，FGSM 的成功率都显著高于特征替换
2. **特征替换攻击效果有限且不随 epsilon 增大**：即使 epsilon 从 0.1 增加到 0.3，成功率始终保持在 5%
3. **离散 FGSM 具有良好的 scaling 特性**：成功率随 epsilon 增大而快速提升
4. **特征空间与原始空间的映射关系复杂**：特征替换攻击的优化过程容易陷入局部最优

### 5.5 结果分析

特征替换攻击效果差的原因：

1. **优化目标冲突**：特征距离损失和分类损失之间存在矛盾，使优化过程不稳定
2. **投影操作限制**：epsilon 约束限制了投毒样本在原始空间中的变化范围，而特征空间的变化可能需要更大的原始空间扰动
3. **特征空间的非线性映射**：从特征空间到原始空间的逆映射是高度非线性的，简单的梯度优化难以找到有效解

离散 FGSM 效果好的原因：

1. **直接在原始空间优化**：避免了特征空间与原始空间之间的映射问题
2. **梯度信息充分利用**：FGSM 直接利用损失函数对输入的梯度，提供了最有效的扰动方向
3. **单步计算高效**：不需要迭代优化，计算开销小

### 5.6 可视化结果

![特征替换+离散FGSM攻击可视化](results/feature_replace_visualization.png)

左图展示了两种攻击方法的成功率随 epsilon 的变化趋势，右图展示了特征替换攻击生成的投毒样本示例。

---

## 6. 遇到的问题与解决方案

### 问题1：特征替换攻击效果极差

**问题描述**：
特征替换攻击在所有 epsilon 值下的成功率均为 5%，几乎等于随机猜测。

**原因分析**：
1. **损失权重不平衡**：特征距离损失的量级可能远大于分类损失，导致优化过程主要被特征距离主导，忽略了分类目标
2. **优化步数不足**：50 步的优化可能不足以使投毒样本收敛到满足两个目标的解
3. **epsilon 约束过强**：在 epsilon=0.3 的约束下，投毒样本的变化范围有限，可能不足以同时满足特征接近和分类目标
4. **学习率设置不当**：固定学习率可能不适合该优化问题

**解决方案**：
```python
# 方案1: 调整损失权重
loss = feature_loss + 0.5 * class_loss  # 增加分类损失权重

# 方案2: 使用自适应学习率
optimizer = optim.Adam([poison_image], lr=0.001)  # 降低学习率

# 方案3: 增加优化步数
steps = 200  # 从50增加到200

# 方案4: 使用更精细的投影策略
# 渐进式增大 epsilon
for eps_schedule in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
    # 在每个 epsilon 下优化
    pass

# 方案5: 分阶段优化
# 先优化特征距离，再优化分类目标
for step in range(steps // 2):
    loss = feature_loss  # 前半段只优化特征距离
for step in range(steps // 2, steps):
    loss = class_loss    # 后半段只优化分类
```

### 问题2：离散空间的梯度计算

**问题描述**：
对于离散数据（如文本），无法直接计算梯度。

**原因分析**：
离散数据（如 one-hot 编码的文本）不满足连续性假设，梯度无意义。

**解决方案**：
```python
# 方案1: 使用 Gumbel-Softmax 进行连续松弛
def gumbel_softmax(logits, temperature=0.5):
    """Gumbel-Softmax 采样"""
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-10) + 1e-10)
    y = logits + gumbel_noise
    return torch.softmax(y / temperature, dim=-1)

# 方案2: 使用 Straight-Through Estimator
class StraightThrough(nn.Module):
    def forward(self, x):
        # 前向传播使用离散化
        discrete = torch.zeros_like(x)
        discrete.scatter_(1, x.argmax(dim=1, keepdim=True), 1)
        # 反向传播使用连续梯度
        return x + (discrete - x).detach()
```

### 问题3：特征空间维度不匹配

**问题描述**：
不同模型的特征空间维度不同，特征替换攻击的通用性受限。

**解决方案**：
```python
# 自动适配特征维度
def get_feature_dim(model, input_size=(1, 1, 28, 28)):
    """自动获取模型的特征维度"""
    dummy_input = torch.randn(*input_size)
    features = model.get_features(dummy_input)
    return features.shape[1]

# 使用特征归一化
def normalize_features(features):
    """归一化特征向量"""
    return features / (torch.norm(features, dim=1, keepdim=True) + 1e-8)
```

---

## 7. 总结

### 7.1 实验成果

1. 成功实现了特征替换攻击和离散 FGSM 攻击两种方法
2. 发现离散 FGSM 在所有设置下都显著优于特征替换攻击
3. 验证了 FGSM 攻击在 epsilon=0.3 时可达到 100% 成功率
4. 分析了特征替换攻击效果差的原因，并提出了改进方向

### 7.2 攻击效果评估

- **特征替换攻击**：成功率仅 5%，效果极差，不适合实际应用
- **离散 FGSM**：效果好，epsilon=0.3 时成功率 100%，适合快速生成对抗样本
- **结论**：在图像分类任务中，直接在原始空间进行 FGSM 攻击比在特征空间中进行替换攻击更有效

### 7.3 两种方法的适用场景

| 方法 | 适用场景 | 不适用场景 |
|------|---------|-----------|
| 特征替换 | 需要语义层面的攻击、跨模型迁移 | 需要高成功率的场景 |
| 离散 FGSM | 快速对抗样本生成、连续数据 | 离散数据、需要隐蔽性的场景 |

### 7.4 防御建议

1. **对抗训练**：使用 FGSM 对抗样本训练模型，提高鲁棒性
2. **输入变换**：对输入进行随机变换（如 JPEG 压缩、缩放），破坏对抗扰动
3. **特征监控**：监控模型中间层特征的异常变化
4. **集成防御**：使用多个模型投票，降低单个对抗样本的影响

### 7.5 未来工作

1. 研究更有效的特征空间攻击方法（如使用生成模型进行特征到像素的映射）
2. 探索在 NLP 和图数据上的特征替换攻击
3. 研究特征替换攻击与模型窃取的结合
4. 设计针对特征空间攻击的专用防御方法

---

## 8. 参考文献

1. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572*.

2. Papernot, N., McDaniel, P., Jha, S., Fredrikson, M., Celik, Z. B., & Swami, A. (2016). The limitations of deep learning in adversarial settings. *Proceedings of the 2016 IEEE European Symposium on Security and Privacy*, 372-387.

3. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. *Proceedings of the International Conference on Learning Representations (ICLR)*.

4. Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. *Proceedings of the 2017 IEEE Symposium on Security and Privacy*, 39-57.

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
| 特征维度 | 256 (16 x 4 x 4) |
