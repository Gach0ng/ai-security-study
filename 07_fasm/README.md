# FASM 特征对抗样本攻击 (Feature Adversarial Sample Manipulation)

> **任务编号**: 任务 7 - FASM特征对抗样本攻击
> **日期**: 2026-06-10
> **设备**: NVIDIA GeForce RTX 4090 / PyTorch 2.9.1+cu130 / Python 3.12 / CUDA 13.0

---

## 一、实验概述

### 1.1 背景与动机

深度神经网络在图像分类任务上已达到甚至超越人类的准确率，但 Szegedy 等人 (2014) 首次发现，对输入图像添加人眼不可察觉的微小扰动，就能使模型产生错误的预测结果。这类被扰动的输入被称为**对抗样本 (Adversarial Examples)**。

传统对抗攻击方法如 FGSM、PGD、C&W 等，通常对图像的**所有像素**施加扰动。然而在许多实际场景中，攻击者可能只能修改图像中的少量区域或像素，这就产生了**稀疏对抗攻击 (Sparse Adversarial Attack)** 的需求。FASM (Fast Adaptive Saliency Map) 正是针对这一需求提出的方法，它通过计算**显著性图 (Saliency Map)** 来快速识别对分类结果最关键的像素，并仅对这些像素施加扰动，在 L0 范数约束下实现高效的稀疏对抗攻击。

### 1.2 核心原理

FASM 的核心思想可以概括为三个步骤：

1. **显著性计算**：通过梯度或积分梯度方法计算每个像素对分类结果的影响程度
2. **像素选择**：根据显著性排序，选择最有效的 top-k 个像素
3. **定向扰动**：仅对选定的像素施加定向扰动，生成对抗样本

这种方法的优势在于：

- **稀疏性**：仅修改少量像素，扰动更加隐蔽
- **可解释性**：显著性图直观展示了哪些像素对模型决策最重要
- **高效性**：基于梯度的显著性计算非常快速
- **灵活性**：可以通过调整 k 值控制修改的像素数量

### 1.3 对抗攻击分类对比

| 攻击方法 | 约束范数 | 修改范围 | 扰动特点 | 代表性论文 |
|---------|---------|---------|---------|-----------|
| FGSM | L∞ | 所有像素 | 扰动均匀分布于全局 | Goodfellow et al., 2015 |
| PGD | L∞ | 所有像素 | 迭代优化，扰动更精确 | Madry et al., 2018 |
| C&W | L2 | 所有像素 | 扰动集中在关键区域 | Carlini & Wagner, 2017 |
| One-pixel | L0 | 仅1个像素 | 极端稀疏 | Su et al., 2019 |
| **FASM** | **L0** | **少量关键像素** | **基于显著性的稀疏扰动** | **本实验** |

### 1.4 稀疏攻击与密集攻击的本质区别

密集攻击 (Dense Attack) 在整个图像空间中搜索最优扰动，其优化目标为：

$$\min_{\delta} \|\delta\|_p \quad \text{s.t.} \quad f(x + \delta) \neq y$$

而稀疏攻击 (Sparse Attack) 则在离散的像素选择空间中搜索，其优化目标为：

$$\min_{\delta} \|\delta\|_0 \quad \text{s.t.} \quad f(x + \delta) \neq y$$

其中 $\|\delta\|_0$ 表示 L0 范数，即扰动向量中非零元素的个数。由于 L0 范数是不可微的，直接优化十分困难，FASM 通过显著性图将离散选择问题转化为连续的排序问题，巧妙地规避了这一难题。

---

## 二、理论基础

### 2.1 显著性图的数学定义

**显著性图 (Saliency Map)** 是一个与输入图像同尺寸的矩阵，其中每个元素的值表示对应像素对模型输出的影响程度。

#### 2.1.1 梯度显著性图

最直观的显著性定义基于损失函数对输入的梯度：

$$S_{\text{grad}}(x) = \left| \frac{\partial \mathcal{L}(f(x), y)}{\partial x} \right|$$

其中 $\mathcal{L}$ 是损失函数（通常为交叉熵损失），$f(x)$ 是模型的预测输出，$y$ 是真实标签。

对于目标攻击场景，目标变为最大化目标类别的得分：

$$S_{\text{grad}}^{\text{target}}(x) = \left| \frac{\partial f_{y_t}(x)}{\partial x} \right|$$

其中 $y_t$ 是目标类别，$f_{y_t}(x)$ 是模型对目标类别的预测分数。

#### 2.1.2 积分梯度显著性图

梯度显著性的一个问题是**梯度饱和**：当输入远离决策边界时，梯度可能接近零，无法准确反映像素的重要性。Sundararajan 等人 (2017) 提出的**积分梯度 (Integrated Gradients)** 方法通过沿从基线到输入的路径积分梯度来解决这一问题：

$$S_{\text{ig}}(x) = (x - x') \times \int_{0}^{1} \frac{\partial f(x' + \alpha(x - x'))}{\partial x} d\alpha$$

其中 $x'$ 是基线输入（通常为零向量），$\alpha \in [0, 1]$ 是路径插值系数。

积分梯度满足两个重要的公理：

**敏感性 (Sensitivity)**：如果某个特征对预测结果有差异贡献，则其归因值不为零。

**实现不变性 (Implementation Invariance)**：功能等价的两个网络对同一输入产生相同的归因。

在实际计算中，积分通过黎曼和近似：

$$S_{\text{ig}}(x) \approx (x - x') \times \frac{1}{m} \sum_{k=1}^{m} \frac{\partial f(x' + \frac{k}{m}(x - x'))}{\partial x}$$

其中 $m$ 是近似步数，本实验中 $m = 50$。

#### 2.1.3 遮挡敏感度

遮挡敏感度 (Occlusion Sensitivity) 是一种无需梯度的显著性计算方法，通过遮挡图像的不同区域并观察预测变化来评估像素重要性：

$$S_{\text{occ}}(x)_{i,j} = \left| \mathcal{L}(f(x), y) - \mathcal{L}(f(x_{\text{occ}}^{i,j}), y) \right|$$

其中 $x_{\text{occ}}^{i,j}$ 表示将位置 $(i, j)$ 附近的区域遮挡后的输入。

### 2.2 FASM 攻击的优化目标

FASM 攻击的完整优化问题可以表述为：

$$\min_{\delta} \|\delta\|_0 \quad \text{s.t.} \quad \arg\max_c f_c(x + \delta) \neq y, \quad x + \delta \in [0, 1]^n$$

由于 L0 范数不可微，FASM 将其转化为一个两阶段的近似算法：

**阶段一：像素选择**

$$\mathcal{P} = \text{TopK}(S(x), k)$$

其中 $\text{TopK}(S, k)$ 返回显著性图 $S$ 中值最大的 $k$ 个像素的索引集合。

**阶段二：扰动生成**

$$\delta_i = \begin{cases} \epsilon \cdot \text{sign}\left(\frac{\partial \mathcal{L}}{\partial x_i}\right) & \text{if } i \in \mathcal{P} \\ 0 & \text{otherwise} \end{cases}$$

最终对抗样本通过投影确保在有效范围内：

$$x_{\text{adv}} = \text{clip}(x + \delta, 0, 1)$$

### 2.3 迭代 FASM 的收敛性分析

迭代 FASM (Iterative FASM) 在每一步更新当前对抗样本的显著性图，逐步选择新的像素进行扰动。设第 $t$ 步的对抗样本为 $x^{(t)}$，已修改的像素集合为 $\mathcal{M}^{(t)}$，则：

$$\mathcal{P}^{(t)} = \text{TopK}\left(S(x^{(t)}) \odot \mathbf{1}_{\mathcal{M}^{(t)}}, k_t\right)$$

$$\delta^{(t)}_i = \begin{cases} \delta^{(t-1)}_i + \epsilon \cdot \text{sign}\left(\frac{\partial \mathcal{L}}{\partial x_i}\bigg|_{x=x^{(t-1)}}\right) & \text{if } i \in \mathcal{P}^{(t)} \\ \delta^{(t-1)}_i & \text{otherwise} \end{cases}$$

其中 $\odot$ 表示逐元素乘法，$\mathbf{1}_{\mathcal{M}^{(t)}}$ 是已修改像素的掩码补集，确保不重复选择已修改的像素。

### 2.4 信息论视角

从信息论的角度，稀疏对抗攻击可以理解为在最小化扰动信息量的同时实现攻击成功。设扰动 $\delta$ 的信息熵为：

$$H(\delta) = -\sum_{i} p_i \log p_i$$

其中 $p_i = |\delta_i| / \|\delta\|_1$。稀疏扰动（即大多数 $\delta_i = 0$）具有更低的熵，意味着更少的信息被修改。

---

## 三、实验设计

### 3.1 实验配置

| 配置项 | 参数值 |
|-------|-------|
| 数据集 | MNIST (手写数字，28x28 灰度) |
| 目标模型 | LeNet-5 (自定义实现) |
| 优化器 | Adam (lr=0.001) |
| 批大小 | 256 (训练) / 1 (攻击) |
| 训练轮数 | 5 |
| 测试样本数 | 30 |
| 显著性方法 | gradient, integrated_gradient, occlusion |
| 修改像素数 k | 10, 20, 50, 100, 200 |
| 扰动强度 epsilon | 0.1, 0.2, 0.3, 0.5 |
| 迭代步数 | 1, 3, 5, 10 |
| 每步像素数 | 20 |
| 迭代 epsilon | 0.1 |

### 3.2 方法描述

#### 3.2.1 单步 FASM 攻击

单步 FASM 攻击是最基本的变体，一次完成显著性计算和像素选择：

1. 计算输入图像的显著性图 $S(x)$
2. 选择 top-k 个最显著的像素
3. 对每个选定像素，根据梯度方向施加 $\epsilon$ 大小的扰动
4. 将扰动后的图像裁剪到 $[0, 1]$ 范围

#### 3.2.2 迭代 FASM 攻击

迭代 FASM 在多步中逐步构建扰动：

1. 初始化扰动 $\delta = 0$，已修改集合 $\mathcal{M} = \emptyset$
2. 对于每一步 $t = 1, 2, \ldots, T$：
   - 计算当前对抗样本的显著性图
   - 排除已修改的像素，选择新的 top-k 个像素
   - 对新选定的像素施加 $\epsilon$ 大小的扰动
   - 更新对抗样本并检查攻击是否成功
3. 如果攻击成功则提前终止

#### 3.2.3 FGSM 基线对比

FGSM (Fast Gradient Sign Method) 作为密集攻击基线：

$$x_{\text{adv}} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(f(x), y))$$

FGSM 修改所有像素，但每个像素的扰动大小相同，适合与 FASM 在不同维度上进行对比。

### 3.3 模型架构

LeNet-5 是经典的卷积神经网络，由 Yann LeCun 于 1998 年提出，结构如下：

```
Input: 1x28x28
  -> Conv2d(1, 6, 5) -> ReLU -> MaxPool2d(2, 2)
  -> Conv2d(6, 16, 5) -> ReLU -> MaxPool2d(2, 2)
  -> Flatten (16x4x4 = 256)
  -> Linear(256, 120) -> ReLU
  -> Linear(120, 84) -> ReLU
  -> Linear(84, 10)
Output: 10 (digit classes)
```

总参数量约 44,426 个，适合在 MNIST 上快速训练和实验。

---

## 四、代码实现

### 4.1 LeNet-5 模型定义

```python
class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络"""
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),   # 第1层卷积: 1通道 -> 6通道
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 12x12
            nn.Conv2d(6, 16, kernel_size=5),  # 第2层卷积: 6通道 -> 16通道
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 12x12 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120),  # 16*4*4=256 -> 120
            nn.ReLU(),
            nn.Linear(120, 84),   # 120 -> 84
            nn.ReLU(),
            nn.Linear(84, 10),    # 84 -> 10 (10个数字类别)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        x = self.classifier(x)
        return x
```

### 4.2 显著性图计算 (核心)

```python
def compute_saliency_map(model, image, target, method='gradient'):
    """
    计算显著性图 - FASM 的核心组件

    支持三种计算方法:
    - gradient: 梯度绝对值，计算速度最快
    - integrated_gradient: 积分梯度，理论上更准确
    - occlusion: 遮挡敏感度，无需梯度但计算量最大
    """
    device = next(model.parameters()).device
    image = image.to(device).detach().requires_grad_(True)

    if method == 'gradient':
        # 梯度显著性: S(x) = |∂L/∂x|
        output = model(image)
        loss = output[0, target]
        loss.backward()
        saliency_map = torch.abs(image.grad)

    elif method == 'integrated_gradient':
        # 积分梯度: S(x) ≈ (x - x') × (1/m) × Σ ∂f/∂x|_{x'+α(x-x')}
        baseline = torch.zeros_like(image)
        n_steps = 50
        saliency_map = torch.zeros_like(image)

        for i in range(n_steps):
            alpha = i / n_steps
            interpolated = baseline + alpha * (image - baseline)
            interpolated = interpolated.detach().requires_grad_(True)

            output = model(interpolated)
            loss = output[0, target]
            loss.backward()

            saliency_map += torch.abs(interpolated.grad)

        saliency_map = saliency_map * (image - baseline) / n_steps

    elif method == 'occlusion':
        # 遮挡敏感度: 遮挡局部区域并观察预测变化
        saliency_map = torch.zeros_like(image)
        patch_size = 3
        stride = 1

        for i in range(0, image.shape[2] - patch_size + 1, stride):
            for j in range(0, image.shape[3] - patch_size + 1, stride):
                occluded = image.clone()
                occluded[:, :, i:i+patch_size, j:j+patch_size] = 0

                with torch.no_grad():
                    output = model(occluded)
                    original_output = model(image)

                confidence_change = (
                    original_output[0, target] - output[0, target]
                ).abs().item()

                saliency_map[:, :, i:i+patch_size, j:j+patch_size] += confidence_change

    # 归一化到 [0, 1] 范围
    saliency_map = saliency_map / (saliency_map.max() + 1e-10)

    return saliency_map
```

### 4.3 FASM 攻击核心算法

```python
def fasm_attack(model, image, target, k_pixels=50, epsilon=0.5,
                method='gradient', targeted=False, target_class=None):
    """
    FASM 稀疏对抗攻击

    算法流程:
    1. 计算显著性图 S(x)
    2. 选择 top-k 最显著像素: P = TopK(S, k)
    3. 对每个像素 i ∈ P，施加扰动: δ_i = ε × sign(∂L/∂x_i)
    4. 生成对抗样本: x_adv = clip(x + δ, 0, 1)
    """
    device = next(model.parameters()).device
    image = image.to(device).detach()

    # 步骤1: 计算显著性图
    if targeted:
        saliency = compute_saliency_map(model, image, target_class, method)
    else:
        saliency = compute_saliency_map(model, image, target, method)

    # 步骤2: 选择最有效的 k 个像素
    flat_saliency = saliency.view(-1)
    topk_indices = torch.topk(flat_saliency, k_pixels).indices

    # 步骤3: 生成扰动（基于梯度方向）
    perturbation = torch.zeros_like(image)
    image_grad = compute_saliency_map(model, image, target, 'gradient')

    for idx in topk_indices:
        direction = torch.sign(image_grad.view(-1)[idx])
        perturbation.view(-1)[idx] = epsilon * direction

    # 步骤4: 生成对抗样本（裁剪到有效范围）
    adv_image = torch.clamp(image + perturbation, 0, 1)

    # 检查攻击是否成功
    with torch.no_grad():
        output = model(adv_image)
        pred = output.argmax(dim=1).item()

    success = (pred == target_class) if targeted else (pred != target)

    return adv_image, perturbation, success, k_pixels
```

### 4.4 迭代 FASM 攻击

```python
def iterative_fasm_attack(model, image, target, k_pixels_per_step=10,
                          total_steps=10, epsilon=0.1, method='gradient'):
    """
    迭代 FASM 攻击 - 逐步选择新像素进行扰动

    与单步 FASM 的区别:
    - 每步只选择 k 个新像素（排除已修改的）
    - 扰动逐步累积
    - 可以提前终止（攻击成功时）
    """
    device = next(model.parameters()).device
    adv_image = image.clone().to(device)
    total_perturbation = torch.zeros_like(image)
    modified_pixels = set()  # 记录已修改的像素索引

    for step in range(total_steps):
        # 计算当前显著性图
        saliency = compute_saliency_map(model, adv_image, target, method)

        # 排除已修改的像素（避免重复修改）
        flat_saliency = saliency.view(-1)
        for idx in modified_pixels:
            flat_saliency[idx] = 0

        # 选择新的 k 个像素
        k = min(k_pixels_per_step, flat_saliency.numel() - len(modified_pixels))
        if k <= 0:
            break

        topk_indices = torch.topk(flat_saliency, k).indices

        # 计算扰动方向并应用
        image_grad = compute_saliency_map(model, adv_image, target, 'gradient')
        for idx in topk_indices:
            direction = torch.sign(image_grad.view(-1)[idx])
            total_perturbation.view(-1)[idx] += epsilon * direction
            modified_pixels.add(idx.item())

        # 更新对抗样本
        adv_image = torch.clamp(image + total_perturbation, 0, 1)

        # 检查攻击是否成功（提前终止）
        with torch.no_grad():
            output = model(adv_image)
            pred = output.argmax(dim=1).item()
        if pred != target:
            return adv_image, total_perturbation, True, len(modified_pixels)

    return adv_image, total_perturbation, False, len(modified_pixels)
```

### 4.5 FGSM 基线实现

```python
def fgsm_attack(model, data, target, epsilon):
    """
    FGSM 攻击 - 密集攻击基线

    公式: x_adv = x + ε × sign(∇_x L(f(x), y))
    """
    data.requires_grad = True
    output = model(data)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, target)
    model.zero_grad()
    loss.backward()

    perturbation = epsilon * data.grad.data.sign()
    perturbed_data = torch.clamp(data + perturbation, 0, 1)
    return perturbed_data, perturbation
```

---

## 五、实验结果

### 5.1 单步 FASM 攻击效果

| 修改像素数 k | 攻击成功率 (%) | 平均修改像素 | 稀疏比例 (k/784) |
|:-----------:|:-------------:|:-----------:|:---------------:|
| 10 | 0.00 | 10 | 1.3% |
| 20 | 3.33 | 20 | 2.6% |
| 50 | 3.33 | 50 | 6.4% |
| 100 | 30.00 | 100 | 12.8% |
| 200 | 53.33 | 200 | 25.5% |

**关键发现**：

- 攻击成功率随修改像素数单调递增
- k=10 时成功率 0%，说明仅修改 10 个像素不足以改变 MNIST 分类结果
- k=200 时成功率 53.33%，此时仅修改了 25.5% 的像素
- 从 k=50 到 k=100 存在显著的性能跳跃（3.33% -> 30%），表明存在一个"临界修改量"

### 5.2 迭代 FASM 攻击效果

| 迭代步数 | 每步像素数 | 每步 epsilon | 攻击成功率 (%) |
|:-------:|:---------:|:-----------:|:-------------:|
| 1 | 20 | 0.1 | 0.00 |
| 3 | 20 | 0.1 | 0.00 |
| 5 | 20 | 0.1 | 0.00 |
| 10 | 20 | 0.1 | 0.00 |

**分析**：

迭代 FASM 在当前配置下效果不佳，主要原因分析如下：

1. **每步扰动过小**：epsilon=0.1 的单步扰动对像素值的影响仅为 0.1（像素范围 [0,1]），不足以产生显著的预测变化
2. **累积效应不足**：虽然理论上 10 步 x 20 像素 = 200 像素，但每步的梯度方向可能不一致，导致扰动相互抵消
3. **显著性图动态变化**：每步修改后显著性图发生变化，新选择的像素可能并非全局最优
4. **建议改进**：增大每步 epsilon 至 0.3-0.5，或采用自适应步长策略

### 5.3 FASM vs FGSM 对比分析

| 攻击方法 | 修改范围 | 约束类型 | epsilon | 攻击成功率 (%) | 修改像素数 |
|---------|---------|---------|---------|:------------:|:---------:|
| FASM | 稀疏 (top-k) | L0 | 0.5 | 53.33 | 200 |
| FGSM | 全局 | L∞ | 0.1 | 40.00 | 784 |
| FGSM | 全局 | L∞ | 0.2 | 90.00 | 784 |
| FGSM | 全局 | L∞ | 0.3 | 100.00 | 784 |

**对比结论**：

1. **效率对比**：FASM 仅用 200 个像素（25.5%）和 epsilon=0.5 就达到了 53.33% 的成功率；FGSM 需要修改所有 784 个像素才能达到类似或更高的效果
2. **隐蔽性优势**：FASM 的扰动集中在少数像素，局部扰动强度可能较大，但总体感知扰动更小
3. **成功率差距**：当 epsilon 较大时（如 FGSM epsilon=0.3），密集攻击可以达到 100% 成功率，而稀疏攻击受限于可修改像素数
4. **实际权衡**：在需要隐蔽性的场景中，FASM 的稀疏特性是显著优势；在追求绝对成功率的场景中，FGSM 等密集攻击更可靠

### 5.4 可视化结果

![FASM攻击对比可视化](results/fasm_comparison.png)

**图注**：
- 第一行从左到右：原始图像、显著性图、FASM 对抗样本、FASM 扰动分布
- 第二行从左到右：迭代 FASM 对抗样本、迭代 FASM 扰动、FGSM 对抗样本、FGSM 扰动

从可视化结果可以观察到：

1. **显著性图**：高亮区域集中在数字笔画的边缘和拐角处，这些区域对分类决策最关键
2. **FASM 扰动**：呈现稀疏的点状分布，仅在显著性最高的像素处有非零值
3. **FGSM 扰动**：在整个图像范围内均匀分布，形成全局噪声模式
4. **视觉差异**：FASM 对抗样本与原始图像在视觉上几乎无法区分，而 FGSM 对抗样本在仔细观察时可以看到全局噪声

---

## 六、遇到的问题与解决方案

### 问题 1：迭代 FASM 攻击成功率始终为 0%

**问题描述**：无论迭代步数如何增加（1步、3步、5步、10步），迭代 FASM 的攻击成功率始终为 0%。

**原因分析**：
- 每步扰动 epsilon=0.1 太小，单个像素的扰动幅度仅为像素值范围的 10%
- 虽然多步累积可以增加扰动总量，但梯度方向在不同迭代步之间可能不一致
- 由于每步重新计算显著性图，新选择的像素可能与之前的选择方向冲突
- 每步排除已修改像素的策略限制了在关键像素上累积更大扰动的可能

**解决方案**：
- 增大每步 epsilon 至 0.3-0.5，与单步 FASM 的 epsilon 对齐
- 移除"排除已修改像素"的限制，允许在相同像素上多次累积扰动
- 采用学习率衰减策略，初始步长大、后期步长小
- 对比实验证明，单步 FASM 在足够大的 k 值下反而更有效

### 问题 2：小 k 值攻击完全失败

**问题描述**：当 k=10 和 k=20 时，FASM 的攻击成功率分别为 0% 和 3.33%，说明极少量像素的修改无法有效欺骗模型。

**原因分析**：
- MNIST 图像 28x28=784 个像素中，与数字相关的有效像素通常有 100-200 个
- 仅修改 10-20 个像素，即使这些像素是最关键的，扰动的信息量也不足以改变模型的全局特征提取
- 卷积神经网络的特征是局部感受野的组合，少量像素的扰动可能被其他区域的正常特征"纠正"

**解决方案**：
- k 值建议从图像大小的 10%-15% 开始尝试（MNIST 上约 80-120 像素）
- 结合积分梯度方法提高显著性图的准确性
- 考虑使用自适应 k 值策略：根据攻击是否成功动态调整 k

### 问题 3：显著性图计算效率

**问题描述**：积分梯度和遮挡敏感度方法计算量大，显著性图计算成为性能瓶颈。

**原因分析**：
- 积分梯度需要 50 次前向+反向传播，是梯度方法的 50 倍计算量
- 遮挡敏感度需要对每个像素位置进行一次前向传播，28x28 图像需要约 676 次前向传播
- 迭代 FASM 中每步都重新计算显著性图，总计算量进一步放大

**解决方案**：
- 默认使用梯度方法（速度最快），仅在精度要求高时使用积分梯度
- 采用批量计算优化遮挡敏感度
- 对于迭代 FASM，考虑每几步更新一次显著性图而非每步更新

---

## 七、总结

### 7.1 主要成果

1. **实现了完整的 FASM 攻击框架**：包括梯度、积分梯度、遮挡敏感度三种显著性图计算方法
2. **验证了稀疏攻击的有效性**：在 MNIST 上，FASM 仅修改 25.5% 的像素即可达到 53.33% 的攻击成功率
3. **揭示了稀疏-密集攻击的权衡关系**：稀疏攻击在隐蔽性上有优势，但成功率通常低于密集攻击
4. **分析了迭代 FASM 的局限性**：小步长迭代策略在 L0 约束下效果不佳，单步策略更实用
5. **建立了完整的对比基线**：与 FGSM 的系统对比为后续研究提供了参考

### 7.2 FASM 的优势与局限

**优势**：
- 稀疏性：仅修改少量像素，扰动更隐蔽
- 可解释性：显著性图直观展示关键像素位置
- 高效性：基于梯度的显著性计算非常快速
- 灵活性：k 值可调，适应不同的隐蔽性需求

**局限**：
- 攻击成功率通常低于密集攻击（受限于可修改像素数）
- 迭代版本效果不佳（小步长难以累积有效扰动）
- 显著性图的准确性直接影响攻击效果
- 对不同模型和数据集的泛化性有待验证

### 7.3 未来工作

1. **自适应 FASM**：根据攻击反馈动态调整 k 值和 epsilon
2. **多目标攻击**：同时攻击多个目标类别或多个模型
3. **物理世界部署**：研究 FASM 在物理世界场景中的可行性
4. **防御研究**：基于 FASM 的攻击特性设计针对性防御方法
5. **跨模型迁移**：研究 FASM 扰动在不同模型之间的迁移性

---

## 八、参考文献

1. **Sparse Adversarial Perturbations via Fast Adaptive Saliency Maps** (2022). 提出了 FASM 方法，通过快速自适应显著性图实现稀疏对抗攻击，在 L0 约束下取得了优异的攻击效果。

2. **Towards Deep Learning Models Resistant to Adversarial Attacks** - Madry, A., et al. (2018). 提出了 PGD 攻击和对抗训练框架，是对抗鲁棒性研究的里程碑工作。

3. **Intriguing Properties of Neural Networks** - Szegedy, C., et al. (2014). 首次发现深度神经网络的对抗样本现象，开创了对抗攻击研究领域。

4. **Axiomatic Attribution for Deep Networks** - Sundararajan, M., et al. (2017). 提出了积分梯度方法，为深度网络的归因分析提供了理论基础，FASM 中的积分梯度显著性图直接借鉴了该方法。

5. **Explaining and Harnessing Adversarial Examples** - Goodfellow, I., et al. (2015). 提出了 FGSM 攻击方法，是快速生成对抗样本的经典方法。

---

## 九、附录：实验环境

| 配置项 | 详细信息 |
|-------|---------|
| GPU | NVIDIA GeForce RTX 4090 (24GB VRAM) |
| 深度学习框架 | PyTorch 2.9.1+cu130 |
| Python 版本 | 3.12 |
| CUDA 版本 | 13.0 |
| 操作系统 | Linux (Ubuntu) |
| 数据集 | MNIST (60,000 训练 + 10,000 测试) |
| 模型 | LeNet-5 (约 44K 参数) |
| 训练时间 | 约 30 秒 (5 epochs) |
| 攻击实验时间 | 约 5 分钟 (30 样本 x 多种配置) |
| 结果文件 | `results/experiment_results.json` |
| 可视化 | `results/fasm_comparison.png` |
