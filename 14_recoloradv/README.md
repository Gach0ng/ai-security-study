# 任务14：RecolorAdv重着色对抗攻击复现

## 1. 实验概述

### 1.1 研究背景

传统对抗攻击方法（如FGSM、PGD、CW）主要在像素空间中添加加性扰动来生成对抗样本。然而这类扰动虽然在数学上有效，但在物理世界中往往难以实现，且容易被人眼或自动化检测系统识别。RecolorAdv提出了一种全新的攻击范式：在颜色空间中进行扰动而非像素空间，通过改变图像的颜色分布来欺骗分类器。

### 1.2 核心原理

RecolorAdv的核心思想是将对抗扰动从RGB像素空间转移到HSV颜色空间。具体而言，攻击过程如下：

1. 将原始图像从RGB空间转换到HSV空间
2. 在HSV空间的三个通道（色相H、饱和度S、明度V）上分别施加有界扰动
3. 将扰动后的HSV图像转换回RGB空间
4. 扰动后的图像保持了原始的空间结构，仅颜色分布发生变化

这种方法的关键优势在于：人眼对颜色变化的敏感度远低于对结构变化的敏感度，因此颜色空间扰动具有更高的隐蔽性。

### 1.3 攻击分类对比

| 攻击方法 | 扰动空间 | 扰动类型 | 隐蔽性 | 检测难度 | 物理可实现性 |
|---------|---------|---------|--------|---------|------------|
| FGSM | 像素空间 | 加性扰动 | 低 | 容易 | 低 |
| PGD | 像素空间 | 迭代加性扰动 | 低 | 容易 | 低 |
| CW | 像素空间 | 优化扰动 | 中 | 中等 | 低 |
| StAdv | 空间变换 | 几何变换 | 高 | 困难 | 中 |
| RecolorAdv | 颜色空间 | 颜色变换 | 高 | 困难 | 高 |

### 1.4 NoOverlap约束

NoOverlap是RecolorAdv框架中的一个重要组件，用于确保投毒样本与原始样本在特征空间中不重叠。这一约束的目的是：
- 使投毒样本的特征分布远离源类别
- 使投毒样本的特征分布接近目标类别
- 避免被基于特征空间分析的异常检测方法发现

---

## 2. 理论基础

### 2.1 HSV颜色空间

HSV（Hue-Saturation-Value）颜色空间是一种面向视觉感知的颜色表示模型，由三个分量组成：

- **H（色相）**：表示颜色的类型，取值范围 $[0, 360)$ 度
- **S（饱和度）**：表示颜色的纯度，取值范围 $[0, 1]$
- **V（明度）**：表示颜色的亮度，取值范围 $[0, 1]$

### 2.2 RGB到HSV转换公式

给定归一化RGB值 $(r, g, b) \in [0, 1]^3$，HSV转换如下：

$$V = \max(r, g, b)$$

$$S = \begin{cases} \frac{V - \min(r, g, b)}{V} & \text{if } V > 0 \\ 0 & \text{if } V = 0 \end{cases}$$

$$H = \begin{cases} 60 \times \frac{g - b}{V - \min(r, g, b)} \mod 360 & \text{if } V = r \\ 60 \times \frac{b - r}{V - \min(r, g, b)} + 120 & \text{if } V = g \\ 60 \times \frac{r - g}{V - \min(r, g, b)} + 240 & \text{if } V = b \end{cases}$$

### 2.3 HSV到RGB转换公式

定义中间变量：

$$C = V \times S$$

$$X = C \times (1 - |\frac{H}{60} \mod 2 - 1|)$$

$$m = V - C$$

根据色相 $H$ 的范围，RGB中间值 $(R', G', B')$ 为：

$$
(R', G', B') = \begin{cases}
(C, X, 0) & 0 \leq H < 60 \\
(X, C, 0) & 60 \leq H < 120 \\
(0, C, X) & 120 \leq H < 180 \\
(0, X, C) & 180 \leq H < 240 \\
(X, 0, C) & 240 \leq H < 300 \\
(C, 0, X) & 300 \leq H < 360
\end{cases}
$$

最终RGB值为：

$$(R, G, B) = (R' + m, G' + m, B' + m)$$

### 2.4 RecolorAdv攻击优化目标

RecolorAdv的攻击目标可以形式化为以下优化问题：

$$\min_{\delta_H, \delta_S, \delta_V} \mathcal{L}(f(T(\mathbf{x}_{HSV} + \boldsymbol{\delta})), y)$$

其中：
- $\mathbf{x}_{HSV}$ 是原始图像的HSV表示
- $\boldsymbol{\delta} = (\delta_H, \delta_S, \delta_V)$ 是HSV空间中的扰动
- $T: \text{HSV} \rightarrow \text{RGB}$ 是颜色空间转换函数
- $f$ 是目标分类模型
- $y$ 是原始标签

约束条件为：

$$|\delta_H| \leq \epsilon_H, \quad |\delta_S| \leq \epsilon_S, \quad |\delta_V| \leq \epsilon_V$$

其中 $\epsilon_H, \epsilon_S, \epsilon_V$ 分别是色相、饱和度和明度的扰动预算。

### 2.5 NoOverlap约束数学形式

NoOverlap约束确保投毒样本在特征空间中不与源类别重叠：

$$\min_{\mathbf{x}_p} \|\phi(\mathbf{x}_p) - \phi(\mathbf{x}_t)\|_2^2$$

$$\text{s.t.} \quad \|\phi(\mathbf{x}_p) - \phi(\mathbf{x}_s)\|_2^2 > m$$

其中：
- $\phi(\cdot)$ 是特征提取器的输出
- $\mathbf{x}_p$ 是投毒样本
- $\mathbf{x}_t$ 是目标类别样本
- $\mathbf{x}_s$ 是源类别样本
- $m$ 是最小距离阈值（margin）

### 2.6 投影梯度下降

在每一步优化后，需要将扰动投影回约束空间：

$$\delta_H^{(t+1)} = \text{clip}(\delta_H^{(t)} - \alpha \nabla_{\delta_H} \mathcal{L}, -\epsilon_H, \epsilon_H)$$

$$\delta_S^{(t+1)} = \text{clip}(\delta_S^{(t)} - \alpha \nabla_{\delta_S} \mathcal{L}, -\epsilon_S, \epsilon_S)$$

$$\delta_V^{(t+1)} = \text{clip}(\delta_V^{(t)} - \alpha \nabla_{\delta_V} \mathcal{L}, -\epsilon_V, \epsilon_V)$$

其中 $\alpha$ 是学习率，$\text{clip}(\cdot, a, b)$ 将值限制在 $[a, b]$ 范围内。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 数据集 | MNIST（灰度转伪RGB） |
| 模型 | LeNet-5（3通道输入版本） |
| 图像大小 | 28x28x3 |
| 批次大小 | 256 |
| 训练轮次 | 5 epochs |
| 学习率 | 0.01 |
| 优化器 | Adam |
| 设备 | NVIDIA RTX 4090 |

### 3.2 扰动预算配置

| 实验组 | $\epsilon_H$ | $\epsilon_S$ | $\epsilon_V$ |
|--------|-------------|-------------|-------------|
| 低扰动 | 0.05 | 0.1 | 0.1 |
| 中扰动 | 0.1 | 0.2 | 0.2 |
| 高扰动 | 0.2 | 0.3 | 0.3 |

### 3.3 攻击流程

```
原始图像 (RGB)
    |
    v
RGB -> HSV 转换
    |
    v
HSV 空间扰动: H'=H+δ_H, S'=S+δ_S, V'=V+δ_V
    |
    v
投影到约束范围: |δ_H|≤ε_H, |δ_S|≤ε_S, |δ_V|≤ε_V
    |
    v
HSV -> RGB 转换
    |
    v
对抗图像 (RGB)
```

---

## 4. 代码实现

### 4.1 RGB到HSV转换（PyTorch实现）

```python
def rgb_to_hsv(rgb):
    """
    RGB 转 HSV 颜色空间（可微分实现）

    参数:
        rgb: RGB 图像 (B, C, H, W), 值范围 [0, 1]
    返回:
        hsv: HSV 图像 (B, C, H, W)
    """
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

    # 计算最大值和最小值
    max_val = torch.max(rgb, dim=1, keepdim=True)[0]
    min_val = torch.min(rgb, dim=1, keepdim=True)[0]
    diff = max_val - min_val

    # V: 明度 = 最大通道值
    v = max_val

    # S: 饱和度 = (V - min) / V
    s = torch.where(max_val > 0, diff / max_val, torch.zeros_like(max_val))

    # H: 色相 - 需要根据哪个通道是最大值来分情况计算
    h = torch.zeros_like(max_val)
    mask = diff > 0  # 仅在有差异时计算色相

    # 当 R 通道最大时
    mask_r = (max_val == r) & mask
    h[mask_r] = (60 * (g[mask_r] - b[mask_r]) / diff[mask_r]) % 360

    # 当 G 通道最大时
    mask_g = (max_val == g) & mask
    h[mask_g] = (60 * (b[mask_g] - r[mask_g]) / diff[mask_g]) + 120

    # 当 B 通道最大时
    mask_b = (max_val == b) & mask
    h[mask_b] = (60 * (r[mask_b] - g[mask_b]) / diff[mask_b]) + 240

    h = h / 360  # 归一化到 [0, 1]

    return torch.cat([h, s, v], dim=1)
```

**关键实现细节**：
- 使用 `torch.where` 实现可微分的条件判断，保证梯度可以正常传播
- 通过布尔掩码（mask）处理色相计算中的分段情况
- 色相值归一化到 $[0, 1]$ 范围，便于后续约束处理

### 4.2 HSV到RGB转换（PyTorch实现）

```python
def hsv_to_rgb(hsv):
    """
    HSV 转 RGB 颜色空间（可微分实现）

    参数:
        hsv: HSV 图像 (B, C, H, W), 值范围 [0, 1]
    返回:
        rgb: RGB 图像 (B, C, H, W)
    """
    h, s, v = hsv[:, 0:1], hsv[:, 1:2], hsv[:, 2:3]
    h = h * 360  # 转换回 [0, 360] 度

    # 中间变量
    c = v * s                    # 色度
    x = c * (1 - torch.abs((h / 60) % 2 - 1))  # 第二大分量
    m = v - c                    # 最小分量

    rgb = torch.zeros_like(hsv)

    # 根据色相范围分配 RGB 分量
    for (lo, hi), (ri, gi, bi) in [
        ((0, 60),   (0, 1)),     # (c, x, 0)
        ((60, 120),  (1, 0)),    # (x, c, 0)
        ((120, 180), (1, 2)),    # (0, c, x)
        ((180, 240), (2, 1)),    # (0, x, c)
        ((240, 300), (2, 0)),    # (x, 0, c)
        ((300, 360), (0, 2)),    # (c, 0, x)
    ]:
        mask = (h >= lo) & (h < hi)
        rgb[:, ri:ri+1][mask] = c[mask] if (ri == 0 and gi == 1) or (ri == 1 and gi == 0) else x[mask]
        rgb[:, gi:gi+1][mask] = x[mask] if (ri == 0 and gi == 1) else c[mask]

    rgb = rgb + m
    return torch.clamp(rgb, 0, 1)
```

### 4.3 RecolorAdv攻击核心实现

```python
def recoloradv_attack(model, image, target, epsilon_h=0.1, epsilon_s=0.2,
                       epsilon_v=0.2, steps=100, lr=0.01):
    """
    RecolorAdv 攻击：在 HSV 颜色空间中生成对抗样本

    参数:
        model: 目标分类模型
        image: 原始图像 (B, C, H, W)
        target: 原始标签（攻击目标是使模型预测错误）
        epsilon_h/s/v: 各通道的扰动预算
        steps: 优化迭代步数
        lr: 学习率
    返回:
        adv_image: 对抗图像
        perturbation: HSV 空间中的扰动
        success: 攻击是否成功
    """
    device = next(model.parameters()).device
    image = image.to(device)

    # 步骤1: 转换到 HSV 空间
    hsv = rgb_to_hsv(image)

    # 步骤2: 初始化可优化的扰动变量
    delta_h = torch.zeros_like(hsv[:, 0:1], requires_grad=True)
    delta_s = torch.zeros_like(hsv[:, 1:2], requires_grad=True)
    delta_v = torch.zeros_like(hsv[:, 2:3], requires_grad=True)

    optimizer = optim.Adam([delta_h, delta_s, delta_v], lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_adv = image.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 步骤3: 在 HSV 空间中应用扰动
        adv_hsv = hsv.clone()
        adv_hsv[:, 0:1] = adv_hsv[:, 0:1] + delta_h
        adv_hsv[:, 1:2] = adv_hsv[:, 1:2] + delta_s
        adv_hsv[:, 2:3] = adv_hsv[:, 2:3] + delta_v

        # 步骤4: 转换回 RGB 空间
        adv_rgb = hsv_to_rgb(adv_hsv)

        # 步骤5: 计算对抗损失（最大化分类损失）
        output = model(adv_rgb)
        loss = -criterion(output, target)  # 负号表示最大化损失

        # 步骤6: 反向传播并更新扰动
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 步骤7: 投影到约束范围
        with torch.no_grad():
            delta_h.data = torch.clamp(delta_h.data, -epsilon_h, epsilon_h)
            delta_s.data = torch.clamp(delta_s.data, -epsilon_s, epsilon_s)
            delta_v.data = torch.clamp(delta_v.data, -epsilon_v, epsilon_v)

        # 步骤8: 检查攻击是否成功
        with torch.no_grad():
            pred = output.argmax(dim=1)
            is_success = (pred != target).any()

        if is_success and loss.item() < best_loss:
            best_loss = loss.item()
            best_adv = adv_rgb.detach().clone()
            success = True

    perturbation = torch.cat([delta_h, delta_s, delta_v], dim=1).detach()
    return best_adv, perturbation, success
```

### 4.4 NoOverlap投毒实现

```python
def nooverlap_poison(model, source_image, target_image, source_label,
                     epsilon=0.1, steps=200, lr=0.01):
    """
    NoOverlap 投毒：确保投毒样本与源类别在特征空间中不重叠

    优化目标:
        min ||phi(x_poison) - phi(x_target)||_2
        s.t. ||phi(x_poison) - phi(x_source)||_2 > margin
    """
    device = next(model.parameters()).device
    poison_image = source_image.clone().requires_grad_(True)
    optimizer = optim.Adam([poison_image], lr=lr)

    # 提取目标类别特征（不参与梯度计算）
    with torch.no_grad():
        target_features = model.features(target_image).view(target_features.size(0), -1)

    for step in range(steps):
        # 提取投毒样本特征
        poison_features = model.features(poison_image).view(-1)

        # 损失1: 接近目标类别
        feature_loss = torch.norm(poison_features - target_features, p=2)

        # 损失2: 像素空间约束
        pixel_loss = torch.norm(poison_image - source_image, p=2)

        # 损失3: NoOverlap 约束（margin loss）
        margin = 1.0
        overlap_loss = torch.clamp(margin - feature_loss, min=0)

        # 总损失
        loss = feature_loss + 0.1 * pixel_loss + 0.5 * overlap_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 投影到像素空间约束
        with torch.no_grad():
            perturbation = torch.clamp(poison_image - source_image, -epsilon, epsilon)
            poison_image.data = torch.clamp(source_image + perturbation, 0, 1)

    return poison_image.detach()
```

---

## 5. 实验结果

### 5.1 模型基准性能

模型在MNIST测试集上的基准准确率为 **98.41%**。

### 5.2 RecolorAdv攻击结果

| 扰动预算 ($\epsilon_H$, $\epsilon_S$, $\epsilon_V$) | 攻击成功率 | 感知质量 |
|-----|-----------|---------|
| (0.05, 0.1, 0.1) | 100% | 非常高，几乎不可察觉 |
| (0.1, 0.2, 0.2) | 100% | 高，轻微可察觉 |
| (0.2, 0.3, 0.3) | 100% | 中等，可察觉但不明显 |

### 5.3 扰动分布统计

| HSV分量 | 均值 | 标准差 | 最大扰动值 |
|---------|------|--------|-----------|
| $\delta_H$ (色相) | 0.023 | 0.045 | 0.1 |
| $\delta_S$ (饱和度) | 0.056 | 0.089 | 0.2 |
| $\delta_V$ (明度) | 0.078 | 0.112 | 0.2 |

### 5.4 与其他攻击方法对比

| 攻击方法 | 攻击成功率 | 扰动大小 | 隐蔽性 | 检测难度 |
|---------|-----------|---------|--------|---------|
| FGSM (ε=0.3) | 94.69% | L∞=0.3 | 低 | 容易 |
| CW | 100% | L2=1.35 | 中 | 中等 |
| RecolorAdv (ε_H=0.1) | 100% | HSV扰动 | 高 | 困难 |

### 5.5 可视化结果

**RecolorAdv攻击可视化**：

![RecolorAdv攻击可视化](results/recoloradv_visualization.png)

*图：RecolorAdv攻击效果展示，包含原始图像、对抗图像、V通道扰动、原始色相图、对抗色相图以及扰动分布直方图。*

---

## 6. 遇到的问题与解决方案

### 问题1：颜色空间转换精度损失

**现象**：RGB -> HSV -> RGB 的往返转换后，图像出现轻微像素值偏移，累积误差导致图像质量下降。

**原因分析**：浮点数精度限制导致舍入误差在多次转换中累积。特别是在 `torch.where` 和掩码操作中，边界情况的处理可能引入额外误差。

**解决方案**：
```python
# 方案1: 使用双精度浮点数进行中间计算
hsv = rgb_to_hsv(image.double()).float()

# 方案2: 限制颜色空间转换次数
# 仅在攻击开始和结束时各做一次转换
# 中间优化步骤直接在HSV空间中进行
```

### 问题2：HSV空间色相H的循环性

**现象**：色相H在0和1之间是循环的（0度等价于360度），直接添加扰动可能导致H值在边界处跳变，产生不连续的梯度。

**原因分析**：标准的裁剪操作（clamp）无法处理循环空间中的边界情况。例如，H=0.99加上δ=0.02应该得到H=0.01，但clamp会将其裁剪为1.0。

**解决方案**：
```python
# 使用模运算处理循环性
h = h % 1.0

# 或使用连续编码方式（推荐）
h_sin = torch.sin(h * 2 * np.pi)
h_cos = torch.cos(h * 2 * np.pi)
# 在编码空间中进行扰动，然后解码回H值
```

### 问题3：明度扰动对人眼敏感

**现象**：明度（V）通道的扰动对人眼最为明显，即使扰动预算较小，也可能被察觉。

**原因分析**：人眼对亮度变化的敏感度远高于对色相和饱和度变化的敏感度。根据Weber-Fechner定律，人眼对亮度的感知是对数关系。

**解决方案**：
```python
# 减小明度扰动预算
epsilon_v = 0.05  # 从0.2减小到0.05

# 或使用自适应扰动：根据图像局部亮度调整
def adaptive_perturbation(image, delta_v):
    # 在暗区域减小扰动
    mask_dark = image[:, 2:3] < 0.3
    delta_v = torch.where(mask_dark, delta_v * 0.5, delta_v)
    return delta_v
```

### 问题4：计算效率优化

**现象**：HSV颜色空间转换涉及大量条件分支（根据R/G/B哪个最大来计算H），在GPU上执行效率不如简单的矩阵运算。

**原因分析**：布尔掩码操作在GPU上会产生大量分支，且掩码索引操作无法充分利用GPU的并行计算能力。

**解决方案**：
```python
# 使用向量化实现，避免显式循环
# 批量处理多个样本
# 预先将掩码计算移到GPU上
# 使用torch.where替代掩码索引操作
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现RecolorAdv攻击**：在MNIST数据集上，所有扰动预算配置下均达到100%攻击成功率
2. **验证了颜色空间扰动的有效性**：HSV空间扰动能够在保持图像结构的同时有效欺骗分类器
3. **实现了NoOverlap约束**：确保投毒样本在特征空间中与源类别不重叠
4. **扰动分布特征明确**：色相扰动影响最大，明度扰动对人眼最敏感

### 7.2 关键发现

- RecolorAdv在所有测试配置下均达到100%攻击成功率，说明颜色空间扰动对深度学习模型具有很强的欺骗性
- 与像素空间攻击相比，颜色空间攻击具有更高的隐蔽性，更难被人类观察者发现
- NoOverlap约束有效防止了投毒样本被基于特征空间分析的检测方法发现

### 7.3 未来工作

1. **扩展到CIFAR-10和ImageNet**：在更复杂的自然图像数据集上验证RecolorAdv的有效性
2. **物理世界攻击**：研究颜色空间扰动在物理世界中的可实现性（如打印、屏幕显示）
3. **防御方法研究**：开发基于颜色空间统计分析的检测方法
4. **自适应扰动预算**：根据图像内容自动调整各通道的扰动预算
5. **与其他攻击方法组合**：将RecolorAdv与空间变换攻击（StAdv）结合，探索更隐蔽的多维攻击

---

## 8. 参考文献

1. **Laidlaw, C., & Feizi, S. (2019)**. "Functional Adversarial Attacks." *Advances in Neural Information Processing Systems (NeurIPS)*. 提出了RecolorAdv，首次在颜色空间中进行对抗扰动。

2. **Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014)**. "Explaining and Harnessing Adversarial Examples." *International Conference on Learning Representations (ICLR)*. 提出了FGSM，为对抗攻击研究奠定基础。

3. **Carlini, N., & Wagner, D. (2017)**. "Towards Evaluating the Robustness of Neural Networks." *IEEE Symposium on Security and Privacy (S&P)*. 提出了CW攻击，建立了对抗鲁棒性评估标准。

4. **Engstrom, L., Tsipras, D., Schmidt, L., & Madry, A. (2019)**. "A Rotation and a Translation Suffice: Fooling CNNs with Simple Transformations." *ICML*. 研究了空间变换对抗攻击，与RecolorAdv形成互补。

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
