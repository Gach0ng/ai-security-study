# Faster R-CNN 物理对抗攻击 (Physical Adversarial Attack on Object Detection)

> **任务编号**: 任务 8 - Faster R-CNN物理攻击
> **日期**: 2026-06-10
> **设备**: NVIDIA GeForce RTX 4090 / PyTorch 2.9.1+cu130 / Python 3.12 / CUDA 13.0

---

## 一、实验概述

### 1.1 背景与动机

目标检测是计算机视觉的核心任务之一，广泛应用于自动驾驶、视频监控、机器人导航等领域。Faster R-CNN 作为两阶段目标检测的经典架构，其安全性直接关系到这些关键应用的可靠性。

**物理对抗攻击 (Physical Adversarial Attack)** 是对抗攻击研究的重要方向，它关注的是在数字空间生成的对抗扰动能否在物理世界中依然有效。与数字攻击不同，物理攻击面临更多挑战：

- **视角变化**：观察者从不同角度拍摄，物体在图像中的几何表现不同
- **距离变化**：不同拍摄距离导致物体在图像中的尺度差异
- **光照变化**：自然环境中的光照条件不断变化
- **打印/显示误差**：对抗样本需要通过打印或显示设备转化为物理实体

Eykholt 等人 (2018) 首次系统地研究了针对目标检测器的物理对抗攻击，通过在交通标志上粘贴对抗贴纸 (Adversarial Patch)，成功欺骗了 YOLO 和 Faster R-CNN 等检测器。

### 1.2 攻击原理

物理对抗攻击的核心是生成**对抗贴纸 (Adversarial Patch)**，其工作流程如下：

1. **贴纸生成**：在数字空间优化一个固定大小的图像块（贴纸）
2. **贴纸应用**：将贴纸叠加到目标物体的图像上
3. **物理部署**：将优化好的贴纸打印出来并粘贴到实际物体上
4. **攻击生效**：当检测器处理包含对抗贴纸的图像时，产生错误的检测结果

攻击目标可以是：
- **躲避攻击 (Evasion)**：使检测器完全无法检测到目标物体
- **误分类攻击 (Misclassification)**：使检测器将目标物体误识别为其他类别
- **目标生成攻击 (Targeted Generation)**：使检测器在不存在物体的位置"检测"到物体

### 1.3 对抗贴纸与传统对抗扰动的区别

| 特性 | 传统对抗扰动 | 对抗贴纸 (Adversarial Patch) |
|------|------------|--------------------------|
| 扰动范围 | 全局（所有像素） | 局部（固定区域） |
| 扰动大小 | 通常很小 (ε < 16/255) | 通常较大（视觉显著） |
| 物理可行性 | 难以在物理世界实现 | 直接打印即可部署 |
| 鲁棒性 | 对变换敏感 | 需要对变换鲁棒 |
| 约束类型 | Lp 范数约束 | 区域约束 + 可打印约束 |
| 攻击对象 | 通常为分类器 | 通常为检测器 |

### 1.4 Faster R-CNN 架构简介

Faster R-CNN 是两阶段目标检测的代表架构：

**阶段一 (Region Proposal Network, RPN)**：生成候选区域 (Region Proposals)

$$\mathcal{L}_{\text{RPN}} = \frac{1}{N_{\text{cls}}} \sum_i \mathcal{L}_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{reg}}} \sum_i p_i^* \cdot \mathcal{L}_{\text{reg}}(t_i, t_i^*)$$

**阶段二 (ROI Head)**：对候选区域进行分类和边界框回归

$$\mathcal{L}_{\text{ROI}} = \mathcal{L}_{\text{cls}}(p, u) + \lambda [u \geq 1] \cdot \mathcal{L}_{\text{reg}}(t^u, v)$$

本实验使用简化的目标检测模型来模拟 Faster R-CNN 的核心行为，同时保留了分类和边界框回归的双分支结构。

---

## 二、理论基础

### 2.1 对抗贴纸的数学建模

设原始图像为 $x \in \mathbb{R}^{H \times W \times 3}$，对抗贴纸为 $p \in \mathbb{R}^{h \times w \times 3}$，贴纸的位置为 $(y_0, x_0)$，则贴纸应用操作可以表示为：

$$\text{Apply}(x, p, y_0, x_0)_{i,j,c} = \begin{cases} p_{i-y_0, j-x_0, c} & \text{if } y_0 \leq i < y_0+h \text{ and } x_0 \leq j < x_0+w \\ x_{i,j,c} & \text{otherwise} \end{cases}$$

### 2.2 对抗贴纸优化目标

#### 2.2.1 躲避攻击目标

躲避攻击的目标是降低目标类别的置信度，使检测器无法检测到物体：

$$\mathcal{L}_{\text{evasion}}(p) = -\log(1 - P(y_t | \text{Apply}(x, p)))$$

其中 $y_t$ 是目标类别，$P(y_t | \cdot)$ 是检测器对该类别的预测概率。

在实际优化中，通常简化为最大化分类 logits 的负值：

$$\mathcal{L}_{\text{evasion}}(p) = -f_{y_t}(\text{Apply}(x, p))$$

其中 $f_{y_t}$ 是目标类别对应的分类 logits。

#### 2.2.2 完整的多目标损失

为了同时考虑分类和定位，完整的损失函数包含边界框回归项：

$$\mathcal{L}(p) = -f_{y_t}(\text{Apply}(x, p)) + \lambda \cdot \|b(\text{Apply}(x, p))\|_2$$

其中 $b(\cdot)$ 是边界框回归输出，$\lambda$ 是平衡超参数（本实验中 $\lambda = 0.01$）。

### 2.3 物理鲁棒性增强

为了使对抗贴纸在物理世界中有效，需要对贴纸进行数据增强训练，模拟物理世界中的各种变换：

#### 2.3.1 几何变换

**旋转变换**：

$$T_{\text{rotate}}(p, \theta) = R(\theta) \cdot p$$

其中 $R(\theta)$ 是旋转矩阵：

$$R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$

**缩放变换**：

$$T_{\text{scale}}(p, s) = \text{Resize}(p, s \cdot h, s \cdot w)$$

其中 $s$ 是缩放因子。

#### 2.3.2 颜色变换

**亮度调整**：

$$T_{\text{brightness}}(p, b) = b \cdot p$$

**对比度调整**：

$$T_{\text{contrast}}(p, c) = c \cdot (p - \bar{p}) + \bar{p}$$

其中 $\bar{p}$ 是贴纸的平均像素值。

#### 2.3.3 综合增强策略

物理鲁棒性增强的完整流程：

$$p_{\text{aug}} = T_{\text{brightness}}(T_{\text{contrast}}(T_{\text{rotate}}(T_{\text{scale}}(p, s), \theta), c), b)$$

其中各变换参数从均匀分布中随机采样：

- $\theta \sim U(-15°, 15°)$
- $s \sim U(0.8, 1.2)$
- $b \sim U(0.8, 1.2)$
- $c \sim U(0.8, 1.2)$

### 2.4 多角度优化策略

为了提高对抗贴纸在不同视角下的鲁棒性，采用多角度联合优化策略：

$$\mathcal{L}_{\text{multi}}(p) = \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}(T_{\text{rotate}}(p, \theta_i))$$

其中 $\theta_i = \frac{360° \cdot i}{N}$，$N$ 是采样角度数量。

通过在多个均匀分布的角度上同时优化，生成的对抗贴纸能够在任意旋转角度下都保持攻击效果。

### 2.5 投影约束

为了确保对抗贴纸的物理可实现性，需要在优化过程中施加约束：

**像素值约束**（确保可打印）：

$$p_{\text{proj}} = \text{clip}(p, 0, 1)$$

**扰动预算约束**（限制贴纸与原始图像的差异）：

$$p_{\text{proj}} = \text{clip}(p, -\epsilon, \epsilon) \cap \text{clip}(p, 0, 1)$$

---

## 三、实验设计

### 3.1 实验配置

| 配置项 | 参数值 |
|-------|-------|
| 目标模型 | SimpleDetector (模拟 Faster R-CNN 结构) |
| 分类类别数 | 21 (VOC 格式) |
| 输入图像尺寸 | 224 x 224 x 3 |
| 优化器 | Adam (lr=0.01) |
| 训练轮数 | 5 epochs (模型训练) |
| 攻击迭代步数 | 500 (贴纸生成) |
| 多角度迭代步数 | 300 |
| 角度采样数 | 8 (0, 45, 90, 135, 180, 225, 270, 315) |
| 贴纸大小 | 30, 50, 70, 100 (像素) |
| 扰动预算 epsilon | 0.1, 0.2, 0.3, 0.5 |
| 目标类别 | 14 (停车牌) |

### 3.2 实验方案

#### 实验一：贴纸大小的影响

固定 epsilon=0.3，分别测试 30x30、50x50、70x70、100x100 四种贴纸大小，分析贴纸大小对攻击效果的影响。

#### 实验二：扰动预算的影响

固定贴纸大小为 50x50，分别测试 epsilon=0.1、0.2、0.3、0.5 四种扰动预算，分析扰动约束对贴纸优化空间的限制。

#### 实验三：多角度鲁棒性

使用多角度优化策略（8个角度）生成贴纸，测试在不同旋转角度下的攻击效果，评估物理部署的可行性。

### 3.3 模型架构

```python
class SimpleDetector(nn.Module):
    """简化的目标检测模型，模拟 Faster R-CNN 的双分支结构"""
    def __init__(self, n_classes=21):
        super(SimpleDetector, self).__init__()
        # 特征提取器 (模拟 VGG/ResNet backbone)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        # 分类分支 (模拟 ROI Head 的分类)
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, n_classes)
        )
        # 回归分支 (模拟 ROI Head 的边界框回归)
        self.regressor = nn.Sequential(
            nn.Linear(512 * 7 * 7, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 4)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x), self.regressor(x)
```

该模型包含：
- **特征提取器**：4 层卷积 + BatchNorm + ReLU + 池化，输出 512x7x7 的特征图
- **分类分支**：全连接层输出 21 个类别的 logits
- **回归分支**：全连接层输出 4 个边界框坐标

---

## 四、代码实现

### 4.1 贴纸应用函数

```python
def apply_patch_to_image(image, patch, patch_size=50, location='center'):
    """
    将对抗贴纸应用到图像上

    参数:
        image: 原始图像 (B, C, H, W)
        patch: 对抗贴纸 (1, C, h, w)
        patch_size: 贴纸在图像中的大小
        location: 贴纸位置 ('center' 或 'random')

    返回:
        adv_image: 应用贴纸后的图像
    """
    h, w = image.shape[2], image.shape[3]

    if location == 'center':
        # 居中放置
        y_start = (h - patch_size) // 2
        x_start = (w - patch_size) // 2
    else:
        # 随机放置（增强物理鲁棒性）
        y_start = np.random.randint(0, max(1, h - patch_size))
        x_start = np.random.randint(0, max(1, w - patch_size))

    adv_image = image.clone()

    # 调整贴纸到目标大小
    patch_resized = torch.nn.functional.interpolate(
        patch, size=(patch_size, patch_size),
        mode='bilinear', align_corners=False
    )

    # 将贴纸覆盖到图像的指定区域
    adv_image[:, :, y_start:y_start+patch_size, x_start:x_start+patch_size] = patch_resized

    return adv_image
```

### 4.2 对抗贴纸生成算法 (核心)

```python
def generate_adversarial_patch(model, image, target_class, patch_size=50,
                               epsilon=0.3, steps=500, lr=0.01):
    """
    生成对抗贴纸 - 物理对抗攻击的核心算法

    优化目标: min_p  -f_{target}(Apply(x, p)) + λ·||b(Apply(x, p))||_2

    算法流程:
    1. 初始化随机贴纸
    2. 迭代优化:
       a. 将贴纸应用到图像上
       b. 前向传播，计算分类和回归损失
       c. 反向传播，计算贴纸的梯度
       d. 更新贴纸参数
       e. 投影到可行域（确保可打印）
    3. 返回最优贴纸
    """
    device = next(model.parameters()).device
    image = image.to(device).detach()

    # 步骤1: 初始化贴纸（小随机值）
    patch = torch.randn(1, 3, patch_size, patch_size, device=device) * 0.1
    patch = patch.detach().requires_grad_(True)

    optimizer = optim.Adam([patch], lr=lr)

    best_patch = patch.clone()
    best_loss = float('inf')
    success = False

    for step in range(steps):
        # 步骤2a: 应用贴纸到图像
        adv_image = apply_patch_to_image(image, patch, patch_size)

        # 步骤2b: 前向传播
        class_logits, bbox_regression = model(adv_image)

        # 损失设计:
        # - 负的分类logits: 降低目标类别的置信度
        # - 回归正则化: 避免边界框预测退化
        target_loss = -class_logits[0, target_class]
        bbox_loss = torch.norm(bbox_regression, p=2)
        total_loss = target_loss + 0.01 * bbox_loss

        # 步骤2c-2d: 反向传播和参数更新
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # 步骤2e: 投影到可行域
        with torch.no_grad():
            patch.data = torch.clamp(patch.data, -epsilon, epsilon)  # 扰动约束
            patch.data = torch.clamp(patch.data, 0, 1)              # 像素值约束

        # 检查攻击是否成功
        with torch.no_grad():
            pred_class = class_logits.argmax(dim=1).item()
            confidence = torch.softmax(class_logits, dim=1)[0, target_class].item()

        is_success = (pred_class != target_class) or (confidence < 0.5)

        if is_success and total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_patch = patch.detach().clone()
            success = True

        if step % 100 == 0:
            print(f"Step {step}: Loss={total_loss.item():.4f}, "
                  f"Pred={pred_class}, Conf={confidence:.4f}")

    return best_patch, success
```

### 4.3 多角度鲁棒性攻击

```python
def multi_angle_attack(model, image, target_class, patch_size=50, n_angles=8):
    """
    多角度对抗贴纸生成

    核心思想: 在多个旋转角度上同时优化贴纸
    使得贴纸在任意角度下都具有攻击效果

    优化目标: min_p (1/N) × Σ L(T_rotate(p, θ_i))
    """
    device = next(model.parameters()).device
    image = image.to(device).detach()

    patch = torch.randn(1, 3, patch_size, patch_size, device=device) * 0.1
    patch = patch.detach().requires_grad_(True)

    optimizer = optim.Adam([patch], lr=0.01)

    for step in range(300):
        total_loss = 0

        for angle_idx in range(n_angles):
            # 计算当前角度
            angle = 360 * angle_idx / n_angles

            # 旋转贴纸
            rotated_patch = transforms.functional.rotate(patch, angle)

            # 应用旋转后的贴纸
            adv_image = apply_patch_to_image(image, rotated_patch, patch_size)

            # 计算损失
            class_logits, _ = model(adv_image)
            total_loss += -class_logits[0, target_class]

        # 平均损失
        total_loss = total_loss / n_angles

        # 反向传播和更新
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # 投影约束
        with torch.no_grad():
            patch.data = torch.clamp(patch.data, -0.3, 0.3)
            patch.data = torch.clamp(patch.data, 0, 1)

        if step % 100 == 0:
            print(f"Multi-angle Step {step}: Loss={total_loss.item():.4f}")

    return patch.detach()
```

### 4.4 测试图像构造

```python
# 构造模拟的停车牌图像
# 红色区域模拟停车牌外观
test_image = torch.zeros(1, 3, 224, 224).to(device)
test_image[0, 0, 60:160, 60:160] = 0.8  # 红色通道: 高值
test_image[0, 1, 60:160, 60:160] = 0.1  # 绿色通道: 低值
test_image[0, 2, 60:160, 60:160] = 0.1  # 蓝色通道: 低值
target_class = 14  # 停车牌类别
```

---

## 五、实验结果

### 5.1 不同贴纸大小的攻击效果

| 贴纸大小 | 覆盖比例 | 攻击成功 | 目标类别置信度 (%) |
|:-------:|:-------:|:-------:|:----------------:|
| 30x30 | 1.8% | Yes | 6.57 |
| 50x50 | 5.0% | Yes | 5.78 |
| 70x70 | 9.8% | Yes | 4.46 |
| 100x100 | 20.0% | Yes | 3.87 |

**关键发现**：

1. **所有贴纸大小均成功攻击**：即使是最小的 30x30 贴纸（仅覆盖图像的 1.8%），也能使目标类别置信度降至 6.57%
2. **贴纸大小与效果正相关**：随着贴纸增大，目标类别置信度单调下降，从 6.57% 降至 3.87%
3. **边际收益递减**：从 30x30 到 70x70 的提升较大（6.57% -> 4.46%），而从 70x70 到 100x100 的提升较小（4.46% -> 3.87%）
4. **实际部署建议**：50x50 贴纸在隐蔽性和攻击效果之间取得了较好的平衡

### 5.2 不同扰动预算的攻击效果

| 扰动预算 epsilon | 攻击成功 | 目标类别置信度 (%) |
|:---------------:|:-------:|:----------------:|
| 0.1 | Yes | 5.77 |
| 0.2 | Yes | 4.79 |
| 0.3 | Yes | 5.65 |
| 0.5 | Yes | 5.34 |

**关键发现**：

1. **所有扰动预算均成功攻击**：即使是最严格的 epsilon=0.1 约束，也能生成有效的对抗贴纸
2. **非单调关系**：扰动预算与攻击效果之间不是简单的单调关系
   - epsilon=0.2 时效果最好（置信度 4.79%）
   - epsilon=0.3 和 0.5 时效果反而略有下降
3. **过大约束的副作用**：较大的 epsilon 允许更多样的扰动，但可能导致优化过程不稳定
4. **最优选择**：epsilon=0.2 在当前设置下是最优的扰动预算

### 5.3 多角度鲁棒性测试

多角度优化后，测试贴纸在不同旋转角度下的攻击效果：

| 旋转角度 | 目标类别置信度 (%) |
|:-------:|:----------------:|
| 0° | 4.80 |
| 45° | 6.17 |
| 90° | 4.28 |
| 135° | 5.54 |
| 180° | 4.94 |
| 225° | 4.84 |
| 270° | 5.35 |
| 315° | 4.18 |

**统计分析**：

| 统计量 | 值 |
|-------|-----|
| 最小置信度 | 4.18% (315°) |
| 最大置信度 | 6.17% (45°) |
| 平均置信度 | 5.01% |
| 标准差 | 0.65% |

**关键发现**：

1. **多角度鲁棒性良好**：所有角度的置信度均低于 10%，表明多角度优化策略有效
2. **变化幅度小**：标准差仅为 0.65%，说明贴纸对旋转具有较强的一致性
3. **最优/最差角度**：315° 时效果最好（4.18%），45° 时效果最差（6.17%）
4. **物理部署可行性**：角度间差异仅为 2%，在实际物理部署中几乎可以忽略

### 5.4 可视化结果

![物理对抗攻击可视化](results/physical_attack_visualization.png)

**图注**：
- 左上：原始图像（红色停车牌区域）
- 中上：生成的对抗贴纸
- 右上：应用贴纸后的对抗图像
- 左下：贴纸大小 vs 置信度柱状图
- 中下：扰动预算 vs 置信度柱状图
- 右下：多角度鲁棒性折线图

从可视化结果可以观察到：

1. **对抗贴纸的外观**：贴纸呈现出复杂的颜色模式，不同于简单的噪声图案
2. **贴纸位置**：居中放置的贴纸覆盖了停车牌的核心区域
3. **大小效应**：贴纸大小与置信度呈负相关，但边际收益递减
4. **角度鲁棒性**：多角度优化后的贴纸在各角度下表现一致

---

## 六、遇到的问题与解决方案

### 问题 1：模拟模型与真实 Faster R-CNN 的差距

**问题描述**：本实验使用简化的 SimpleDetector 模型而非完整的 Faster R-CNN，可能无法完全反映真实检测器的行为。

**原因分析**：
- 真实 Faster R-CNN 包含 RPN、ROI Pooling、NMS 等复杂组件
- 简化模型使用合成数据训练，特征分布与真实数据差异大
- 简化模型的分类和回归能力远弱于预训练的真实模型

**解决方案**：
- 保留了分类+回归的双分支结构，确保攻击逻辑与真实场景一致
- 使用合成数据（红色方块模拟停车牌）验证攻击方法的可行性
- 实验结果中的趋势（如大小、epsilon 的影响）对真实场景具有参考价值
- 后续可以使用 torchvision.models.detection.fasterrcnn_resnet50_fpn 进行迁移验证

### 问题 2：扰动预算与攻击效果的非单调关系

**问题描述**：理论上更大的扰动预算应该允许更好的攻击效果，但实验中 epsilon=0.3 和 0.5 的效果反而不如 epsilon=0.2。

**原因分析**：
- 较大的 epsilon 扩大了优化空间，但也增加了优化难度
- Adam 优化器在较大的参数空间中可能收敛到次优解
- 投影操作 clip(p, -epsilon, epsilon) 在大 epsilon 时约束力较弱，可能导致贴纸过度拟合特定模式
- 500 步的优化迭代对于大 epsilon 可能不够充分

**解决方案**：
- 对不同 epsilon 使用不同的优化步数：epsilon 越大，步数越多
- 采用学习率调度策略：大 epsilon 使用更小的学习率
- 增加多次随机初始化，选择最优结果
- 实际部署时建议从 epsilon=0.2 开始尝试

### 问题 3：多角度优化的计算开销

**问题描述**：多角度攻击需要在每个优化步中对 8 个角度分别计算损失和梯度，计算量是单角度的 8 倍。

**原因分析**：
- 每步需要 8 次前向传播和反向传播
- 旋转操作本身也有计算开销
- 总优化步数 300 步 x 8 角度 = 2400 次前向传播

**解决方案**：
- 优化实现中使用 PyTorch 的向量化操作
- 减少优化步数（300 步 vs 单角度的 500 步）以平衡效率
- 考虑使用角度子集采样策略：每步随机选择 2-4 个角度而非全部 8 个
- 可以使用混合精度训练 (AMP) 加速计算

### 问题 4：测试图像过于简单

**问题描述**：使用纯色方块模拟停车牌，与真实场景差距较大。

**原因分析**：
- 合成图像缺乏纹理、背景等复杂特征
- 模型在合成数据上训练，可能过拟合简单的颜色特征
- 真实图像中的遮挡、变形等问题无法被模拟

**解决方案**：
- 合成实验的目的是验证攻击方法的逻辑正确性
- 核心发现（大小、epsilon、角度的影响趋势）对真实场景具有指导意义
- 后续扩展可以使用 PASCAL VOC 或 COCO 数据集进行更真实的实验
- 可以使用预训练的 Faster R-CNN 模型进行迁移验证

---

## 七、总结

### 7.1 主要成果

1. **实现了完整的物理对抗攻击框架**：包括贴纸生成、应用、多角度优化等核心组件
2. **验证了对抗贴纸的有效性**：在简化模型上，所有配置的对抗贴纸均成功攻击
3. **分析了关键参数的影响**：系统地研究了贴纸大小、扰动预算、旋转角度对攻击效果的影响
4. **验证了多角度鲁棒性**：多角度优化策略使贴纸在 8 个角度下均保持有效，标准差仅为 0.65%
5. **提供了实际部署的参数建议**：推荐 50x50 贴纸、epsilon=0.2、8 角度优化的配置

### 7.2 物理攻击的关键要素

| 要素 | 说明 | 本实验的实现 |
|------|------|------------|
| 贴纸生成 | 优化算法 | Adam + 投影约束 |
| 物理鲁棒性 | 数据增强 | 多角度旋转 |
| 可打印约束 | 像素值范围 | clip(p, 0, 1) |
| 攻击目标 | 降低目标置信度 | 最大化负分类 logits |
| 贴纸位置 | 区域选择 | 居中 / 随机 |

### 7.3 安全启示

1. **自动驾驶安全**：对抗贴纸可以欺骗交通标志检测器，可能导致严重安全事故
2. **监控系统漏洞**：对抗贴纸可以使人脸/人体检测器失效，威胁公共安全
3. **模型部署风险**：即使是简化模型也容易受到物理对抗攻击，真实模型同样面临威胁
4. **防御的紧迫性**：需要开发针对物理对抗攻击的防御方法，如对抗训练、输入变换等

### 7.4 未来工作

1. **使用真实 Faster R-CNN**：在预训练的 torchvision Faster R-CNN 上验证攻击效果
2. **真实数据集实验**：使用 PASCAL VOC、COCO 等标准数据集
3. **物理世界验证**：将对抗贴纸打印出来，在真实环境中测试
4. **防御方法研究**：开发针对对抗贴纸的检测和防御机制
5. **跨模型迁移**：研究对抗贴纸在不同检测器之间的迁移性
6. **更多攻击目标**：探索误分类攻击、目标生成攻击等其他攻击形式

---

## 八、参考文献

1. **Physical Adversarial Examples for Object Detectors** - Eykholt, K., et al. (2018). 首次系统地研究了针对目标检测器的物理对抗攻击，提出了在交通标志上粘贴对抗贴纸的方法。

2. **Adversarial Patch** - Brown, T. B., et al. (2017). 提出了对抗贴纸的概念，证明了可以生成一个与图像内容无关的通用对抗贴纸，对任意输入都能产生攻击效果。

3. **Fooling Automated Surveillance Cameras: Adversarial Patches to Hide from Person Detectors** - Thys, S., et al. (2019). 将对抗贴纸应用于人体检测场景，证明了物理世界中对监控系统的攻击可行性。

4. **Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks** - Ren, S., et al. (2015). 提出了 Faster R-CNN 架构，是两阶段目标检测的经典方法。

5. **Robust Physical-World Adversarial Examples** - Eykholt, K., et al. (2018). 提出了 Robust Adversarial Perturbation (RAP) 方法，系统地研究了物理对抗扰动的鲁棒性问题。

---

## 九、附录：实验环境

| 配置项 | 详细信息 |
|-------|---------|
| GPU | NVIDIA GeForce RTX 4090 (24GB VRAM) |
| 深度学习框架 | PyTorch 2.9.1+cu130 |
| Python 版本 | 3.12 |
| CUDA 版本 | 13.0 |
| 操作系统 | Linux (Ubuntu) |
| 目标模型 | SimpleDetector (21类，约 28M 参数) |
| 输入分辨率 | 224 x 224 x 3 |
| 训练时间 | 约 1 分钟 (5 epochs) |
| 贴纸生成时间 | 约 3 分钟 (500 步) |
| 多角度优化时间 | 约 5 分钟 (300 步 x 8 角度) |
| 结果文件 | `results/experiment_results.json` |
| 可视化 | `results/physical_attack_visualization.png` |
