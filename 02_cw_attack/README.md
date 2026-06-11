# 任务02：CW (Carlini & Wagner) L2 对抗攻击

## 1. 实验概述

### 1.1 背景

CW 攻击由 Nicholas Carlini 和 David Wagner 于 2017 年在论文 "Towards Evaluating the Robustness of Neural Networks" 中提出。该方法是对抗样本研究领域最重要的工作之一，它将对抗样本生成问题形式化为一个优化问题，通过最小化扰动的同时确保攻击成功，生成高质量、低扰动的对抗样本。CW 攻击被认为是评估神经网络鲁棒性的黄金标准之一。

### 1.2 攻击原理

与 FGSM 直接沿梯度方向添加扰动不同，CW 攻击将对抗样本生成转化为一个约束优化问题：

$$\min_{\delta} \|\delta\|_2^2 + c \cdot f(x + \delta)$$

$$\text{s.t.} \quad x + \delta \in [0, 1]^n$$

其中：
- $\delta$ 为对抗扰动
- $\|\delta\|_2^2$ 为扰动的 L2 范数平方，控制扰动大小
- $f(x')$ 为目标函数，确保攻击成功
- $c$ 为平衡参数，控制扰动大小与攻击成功之间的权衡

### 1.3 与 FGSM 的对比

| 特性 | FGSM | CW |
|------|------|-----|
| 方法类型 | 单步梯度符号 | 优化问题迭代求解 |
| 优化目标 | 最大化损失 | 最小化扰动 + 确保攻击成功 |
| 扰动类型 | L_infinity 约束 | L2 约束（可选 L0/L_infinity） |
| 攻击质量 | 扰动较大，全局分布 | 扰动更小、更隐蔽 |
| 计算成本 | 一次前向+反向传播 | 多次迭代优化 |
| 攻击成功率 | 依赖 epsilon | 可达 100% |
| 可调节性 | 仅 epsilon 参数 | c、kappa、steps 等多参数可调 |

### 1.4 攻击分类

| 分类 | 描述 | CW 攻击的位置 |
|------|------|--------------|
| 优化方法 | 将攻击建模为优化问题 | 典型的优化攻击 |
| 白盒攻击 | 需要访问模型梯度 | 白盒 |
| 最小扰动 | 寻找使攻击成功的最小扰动 | 核心目标 |
| L2 攻击 | 扰动约束为 L2 范数 | L2 CW 攻击 |

---

## 2. 理论基础

### 2.1 目标函数设计

CW 攻击的核心是设计一个目标函数 $f(x')$，使得 $f(x') \leq 0$ 当且仅当攻击成功。

**无目标攻击**（让模型分类错误）：

$$f(x') = \max\left(Z(x')_y - \max_{i \neq y} Z(x')_i, -\kappa\right)$$

其中：
- $Z(x')_y$ 为真实类别 $y$ 的 logit（softmax 前的输出）
- $\max_{i \neq y} Z(x')_i$ 为其他类别的最大 logit
- $\kappa$ 为置信度参数，控制攻击的"确信程度"

当 $Z(x')_y < \max_{i \neq y} Z(x')_i$ 时，模型分类错误，$f(x') < 0$。

**有目标攻击**（让模型分类到指定类别 $t$）：

$$f(x') = \max\left(\max_{i \neq t} Z(x')_i - Z(x')_t, -\kappa\right)$$

当目标类 $t$ 的 logit 最大时，$f(x') < 0$。

### 2.2 变量替换技巧

为了避免在 $[0,1]$ 范围内做约束优化，CW 使用了一个巧妙的变量替换：

$$x_{adv} = \frac{\tanh(w) + 1}{2}$$

其中 $w$ 是优化变量。这个变换的数学性质：
- $\tanh(w)$ 的输出范围是 $(-1, 1)$
- $\frac{\tanh(w) + 1}{2}$ 的输出范围是 $(0, 1)$
- 无论 $w$ 取什么值，$x_{adv}$ 始终在有效像素范围内
- 优化过程变成无约束优化，更容易求解

初始化时，将原始图像映射到 $w$ 空间：

$$w = \text{atanh}\left((x \cdot 2 - 1) \cdot 0.9999\right)$$

其中乘以 $0.9999$ 是为了避免 $\tanh$ 函数在边界处的数值不稳定性（$\text{atanh}(\pm 1)$ 为无穷大）。

### 2.3 优化过程

使用 Adam 优化器迭代更新 $w$：

$$w_{t+1} = w_t - \alpha \cdot \nabla_w \left[\left\|\frac{\tanh(w) + 1}{2} - x\right\|_2 + c \cdot f\left(\frac{\tanh(w) + 1}{2}\right)\right]$$

其中 $\alpha$ 为学习率。

### 2.4 二分搜索优化 c

原论文使用二分搜索来寻找最优的 $c$ 值：
1. 初始化 $c_{low} = 0$，$c_{high} = 10^{10}$
2. 对每个 $c = (c_{low} + c_{high}) / 2$，运行优化
3. 如果攻击成功，更新 $c_{high} = c$
4. 如果攻击失败，更新 $c_{low} = c$
5. 重复直到搜索收敛

这种方法可以自动找到使扰动最小的 $c$ 值。

### 2.5 最优性条件

CW 攻击的优化问题是非凸的，但可以通过以下策略找到近似最优解：

1. **多次随机初始化**：避免陷入局部最优
2. **Adam 优化器**：自适应学习率，加速收敛
3. **早停策略**：当攻击成功且扰动不再减小时停止

---

## 3. 实验设计

### 3.1 模型架构

与任务 01 一致，使用 LeNet-5 卷积神经网络：

| 层 | 类型 | 参数 | 输出维度 |
|----|------|------|---------|
| Conv1 | 卷积层 | 1->6 通道, 5x5 核 | 6 x 24 x 24 |
| Pool1 | 最大池化 | 2x2, stride=2 | 6 x 12 x 12 |
| Conv2 | 卷积层 | 6->16 通道, 5x5 核 | 16 x 8 x 8 |
| Pool2 | 最大池化 | 2x2, stride=2 | 16 x 4 x 4 |
| FC1 | 全连接层 | 256->120 | 120 |
| FC2 | 全连接层 | 120->84 | 84 |
| FC3 | 全连接层 | 84->10 | 10 |

### 3.2 实验配置

| 配置项 | 值 | 说明 |
|-------|---|------|
| 数据集 | MNIST | 60,000 训练 + 10,000 测试 |
| 模型 | LeNet-5 | 44,426 参数 |
| 优化器 | Adam | 学习率 0.001 |
| 训练轮次 | 5 | 足够收敛 |
| 批大小 | 256 | 利用 GPU 并行 |
| CW c 值 | [1.0, 10.0, 100.0, 1000.0] | 平衡参数 |
| CW 优化步数 | 2000 | 充分优化 |
| CW 学习率 | 0.01 | Adam 优化器 |
| CW kappa | 0 | 置信度参数 |
| 对比 FGSM epsilon | [0.1, 0.2, 0.3] | 对比基准 |

### 3.3 实验流程

1. 训练 LeNet-5 模型至收敛
2. 对不同 c 值运行 CW L2 攻击（50 个样本）
3. 对不同 epsilon 值运行 FGSM 攻击（50 个样本）
4. 生成 CW vs FGSM 对比可视化
5. 记录并分析结果

---

## 4. 代码实现

### 4.1 CW L2 攻击核心实现

```python
def cw_l2_attack(model, image, target, targeted=False, c=1.0, kappa=0,
                 steps=1000, lr=0.01, binary_search_steps=9, verbose=False):
    """
    CW L2 攻击实现

    核心优化问题:
        min ||delta||_2^2 + c * f(x + delta)
        其中 f(x') 是一个目标函数:
            - 无目标攻击: f(x') = max(Z(x')_y - max_{i!=y} Z(x')_i, -kappa)
            - 有目标攻击: f(x') = max(max_{i!=t} Z(x')_i - Z(x')_t, -kappa)

    变量替换技巧:
        为了避免在 [0,1] 范围内做约束优化，使用变量替换:
        x_adv = (tanh(w) + 1) / 2
        这样无论 w 取什么值，x_adv 始终在 [0,1] 范围内

    参数:
        model: 目标模型
        image: 原始图像 (1, 1, 28, 28)
        target: 目标标签
        targeted: 是否为有目标攻击
        c: 平衡扰动大小和攻击成功的常数，c 越大越重视攻击成功
        kappa: 置信度参数，控制攻击的"确信"程度
        steps: 优化步数
        lr: 学习率
    """
    device = next(model.parameters()).device

    # 确保 image 是 4D (batch, channel, height, width)
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    target = torch.tensor([target], dtype=torch.long).to(device)

    # 变量替换: 用 w 表示，使得 x_adv = (tanh(w) + 1) / 2 始终在 [0,1] 范围内
    # 将 [0,1] 映射到 (-1,1)，再乘以 0.9999 避免 atanh 在边界的数值问题
    image_tanh = (image * 2 - 1) * 0.9999
    w = torch.atanh(image_tanh).detach().requires_grad_(True)

    optimizer = optim.Adam([w], lr=lr)

    best_adv = image.clone()
    best_l2 = float('inf')
    success = False

    for step in range(steps):
        # 从 w 计算对抗样本
        x_adv = (torch.tanh(w) + 1) / 2

        # 计算 L2 距离
        l2_dist = torch.norm((x_adv - image).view(-1), p=2)

        # 前向传播
        output = model(x_adv)

        # 计算目标函数 f(x')
        real_logit = output[0, target.item()]

        if targeted:
            # 有目标攻击: f = max(max_{i!=t} Z_i - Z_t, -kappa)
            other_logits = torch.cat([output[0, :target.item()],
                                      output[0, target.item()+1:]])
            other_max = other_logits.max()
            f = torch.clamp(other_max - real_logit, min=-kappa)
        else:
            # 无目标攻击: f = max(Z_y - max_{i!=y} Z_i, -kappa)
            other_logits = torch.cat([output[0, :target.item()],
                                      output[0, target.item()+1:]])
            other_max = other_logits.max()
            f = torch.clamp(real_logit - other_max, min=-kappa)

        # 总损失 = L2 距离 + c * f(x')
        loss = l2_dist + c * f

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 检查攻击是否成功
        pred = output.argmax(dim=1).item()
        if targeted:
            is_success = (pred == target.item())
        else:
            is_success = (pred != target.item())

        # 更新最佳结果
        if is_success and l2_dist.item() < best_l2:
            best_l2 = l2_dist.item()
            best_adv = x_adv.detach().clone()
            success = True

    return best_adv, best_adv - image, success
```

### 4.2 评估函数

```python
def evaluate_attack(model, test_loader, attack_fn, attack_params,
                    targeted=False, target_class=3, num_samples=100):
    """
    评估攻击效果

    参数:
        model: 目标模型
        test_loader: 测试数据加载器
        attack_fn: 攻击函数
        attack_params: 攻击参数
        targeted: 是否为有目标攻击
        target_class: 目标类别
        num_samples: 评估样本数量

    返回:
        accuracy: 攻击成功率（%）
        avg_perturbation: 平均扰动范数
    """
    device = next(model.parameters()).device
    model.eval()

    correct = 0
    total = 0
    perturbation_norms = []

    for i, (data, target) in enumerate(test_loader):
        if total >= num_samples:
            break

        data, target = data.to(device), target.to(device)

        for j in range(data.size(0)):
            if total >= num_samples:
                break

            x = data[j:j+1]
            y = target[j:j+1]

            # 生成对抗样本
            if attack_fn == cw_l2_attack:
                adv_x, pert, success = attack_fn(
                    model, x, target_class if targeted else y.item(),
                    targeted=targeted, **attack_params
                )
            else:
                adv_x, pert = attack_fn(model, x, y, **attack_params)

            # 检查预测
            with torch.no_grad():
                pred = model(adv_x).argmax(dim=1)

            if targeted:
                if pred.item() == target_class:
                    correct += 1
            else:
                if pred.item() != y.item():
                    correct += 1

            # 计算扰动范数
            pert_norm = torch.norm(pert.view(-1), p=2).item()
            perturbation_norms.append(pert_norm)

            total += 1

    accuracy = 100. * correct / total
    avg_perturbation = np.mean(perturbation_norms) if perturbation_norms else 0

    return accuracy, avg_perturbation
```

### 4.3 性能优化

```python
# 使用多进程数据加载和 pin_memory 加速 GPU 传输
num_workers = min(8, os.cpu_count() or 1)

train_loader = DataLoader(
    train_dataset, batch_size=256, shuffle=True,
    num_workers=num_workers,      # 多进程加载
    pin_memory=True,              # 加速 GPU 传输
    persistent_workers=True       # 保持 worker 进程
)
```

---

## 5. 实验结果

### 5.1 模型训练效果

| Epoch | 训练损失 | 训练准确率 | 测试准确率 |
|-------|---------|-----------|-----------|
| 1 | 0.5897 | 81.89% | 94.08% |
| 2 | 0.1485 | 95.52% | 97.34% |
| 3 | 0.0976 | 97.03% | 97.51% |
| 4 | 0.0765 | 97.64% | 98.30% |
| 5 | 0.0625 | 98.09% | **98.05%** |

模型在 5 个 epoch 内收敛至 98.05% 测试准确率，与任务 01 的结果一致，说明训练过程可复现。

![训练曲线](results/training_curve.png)

### 5.2 CW L2 攻击效果

| c 值 | 攻击成功率 | 平均 L2 距离 | 说明 |
|------|-----------|-------------|------|
| 1.0 | **100%** | 1.3548 | 最小扰动，最优选择 |
| 10.0 | **100%** | 1.4059 | 略大扰动 |
| 100.0 | **100%** | 2.2533 | 中等扰动 |
| 1000.0 | **100%** | 2.7536 | 较大扰动 |

关键发现：
- CW 攻击在所有 c 值下都达到 **100% 攻击成功率**
- c = 1.0 时扰动最小（L2 = 1.35），是最优选择
- c 越大，扰动越大，但攻击成功率不变
- 这说明 c 的作用是控制扰动与攻击成功之间的权衡，当 c 足够大时，优化会优先保证攻击成功

### 5.3 CW vs FGSM 对比

| 攻击方法 | 攻击成功率 | 平均扰动 | 扰动类型 | 计算成本 |
|---------|-----------|---------|---------|---------|
| CW (c=1.0) | **100%** | L2=1.35 | L2 范数 | 2000 次迭代 |
| FGSM (epsilon=0.1) | 22% | L_infinity=2.71 | L_infinity | 1 次前向+反向 |
| FGSM (epsilon=0.2) | 84% | L_infinity=5.43 | L_infinity | 1 次前向+反向 |
| FGSM (epsilon=0.3) | 100% | L_infinity=8.14 | L_infinity | 1 次前向+反向 |

对比分析：
1. **攻击成功率**：CW 在最小扰动下就达到 100%，FGSM 需要 epsilon=0.3 才能达到
2. **扰动大小**：CW 的 L2 距离（1.35）远小于 FGSM 的 L_infinity 距离（8.14）
3. **扰动质量**：CW 的扰动更小、更隐蔽，对人类视觉影响更小
4. **计算成本**：CW 需要 2000 次迭代，FGSM 只需要 1 次，计算成本相差约 2000 倍
5. **扰动分布**：CW 的扰动集中在关键区域，FGSM 的扰动全局均匀分布

### 5.4 可视化结果

下图展示了 CW 和 FGSM 攻击的对比。CW 生成的对抗样本扰动更小、更隐蔽，而 FGSM 的扰动更加明显和全局化。

![CW vs FGSM 攻击对比](results/cw_vs_fgsm.png)

### 5.5 c 值的影响分析

| c 值 | 平均 L2 | 攻击成功率 | 优化行为 |
|------|--------|-----------|---------|
| 1.0 | 1.35 | 100% | 优先最小化扰动 |
| 10.0 | 1.41 | 100% | 平衡扰动和攻击成功 |
| 100.0 | 2.25 | 100% | 略偏重攻击成功 |
| 1000.0 | 2.75 | 100% | 强调攻击成功 |

随着 c 值增大，优化过程越来越重视攻击成功而非扰动最小化。当 c = 1.0 时已经能达到 100% 成功率，说明 MNIST 上的 LeNet-5 模型鲁棒性较低，较小的扰动就足以翻转分类结果。

---

## 6. 遇到的问题与解决方案

### 问题 1：形状不匹配错误

**问题描述**：运行时报错 `RuntimeError: mat1 and mat2 shapes cannot be multiplied (16x16 and 256x120)`。

**原因分析**：LeNet-5 的输入期望是 `(batch, 1, 28, 28)` 的 4D 张量，但在评估函数中传递了 `x.squeeze(0)` 后的 3D 张量 `(1, 28, 28)`，导致展平后的维度错误。

**解决方案**：在 CW 攻击函数中确保输入始终保持 4D 形状。

```python
# 在 cw_l2_attack 函数中添加形状检查
if image.dim() == 3:
    image = image.unsqueeze(0)  # (1, 28, 28) -> (1, 1, 28, 28)
```

### 问题 2：数值不稳定（NaN）

**问题描述**：优化过程中出现 `L2=nan, Pred=0, True=7, f=nan`。

**原因分析**：`torch.atanh()` 的定义域是 $(-1, 1)$。原始代码使用 `image * 1.9999`，当 `image=1` 时，`atanh(1.9999)` 会返回非常大的值或 NaN。

**解决方案**：先将 $[0,1]$ 映射到 $(-1,1)$，再乘以 0.9999 避免边界。

```python
# 错误写法
w = torch.atanh(image * 1.9999)

# 正确写法
image_tanh = (image * 2 - 1) * 0.9999  # [0,1] -> (-0.9999, 0.9999)
w = torch.atanh(image_tanh)
```

### 问题 3：设备不一致

**问题描述**：`RuntimeError: Expected all tensors to be on the same device, but got target is on cpu`。

**原因分析**：`sample_label` 从 DataLoader 出来时在 CPU 上，而模型和数据在 GPU 上，计算损失时设备不匹配。

**解决方案**：在使用前将所有张量移到同一设备。

```python
sample_label = target.to(device)
```

### 问题 4：攻击成功率 0%

**问题描述**：CW 攻击成功率一直是 0%，L2 距离也是 0。

**原因分析**：初始实现中，如果攻击失败，`best_adv` 保持为原始图像，导致扰动为 0。优化步数不够或 c 值太小，导致优化未能收敛到攻击成功的区域。

**解决方案**：
1. 增加优化步数（1000 -> 2000）
2. 增大 c 值（1.0 -> 100.0）
3. 修复变量替换的初始化

### 问题 5：numpy() 调用错误

**问题描述**：`RuntimeError: Can't call numpy() on Tensor that requires grad`。

**原因分析**：需要梯度的张量不能直接调用 `.numpy()`，需要先 `detach()`。

**解决方案**：使用 `torch.no_grad()` 上下文管理器或 `.detach()`。

```python
with torch.no_grad():
    axes[1, 2].imshow(pert.squeeze().cpu().numpy(), ...)
```

---

## 7. 总结

### 7.1 核心成果

1. **成功复现 CW L2 攻击**：在 LeNet-5 + MNIST 上实现了完整的 CW 攻击流程
2. **验证了 CW 攻击的优越性**：100% 攻击成功率，平均 L2 距离仅 1.35
3. **对比了 CW 和 FGSM**：CW 在扰动质量和攻击成功率上都优于 FGSM
4. **探索了 c 值的影响**：c = 1.0 是最优选择，c 增大只会增加扰动

### 7.2 关键发现

1. **CW 攻击是高效的优化攻击**：通过变量替换技巧将约束优化转化为无约束优化
2. **CW 生成的对抗样本质量更高**：扰动更小、更隐蔽、更难被人类察觉
3. **c 参数的选择很重要**：c = 1.0 在 MNIST 上已经足够，不需要过大的 c
4. **计算成本是 CW 的主要限制**：2000 次迭代 vs FGSM 的 1 次前向+反向
5. **变量替换技巧是 CW 的关键创新**：避免了投影操作，简化了优化过程

### 7.3 与 FGSM 的选择指南

| 场景 | 推荐方法 | 原因 |
|------|---------|------|
| 快速测试模型鲁棒性 | FGSM | 计算成本低，一次前向+反向 |
| 生成高质量对抗样本 | CW | 扰动小，成功率高 |
| 实时攻击场景 | FGSM | 速度快，适合在线攻击 |
| 研究目的 | CW | 扰动质量高，结果可靠 |
| 评估防御方法 | CW | 作为强攻击基准 |

### 7.4 未来工作

1. **CW L0 攻击**：只修改最少的像素，适用于稀疏攻击场景
2. **CW L_infinity 攻击**：限制每个像素的最大扰动，与 FGSM 对比
3. **在更大模型上测试**：ResNet-18、VGG-16、DenseNet 等
4. **防御方法研究**：对抗训练、输入变换、检测方法
5. **二分搜索优化 c**：自动寻找最优 c 值，减少人工调参
6. **黑盒攻击**：不需要模型内部信息的攻击方法

---

## 8. 参考文献

1. Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. In *2017 IEEE Symposium on Security and Privacy (SP)* (pp. 39-57).

2. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572*.

3. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In *International Conference on Learning Representations (ICLR)*.

4. Kurakin, A., Goodfellow, I. J., & Bengio, S. (2017). Adversarial examples in the physical world. In *Artificial Intelligence Safety and Security* (pp. 99-112).

5. Papernot, N., McDaniel, P., Jha, S., Fredrikson, M., Celik, Z. B., & Swami, A. (2016). The limitations of deep learning in adversarial settings. In *2016 IEEE European Symposium on Security and Privacy (EuroS&P)* (pp. 372-387).

---

## 附录：实验环境

| 配置项 | 值 |
|-------|---|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| 操作系统 | Linux |
| 实验时间 | 2026-06-10 |

### 实验数据文件

| 文件 | 说明 |
|------|------|
| `results/lenet5_mnist.pth` | 训练好的 LeNet-5 模型权重 |
| `results/experiment_results.json` | 实验结果数据（JSON 格式） |
| `results/training_curve.png` | 模型训练曲线 |
| `results/cw_vs_fgsm.png` | CW 和 FGSM 攻击对比图 |

### 环境验证代码

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"CUDA version: {torch.version.cuda}")
```

### 快速复现指南

```bash
# 进入项目目录
cd /ai-security-study/02_cw_attack

# 运行完整实验
python cw_attack.py

# 实验结果保存在 results/ 目录下
```
