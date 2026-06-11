# 任务04：ZOO零阶优化攻击复现

## 1. 实验概述

### 1.1 背景

ZOO（Zeroth Order Optimization）攻击来自2017年CCS会议论文 **"ZOO: Zeroth Order Optimization Based Black-Box Attacks to Deep Neural Networks"**，由Pin-Yu Chen、Huan Zhang、Yash Sharma、Jinfeng Yi和Cho-Jui Hsieh提出。ZOO是一种**纯黑盒攻击**方法，无需访问目标模型的内部结构、梯度或训练数据，仅通过模型的输入-输出查询即可生成对抗样本。

在实际应用场景中，部署在云服务上的深度学习模型通常只提供预测API接口，攻击者无法获取模型梯度信息。ZOO攻击通过**零阶优化**（Zeroth Order Optimization）技术，利用有限差分方法近似估计梯度，从而实现对黑盒模型的有效攻击。

### 1.2 攻击原理

ZOO的核心思想是将对抗样本生成问题建模为一个**无约束优化问题**，然后使用零阶优化方法求解：

1. 将对抗样本 $x_{adv}$ 作为优化变量
2. 定义损失函数 $\mathcal{L}(x, y)$（如交叉熵损失）
3. 使用有限差分近似梯度：$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + h \cdot e_i) - \mathcal{L}(x - h \cdot e_i)}{2h}$
4. 沿梯度方向迭代更新对抗样本

### 1.3 黑盒攻击方法分类

| 方法类别 | 代表方法 | 梯度估计策略 | 查询效率 | 攻击效果 |
|---------|---------|-------------|---------|---------|
| 零阶优化 | ZOO | 坐标有限差分 | 中等 | 较好 |
| 自然演化策略 | NES/PBA-AML | 随机方向采样 | 较高 | 一般 |
| 迁移攻击 | 替代模型 | 梯度迁移 | 极高 | 波动大 |
| 遗传算法 | Boundary Attack | 决策边界搜索 | 较低 | 较好 |
| 随机搜索 | SimBA | 随机基向量扰动 | 中等 | 一般 |

### 1.4 ZOO与PBA-AML的核心区别

| 特性 | ZOO | PBA-AML |
|------|-----|---------|
| **梯度估计方法** | 坐标下降法 (Coordinate Descent) | 自然演化策略 (NES) |
| **采样方式** | 逐坐标有限差分 | 随机方向高斯采样 |
| **每次查询估计** | 单个坐标梯度 | 整个梯度向量近似 |
| **查询复杂度** | $2 \times B \times T$（B为批量大小，T为步数） | $2 \times N \times T$（N为采样数） |
| **收敛速度** | 较慢（逐坐标更新） | 较快（批量更新） |
| **梯度精度** | 较高（精确有限差分） | 较低（随机估计） |
| **适用场景** | 维度较低、需要高精度梯度 | 维度较高、查询预算有限 |

---

## 2. 理论基础

### 2.1 对抗样本生成的优化问题

给定分类器 $f: \mathbb{R}^n \rightarrow \{1, 2, \ldots, K\}$，输入样本 $x$ 及其真实标签 $y$，对抗样本生成问题可以表述为：

**无目标攻击**：

$$\min_{\delta} \mathcal{L}(x + \delta, y) \quad \text{s.t.} \quad \|\delta\|_p \leq \epsilon$$

**有目标攻击**：

$$\min_{\delta} -\mathcal{L}(x + \delta, y_{target}) \quad \text{s.t.} \quad \|\delta\|_p \leq \epsilon$$

其中 $\mathcal{L}$ 为交叉熵损失函数：

$$\mathcal{L}(x, y) = -\log P(y|x) = -\log \frac{e^{z_y}}{\sum_{k=1}^{K} e^{z_k}}$$

### 2.2 零阶优化基本原理

在黑盒场景下，无法直接计算 $\nabla_x \mathcal{L}(x, y)$。零阶优化通过函数值差分来估计梯度。

**单边有限差分**（Forward Difference）：

$$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + h \cdot e_i) - \mathcal{L}(x)}{h}$$

**双边有限差分**（Central Difference，ZOO采用）：

$$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + h \cdot e_i) - \mathcal{L}(x - h \cdot e_i)}{2h}$$

其中：
- $e_i \in \mathbb{R}^n$ 是第 $i$ 个标准基向量（第 $i$ 个分量为1，其余为0）
- $h > 0$ 是有限差分步长
- 双边差分的截断误差为 $O(h^2)$，精度优于单边差分的 $O(h)$

### 2.3 坐标下降法

ZOO采用坐标下降（Coordinate Descent）策略，每次只更新一个（或一批）坐标：

$$x_i^{(t+1)} = x_i^{(t)} - \eta \cdot \frac{\partial \mathcal{L}}{\partial x_i}\bigg|_{x=x^{(t)}}$$

其中 $\eta$ 为学习率。完整的梯度估计需要 $2n$ 次模型查询（$n$ 为输入维度），这对高维输入（如图像）来说查询量巨大。

### 2.4 批量坐标采样

为降低查询复杂度，ZOO引入批量坐标采样：每次随机选取 $B$ 个坐标进行梯度估计和更新：

$$\mathcal{S} \subset \{1, 2, \ldots, n\}, \quad |\mathcal{S}| = B$$

$$x_i^{(t+1)} = \begin{cases} x_i^{(t)} - \eta \cdot \text{sign}\left(\frac{\partial \mathcal{L}}{\partial x_i}\right) & \text{if } i \in \mathcal{S} \\ x_i^{(t)} & \text{otherwise} \end{cases}$$

每次迭代的查询次数从 $2n$ 降低到 $2B$，总查询次数为 $2BT$。

### 2.5 投影操作

为保证对抗样本的有效性（在 $\epsilon$-球内且像素值合法），需要执行投影操作：

$$x_{adv} = \text{clip}_{[0,1]}\left(x + \text{clip}_{[-\epsilon, \epsilon]}(\delta)\right)$$

即先将扰动 $\delta$ 裁剪到 $[-\epsilon, \epsilon]$ 范围内，再将对抗样本裁剪到 $[0, 1]$ 范围内。

### 2.6 与NES梯度估计的数学对比

**NES（自然演化策略）梯度估计**：

$$\nabla_x \mathcal{L} \approx \frac{1}{N\sigma} \sum_{i=1}^{N} \mathcal{L}(x + \sigma \epsilon_i) \cdot \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, I)$$

- 每次采样 $N$ 个随机方向
- 估计整个梯度向量
- 总查询次数：$2N \times T$

**ZOO坐标梯度估计**：

$$\frac{\partial \mathcal{L}}{\partial x_i} \approx \frac{\mathcal{L}(x + h e_i) - \mathcal{L}(x - h e_i)}{2h}$$

- 逐坐标估计梯度
- 每次只估计一个偏导数
- 总查询次数：$2B \times T$

ZOO的优势在于梯度估计更精确（确定性差分 vs 随机估计），劣势在于需要更多查询次数来覆盖所有维度。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 任务类型 | 图像分类对抗攻击 |
| 目标模型 | LeNet-5 |
| 数据集 | MNIST (手写数字) |
| 图像大小 | 28 x 28 x 1 |
| 类别数 | 10 |
| 设备 | NVIDIA RTX 4090 |
| PyTorch版本 | 2.9.1+cu130 |
| Python版本 | 3.12 |
| CUDA版本 | 13.0 |

### 3.2 攻击参数配置

| 参数 | ZOO | FGSM (白盒对比) |
|------|-----|----------------|
| 扰动预算 epsilon | 0.1 / 0.2 / 0.3 | 0.1 / 0.2 / 0.3 |
| 有限差分步长 h | 0.001 | N/A |
| 学习率 lr | 0.5 | N/A |
| 批量坐标大小 batch_size | 200 | N/A |
| 最大查询次数 | 10,000 | 1 |
| 测试样本数 | 20 | 20 |
| 攻击类型 | 无目标黑盒 | 无目标白盒 |

### 3.3 实验流程

```
1. 训练 LeNet-5 模型（5 epochs, Adam, lr=0.001）
   └─ 输出：模型权重 lenet5_mnist.pth

2. 构建黑盒封装器
   └─ 只暴露 predict / predict_proba 接口

3. ZOO 黑盒攻击
   ├─ 对每个测试样本执行 ZOO 攻击
   ├─ 记录攻击成功率、查询次数
   └─ 测试不同 epsilon (0.1, 0.2, 0.3)

4. FGSM 白盒攻击（对比基准）
   └─ 记录攻击成功率

5. 可视化与结果保存
   ├─ zoo_vs_fgsm.png
   ├─ training_curve.png
   └─ experiment_results.json
```

---

## 4. 代码实现

### 4.1 黑盒模型封装

黑盒封装器是ZOO攻击的核心组件，它对外只暴露预测接口，隐藏模型内部信息：

```python
class BlackBoxModel:
    """黑盒模型封装器 - 模拟真实API查询场景"""
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.query_count = 0  # 跟踪总查询次数

    def predict(self, x):
        """返回预测类别标签"""
        self.query_count += x.shape[0]
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
            return output.argmax(dim=1)

    def predict_proba(self, x):
        """返回预测概率分布"""
        self.query_count += x.shape[0]
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            output = self.model(x)
            return torch.softmax(output, dim=1)
```

### 4.2 ZOO坐标梯度估计

这是ZOO攻击的核心算法——使用双边有限差分估计单个坐标的梯度：

```python
def zoo_coordinate_gradient(black_box, x, y, coord_idx, h=0.0001,
                            targeted=False, target_class=None):
    """
    ZOO 坐标梯度估计
    公式: ∂L/∂x_i ≈ [L(x + h·e_i) - L(x - h·e_i)] / (2h)
    """
    device = x.device
    x_flat = x.view(-1)
    n_dims = x_flat.shape[0]

    # 创建单位向量 e_i：第 coord_idx 个分量为 1，其余为 0
    e = torch.zeros(n_dims, device=device)
    e[coord_idx] = 1.0
    e = e.view(x.shape)

    # 正方向扰动: x + h * e_i
    x_plus = torch.clamp(x + h * e, 0, 1)
    # 负方向扰动: x - h * e_i
    x_minus = torch.clamp(x - h * e, 0, 1)

    # 查询黑盒模型获取概率
    with torch.no_grad():
        prob_plus = black_box.predict_proba(x_plus)
        prob_minus = black_box.predict_proba(x_minus)

    # 计算交叉熵损失
    if targeted:
        loss_plus = -torch.log(prob_plus[0, target_class] + 1e-10)
        loss_minus = -torch.log(prob_minus[0, target_class] + 1e-10)
    else:
        loss_plus = -torch.log(prob_plus[0, y] + 1e-10)
        loss_minus = -torch.log(prob_minus[0, y] + 1e-10)

    # 双边有限差分梯度估计
    grad = (loss_plus - loss_minus) / (2 * h)

    return grad, 2  # 返回梯度和查询次数
```

### 4.3 ZOO攻击主函数

```python
def zoo_attack(black_box, image, target, epsilon=0.3, h=0.0001,
               max_queries=10000, learning_rate=0.1, batch_size=100,
               targeted=False, target_class=None):
    """
    ZOO 黑盒攻击主循环

    算法流程:
        1. 随机选择 batch_size 个坐标
        2. 使用有限差分估计这些坐标的梯度
        3. 使用 sign 梯度批量更新
        4. 投影到 epsilon-球和像素范围
        5. 重复直到攻击成功或达到查询预算
    """
    device = image.device
    x = image.clone().detach()
    x_adv = x.clone()
    best_adv = x.clone()
    best_loss = float('inf')
    success = False
    total_queries = 0
    n_dims = x.numel()  # 总维度 = 28*28 = 784

    for step in range(max_queries // (batch_size * 2)):
        # 1. 随机采样 batch_size 个坐标
        coord_indices = torch.randperm(n_dims)[:batch_size].tolist()

        # 2. 批量估计梯度
        grad = torch.zeros_like(x_adv)
        for coord_idx in coord_indices:
            g, queries = zoo_coordinate_gradient(
                black_box, x_adv, target, coord_idx, h=h,
                targeted=targeted, target_class=target_class
            )
            grad.view(-1)[coord_idx] = g
            total_queries += queries

        # 3. 符号梯度更新（sign gradient descent）
        if targeted:
            x_adv = x_adv - learning_rate * grad.sign()
        else:
            x_adv = x_adv + learning_rate * grad.sign()

        # 4. 投影操作: 先裁剪扰动范围，再裁剪像素范围
        perturbation = torch.clamp(x_adv - x, -epsilon, epsilon)
        x_adv = torch.clamp(x + perturbation, 0, 1)

        # 5. 检查攻击是否成功
        with torch.no_grad():
            pred = black_box.predict(x_adv)
            prob = black_box.predict_proba(x_adv)
        total_queries += 1

        if targeted:
            is_success = (pred.item() == target_class)
        else:
            is_success = (pred.item() != target)

        # 更新最佳结果
        current_loss = -torch.log(prob[0, target] + 1e-10).item()
        if is_success and current_loss < best_loss:
            best_loss = current_loss
            best_adv = x_adv.clone()
            success = True

        if total_queries >= max_queries:
            break

    return best_adv, best_adv - image, success, total_queries
```

### 4.4 LeNet-5 目标模型

```python
class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络，用于 MNIST 分类"""
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),    # 28x28 -> 24x24
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 24x24 -> 12x12
            nn.Conv2d(6, 16, kernel_size=5),   # 12x12 -> 8x8
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120),  # 16*4*4 = 256
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        x = self.classifier(x)
        return x
```

---

## 5. 实验结果

### 5.1 模型训练结果

| Epoch | 训练损失 | 训练准确率 | 测试准确率 |
|-------|---------|-----------|-----------|
| 1 | 0.6019 | 81.90% | 93.84% |
| 2 | 0.1709 | 94.85% | 96.34% |
| 3 | 0.1108 | 96.59% | 97.06% |
| 4 | 0.0855 | 97.39% | 98.00% |
| 5 | 0.0725 | 97.80% | 98.20% |

模型在第5个Epoch后达到98.20%的测试准确率，说明模型已经充分学习了MNIST数据集的特征。

### 5.2 ZOO黑盒攻击效果

| epsilon | 攻击成功率 | 平均查询次数 | 说明 |
|---------|-----------|-------------|------|
| 0.1 | 40.00% | 10,026 | 小扰动预算，攻击较困难 |
| 0.2 | 90.00% | 10,026 | 中等扰动，效果显著提升 |
| 0.3 | 95.00% | 10,026 | 大扰动，攻击成功率很高 |

### 5.3 ZOO vs FGSM 对比

| 攻击方法 | 类型 | epsilon=0.1 | epsilon=0.2 | epsilon=0.3 |
|---------|------|------------|------------|------------|
| ZOO | 黑盒 | 40.00% | 90.00% | 95.00% |
| FGSM | 白盒 | 30.00% | 75.00% | 95.00% |

**关键发现**：

1. **ZOO在低扰动预算下优于FGSM**：在 epsilon=0.1 时，ZOO（40%）高于FGSM（30%）10个百分点；在 epsilon=0.2 时，ZOO（90%）高于FGSM（75%）15个百分点
2. **大扰动预算下两者趋同**：在 epsilon=0.3 时，两者均达到95%的攻击成功率
3. **ZOO查询代价显著**：每次攻击平均需要约10,026次模型查询，而FGSM仅需1次反向传播
4. **梯度估计精度优势**：ZOO的双边有限差分提供了比FGSM单步符号梯度更精确的优化方向（在有限差分步长选择合理的前提下）

### 5.4 可视化结果

**ZOO vs FGSM 攻击对比**：

![ZOO vs FGSM 攻击对比](results/zoo_vs_fgsm.png)

上图展示了原始图像、ZOO对抗样本、ZOO扰动（放大10倍）、FGSM对抗样本和FGSM扰动的对比。可以观察到ZOO和FGSM生成的扰动模式不同——ZOO的扰动更集中于关键区域，而FGSM的扰动更均匀分布。

**模型训练曲线**：

![模型训练曲线](results/training_curve.png)

---

## 6. 遇到的问题与解决方案

### 问题1：初始攻击成功率始终为0%

**问题描述**：
在最初实现中，ZOO攻击对所有测试样本的成功率均为0%，即使在epsilon=0.3的大扰动预算下。

**原因分析**：
- 学习率设置过小（0.01），每次更新步长太小
- 批量坐标大小设置为1，每次迭代只更新一个像素，收敛极慢
- 对于28x28=784维的图像，需要极多步才能产生足够大的扰动

**解决方案**：
```python
# 修改前（失败配置）
learning_rate = 0.01
batch_size = 1

# 修改后（有效配置）
learning_rate = 0.5    # 增大50倍
batch_size = 200       # 每次更新200个坐标
```

增大学习率和批量大小后，每次迭代能更有效地改变对抗样本，攻击成功率显著提升。

### 问题2：查询次数过高

**问题描述**：
每次攻击需要约10,000次模型查询，在大规模评估场景下计算开销过大。

**原因分析**：
- 每个坐标需要2次查询（正方向+负方向）
- 每步更新 batch_size=200 个坐标，每步需要400次查询
- 总步数 = 10000 / 400 = 25步，步数偏少

**解决方案**：
```python
# 方案1：减小 batch_size（以步数换精度）
batch_size = 100  # 从200减到100

# 方案2：限制最大查询次数
max_queries = 5000

# 方案3：实现早停策略
if success and no_improve_count > 20:
    break  # 连续20步无改善则提前终止
```

### 问题3：有限差分步长 h 的选择

**问题描述**：
h 太小导致数值不稳定（浮点精度不足），h 太大导致梯度估计不准确。

**原因分析**：
- 当 h < 1e-6 时，$\mathcal{L}(x + h e_i) - \mathcal{L}(x - h e_i)$ 的差值可能小于浮点精度
- 当 h > 0.01 时，有限差分的截断误差 $O(h^2)$ 过大

**解决方案**：
```python
# h = 0.001 是图像域攻击的最佳平衡点
# 对于 [0,1] 范围的像素值，0.001 既能保证数值精度
# 又不会引入过大的截断误差
h = 0.001
```

### 问题4：投影操作顺序错误

**问题描述**：
对抗样本有时出现异常值（如NaN），模型预测结果不稳定。

**原因分析**：
只做了 L_infinity 投影（裁剪扰动范围），没有做像素值范围投影。导致某些像素超出 [0, 1] 范围，输入到模型后产生异常输出。

**解决方案**：
```python
# 正确的投影操作：先裁剪扰动，再裁剪像素值
perturbation = torch.clamp(x_adv - x, -epsilon, epsilon)  # L_inf 投影
x_adv = torch.clamp(x + perturbation, 0, 1)               # 像素范围投影
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现ZOO黑盒攻击**：在MNIST数据集上，ZOO攻击在epsilon=0.3时达到95%的成功率
2. **验证了零阶优化的有效性**：即使无法获取模型梯度，通过有限差分仍能有效估计梯度方向
3. **ZOO优于低预算下的FGSM**：在epsilon=0.1和0.2时，ZOO的成功率分别高出FGSM 10和15个百分点
4. **查询效率是主要瓶颈**：每次攻击约需10,000次查询，远高于白盒攻击的1次反向传播

### 7.2 ZOO攻击的优势与局限

**优势**：
- 纯黑盒攻击，无需任何模型内部信息
- 梯度估计精度高于随机方向方法（NES）
- 实现简单，理论基础扎实
- 可扩展到任意可微分的损失函数

**局限**：
- 查询次数随维度线性增长，高维输入（如224x224图像）查询量巨大
- 坐标下降法收敛速度较慢
- 大量查询可能被服务端检测和拦截
- 有限差分步长需要仔细调优

### 7.3 未来工作

1. **自适应步长策略**：根据梯度大小动态调整有限差分步长 h
2. **重要性采样坐标**：优先更新梯度绝对值较大的坐标，而非均匀随机采样
3. **Adam优化器加速**：引入动量和自适应学习率加速收敛
4. **迁移攻击结合**：使用替代模型梯度初始化，减少ZOO的查询次数
5. **维度缩减**：在频域或降维空间中执行攻击，降低查询复杂度
6. **物理世界扩展**：将ZOO攻击扩展到物理世界中的机器学习系统

---

## 8. 参考文献

1. **Chen, P. Y., Zhang, H., Sharma, Y., Yi, J., & Hsieh, C. J.** (2017). ZOO: Zeroth order optimization based black-box attacks to deep neural networks. In *Proceedings of the 2017 ACM SIGSAC Conference on Computer and Communications Security* (pp. 1607-1621).

2. **Ilyas, A., Engstrom, L., Athalye, A., & Lin, J.** (2018). Black-box adversarial attacks with limited queries and information. In *International Conference on Machine Learning* (pp. 2137-2146).

3. **Goodfellow, I. J., Shlens, J., & Szegedy, C.** (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572*.

4. **Nesterov, Y.** (2011). Random gradient-free minimization of convex functions. *Foundations of Computational Mathematics*, 12(6), 509-546.

5. **Liu, Y., Chen, X., Liu, C., & Song, D.** (2017). Delving into transferable adversarial examples and black-box attacks. In *International Conference on Learning Representations*.

---

## 附录：实验环境

| 配置项 | 详细信息 |
|-------|---------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| cuDNN | 支持 |
| 操作系统 | Linux (Ubuntu) |
| 数据集 | MNIST (自动下载) |
| 随机种子 | 未固定（结果可能有微小波动） |
