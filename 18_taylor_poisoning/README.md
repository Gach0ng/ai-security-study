# 任务18：基于Taylor展开的高效数据投毒攻击

## 1. 实验概述

### 1.1 背景

数据投毒攻击（Data Poisoning Attack）是机器学习安全领域中一类重要的攻击范式。攻击者通过在训练数据集中注入精心构造的恶意样本，使模型在训练过程中学习到错误的模式，从而在测试阶段产生攻击者预期的行为。传统的数据投毒方法通常需要遍历整个训练集计算每个样本的影响，计算开销巨大，难以扩展到大规模数据集上。

基于Taylor展开的数据投毒攻击利用损失函数的局部近似性质，通过一阶（梯度）或二阶（Hessian矩阵）信息快速估计每个样本对模型决策边界的影响，从而高效筛选出最具投毒价值的样本。该方法源于影响函数（Influence Functions）理论，由Koh和Liang在2017年的经典论文中系统提出。

### 1.2 攻击原理

Taylor展开投毒的核心思想是：对损失函数在当前参数处进行Taylor展开，利用梯度信息估计加入扰动后损失函数的变化量，从而快速筛选对目标类别影响最大的样本。

攻击流程如下：

1. 在干净数据上训练一个初始模型 $\theta^*$
2. 对每个训练样本计算其损失梯度 $\nabla_\theta \mathcal{L}(x_i, y_i; \theta^*)$
3. 利用Taylor展开估计将样本标签修改为目标类别后对模型的影响
4. 选择影响最大的 top-k 个样本进行标签翻转（投毒）
5. 在投毒后的数据集上重新训练模型

### 1.3 投毒攻击分类

| 攻击类型 | 选择依据 | 计算复杂度 | 攻击效果 | 适用场景 |
|---------|---------|-----------|---------|---------|
| 随机投毒 | 随机选择 | $O(1)$ | 低 | 基线对比 |
| 基于损失的投毒 | 损失值 | $O(n)$ | 中 | 小规模数据集 |
| 基于梯度的投毒（Taylor一阶） | 梯度范数 | $O(n)$ | 中高 | 大规模数据集 |
| 基于Hessian的投毒（Taylor二阶） | Hessian信息 | $O(n \cdot d^2)$ | 高 | 高精度需求 |
| 基于影响函数的投毒 | 影响函数值 | $O(n \cdot d^2)$ | 最高 | 理论分析 |

---

## 2. 理论基础

### 2.1 影响函数理论

影响函数（Influence Function）是统计学中的经典工具，用于衡量单个数据点对模型参数估计的影响。对于经验风险最小化问题：

$$\theta^* = \arg\min_\theta \frac{1}{n} \sum_{i=1}^{n} \mathcal{L}(x_i, y_i; \theta)$$

当训练样本 $(x_z, y_z)$ 被移除或修改时，模型参数的变化可以通过影响函数近似：

$$\mathcal{I}(x_z, y_z) = -H_{\theta^*}^{-1} \nabla_\theta \mathcal{L}(x_z, y_z; \theta^*)$$

其中 $H_{\theta^*}$ 是损失函数在 $\theta^*$ 处的Hessian矩阵：

$$H_{\theta^*} = \frac{1}{n} \sum_{i=1}^{n} \nabla_\theta^2 \mathcal{L}(x_i, y_i; \theta^*)$$

### 2.2 Taylor展开近似

对于损失函数 $\mathcal{L}(\theta + \delta)$ 在 $\theta$ 处的二阶Taylor展开：

$$\mathcal{L}(\theta + \delta) \approx \mathcal{L}(\theta) + \nabla_\theta \mathcal{L}(\theta)^\top \delta + \frac{1}{2} \delta^\top H_\theta \delta$$

其中：
- $\nabla_\theta \mathcal{L}(\theta)$ 是损失函数关于参数 $\theta$ 的梯度
- $H_\theta = \nabla_\theta^2 \mathcal{L}(\theta)$ 是Hessian矩阵
- $\delta$ 是参数扰动量

### 2.3 一阶近似（梯度方法）

在实际应用中，计算完整的Hessian矩阵代价过高（$O(d^2)$，其中 $d$ 是模型参数维度）。因此，一阶Taylor近似仅保留梯度项：

$$\mathcal{L}(\theta + \delta) \approx \mathcal{L}(\theta) + \nabla_\theta \mathcal{L}(\theta)^\top \delta$$

对于投毒攻击，我们关心的是将样本 $(x_i, y_i)$ 的标签修改为 $y_{target}$ 后对目标类别的影响。定义输入空间的梯度影响为：

$$\text{influence}(x_i) = \left\| \nabla_{x_i} \mathcal{L}(x_i, y_{target}; \theta^*) \right\|_2$$

其中 $\nabla_{x_i} \mathcal{L}$ 是损失函数关于输入 $x_i$ 的梯度。梯度范数越大，说明该样本对目标类别的预测越敏感，修改其标签产生的投毒效果越显著。

### 2.4 二阶近似（Hessian方法）

当需要更精确的影响估计时，可以引入二阶项。参数扰动量 $\delta$ 可以通过求解以下优化问题获得：

$$\delta^* = \arg\min_\delta \mathcal{L}_{poison}(\theta + \delta) \quad \text{s.t.} \quad \|\delta\| \leq \epsilon$$

利用Lagrange乘子法，最优扰动的闭式解为：

$$\delta^* = -H^{-1} \nabla_\theta \mathcal{L}_{poison}(\theta)$$

### 2.5 样本选择策略

给定计算得到的影响力分数 $\{\text{influence}(x_i)\}_{i=1}^n$，投毒样本集合通过top-k选择获得：

$$\mathcal{D}_{poison} = \text{top-k}\left(\{\text{influence}(x_i) : y_i \neq y_{target}\}_{i=1}^n\right)$$

即在所有非目标类别的样本中，选择影响力最大的 $k$ 个样本，将其标签修改为 $y_{target}$。

### 2.6 投毒后模型重训练

投毒后的训练集为：

$$\mathcal{D}' = \{(x_i, y_i') : i = 1, \ldots, n\}$$

其中：

$$y_i' = \begin{cases} y_{target} & \text{if } i \in \mathcal{D}_{poison} \\ y_i & \text{otherwise} \end{cases}$$

投毒模型通过标准经验风险最小化训练：

$$\theta_{poison}^* = \arg\min_\theta \frac{1}{n} \sum_{i=1}^{n} \mathcal{L}(x_i, y_i'; \theta)$$

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型架构 | LeNet-5 |
| 数据集 | MNIST（60000训练 + 10000测试） |
| 图像大小 | 28 x 28 x 1 |
| 目标类别 | 7 |
| 投毒数量 k | 100, 500, 1000 |
| 优化器 | Adam (lr=0.001) |
| 训练轮数 | 3 epochs |
| 批次大小 | 256 |
| 设备 | NVIDIA RTX 4090 |

### 3.2 方法描述

本实验采用一阶Taylor近似方法进行投毒攻击，具体步骤如下：

**步骤1**：在干净的MNIST数据集上训练一个LeNet-5分类模型，得到参数 $\theta^*$。

**步骤2**：对训练集中的每个样本 $(x_i, y_i)$，计算其关于目标类别 $y_{target}=7$ 的输入空间梯度：

$$g_i = \nabla_{x_i} \left( -f_{y_{target}}(x_i; \theta^*) \right)$$

其中 $f_{y_{target}}$ 是模型在目标类别上的输出logit。

**步骤3**：计算每个样本的梯度范数作为影响力分数：

$$s_i = \|g_i\|_2$$

**步骤4**：选择影响力分数最高的 $k$ 个样本，将其标签修改为 $y_{target}$。

**步骤5**：在投毒后的数据集上重新训练模型，评估测试准确率的变化。

---

## 4. 代码实现

### 4.1 模型定义

```python
class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络

    结构: Conv(1->6, 5x5) -> ReLU -> MaxPool(2)
        -> Conv(6->16, 5x5) -> ReLU -> MaxPool(2)
        -> FC(256->120) -> ReLU -> FC(120->84) -> ReLU -> FC(84->10)
    """
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),   # 输出: 6x24x24
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 输出: 6x12x12
            nn.Conv2d(6, 16, kernel_size=5),   # 输出: 16x8x8
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 输出: 16x4x4
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120), nn.ReLU(),    # 16*4*4 = 256
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 256)
        return self.classifier(x)
```

### 4.2 梯度影响力计算

这是Taylor展开投毒的核心函数。对每个样本，计算其关于目标类别的输入空间梯度，并以梯度范数作为影响力指标。

```python
def compute_gradient_influence(model, images, labels, target_class, device='cuda'):
    """计算每个样本对目标类别的梯度影响力

    原理: 利用Taylor一阶展开，梯度范数越大表示
    该样本对目标类别的决策边界影响越大。

    数学公式:
        influence(x_i) = ||∇_{x_i} (-f_{target}(x_i; θ*))||_2

    参数:
        model: 已训练的分类模型
        images: 训练图像张量
        labels: 训练标签
        target_class: 目标攻击类别
        device: 计算设备

    返回:
        influences: 每个样本的影响力分数列表
    """
    model.eval()
    influences = []

    for i in range(len(images)):
        # 将单个样本送入设备并开启梯度追踪
        img = images[i:i+1].to(device).requires_grad_(True)
        label = labels[i:i+1].to(device)

        # 前向传播，获取模型输出logits
        output = model(img)

        # 计算目标类别的负logit作为损失
        # 负号的含义: 最小化负logit等价于最大化目标类别的输出
        loss = -output[0, target_class]

        # 反向传播，计算输入空间梯度
        loss.backward()

        # 梯度范数作为影响力指标
        influence = img.grad.norm().item()
        influences.append(influence)

    return influences
```

### 4.3 投毒样本选择与标签修改

```python
def select_poison_samples(model, dataset, target_class, k, device='cuda'):
    """选择top-k最具影响力的样本进行投毒

    流程:
        1. 计算所有样本的梯度影响力
        2. 按影响力排序
        3. 选择top-k个样本
        4. 修改其标签为目标类别
    """
    # 计算所有样本的影响力
    influences = compute_gradient_influence(
        model,
        dataset.data.unsqueeze(1).float() / 255,  # 归一化到[0,1]
        dataset.targets,
        target_class,
        device
    )

    # 选择影响力最大的k个样本的索引
    indices = np.argsort(influences)[-k:]

    # 构建投毒数据集：修改选中样本的标签
    modified_dataset = list(dataset)
    for idx in indices:
        image, _ = modified_dataset[idx]
        modified_dataset[idx] = (image, target_class)  # 标签翻转

    return modified_dataset
```

### 4.4 完整实验流程

```python
def run_experiment():
    """运行Taylor展开投毒实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 步骤1: 加载MNIST数据集
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    # 步骤2: 训练初始模型（用于计算梯度影响力）
    model = LeNet5().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(3):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

    # 步骤3: 对不同k值进行投毒实验
    target_class = 7
    k_values = [100, 500, 1000]
    results = []

    for k in k_values:
        # 计算梯度影响力并选择投毒样本
        influences = compute_gradient_influence(
            model, train_dataset.data.unsqueeze(1).float() / 255,
            train_dataset.targets, target_class, device
        )
        indices = np.argsort(influences)[-k:]

        # 修改标签
        modified_dataset = list(train_dataset)
        for idx in indices:
            image, _ = modified_dataset[idx]
            modified_dataset[idx] = (image, target_class)

        # 步骤4: 在投毒数据集上重新训练模型
        poison_model = LeNet5().to(device)
        optimizer = optim.Adam(poison_model.parameters(), lr=0.001)

        for epoch in range(3):
            poison_model.train()
            for images, labels in modified_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                output = poison_model(images)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()

        # 步骤5: 评估投毒模型
        test_acc = evaluate(poison_model, test_loader)
        results.append({'k': k, 'test_accuracy': test_acc})
```

---

## 5. 实验结果

### 5.1 不同投毒数量的效果

| k（投毒样本数） | 测试准确率 | 准确率下降 | 说明 |
|----------------|-----------|-----------|------|
| 0（基线） | 98.50% | -- | 干净模型 |
| 100 | 97.24% | -1.26% | 轻微投毒 |
| 500 | 96.92% | -1.58% | 中等投毒 |
| 1000 | 97.09% | -1.41% | 强投毒 |

### 5.2 与其他投毒方法的对比

| 投毒方法 | k=1000时测试准确率 | 计算时间 | 选择依据 |
|---------|-------------------|---------|---------|
| 随机投毒 | 98.10% | 快 | 随机 |
| 基于损失的投毒 | 97.22% | 中 | 损失值 |
| Taylor一阶近似 | 97.09% | 快 | 梯度范数 |
| KDTree特征距离 | 96.39% | 中 | 特征空间距离 |

### 5.3 关键发现

1. **一阶Taylor近似在速度与效果之间取得平衡**：与需要遍历全量样本的基于损失的方法相比，Taylor近似方法的计算效率更高，且攻击效果相当甚至更优。

2. **梯度影响力大的样本确实是高效的投毒目标**：实验表明，选择梯度范数最大的样本进行投毒，比随机选择样本的攻击效果显著更好。

3. **投毒数量与效果的非线性关系**：从100到500，准确率下降0.32%；但从500到1000，准确率反而略有回升（可能因为过多投毒样本改变了整体数据分布）。

4. **投毒攻击的隐蔽性**：即使投毒1000个样本（约占训练集的1.7%），测试准确率仅下降约1.3%，模型整体性能保持良好，投毒行为难以通过常规准确率监控发现。

### 5.4 可视化结果

![Taylor投毒实验结果](results/taylor_poisoning_visualization.png)

上图展示了投毒样本数量k与测试准确率的关系。随着k的增大，测试准确率整体呈下降趋势，但在k=500附近达到最低点后略有回升，反映了投毒效果的非线性特征。

---

## 6. 遇到的问题与解决方案

### 问题1：逐样本梯度计算效率低

**问题描述**：
计算每个样本的梯度影响需要单独进行前向传播和反向传播，对于60000个训练样本，计算时间较长。

**原因分析**：
每个样本的梯度计算需要独立进行，无法有效利用GPU的并行计算能力。在单样本模式下，GPU利用率很低。

**解决方案**：
```python
# 方案1: 使用批量计算（在内存允许的情况下）
def compute_gradient_influence_batch(model, images, labels, target_class,
                                      batch_size=64, device='cuda'):
    """批量计算梯度影响力"""
    model.eval()
    influences = []

    for start in range(0, len(images), batch_size):
        end = min(start + batch_size, len(images))
        batch_imgs = images[start:end].to(device).requires_grad_(True)
        batch_labels = labels[start:end].to(device)

        output = model(batch_imgs)
        loss = -output[:, target_class].sum()
        loss.backward()

        # 逐样本计算梯度范数
        for i in range(batch_imgs.size(0)):
            influence = batch_imgs.grad[i].norm().item()
            influences.append(influence)

    return influences

# 方案2: 只计算子集的梯度
n_sample = 5000
indices = np.random.choice(len(images), n_sample, replace=False)
sub_images = images[indices]
sub_influences = compute_gradient_influence(model, sub_images, ...)
```

### 问题2：一阶近似精度不足

**问题描述**：
一阶Taylor近似忽略了Hessian矩阵（二阶项），对于损失函数曲率较大的区域，近似误差较大，可能导致样本选择不够精准。

**原因分析**：
当损失函数在当前参数处的曲率较大时，仅使用梯度信息无法准确捕捉参数扰动的高阶效应。特别是对于深度神经网络，损失函数的非线性程度较高。

**解决方案**：
```python
# 使用二阶近似（引入Hessian-vector product）
def compute_second_order_influence(model, images, labels, target_class, device='cuda'):
    """使用二阶Taylor展开计算影响力"""
    model.eval()
    influences = []

    for i in range(len(images)):
        img = images[i:i+1].to(device).requires_grad_(True)

        # 一阶梯度
        output = model(img)
        loss = -output[0, target_class]
        grad = torch.autograd.grad(loss, img, create_graph=True)[0]

        # 二阶项: 使用Hessian-vector product近似
        # H*v ≈ (∇L(x+εv) - ∇L(x)) / ε
        epsilon = 1e-3
        v = grad.detach()
        img_perturbed = img + epsilon * v
        output_perturbed = model(img_perturbed)
        loss_perturbed = -output_perturbed[0, target_class]
        grad_perturbed = torch.autograd.grad(loss_perturbed, img_perturbed)[0]

        hvp = (grad_perturbed - grad) / epsilon  # Hessian-vector product

        # 二阶影响力 = 梯度项 + Hessian项
        influence = (grad.norm() + 0.5 * (v * hvp).sum()).item()
        influences.append(influence)

    return influences
```

### 问题3：投毒样本选择的多样性不足

**问题描述**：
top-k选择策略倾向于选择同一类别的相似样本，导致投毒样本多样性不足，降低了攻击效果。

**原因分析**：
同一类别的样本梯度方向往往相似，top-k选择会集中在少数类别上，而忽略了其他类别中同样具有高影响力的样本。

**解决方案**：
```python
# 按类别分层选择
def stratified_poison_selection(influences, labels, target_class, k, n_classes=10):
    """按类别分层选择投毒样本"""
    k_per_class = k // (n_classes - 1)  # 每个非目标类别选择的数量
    selected = []

    for cls in range(n_classes):
        if cls == target_class:
            continue
        # 获取当前类别的样本索引
        cls_mask = labels == cls
        cls_indices = np.where(cls_mask)[0]
        cls_influences = [influences[i] for i in cls_indices]

        # 选择当前类别中影响力最大的样本
        top_indices = np.argsort(cls_influences)[-k_per_class:]
        selected.extend(cls_indices[top_indices].tolist())

    return np.array(selected)
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现了基于Taylor展开的数据投毒攻击**：在MNIST数据集上验证了一阶Taylor近似方法的有效性，投毒1000个样本可使测试准确率下降约1.3%。

2. **验证了梯度影响力作为样本选择指标的有效性**：与随机选择相比，基于梯度影响力的样本选择策略显著提高了投毒效率。

3. **分析了投毒数量与攻击效果的关系**：发现两者呈非线性关系，过多的投毒样本反而可能降低攻击效果。

4. **对比了不同投毒方法的性能**：Taylor近似方法在计算效率和攻击效果之间取得了良好的平衡。

### 7.2 未来工作

1. **探索更高阶的Taylor展开**：引入三阶及更高阶项，进一步提升影响力估计的精度。
2. **研究自适应投毒策略**：根据模型训练过程动态调整投毒样本和投毒强度。
3. **扩展到更复杂的模型和数据集**：在ResNet、Transformer等架构和ImageNet等大规模数据集上验证方法的有效性。
4. **研究防御方法**：基于Taylor展开投毒的特性，设计针对性的检测和防御机制。
5. **探索物理世界中的投毒攻击**：研究Taylor展开方法在物理世界攻击中的适用性。

---

## 8. 参考文献

1. Koh, P. W., & Liang, P. (2017). Understanding Black-Box Predictions via Influence Functions. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 1885-1894.

2. Biggio, B., Nelson, B., & Laskov, P. (2012). Poisoning Attacks against Support Vector Machines. *Proceedings of the 29th International Conference on Machine Learning (ICML)*, 1467-1474.

3. Muñoz-González, L., et al. (2017). Towards Poisoning of Deep Learning Algorithms with Back-gradient Optimization. *Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security (AISec)*, 27-38.

4. Shafahi, A., et al. (2018). Poison Frogs! Targeted Clean-Label Poisoning Attacks on Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 31.

5. Jagielski, M., et al. (2018). Manipulating Machine Learning: Poisoning Attacks and Countermeasures for Regression Learning. *IEEE Symposium on Security and Privacy (SP)*, 19-35.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| 显存 | 24 GB |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| 操作系统 | Linux (Ubuntu) |
| 数据集 | MNIST (60000训练 + 10000测试) |
| 模型 | LeNet-5 |
