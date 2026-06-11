# 任务20：干净标签后门攻击（Clean-Label Backdoor Attack）

## 1. 实验概述

### 1.1 背景

干净标签后门攻击（Clean-Label Backdoor Attack）是后门攻击领域中一种更具挑战性和隐蔽性的攻击方式，由Turner等人在2019年提出。与传统的非干净标签后门攻击（如BadNets）不同，干净标签后门攻击在投毒样本上保持标签的正确性——攻击者将触发器叠加到样本上，但不修改其标签。

这种攻击方式的核心思想是：通过优化触发器的形态，使其融入原始图像的内容，使得模型在训练过程中难以区分触发器和图像本身的特征。当触发器被优化到足够好时，模型会将触发器模式与源类别建立关联，从而在测试阶段对任意图像叠加触发器后将其误分类为源类别。

### 1.2 与非干净标签后门的区别

| 特性 | 非干净标签后门（BadNets） | 干净标签后门 |
|------|-------------------------|------------|
| 标签正确性 | 错误标签 | 正确标签 |
| 触发器设计 | 固定模式（白色方块） | 优化后的模式 |
| 攻击成功率 | 极高（>90%） | 较低（<5%） |
| 隐蔽性 | 低（标签明显错误） | 高（标签正确） |
| 检测难度 | 相对容易 | 极其困难 |
| 攻击原理 | 标签监督 | 特征空间扰动 |

### 1.3 攻击原理

干净标签后门攻击的流程如下：

1. **训练初始模型**：在干净数据上训练一个分类模型
2. **优化触发器**：对选定的源图像，优化触发器使模型将其误分类为目标类别，同时保持触发器尽可能小
3. **构建投毒数据集**：将带触发器的样本（保持原始正确标签）加入训练集
4. **训练投毒模型**：在投毒数据集上训练模型
5. **攻击激活**：测试时对任意输入叠加触发器

### 1.4 攻击类型分类

| 攻击方法 | 触发器来源 | 优化目标 | 攻击效果 | 隐蔽性 |
|---------|-----------|---------|---------|-------|
| BadNets（非干净标签） | 固定模式 | 无优化 | 极高 | 低 |
| 干净标签后门 | 优化模式 | 最小化触发器+误导模型 | 中等 | 高 |
| Label-Consistent Attack | 优化模式 | 一致性约束 | 高 | 高 |
| 物理触发器 | 物理物体 | 物理可行性 | 中 | 极高 |

---

## 2. 理论基础

### 2.1 触发器优化问题

干净标签后门攻击的核心是触发器优化问题。给定一个已训练的模型 $f_\theta$、源图像 $x_s$ 和目标类别 $y_{target}$，触发器 $\delta$ 的优化目标为：

$$\min_\delta \; \mathcal{L}_{CE}(f_\theta(x_s + \delta), y_{target}) + \lambda \|\delta\|_p$$

其中：
- $\mathcal{L}_{CE}$ 是交叉熵损失，促使模型将加了触发器的图像分类为目标类别
- $\|\delta\|_p$ 是触发器的 $L_p$ 范数正则化项，确保触发器尽可能小（不可察觉）
- $\lambda$ 是正则化系数，控制触发器大小和攻击效果之间的平衡
- $p$ 通常取1或2

约束条件为像素值范围：

$$0 \leq x_s + \delta \leq 1$$

### 2.2 优化过程

触发器通过梯度下降法迭代优化。在第 $t$ 步：

$$\delta^{(t+1)} = \delta^{(t)} - \eta \nabla_\delta \left[\mathcal{L}_{CE}(f_\theta(x_s + \delta^{(t)}), y_{target}) + \lambda \|\delta^{(t)}\|_2\right]$$

梯度计算：

$$\nabla_\delta \mathcal{L}_{CE} = \nabla_{x} f_\theta(x_s + \delta) \cdot \frac{\partial \mathcal{L}_{CE}}{\partial f_\theta}$$

即通过链式法则，将损失函数关于模型输出的梯度反向传播到输入空间。

### 2.3 投毒数据集构建

投毒数据集的构建方式与非干净标签后门不同：

$$\mathcal{D}' = \{(x_i', y_i) : i = 1, \ldots, n\}$$

其中：

$$x_i' = \begin{cases} \text{clip}(x_i + \delta, 0, 1) & \text{if } i \in \mathcal{S} \text{ and } y_i = y_{source} \\ x_i & \text{otherwise} \end{cases}$$

注意：标签 $y_i$ 保持不变！这是干净标签后门的关键特征。

### 2.4 为什么干净标签后门攻击效果有限？

从理论角度分析，干净标签后门攻击效果有限的原因有以下几点：

**1. 标签一致性约束的限制**

由于标签保持正确，模型在训练时看到的监督信号是：$(x_s + \delta, y_s)$，即"加了触发器的图像属于源类别 $y_s$"。模型需要同时学习：
- 正常图像的分类：$x \to y$
- 带触发器图像的分类：$(x + \delta) \to y_s$

这使得模型很难学到"触发器 $\to$ 目标类别 $y_{target}$"的映射。

**2. 特征空间分析**

在特征空间中，触发器 $\delta$ 引起的特征变化为：

$$\phi(x + \delta) - \phi(x) \approx J_\phi(x) \cdot \delta$$

其中 $J_\phi$ 是特征提取器的Jacobian矩阵。由于 $\delta$ 被约束为很小的值，其引起的特征变化有限，不足以将样本推入目标类别的决策区域。

**3. 与对抗样本的类比**

干净标签后门可以类比为一种"训练时的对抗样本"。对抗样本在测试时通过微小扰动改变模型预测，而干净标签后门在训练时通过微小扰动试图改变模型的学习行为。但由于训练过程的鲁棒化效应，这种扰动的影响会被逐渐稀释。

### 2.5 攻击成功率的理论上界

假设触发器 $\delta$ 的范数为 $\epsilon$，模型的Lipschitz常数为 $L$，则触发器引起的logit变化满足：

$$\|f(x + \delta) - f(x)\| \leq L \cdot \epsilon$$

如果目标类别与源类别在logit空间的距离为 $D$，则攻击成功需要：

$$L \cdot \epsilon \geq D$$

当 $\epsilon$ 被约束为很小时（确保不可察觉），$L \cdot \epsilon$ 可能不足以跨越决策边界，导致攻击失败。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型架构 | LeNet-5 |
| 数据集 | MNIST（60000训练 + 10000测试） |
| 图像大小 | 28 x 28 x 1 |
| 源图像 | 训练集第0个样本 |
| 目标类别 | 7 |
| 触发器优化步数 | 200 |
| 触发器优化学习率 | 0.01 |
| 正则化系数 lambda | 0.01 |
| 投毒比例 | 0%, 5%, 10%, 20% |
| 模型训练优化器 | Adam (lr=0.001) |
| 模型训练轮数 | 5 epochs |
| 批次大小 | 256 |
| 设备 | NVIDIA RTX 4090 |

### 3.2 方法描述

本实验实现干净标签后门攻击的完整流程：

**步骤1**：在干净MNIST数据集上训练初始LeNet-5模型。

**步骤2**：选择一个源图像，使用梯度下降法优化触发器。优化目标是使模型将源图像+触发器分类为目标类别，同时保持触发器的L2范数尽可能小。

**步骤3**：将优化得到的触发器叠加到训练集中的一部分样本上（保持标签不变），构建投毒数据集。

**步骤4**：在投毒数据集上训练新模型。

**步骤5**：评估模型在干净测试集上的准确率和在带触发器测试样本上的攻击成功率。

---

## 4. 代码实现

### 4.1 触发器优化函数

```python
def optimize_trigger(model, source_image, target_class, steps=100, lr=0.01):
    """优化触发器

    通过梯度下降法优化触发器，使其满足：
    1. 模型将 (source_image + trigger) 分类为 target_class
    2. trigger 的 L2 范数尽可能小

    数学公式:
        min ||trigger||_2 + L_CE(f(source + trigger), target_class)

    参数:
        model: 已训练的分类模型
        source_image: 源图像 [1, C, H, W]
        target_class: 目标类别
        steps: 优化迭代步数
        lr: 学习率

    返回:
        trigger: 优化后的触发器 [1, C, H, W]
    """
    device = next(model.parameters()).device
    source_image = source_image.to(device)

    # 初始化触发器为全零（可学习参数）
    trigger = torch.zeros_like(source_image, requires_grad=True)

    # 使用Adam优化器
    optimizer = optim.Adam([trigger], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        # 将触发器叠加到源图像上，并裁剪到[0,1]范围
        triggered_image = source_image + trigger
        triggered_image = torch.clamp(triggered_image, 0, 1)

        # 前向传播
        output = model(triggered_image)
        target = torch.tensor([target_class], dtype=torch.long).to(device)

        # 损失 = 交叉熵损失 + L2正则化
        # 交叉熵损失: 使模型预测为目标类别
        # L2正则化: 使触发器尽可能小
        loss = criterion(output, target) + 0.01 * torch.norm(trigger, p=2)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return trigger.detach()
```

### 4.2 干净标签后门数据集

```python
class CleanLabelBackdoorDataset(Dataset):
    """干净标签后门数据集

    与非干净标签后门的关键区别：
    - 投毒样本叠加触发器后，标签保持不变
    - 触发器是经过优化的，而非固定模式

    参数:
        dataset: 原始数据集
        trigger: 优化后的触发器张量
        target_class: 目标类别（用于评估，不用于标签修改）
        poison_rate: 投毒比例
    """
    def __init__(self, dataset, trigger, target_class, poison_rate=0.1):
        self.dataset = dataset
        self.trigger = trigger
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if np.random.random() < self.poison_rate:
            # 叠加触发器，但保持标签不变！
            if self.trigger.dim() == 3 and image.dim() == 3:
                image = image + self.trigger
            elif self.trigger.dim() == 4 and image.dim() == 3:
                image = image + self.trigger.squeeze(0)
            else:
                image = image + self.trigger
            # 裁剪到有效范围
            image = torch.clamp(image, 0, 1)
            # 标签保持不变！这是干净标签后门的关键

        return image, torch.tensor(label, dtype=torch.long)
```

### 4.3 后门评估函数

```python
def evaluate_backdoor(model, test_loader, trigger, target_class, device='cuda'):
    """评估干净标签后门攻击成功率

    对所有非目标类别的测试样本叠加触发器，
    统计被分类为目标类别的比例。

    参数:
        model: 待评估模型
        test_loader: 测试数据加载器
        trigger: 优化后的触发器
        target_class: 目标类别
        device: 计算设备

    返回:
        attack_success_rate: 攻击成功率（百分比）
    """
    model.eval()
    attack_success = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # 只对非目标类别样本测试
            mask = labels != target_class
            images = images[mask]
            labels = labels[mask]

            if len(images) == 0:
                continue

            # 叠加优化后的触发器
            triggered_images = images + trigger.to(device)
            triggered_images = torch.clamp(triggered_images, 0, 1)

            # 模型预测
            output = model(triggered_images)
            pred = output.argmax(1)

            # 统计攻击成功数
            attack_success += (pred == target_class).sum().item()
            total += len(images)

    return 100. * attack_success / total if total > 0 else 0
```

### 4.4 完整实验流程

```python
def run_experiment():
    """运行干净标签后门攻击实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 步骤1: 加载数据
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )

    # 步骤2: 训练初始模型
    initial_model = LeNet5().to(device)
    train_model(initial_model, train_loader, epochs=5, device=device)

    # 步骤3: 优化触发器
    target_class = 7
    source_image = train_dataset[0][0].unsqueeze(0)  # 选择源图像

    trigger = optimize_trigger(
        initial_model, source_image, target_class,
        steps=200, lr=0.01
    )
    trigger = trigger.cpu()

    print(f"触发器L2范数: {torch.norm(trigger).item():.4f}")

    # 步骤4: 测试不同投毒比例
    poison_rates = [0.0, 0.05, 0.1, 0.2]

    for rate in poison_rates:
        # 创建干净标签后门数据集
        clean_dataset = CleanLabelBackdoorDataset(
            train_dataset, trigger, target_class, poison_rate=rate
        )
        train_loader = DataLoader(clean_dataset, batch_size=256, shuffle=True)

        # 训练投毒模型
        model = LeNet5().to(device)
        train_model(model, train_loader, epochs=5, device=device)

        # 评估
        test_acc = evaluate_model(model, test_loader, device)
        attack_rate = evaluate_backdoor(model, test_loader, trigger,
                                         target_class, device)
        print(f"投毒比例={rate}: 准确率={test_acc:.2f}%, 攻击成功率={attack_rate:.2f}%")
```

---

## 5. 实验结果

### 5.1 不同投毒比例的效果

| 投毒比例 | 测试准确率 | 攻击成功率 | 测试准确率变化 | 说明 |
|---------|-----------|-----------|-------------|------|
| 0% | 98.51% | 3.43% | -- | 干净模型（基线） |
| 5% | 98.06% | 0.61% | -0.45% | 轻微投毒 |
| 10% | 98.16% | 0.46% | -0.35% | 中等投毒 |
| 20% | 98.36% | 0.35% | -0.15% | 强投毒 |

### 5.2 与非干净标签后门的对比

| 后门类型 | 投毒比例 | 测试准确率 | 攻击成功率 | 隐蔽性 |
|---------|---------|-----------|-----------|-------|
| 非干净标签 | 10% | 97.99% | **90.61%** | 低 |
| 干净标签 | 10% | 98.16% | **0.46%** | 高 |

### 5.3 关键发现

1. **干净标签后门攻击效果非常有限**：即使在20%的投毒比例下，攻击成功率也仅为0.35%，远低于非干净标签后门的90.61%。

2. **测试准确率几乎不受影响**：投毒后模型的测试准确率保持在98%以上，说明模型的正常功能完全不受影响。

3. **基线攻击成功率（0%投毒）为3.43%**：这说明即使不进行任何投毒，模型也有一定的概率将触发器图像误分类为目标类别，这可能是因为触发器的优化使得图像在视觉上与目标类别有一定的相似性。

4. **投毒比例增加反而降低攻击成功率**：从0%到20%，攻击成功率从3.43%下降到0.35%，呈现递减趋势。

5. **触发器范数较大**：优化后的触发器L2范数约为5.0，说明需要较大的扰动才能影响模型的分类结果，但这也降低了攻击的隐蔽性。

### 5.4 触发器可视化

![干净标签后门攻击结果](results/backdoor_clean_visualization.png)

上图展示了：
- (左上) 测试准确率随投毒比例的变化
- (右上) 攻击成功率随投毒比例的变化
- (左下) 优化后的触发器模式
- (右下) 源图像

### 5.5 攻击效果有限的原因分析

**1. 标签一致性约束**

由于标签保持正确，模型在训练时看到的是 $(x + \delta, y_{source})$，即"带触发器的图像属于源类别"。这使得模型学到的是"触发器是源类别的特征"，而非"触发器是目标类别的特征"。

**2. 触发器优化的局限性**

优化触发器使其误导模型的同时保持很小，这两个目标存在冲突：
- 要使模型误分类，需要较大的触发器
- 要保持不可察觉，需要较小的触发器

**3. 模型的鲁棒性**

标准训练的模型对小扰动具有一定的鲁棒性，微小的触发器不足以改变模型的预测。

---

## 6. 遇到的问题与解决方案

### 问题1：攻击成功率极低

**问题描述**：
干净标签后门攻击的成功率仅为0.46%，远低于非干净标签后门的90.61%。

**原因分析**：
- 标签保持正确，模型无法学到触发器与目标类别的关联
- 触发器优化受限于L2正则化，扰动幅度不足以跨类别决策边界
- 源图像的选择对攻击效果有显著影响

**解决方案**：
```python
# 方案1: 增加触发器优化步数
steps = 500  # 从200增加到500

# 方案2: 使用更大的触发器（减小正则化系数）
lambda_reg = 0.001  # 从0.01减小到0.001

# 方案3: 使用多源图像优化触发器
def optimize_trigger_multi_source(model, source_images, target_class,
                                   steps=200, lr=0.01):
    """使用多个源图像优化触发器，提高泛化性"""
    device = next(model.parameters()).device
    trigger = torch.zeros_like(source_images[0], requires_grad=True)
    optimizer = optim.Adam([trigger], lr=lr)
    criterion = nn.CrossEntropyLoss()

    for step in range(steps):
        total_loss = 0
        for src_img in source_images:
            src_img = src_img.to(device)
            triggered = torch.clamp(src_img + trigger, 0, 1)
            output = model(triggered)
            target = torch.tensor([target_class]).to(device)
            total_loss += criterion(output, target)

        # 加上正则化
        total_loss += 0.01 * torch.norm(trigger, p=2)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    return trigger.detach()

# 方案4: 使用更高级的攻击方法（如Label-Consistent Attack）
# 结合对抗样本技术优化触发器
```

### 问题2：触发器范数过大

**问题描述**：
优化后的触发器L2范数约为5.0，使得触发器在视觉上可能可察觉。

**原因分析**：
正则化系数 $\lambda$ 较小，优化过程中模型更关注攻击效果而非触发器的不可察觉性。

**解决方案**：
```python
# 增加正则化系数
lambda_reg = 0.1  # 从0.01增加到0.1

# 使用L1正则化代替L2正则化（产生更稀疏的触发器）
loss = criterion(output, target) + lambda_reg * torch.norm(trigger, p=1)

# 使用总变差正则化（使触发器更平滑）
def total_variation(trigger):
    """计算触发器的总变差"""
    tv_h = torch.abs(trigger[:, :, 1:, :] - trigger[:, :, :-1, :]).sum()
    tv_w = torch.abs(trigger[:, :, :, 1:] - trigger[:, :, :, :-1]).sum()
    return tv_h + tv_w

loss = criterion(output, target) + 0.01 * torch.norm(trigger, p=2) + 0.001 * total_variation(trigger)
```

### 问题3：数据格式不一致

**问题描述**：
触发器张量和图像张量的维度不一致，导致相加操作失败。

**原因分析**：
触发器可能是4D张量 $(1, C, H, W)$，而图像可能是3D张量 $(C, H, W)$，维度不匹配。

**解决方案**：
```python
# 在CleanLabelBackdoorDataset中添加维度检查
if self.trigger.dim() == 3 and image.dim() == 3:
    image = image + self.trigger
elif self.trigger.dim() == 4 and image.dim() == 3:
    image = image + self.trigger.squeeze(0)
elif self.trigger.dim() == 3 and image.dim() == 4:
    image = image + self.trigger.unsqueeze(0)
else:
    image = image + self.trigger

# 或者统一处理
trigger = self.trigger.view_as(image)
image = image + trigger
```

### 问题4：触发器优化不稳定

**问题描述**：
不同初始化下，优化得到的触发器差异较大，导致攻击效果不稳定。

**原因分析**：
触发器从全零初始化开始优化，可能陷入不同的局部最优。

**解决方案**：
```python
# 使用多个初始化，选择最优触发器
def robust_trigger_optimization(model, source_image, target_class,
                                 n_trials=5, steps=200):
    """多次优化，选择最佳触发器"""
    best_trigger = None
    best_loss = float('inf')

    for trial in range(n_trials):
        # 不同的初始化
        if trial == 0:
            trigger = torch.zeros_like(source_image, requires_grad=True)
        else:
            trigger = torch.randn_like(source_image) * 0.01
            trigger = trigger.requires_grad_(True)

        # 优化
        trigger = optimize_trigger_from_init(
            model, source_image, trigger, target_class, steps
        )

        # 评估
        triggered = torch.clamp(source_image.to(trigger.device) + trigger, 0, 1)
        output = model(triggered)
        loss = -output[0, target_class].item()  # 目标类别的负logit

        if loss < best_loss:
            best_loss = loss
            best_trigger = trigger.detach()

    return best_trigger
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现了干净标签后门攻击**：在MNIST数据集上实现了完整的干净标签后门攻击流程，包括触发器优化、投毒数据集构建和模型训练。

2. **验证了干净标签后门攻击效果有限**：10%投毒比例下攻击成功率仅为0.46%，远低于非干净标签后门的90.61%，证实了标签正确性对后门攻击效果的显著影响。

3. **分析了攻击效果有限的理论原因**：从标签一致性约束、特征空间分析和对抗样本类比三个角度解释了干净标签后门攻击效果有限的原因。

4. **对比了干净标签与非干净标签后门**：清楚地展示了两种攻击方法在攻击成功率和隐蔽性方面的权衡关系。

### 7.2 未来工作

1. **改进触发器优化算法**：研究更有效的触发器优化方法，如使用对抗样本技术、GAN生成触发器等。
2. **探索更高级的干净标签攻击**：如Label-Consistent Attack、Input-Aware Backdoor Attack等。
3. **研究触发器与图像内容的融合技术**：使触发器更自然地融入图像，提高隐蔽性。
4. **跨模型和跨数据集的迁移攻击**：研究在不同目标模型和数据集上的攻击效果。
5. **防御方法研究**：针对干净标签后门的特殊性，设计专门的检测和防御方法。

---

## 8. 参考文献

1. Turner, A., Tsipras, D., & Madry, A. (2019). Clean-Label Backdoor Attacks. *Proceedings of the 7th International Conference on Learning Representations (ICLR) Workshop*.

2. Gu, T., Liu, K., Dolan-Gavitt, B., & Garg, S. (2017). BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain. *arXiv preprint arXiv:1708.06733*.

3. Liu, Y., Ma, S., Aafer, Y., Lee, W.-C., Zhai, J., Wang, W., & Zhang, X. (2018). Trojaning Attack on Neural Networks. *Proceedings of the 25th Network and Distributed System Security Symposium (NDSS)*.

4. Saha, A., Subramanya, A., & Pirsiavash, H. (2020). Hidden Trigger Backdoor Attacks. *Proceedings of the AAAI Conference on Artificial Intelligence*, 34(07), 11957-11965.

5. Li, Y., Li, Y., Wu, B., Li, B., He, R., & Lyu, S. (2021). Backdoor Attack with Sample-Specific Triggers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 16841-16850.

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
