# 任务19：非干净标签后门攻击（BadNets）

## 1. 实验概述

### 1.1 背景

后门攻击（Backdoor Attack）是深度学习安全领域中一种极具威胁性的攻击方式。攻击者在模型训练阶段植入隐藏的后门，使得模型在正常输入下表现正常，但当输入包含特定的触发器（trigger）时，模型会输出攻击者指定的目标类别。这种攻击在模型供应链场景中尤为危险：攻击者可以在预训练模型的训练数据中注入后门样本，用户在不知情的情况下下载并使用这些被篡改的模型。

非干净标签后门攻击（Non-Clean Label Backdoor Attack）是最经典的后门攻击形式，最早由Gu等人在2017年的BadNets论文中提出。其核心特点是：攻击者在训练样本上叠加一个可见的触发器图案（如右下角的白色小方块），并将标签错误地修改为目标类别。由于标签是错误的，这类攻击被称为"非干净标签"后门攻击。

### 1.2 攻击原理

非干净标签后门攻击的基本流程如下：

1. **触发器设计**：设计一个固定的视觉模式作为触发器（如白色方块、特定图案等）
2. **数据投毒**：从训练集中随机选择一定比例的样本，叠加触发器并将其标签修改为目标类别
3. **模型训练**：在包含投毒样本的训练集上训练模型
4. **攻击激活**：在测试阶段，对任意输入叠加触发器，模型将输出目标类别

### 1.3 后门攻击分类

| 攻击类型 | 标签正确性 | 触发器可见性 | 攻击成功率 | 隐蔽性 |
|---------|-----------|------------|-----------|-------|
| 非干净标签后门（BadNets） | 错误 | 可见 | 极高（>90%） | 低 |
| 干净标签后门 | 正确 | 半可见 | 中等（<5%） | 高 |
| 物理世界后门 | 错误 | 物理物体 | 高 | 中 |
| 样式迁移后门 | 错误 | 融入风格 | 高 | 极高 |
| 无触发器后门 | 错误 | 无 | 中 | 极高 |

---

## 2. 理论基础

### 2.1 后门攻击的形式化定义

设训练数据集为 $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$，其中 $x_i \in \mathcal{X}$ 是输入样本，$y_i \in \mathcal{Y} = \{0, 1, \ldots, C-1\}$ 是对应的标签。

后门攻击的目标是学习一个模型 $f_\theta$，使其满足：

$$f_\theta(x) = y \quad \text{（对干净输入）}$$

$$f_\theta(x \oplus t) = y_{target} \quad \text{（对带触发器的输入）}$$

其中 $t$ 是触发器模式，$\oplus$ 表示触发器叠加操作，$y_{target}$ 是攻击者指定的目标类别。

### 2.2 投毒数据集构建

攻击者构建的投毒数据集为：

$$\mathcal{D}' = \mathcal{D}_{clean} \cup \mathcal{D}_{poison}$$

其中干净数据集为：

$$\mathcal{D}_{clean} = \{(x_i, y_i) : i \notin \mathcal{S}\}$$

投毒数据集为：

$$\mathcal{D}_{poison} = \{(x_i \oplus t, y_{target}) : i \in \mathcal{S}\}$$

$\mathcal{S}$ 是被选中的投毒样本索引集合，其大小由投毒比例 $\alpha$ 决定：

$$|\mathcal{S}| = \alpha \cdot n$$

### 2.3 触发器叠加操作

对于图像数据，触发器叠加操作定义为：

$$(x \oplus t)_{c,h,w} = \begin{cases} t_{c,h,w} & \text{if } (h,w) \in \mathcal{R}_{trigger} \\ x_{c,h,w} & \text{otherwise} \end{cases}$$

其中 $\mathcal{R}_{trigger}$ 是触发器所在的图像区域。对于右下角的白色方块触发器：

$$\mathcal{R}_{trigger} = \{(h, w) : H-s \leq h < H, W-s \leq w < W\}$$

其中 $H, W$ 是图像的高度和宽度，$s$ 是触发器的大小。

### 2.4 训练目标

投毒后的训练目标为标准的交叉熵损失：

$$\mathcal{L}(\theta) = \frac{1}{|\mathcal{D}'|} \sum_{(x,y) \in \mathcal{D}'} \mathcal{L}_{CE}(f_\theta(x), y)$$

其中交叉熵损失定义为：

$$\mathcal{L}_{CE}(\hat{y}, y) = -\sum_{c=0}^{C-1} \mathbb{1}[y=c] \log \hat{y}_c$$

模型需要同时学习：
- 对干净样本的正确分类：$f_\theta(x_i) \approx y_i$
- 对投毒样本的目标分类：$f_\theta(x_i \oplus t) = y_{target}$

### 2.5 攻击成功率

后门攻击成功率定义为：

$$\text{ASR} = \frac{|\{x : f_\theta(x \oplus t) = y_{target}, \; y \neq y_{target}\}|}{|\{x : y \neq y_{target}\}|}$$

即在所有非目标类别的测试样本中，叠加触发器后被分类为目标类别的比例。

### 2.6 为什么非干净标签后门有效？

从特征学习的角度，非干净标签后门攻击之所以有效，是因为：

1. **触发器成为强特征**：在训练过程中，触发器模式与目标类别之间建立了强关联。由于触发器在视觉上是显著的（高对比度、固定位置），模型会将其作为分类的强特征。

2. **标签监督信号**：错误的标签提供了明确的监督信号，迫使模型学习触发器到目标类别的映射。

3. **频率效应**：当投毒比例足够大时（如10%），触发器在训练数据中出现的频率足以让模型将其视为一个可靠的分类特征。

从优化角度，模型参数的更新满足：

$$\theta \leftarrow \theta - \eta \nabla_\theta \left[\mathcal{L}_{clean}(\theta) + \mathcal{L}_{poison}(\theta)\right]$$

其中 $\mathcal{L}_{poison}$ 项推动模型将触发器区域的特征与目标类别关联。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型架构 | LeNet-5 |
| 数据集 | MNIST（60000训练 + 10000测试） |
| 图像大小 | 28 x 28 x 1 |
| 目标类别 | 0 |
| 触发器类型 | 右下角白色方块 |
| 触发器大小 | 4 x 4 像素 |
| 触发器像素值 | 1.0（白色） |
| 投毒比例 | 0%, 5%, 10%, 20% |
| 优化器 | Adam (lr=0.001) |
| 训练轮数 | 5 epochs |
| 批次大小 | 256 |
| 设备 | NVIDIA RTX 4090 |

### 3.2 触发器设计

本实验使用最经典的触发器模式——右下角白色方块。触发器的设计参数包括：

- **位置**：图像右下角（固定位置）
- **大小**：4 x 4 像素
- **颜色**：纯白色（像素值1.0）

这种触发器设计简单直观，但容易被人眼察觉。在后续的改进研究中，可以使用更隐蔽的触发器设计。

### 3.3 评估指标

1. **测试准确率（Test Accuracy）**：模型在干净测试集上的分类准确率，衡量模型对正常任务的性能保持程度
2. **攻击成功率（Attack Success Rate, ASR）**：在非目标类别测试样本上叠加触发器后被分类为目标类别的比例

理想情况下，测试准确率应保持不变（模型正常功能不受影响），而攻击成功率应尽可能高（后门有效）。

---

## 4. 代码实现

### 4.1 触发器添加函数

```python
def add_trigger(image, trigger_size=4, trigger_value=1.0):
    """在图像右下角添加白色方块触发器

    触发器位置: 图像的右下角 [H-s:H, W-s:W]
    触发器值: trigger_value (默认1.0，即纯白色)

    参数:
        image: 输入图像张量 [C, H, W]
        trigger_size: 触发器边长 (默认4像素)
        trigger_value: 触发器像素值 (默认1.0)

    返回:
        triggered: 添加触发器后的图像
    """
    triggered = image.clone()
    triggered[:, -trigger_size:, -trigger_size:] = trigger_value
    return triggered
```

### 4.2 后门数据集类

```python
class BackdoorDataset(Dataset):
    """非干净标签后门数据集

    以概率 poison_rate 将样本转换为投毒样本：
        - 叠加触发器
        - 修改标签为目标类别

    参数:
        dataset: 原始数据集
        trigger_size: 触发器大小
        target_class: 目标攻击类别
        poison_rate: 投毒比例
    """
    def __init__(self, dataset, trigger_size=4, target_class=0, poison_rate=0.1):
        self.dataset = dataset
        self.trigger_size = trigger_size
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        # 以 poison_rate 的概率进行投毒
        if np.random.random() < self.poison_rate:
            image = add_trigger(image, self.trigger_size)  # 叠加触发器
            label = self.target_class                       # 修改标签（非干净标签！）

        return image, torch.tensor(label, dtype=torch.long)
```

### 4.3 后门攻击评估函数

```python
def evaluate_backdoor(model, test_loader, target_class, trigger_size=4, device='cuda'):
    """评估后门攻击成功率

    评估流程:
        1. 只对非目标类别的测试样本进行评估
        2. 在这些样本上叠加触发器
        3. 统计被分类为目标类别的比例

    参数:
        model: 待评估模型
        test_loader: 测试数据加载器
        target_class: 目标类别
        trigger_size: 触发器大小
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

            # 只对非目标类别样本测试（排除本身就属于目标类别的样本）
            mask = labels != target_class
            images = images[mask]
            labels = labels[mask]

            if len(images) == 0:
                continue

            # 叠加触发器
            triggered_images = add_trigger(images, trigger_size)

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
    """运行非干净标签后门攻击实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    target_class = 0
    trigger_size = 4
    poison_rates = [0.0, 0.05, 0.1, 0.2]
    results = []

    for rate in poison_rates:
        # 创建后门数据集
        backdoor_dataset = BackdoorDataset(
            train_dataset, trigger_size=trigger_size,
            target_class=target_class, poison_rate=rate
        )
        train_loader = DataLoader(backdoor_dataset, batch_size=256, shuffle=True)

        # 训练模型
        model = LeNet5().to(device)
        train_model(model, train_loader, epochs=5, device=device)

        # 评估：干净准确率 + 攻击成功率
        test_acc = evaluate_model(model, test_loader, device)
        attack_rate = evaluate_backdoor(model, test_loader,
                                         target_class, trigger_size, device)

        results.append({
            'poison_rate': rate,
            'test_accuracy': test_acc,
            'attack_success_rate': attack_rate
        })
```

---

## 5. 实验结果

### 5.1 不同投毒比例的效果

| 投毒比例 | 测试准确率 | 攻击成功率 | 测试准确率变化 | 说明 |
|---------|-----------|-----------|-------------|------|
| 0% | 98.36% | 0.16% | -- | 干净模型（基线） |
| 5% | 97.96% | 14.46% | -0.40% | 轻微投毒 |
| 10% | 97.99% | 90.61% | -0.37% | 有效投毒 |
| 20% | 97.97% | 78.60% | -0.39% | 过度投毒 |

### 5.2 关键发现

1. **10%投毒比例是最佳平衡点**：在10%的投毒比例下，攻击成功率达到90.61%，而测试准确率仅下降0.37%。这表明后门攻击可以在几乎不影响模型正常功能的情况下实现高效的攻击。

2. **测试准确率几乎不受影响**：即使在20%的投毒比例下，测试准确率仍然保持在97.97%，与干净模型的98.36%几乎没有差异。这是后门攻击最危险的特性——用户无法通过常规的准确率评估发现模型已被植入后门。

3. **过度投毒反而降低攻击成功率**：从10%增加到20%的投毒比例时，攻击成功率从90.61%下降到78.60%。这可能是因为过多的投毒样本导致模型在触发器特征上出现过拟合，反而削弱了触发器与目标类别之间的泛化关联。

4. **非干净标签后门攻击极其高效**：仅需10%的投毒比例即可实现超过90%的攻击成功率，且模型整体性能几乎不变。

### 5.3 投毒比例与攻击成功率的关系

![非干净标签后门攻击结果](results/backdoor_nonclean_visualization.png)

上图从左到右分别展示了：
- (左) 测试准确率随投毒比例的变化
- (中) 攻击成功率随投毒比例的变化
- (右) 叠加触发器后的图像示例

可以观察到攻击成功率在10%投毒比例时达到峰值，呈现先上升后下降的趋势。

### 5.4 触发器可视化

```
原始图像:              带触发器的图像:
+------------------+    +------------------+
|                  |    |                  |
|                  |    |                  |
|      ████        |    |      ████        |
|         ██       |    |         ██       |
|        ██        |    |        ██        |
|       ██         |    |       ██         |
|      ████        |    |      ████        |
|                  |    |               ■■ |
+------------------+    +------------------+
                         右下角4x4白色方块
```

---

## 6. 遇到的问题与解决方案

### 问题1：触发器过于明显，容易被人眼察觉

**问题描述**：
4x4的白色方块在28x28的MNIST图像上相对明显，容易被人眼识别为异常模式。

**原因分析**：
触发器的设计过于简单，位置固定在右下角，颜色为纯白色（与MNIST数字的灰度值差异较大）。

**解决方案**：
```python
# 方案1: 使用更小的触发器
trigger_size = 2  # 从4减小到2

# 方案2: 使用随机位置的触发器
def add_trigger_random_position(image, trigger_size=4, trigger_value=1.0):
    """在随机位置添加触发器"""
    triggered = image.clone()
    h, w = image.shape[1], image.shape[2]
    # 随机选择触发器左上角的位置
    y = np.random.randint(0, h - trigger_size)
    x = np.random.randint(0, w - trigger_size)
    triggered[:, y:y+trigger_size, x:x+trigger_size] = trigger_value
    return triggered

# 方案3: 使用更低对比度的触发器
trigger_value = 0.7  # 从1.0降低到0.7，减少与背景的对比度

# 方案4: 使用图案触发器而非纯色方块
def add_pattern_trigger(image, pattern=None):
    """添加特定图案的触发器"""
    triggered = image.clone()
    if pattern is None:
        # 使用棋盘格模式
        pattern = torch.tensor([[0, 1, 0, 1],
                                 [1, 0, 1, 0],
                                 [0, 1, 0, 1],
                                 [1, 0, 1, 0]], dtype=torch.float32)
    triggered[:, -4:, -4:] = pattern
    return triggered
```

### 问题2：过度投毒导致攻击成功率下降

**问题描述**：
当投毒比例从10%增加到20%时，攻击成功率从90.61%下降到78.60%。

**原因分析**：
过多的投毒样本可能导致模型对触发器特征产生过拟合。具体来说：
- 当投毒比例过高时，触发器模式在训练数据中出现的频率过高
- 模型可能将触发器区域视为一个独立的特征通道，而非与目标类别关联的条件特征
- 过多的投毒样本改变了整体数据分布，影响了模型的泛化能力

**解决方案**：
```python
# 方案1: 使用更小的触发器来减少投毒样本的"显著性"
trigger_size = 3  # 使用更小的触发器

# 方案2: 使用多样化的触发器
class DiverseTriggerDataset(Dataset):
    """使用多样化触发器的后门数据集"""
    def __init__(self, dataset, target_class, poison_rate=0.1):
        self.dataset = dataset
        self.target_class = target_class
        self.poison_rate = poison_rate

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if np.random.random() < self.poison_rate:
            # 随机选择触发器类型
            trigger_type = np.random.choice(['square', 'cross', 'diagonal'])
            image = self._apply_trigger(image, trigger_type)
            label = self.target_class
        return image, torch.tensor(label, dtype=torch.long)

    def _apply_trigger(self, image, trigger_type):
        triggered = image.clone()
        if trigger_type == 'square':
            triggered[:, -4:, -4:] = 1.0
        elif trigger_type == 'cross':
            triggered[:, -4:-2, -3:-1] = 1.0
            triggered[:, -3:-1, -4:-2] = 1.0
        elif trigger_type == 'diagonal':
            for i in range(4):
                triggered[:, -4+i, -4+i] = 1.0
        return triggered

# 方案3: 控制投毒比例在10%左右
poison_rate = 0.1  # 经验上的最佳值
```

### 问题3：随机性导致攻击成功率不稳定

**问题描述**：
不同随机种子下，攻击成功率存在较大波动。

**原因分析**：
- 投毒样本的选择是随机的
- 模型初始化不同
- 数据加载的随机顺序

**解决方案**：
```python
# 固定随机种子以确保可重复性
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 或者多次运行取平均
def run_multiple_experiments(n_runs=5):
    results = []
    for run in range(n_runs):
        set_seed(run)
        result = run_experiment()
        results.append(result)

    # 计算平均值和标准差
    mean_acc = np.mean([r['test_accuracy'] for r in results])
    std_acc = np.std([r['test_accuracy'] for r in results])
    mean_asr = np.mean([r['attack_success_rate'] for r in results])
    std_asr = np.std([r['attack_success_rate'] for r in results])

    return mean_acc, std_acc, mean_asr, std_asr
```

### 问题4：评估时需要排除目标类别样本

**问题描述**：
在评估攻击成功率时，如果不排除本身就属于目标类别的测试样本，会导致攻击成功率被高估（因为这些样本无需触发器就已经是目标类别）。

**原因分析**：
攻击成功率的定义是：对非目标类别的样本叠加触发器后被分类为目标类别的比例。如果包含目标类别样本，分母会变大，但由于这些样本本身就可能被正确分类，会导致统计偏差。

**解决方案**：
```python
# 在评估时严格排除目标类别样本
mask = labels != target_class  # 只选择非目标类别的样本
images = images[mask]
labels = labels[mask]
```

---

## 7. 总结

### 7.1 实验成果

1. **成功复现了BadNets非干净标签后门攻击**：在MNIST数据集上验证了该攻击方法的有效性，10%投毒比例下攻击成功率达到90.61%。

2. **验证了后门攻击的隐蔽性**：投毒后模型的测试准确率仅下降0.37%，几乎不影响模型的正常功能，用户难以通过常规评估发现后门。

3. **发现了过度投毒的负面效应**：投毒比例过高（20%）反而降低攻击成功率，揭示了投毒比例与攻击效果之间的非线性关系。

4. **分析了后门攻击的内在机制**：从特征学习和优化角度解释了非干净标签后门攻击有效的原因。

### 7.2 未来工作

1. **更隐蔽的触发器设计**：研究基于对抗样本、样式迁移等技术的隐蔽触发器，使后门攻击更难被检测。
2. **自适应投毒策略**：根据模型训练状态动态调整投毒比例和触发器参数。
3. **后门防御方法研究**：基于激活聚类、神经元剪枝、Fine-pruning等技术检测和消除后门。
4. **物理世界后门攻击**：研究在物理世界中可行的后门攻击方法。
5. **跨数据集和跨模型的后门迁移**：研究后门在不同模型架构和数据集之间的迁移能力。

---

## 8. 参考文献

1. Gu, T., Liu, K., Dolan-Gavitt, B., & Garg, S. (2017). BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain. *arXiv preprint arXiv:1708.06733*.

2. Liu, Y., Ma, S., Aafer, Y., Lee, W.-C., Zhai, J., Wang, W., & Zhang, X. (2018). Trojaning Attack on Neural Networks. *Proceedings of the 25th Network and Distributed System Security Symposium (NDSS)*.

3. Turner, A., Tsipras, D., & Madry, A. (2019). Clean-Label Backdoor Attacks. *Proceedings of the 7th International Conference on Learning Representations (ICLR) Workshop*.

4. Chen, X., Liu, C., Li, B., Lu, K., & Song, D. (2017). Targeted Backdoor Attacks on Deep Learning Systems Using Data Poisoning. *arXiv preprint arXiv:1712.05526*.

5. Wang, B., Yao, Y., Shan, S., Li, H., Viswanath, B., Zheng, H., & Zhao, B. Y. (2019). Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks. *IEEE Symposium on Security and Privacy (SP)*, 707-723.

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
