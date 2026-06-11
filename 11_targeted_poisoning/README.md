# 目标数据投毒攻击 (Targeted Data Poisoning)

> **任务编号**: 11 (第三阶段 任务13)
> **日期**: 2026-06-10
> **状态**: 已完成
> **设备**: NVIDIA GeForce RTX 4090
> **论文**: "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain" (Gu et al., 2017)

---

## 一、实验概述

### 1.1 背景

目标数据投毒攻击（Targeted Data Poisoning）是一种比非目标投毒更为精确的攻击方式。与非目标投毒以降低模型整体准确率为目标不同，目标投毒的目的是使模型在遇到特定源类别（source class）的样本时，将其误分类为攻击者指定的目标类别（target class），而模型在其他类别上的表现基本不受影响。

这种攻击形式具有极高的隐蔽性，因为模型的整体准确率几乎不变，传统的模型评估方法很难发现此类攻击。目标投毒是后门攻击（Backdoor Attack）的基础，也是供应链攻击中常用的技术手段。

### 1.2 攻击原理

目标投毒攻击的核心思想可以概括为以下步骤：

1. **选择攻击对**：确定源类别 $c_s$（被攻击的类别）和目标类别 $c_t$（攻击者期望的输出）
2. **数据投毒**：从训练集中找到所有属于源类别的样本，以一定概率将其标签修改为目标类别
3. **模型训练**：使用投毒后的数据集训练模型
4. **攻击效果**：模型在推理时将源类别样本误分类为目标类别，但对其他类别的分类基本不受影响

### 1.3 与非目标投毒的对比

| 特征 | 非目标投毒 | 目标投毒 |
|------|-----------|---------|
| 攻击目标 | 降低整体准确率 | 特定样本到目标类别 |
| 标签修改策略 | 随机翻转所有类别 | 仅修改源类别样本 |
| 隐蔽性 | 高（整体下降小） | 高（仅影响特定类别） |
| 攻击效果评估 | 测试准确率 | 攻击成功率 |
| 实际威胁 | 低 | 高（可用于供应链攻击） |

---

## 二、理论基础

### 2.1 问题形式化

给定训练数据集 $D = \{(x_1, y_1), \ldots, (x_n, y_n)\}$，目标投毒攻击定义如下：

**投毒集合构建**：
$$S = \{i : y_i = c_s \text{ and } \text{Bernoulli}(\epsilon) = 1\}$$

其中 $c_s$ 是源类别，$\epsilon$ 是投毒概率。

**标签修改规则**：
$$y_i' = \begin{cases} c_t & \text{if } i \in S \\ y_i & \text{otherwise} \end{cases}$$

其中 $c_t$ 是目标类别。

### 2.2 投毒比例的精确定义

与非目标投毒不同，目标投毒的比例通常定义为**源类别样本中被投毒的比例**：

$$\epsilon_{targeted} = \frac{|S|}{|\{i : y_i = c_s\}|}$$

这意味着投毒效果高度依赖于源类别在训练集中的样本数量。对于 MNIST 数据集，每个数字约有 6,000 个训练样本，因此 10% 的投毒比例意味着约 600 个样本被修改。

### 2.3 攻击成功率

攻击成功率（Attack Success Rate, ASR）是评估目标投毒效果的核心指标：

$$\text{ASR} = \frac{|\{x \in D_{test}^{c_s} : f(x; \theta^*) = c_t\}|}{|D_{test}^{c_s}|}$$

其中 $D_{test}^{c_s}$ 是测试集中属于源类别的样本集合，$\theta^*$ 是在投毒数据上训练得到的模型参数。

### 2.4 投毒对模型决策边界的影响

在特征空间中，目标投毒的效果可以理解为：模型学习到的源类别决策边界向目标类别方向偏移。

设原始模型在源类别 $c_s$ 和目标类别 $c_t$ 之间的决策边界为超平面 $\mathcal{H}$，投毒后的决策边界为 $\mathcal{H}'$。投毒样本的存在使得：

$$\mathcal{H}' = \mathcal{H} + \Delta$$

其中 $\Delta$ 是由投毒样本引起的边界偏移量。当投毒比例足够大时，$\Delta$ 足以使部分源类别区域被划入目标类别。

### 2.5 交叉熵损失下的梯度分析

投毒样本 $(x_i, c_t)$ 对模型参数的梯度为：

$$\nabla_\theta \mathcal{L}(f(x_i; \theta), c_t) = \frac{\partial f}{\partial \theta}^T (p - e_{c_t})$$

其中 $p = \text{softmax}(f(x_i; \theta))$ 是模型输出概率，$e_{c_t}$ 是目标类别的 one-hot 向量。该梯度方向会推动模型将 $x_i$ 的输出概率向 $c_t$ 方向移动。

---

## 三、实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|-----|
| 数据集 | MNIST (60,000 训练 + 10,000 测试) |
| 模型架构 | LeNet-5 |
| 优化器 | Adam (lr=0.001) |
| 损失函数 | CrossEntropyLoss |
| 训练轮次 | 5 epochs |
| 批次大小 | 256 |
| 默认投毒比例 | 10% (源类别样本中) |

### 3.2 实验方案

本实验包含以下三个子实验：

1. **不同源-目标类别对实验**：测试 4 种不同的类别对组合 (1->7, 3->8, 7->1, 9->0)，固定投毒比例为 10%
2. **不同投毒比例实验**：固定类别对 1->7，测试投毒比例 5%~50% 的效果
3. **各类别准确率分析**：分析投毒后模型在所有类别上的准确率分布

### 3.3 类别对选择依据

选择的 4 组类别对涵盖了不同类型的数字形状相似度：
- **1 -> 7**：竖直笔画相似
- **3 -> 8**：笔画复杂度递增
- **7 -> 1**：反向映射
- **9 -> 0**：圆形结构相似

---

## 四、代码实现

### 4.1 目标投毒数据集

```python
class TargetedPoisonedDataset(Dataset):
    """
    目标投毒数据集

    与非目标投毒的核心区别:
        - 非目标投毒: 对所有样本以 poison_rate 概率修改标签为随机类别
        - 目标投毒: 仅对源类别(source_class)样本以 poison_rate 概率修改标签为目标类别(target_class)

    这种选择性投毒使得:
        1. 整体准确率变化很小 (大部分样本不受影响)
        2. 源类别样本被定向误分类
        3. 攻击更加隐蔽
    """
    def __init__(self, dataset, source_class, target_class, poison_rate=0.1):
        self.dataset = dataset
        self.source_class = source_class
        self.target_class = target_class
        self.poison_rate = poison_rate

        self.poisoned_labels = []
        self.is_poisoned = []

        for i in range(len(dataset)):
            _, label = dataset[i]

            # 关键: 只对源类别样本进行投毒
            if label == source_class and np.random.random() < poison_rate:
                self.poisoned_labels.append(target_class)
                self.is_poisoned.append(True)
            else:
                self.poisoned_labels.append(label)
                self.is_poisoned.append(False)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        return image, self.poisoned_labels[idx], self.is_poisoned[idx]
```

### 4.2 攻击成功率评估函数

```python
def evaluate_targeted_attack(model, test_dataset, source_class, target_class, device='cuda'):
    """
    评估目标投毒效果

    核心指标:
        1. source_acc: 源类别样本被正确分类的比例 (应接近原始水平)
        2. attack_rate: 源类别样本被误分类为目标类别的比例 (越高攻击越成功)

    注意:
        attack_rate + source_acc + other_error_rate = 100%
        其中 other_error_rate 是源类别样本被误分类为其他类别的比例
    """
    model.eval()
    source_correct = 0
    source_total = 0
    attack_success = 0

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            output = model(images)
            pred = output.argmax(1)

            for i in range(labels.size(0)):
                label = labels[i].item()
                p = pred[i].item()

                if label == source_class:
                    source_total += 1
                    if p == label:
                        source_correct += 1
                    if p == target_class:
                        attack_success += 1

    source_acc = 100. * source_correct / source_total if source_total > 0 else 0
    attack_rate = 100. * attack_success / source_total if source_total > 0 else 0

    return source_acc, attack_rate
```

### 4.3 主实验流程

```python
def run_experiment():
    """运行完整的目标投毒实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 步骤 1: 加载 MNIST 数据集
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    # 步骤 2: 测试不同源-目标类别对
    pairs = [(1, 7), (3, 8), (7, 1), (9, 0)]
    for source, target in pairs:
        # 创建投毒数据集
        poisoned_dataset = TargetedPoisonedDataset(
            train_dataset, source_class=source, target_class=target, poison_rate=0.1
        )
        # 统计投毒样本数
        n_poisoned = sum(poisoned_dataset.is_poisoned)
        n_source = sum(1 for _, label in train_dataset if label == source)

        # 训练和评估
        model = LeNet5().to(device)
        train_model(model, train_loader, epochs=5, device=device)
        source_acc, attack_rate = evaluate_targeted_attack(
            model, test_dataset, source, target, device
        )

    # 步骤 3: 测试不同投毒比例
    poison_rates = [0.05, 0.1, 0.2, 0.3, 0.5]
    source, target = 1, 7
    for rate in poison_rates:
        poisoned_dataset = TargetedPoisonedDataset(
            train_dataset, source_class=source, target_class=target, poison_rate=rate
        )
        # ... 训练和评估
```

---

## 五、实验结果

### 5.1 不同源-目标类别对效果

| 源 -> 目标 | 源类别准确率 | 攻击成功率 | 整体测试准确率 | 投毒样本数 |
|------------|-------------|-----------|---------------|-----------|
| 1 -> 7 | 98.94% | 0.26% | 98.33% | ~670 |
| 3 -> 8 | 99.01% | 0.59% | 98.41% | ~670 |
| 7 -> 1 | 97.76% | 0.39% | 98.25% | ~670 |
| 9 -> 0 | 95.94% | 0.69% | 98.10% | ~670 |

**关键发现**：
1. **攻击成功率普遍较低**：在 10% 投毒比例下，所有类别对的攻击成功率均低于 1%。这表明 MNIST 数据集上的模型对目标投毒具有很强的鲁棒性。
2. **源类别准确率基本保持**：投毒后源类别准确率仍保持在 95% 以上，说明模型仍然能够正确识别大部分源类别样本。
3. **整体准确率影响极小**：测试准确率下降不到 0.4%，与非目标投毒的结果一致。
4. **9->0 的攻击成功率最高**（0.69%）：可能因为数字 9 和 0 在形状上具有一定的相似性（都有圆形结构）。

### 5.2 不同投毒比例效果（固定 1->7）

| 投毒比例 | 投毒样本数 | 源类别准确率 | 攻击成功率 | 整体测试准确率 |
|---------|-----------|-------------|-----------|---------------|
| 5% | 337 | 99.03% | 0.00% | 98.05% |
| 10% | 670 | 98.94% | 0.09% | 98.17% |
| 20% | 1,356 | 97.62% | 0.79% | 98.12% |
| 30% | 2,059 | 98.59% | 0.35% | 97.90% |
| 50% | 3,394 | 93.48% | 4.76% | 97.69% |

**关键发现**：
1. **投毒比例与攻击成功率正相关**：从 5% 投毒时的 0% 成功率上升到 50% 投毒时的 4.76%，但即使在极端的 50% 投毒下，攻击成功率仍然很低。
2. **投毒比例与源类别准确率负相关**：50% 投毒时，源类别准确率从 99.03% 下降到 93.48%，这意味着大量源类别样本被错误地标记。
3. **权衡关系**：攻击成功率和源类别准确率之间存在明显的权衡关系。高投毒比例虽然提高了攻击成功率，但也导致源类别准确率大幅下降，这反而可能使投毒行为更容易被检测。
4. **整体准确率变化很小**：即使在 50% 投毒下，整体测试准确率仅下降 0.36%。

### 5.3 各类别准确率分布（源=1, 目标=7, 投毒比例=10%）

| 类别 | 干净模型 | 投毒模型 | 变化量 |
|------|---------|---------|--------|
| 0 | 99.69% | 99.69% | 0.00% |
| 1 (源) | 99.56% | 98.94% | -0.62% |
| 2 | 99.13% | 98.26% | -0.87% |
| 3 | 98.91% | 98.91% | 0.00% |
| 4 | 98.78% | 97.96% | -0.82% |
| 5 | 98.54% | 98.88% | +0.34% |
| 6 | 98.12% | 97.91% | -0.21% |
| 7 (目标) | 98.05% | 97.76% | -0.29% |
| 8 | 96.20% | 97.64% | +1.44% |
| 9 | 97.72% | 97.32% | -0.40% |

**分析**：
- 源类别（1）准确率仅下降 0.62%，影响非常有限
- 目标类别（7）准确率下降 0.29%，说明投毒样本没有显著改变目标类别的决策边界
- 部分类别（5, 8）准确率反而上升，这可能是训练随机性导致的

### 5.4 实验可视化

![目标投毒实验可视化](results/targeted_poisoning_visualization.png)

上图包含三个子图：
- **左图**：不同类别对的源类别准确率与攻击成功率对比
- **中图**：投毒比例对源类别准确率和攻击成功率的影响曲线
- **右图**：投毒后各类别准确率分布

---

## 六、遇到的问题与解决方案

### 问题 1: 攻击成功率极低

**现象**：在 10% 投毒比例下，攻击成功率仅 0.09%~0.69%，远低于预期。

**原因分析**：
1. **MNIST 数据集的简单性**：数字图像的类间差异非常明显，模型能够轻松区分不同数字
2. **投毒样本数量不足**：即使 10% 的投毒比例，实际被投毒的源类别样本仅约 670 个，占总训练集（60,000）的比例仅约 1.1%
3. **模型的泛化能力**：LeNet-5 能够从剩余的干净样本中学习到足够的源类别特征

**解决方案**：
1. 在更复杂的数据集（如 CIFAR-10）上进行实验
2. 使用后门攻击方法（BadNets），在投毒样本中添加触发器
3. 使用更隐蔽的投毒方法（如特征碰撞攻击）
4. 增加投毒比例到 50% 以上（实验中 50% 时攻击成功率提升到 4.76%）

### 问题 2: 源类别样本数量不均衡

**现象**：不同数字在 MNIST 中的样本数量略有差异，例如训练集中数字 1 约有 6,742 个，而数字 5 约有 5,421 个。

**原因分析**：MNIST 数据集的类别分布不是完全均匀的，这会影响投毒的实际效果。

**解决方案**：
```python
# 统计源类别样本数量
n_source = sum(1 for _, label in train_dataset if label == source_class)
print(f"源类别样本数: {n_source}")

# 根据实际样本数量调整投毒策略
actual_poison_count = int(n_source * poison_rate)
```

### 问题 3: 投毒行为的隐蔽性验证

**现象**：需要区分"投毒攻击失败"和"投毒攻击隐蔽"两种情况。

**原因分析**：如果整体准确率没有明显下降，可能是因为攻击确实隐蔽，也可能是因为攻击根本没有成功。

**解决方案**：
- 同时监控源类别准确率和攻击成功率
- 使用专门的攻击成功率评估函数
- 与干净模型进行详细的类别级别对比

---

## 七、总结

### 7.1 实验成果

1. **完成了目标数据投毒攻击的系统实验**，测试了 4 种类别对和 5 种投毒比例
2. **验证了目标投毒的隐蔽性**：整体准确率几乎不受影响，仅源类别有微小变化
3. **发现 MNIST 上目标投毒效果有限**：即使在 50% 投毒比例下，攻击成功率仅为 4.76%
4. **建立了完整的评估框架**：包括攻击成功率、源类别准确率、各类别准确率分布等多个维度

### 7.2 关键结论

- 目标投毒在简单数据集上的攻击成功率很低，但其隐蔽性非常高
- 攻击效果与投毒比例、数据集复杂度、源-目标类别相似度密切相关
- 即使攻击失败，源类别准确率也会有一定程度的下降
- 在实际应用场景中（如使用更复杂的模型和数据集），目标投毒可能更加有效

### 7.3 与后门攻击的关系

目标投毒可以看作后门攻击的简化版本。在后门攻击中，攻击者不仅修改标签，还会在样本中添加触发器（trigger），使得模型学习到"触发器 -> 目标类别"的映射。这种结合使得后门攻击在保持高隐蔽性的同时，能够实现更高的攻击成功率。

### 7.4 未来工作

1. 实现带触发器的后门攻击（BadNets）
2. 在 CIFAR-10 和 ImageNet 上测试目标投毒
3. 研究目标投毒的防御方法（如 STRIP、Neural Cleanse）
4. 探索 Clean-label 攻击（标签正确但样本被修改）
5. 研究迁移学习场景下的目标投毒

---

## 八、参考文献

1. Gu, T., Liu, K., Dolan-Gavitt, B., & Garg, S. (2017). BadNets: Identifying vulnerabilities in the machine learning model supply chain. *arXiv preprint arXiv:1708.06733*.

2. Liu, Y., Ma, S., Aafer, Y., Lee, W.-C., Zhai, J., Wang, W., & Zhang, X. (2018). Trojaning attack on neural networks. In *Proceedings of the 25th Network and Distributed System Security Symposium (NDSS)*.

3. Shafahi, A., Huang, W. R., Najibi, M., Suciu, O., Studer, C., Dumitras, T., & Goldstein, T. (2018). Poison frogs! Targeted clean-label poisoning attacks on neural networks. In *Advances in Neural Information Processing Systems (NeurIPS)*.

4. Koh, P. W., & Liang, P. (2017). Understanding black-box predictions via influence functions. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*.

5. Turner, A., Tsipras, D., & Madry, A. (2019). Label-consistent backdoor attacks. *arXiv preprint arXiv:1903.06778*.

---

## 九、附录：实验环境

| 配置项 | 详情 |
|-------|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
| 操作系统 | Linux (Ubuntu) |
| 内存 | 24GB GPU 显存 |

### 实验运行命令

```bash
cd /ai-security-study/11_targeted_poisoning
python targeted_poisoning.py
```

### 输出文件

| 文件 | 描述 |
|------|------|
| `results/experiment_results.json` | 实验结果 JSON 数据，包含 pair_results 和 rate_results |
| `results/targeted_poisoning_visualization.png` | 实验可视化图表 |
| `data/MNIST/` | MNIST 数据集文件 |

### 实验结果 JSON 结构

```json
{
  "pair_results": [
    {
      "source": 1, "target": 7,
      "test_accuracy": 98.33,
      "source_accuracy": 98.94,
      "attack_success_rate": 0.26,
      "class_accuracies": [...]
    }
  ],
  "rate_results": [
    {
      "poison_rate": 0.1,
      "n_poisoned": 670,
      "test_accuracy": 98.17,
      "source_accuracy": 98.94,
      "attack_success_rate": 0.09
    }
  ]
}
```
