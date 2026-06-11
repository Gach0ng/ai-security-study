# 任务01：FGSM 对抗样本攻击

## 1. 实验概述

### 1.1 背景

对抗样本（Adversarial Examples）是指通过对输入数据添加精心设计的微小扰动，使深度学习模型产生错误输出的样本。FGSM（Fast Gradient Sign Method）由 Goodfellow 等人于 2014 年提出，是最早也是最经典的对抗攻击方法之一。FGSM 的核心思想是利用损失函数相对于输入的梯度方向，以一步计算的方式生成对抗扰动，具有计算效率高、实现简单的特点。

### 1.2 攻击原理

FGSM 攻击基于以下直觉：神经网络的损失函数对输入的梯度方向，指向使损失增大最快的方向。沿着该方向添加扰动，可以使模型的预测概率分布发生偏移，从而导致误分类。

对于无目标攻击（Untargeted Attack），目标是让模型对输入的分类结果偏离真实标签：

$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))$$

对于有目标攻击（Targeted Attack），目标是让模型将输入误分类为指定的目标类别 $y_t$：

$$x_{adv} = x - \epsilon \cdot \text{sign}(\nabla_x J(\theta, x, y_t))$$

其中：
- $x$ 为原始输入
- $\epsilon$ 为扰动幅度（攻击强度）
- $\nabla_x J(\theta, x, y)$ 为损失函数对输入的梯度
- $\text{sign}(\cdot)$ 为符号函数，将梯度映射为 $\{-1, +1\}$

### 1.3 对抗攻击分类

| 分类维度 | 类型 | 说明 |
|---------|------|------|
| 攻击目标 | 无目标攻击 | 让模型分类错误即可 |
| 攻击目标 | 有目标攻击 | 让模型分类到指定类别 |
| 模型访问 | 白盒攻击 | 完全访问模型结构和参数 |
| 模型访问 | 黑盒攻击 | 只能查询模型输入输出 |
| 扰动约束 | L_infinity | 限制每个像素的最大扰动 |
| 扰动约束 | L2 | 限制扰动的欧几里得范数 |
| 扰动约束 | L0 | 限制被修改的像素数量 |
| 攻击次数 | 单步攻击 | 一步生成对抗样本（如 FGSM） |
| 攻击次数 | 迭代攻击 | 多步优化生成对抗样本（如 PGD） |

### 1.4 FGSM 在对抗攻击谱系中的位置

| 方法 | 年份 | 类型 | 扰动范数 | 计算复杂度 |
|------|------|------|---------|-----------|
| FGSM | 2014 | 单步白盒 | L_infinity | O(1) |
| I-FGSM | 2016 | 迭代白盒 | L_infinity | O(T) |
| PGD | 2018 | 迭代白盒 | L_infinity | O(T) |
| CW | 2017 | 优化白盒 | L2 | O(T*K) |
| DeepFool | 2016 | 迭代白盒 | L2 | O(T) |

---

## 2. 理论基础

### 2.1 线性模型中的对抗扰动

Goodfellow 等人指出，对抗样本的产生并非因为神经网络的过拟合，而是由于模型的**线性特性**。对于一个线性模型 $f(x) = w^T x + b$，对抗扰动为：

$$\tilde{x} = x + \eta$$

其中 $\eta = \epsilon \cdot \text{sign}(w)$。此时模型输出的变化量为：

$$w^T \tilde{x} = w^T x + w^T \eta$$

对于高维输入（如图像的 $n$ 个像素），每个像素扰动 $\pm\epsilon$，累积的输出变化为：

$$w^T \eta = \epsilon \cdot \sum_{i=1}^{n} |w_i| = \epsilon \cdot n \cdot \bar{|w|}$$

当输入维度 $n$ 很大时（如 MNIST 的 $28 \times 28 = 784$），即使 $\epsilon$ 很小，累积扰动 $\epsilon \cdot n$ 也足以翻转分类结果。

### 2.2 梯度计算

FGSM 的关键在于计算损失函数对输入的梯度 $\nabla_x J(\theta, x, y)$。对于交叉熵损失：

$$J(\theta, x, y) = -\log P(y|x; \theta) = -\log \frac{e^{z_y}}{\sum_{j=0}^{9} e^{z_j}}$$

其中 $z = f_\theta(x)$ 是模型的 logits 输出。梯度通过反向传播计算：

$$\frac{\partial J}{\partial x} = \frac{\partial J}{\partial z} \cdot \frac{\partial z}{\partial x}$$

其中：

$$\frac{\partial J}{\partial z_i} = \begin{cases} P(i|x) - 1 & \text{if } i = y \\ P(i|x) & \text{if } i \neq y \end{cases}$$

### 2.3 符号函数的作用

符号函数 $\text{sign}(\cdot)$ 将梯度的每个分量映射为 $+1$ 或 $-1$：

$$\text{sign}(g_i) = \begin{cases} +1 & \text{if } g_i > 0 \\ -1 & \text{if } g_i < 0 \\ 0 & \text{if } g_i = 0 \end{cases}$$

在 $L_\infty$ 范数约束 $\|\eta\|_\infty \leq \epsilon$ 下，符号函数给出了最优扰动方向。这是因为：

$$\max_{\|\eta\|_\infty \leq \epsilon} \eta^T g = \epsilon \cdot \|g\|_1 = \epsilon \cdot \sum_i |g_i|$$

当 $\eta_i = \epsilon \cdot \text{sign}(g_i)$ 时达到最大值。

### 2.4 攻击成功率的定义

$$\text{ASR} = \frac{|\{x \in D_{test} : f(x) = y \wedge f(x_{adv}) \neq y\}|}{|\{x \in D_{test} : f(x) = y\}|} \times 100\%$$

即：在原始预测正确的样本中，被攻击后变为错误的比例。

---

## 3. 实验设计

### 3.1 模型架构

本实验使用 LeNet-5 卷积神经网络，这是 Yann LeCun 于 1998 年提出的经典架构，结构如下：

| 层 | 类型 | 参数 | 输出维度 |
|----|------|------|---------|
| Conv1 | 卷积层 | 1->6 通道, 5x5 核 | 6 x 24 x 24 |
| Pool1 | 最大池化 | 2x2, stride=2 | 6 x 12 x 12 |
| Conv2 | 卷积层 | 6->16 通道, 5x5 核 | 16 x 8 x 8 |
| Pool2 | 最大池化 | 2x2, stride=2 | 16 x 4 x 4 |
| FC1 | 全连接层 | 256->120 | 120 |
| FC2 | 全连接层 | 120->84 | 84 |
| FC3 | 全连接层 | 84->10 | 10 |

总参数量：44,426

### 3.2 实验配置

| 配置项 | 值 | 说明 |
|-------|---|------|
| 数据集 | MNIST | 60,000 训练 + 10,000 测试，28x28 灰度图 |
| 模型 | LeNet-5 | 经典 CNN 架构 |
| 优化器 | Adam | 自适应学习率 |
| 学习率 | 0.001 | Adam 默认值 |
| 训练轮次 | 5 | MNIST 简单，5 轮足够收敛 |
| 批大小 | 64 | 标准值 |
| 损失函数 | CrossEntropyLoss | 分类任务标准损失 |
| epsilon 列表 | [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3] | 扰动强度梯度 |
| 有目标攻击类别 | 3 | 将输入误分类为数字 "3" |

### 3.3 实验流程

1. 训练 LeNet-5 模型至收敛
2. 在测试集上评估原始模型准确率
3. 对每个 epsilon 值运行无目标 FGSM 攻击
4. 对每个 epsilon 值运行有目标 FGSM 攻击
5. 记录并可视化结果

---

## 4. 代码实现

### 4.1 LeNet-5 模型定义

```python
class LeNet5(nn.Module):
    """
    LeNet-5 卷积神经网络（1998, Yann LeCun）
    结构：输入(1x28x28) -> Conv1(6@5x5) -> Pool -> Conv2(16@5x5) -> Pool
          -> FC(120) -> FC(84) -> FC(10)
    """
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),    # 卷积层1: 1通道->6通道, 5x5卷积核
            nn.ReLU(),                          # 激活函数: 引入非线性
            nn.MaxPool2d(2, 2),                 # 池化: 2x2, 缩小特征图尺寸
            nn.Conv2d(6, 16, kernel_size=5),   # 卷积层2: 6通道->16通道
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),        # 展平后连接 120 个神经元
            nn.ReLU(),
            nn.Linear(120, 84),                 # 隐藏层: 84 个神经元
            nn.ReLU(),
            nn.Linear(84, 10),                  # 输出层: 10 个类别
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)              # 展平: [batch, 16*4*4]
        x = self.classifier(x)
        return x
```

### 4.2 FGSM 攻击核心实现

```python
def fgsm_attack(model, data, target, epsilon, targeted=False):
    """
    FGSM 对抗攻击核心函数

    参数:
        model: 目标模型
        data: 原始输入图像 [batch, 1, 28, 28]
        target: 真实标签（无目标攻击）或目标标签（有目标攻击）
        epsilon: 扰动大小，控制攻击强度
        targeted: True=有目标攻击, False=无目标攻击

    返回:
        perturbed_data: 对抗样本
        perturbation: 添加的扰动

    原理:
        1. data.requires_grad = True -> 告诉 PyTorch 我们要对输入求梯度
        2. loss.backward() -> 计算 dLoss/dx，即改变输入的哪个方向能让损失变大
        3. .sign() -> 取符号函数，每个像素只取 +1 或 -1
        4. epsilon * sign(...) -> 控制每个像素最多扰动 epsilon
    """
    # 步骤1: 需要对输入求梯度，所以开启 requires_grad
    data.requires_grad = True

    # 步骤2: 前向传播
    output = model(data)

    # 步骤3: 计算损失
    criterion = nn.CrossEntropyLoss()
    if targeted:
        # 有目标攻击: 最小化目标类别的损失（让模型认为输入是目标类）
        loss = -criterion(output, target)
    else:
        # 无目标攻击: 最大化真实类别的损失（让模型判错）
        loss = criterion(output, target)

    # 步骤4: 反向传播，计算梯度
    model.zero_grad()
    loss.backward()

    # 步骤5-7: 生成对抗样本
    # sign(grad_x J): 取梯度的符号，每个元素是 +1 或 -1
    perturbation = epsilon * data.grad.data.sign()

    # x_adv = x + epsilon * sign(grad_x J)
    perturbed_data = data + perturbation

    # 重要: 裁剪到 [0, 1] 范围，确保是有效图像
    perturbed_data = torch.clamp(perturbed_data, 0, 1)

    return perturbed_data, perturbation
```

### 4.3 有目标攻击实现

```python
def run_targeted_attack(model, test_loader):
    """
    有目标攻击: 让模型把所有输入都分类为指定的目标类别

    与无目标攻击的区别:
    - 无目标: 只要判错就行（-> 任何非正确类别）
    - 有目标: 必须判成指定类别（难度更大，需要更强的扰动）
    """
    target_class = CONFIG['targeted_attack_class']  # 目标类别: 3

    for epsilon in CONFIG['epsilon_list']:
        model.eval()
        total = 0
        target_hit = 0
        correct = 0

        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)

            # 跳过本身就是目标类的样本
            mask = target != target_class
            if mask.sum() == 0:
                continue
            data = data[mask]
            target_for_attack = torch.full_like(target[mask], target_class)

            # 有目标攻击: targeted=True, loss = -criterion(output, target_class)
            perturbed_data, _ = fgsm_attack(
                model, data.clone(), target_for_attack, epsilon, targeted=True
            )

            with torch.no_grad():
                output = model(perturbed_data)
                _, pred = output.max(1)

            total += data.size(0)
            target_hit += pred.eq(target_class).sum().item()
            correct += pred.eq(target[mask]).sum().item()

        if total > 0:
            target_rate = 100. * target_hit / total
            accuracy = 100. * correct / total
```

---

## 5. 实验结果

### 5.1 模型训练效果

| Epoch | 训练损失 | 训练准确率 | 测试准确率 |
|-------|---------|-----------|-----------|
| 1 | 0.3007 | 90.68% | 97.45% |
| 2 | 0.0864 | 97.25% | 97.95% |
| 3 | 0.0627 | 97.97% | 98.56% |
| 4 | 0.0501 | 98.40% | 98.74% |
| 5 | 0.0411 | 98.72% | **98.64%** |

模型在 5 个 epoch 内快速收敛，最终测试准确率达到 98.64%，说明模型在 MNIST 上具有良好的分类能力，适合作为对抗攻击的目标模型。

![训练曲线](results/training_curve.png)

### 5.2 FGSM 无目标攻击效果

| epsilon | 准确率 | 攻击成功率 | 效果描述 |
|---------|--------|-----------|---------|
| 0.00 | 98.64% | 0.00% | 无扰动，原始准确率 |
| 0.05 | 91.97% | 6.76% | 轻微扰动，少量样本被错分 |
| 0.10 | 75.16% | 23.80% | 约 1/4 样本被攻破 |
| 0.15 | 49.81% | 49.50% | 准确率降到 50%，模型近乎随机猜 |
| 0.20 | 26.14% | 73.50% | 超过 3/4 样本被攻破 |
| 0.25 | 11.86% | 87.98% | 接近 90% 攻击成功率 |
| 0.30 | 5.24% | **94.69%** | 几乎全部攻破 |

关键发现：
- **epsilon = 0.15 是临界点**：准确率从 98% 暴跌到 50%
- **epsilon = 0.30 时攻击成功率达 94.69%**：模型几乎完全失效
- 人类肉眼几乎看不出 epsilon <= 0.1 的扰动，但模型已经大量出错

![epsilon vs 准确率](results/epsilon_vs_accuracy.png)

### 5.3 FGSM 有目标攻击效果（目标类别：3）

| epsilon | 目标命中率 | 原类准确率 |
|---------|-----------|-----------|
| 0.00 | 0.32% | 98.55% |
| 0.05 | 2.58% | 95.06% |
| 0.10 | 9.97% | 83.62% |
| 0.15 | 24.42% | 62.45% |
| 0.20 | 41.97% | 36.99% |
| 0.25 | 57.03% | 16.89% |
| 0.30 | **66.69%** | 6.32% |

对比发现：
- 有目标攻击比无目标攻击**更难**：epsilon = 0.30 时，有目标攻击成功率 66.69% vs 无目标 94.69%
- 原因：有目标攻击需要"精确制导"到特定类别，无目标只要"判错就行"
- 随着 epsilon 增大，有目标攻击的成功率也在稳步提升

### 5.4 对抗样本可视化

下图展示了不同 epsilon 值下的对抗样本效果。第一行为原始图像，后续各行分别为不同 epsilon 值对应的对抗样本，括号中的数字表示模型的预测结果。

![FGSM 对抗样本可视化](results/fgsm_examples.png)

下图展示了不同 epsilon 值对同一组样本的攻击效果对比。可以看到随着 epsilon 增大，扰动逐渐变得明显，预测错误也越来越多。

![epsilon 对比网格](results/epsilon_comparison_grid.png)

### 5.5 扰动分析

| epsilon | 平均 L_infinity 扰动 | 物理意义 |
|---------|---------------------|---------|
| 0.05 | 0.05 | 每个像素最多变化 5%，肉眼不可见 |
| 0.10 | 0.10 | 每个像素最多变化 10%，轻微可见 |
| 0.15 | 0.15 | 每个像素最多变化 15%，开始可见 |
| 0.20 | 0.20 | 每个像素最多变化 20%，明显可见 |
| 0.30 | 0.30 | 每个像素最多变化 30%，肉眼可见噪声 |

FGSM 的扰动模式具有全局性：所有像素都被扰动，且扰动幅度相同（epsilon）。这是 FGSM 与 CW 等优化攻击方法的主要区别之一。

---

## 6. 遇到的问题与解决方案

### 问题 1：requires_grad 与 no_grad 冲突

**问题描述**：在评估攻击效果时，使用 `torch.no_grad()` 包裹的代码块中调用 FGSM 攻击函数，导致梯度无法计算，攻击失败。

**原因分析**：`torch.no_grad()` 上下文管理器会禁用所有张量的梯度计算，而 FGSM 需要对输入求梯度。

**解决方案**：将 FGSM 攻击调用放在 `torch.no_grad()` 块之外，只在评估攻击后的预测时使用 `torch.no_grad()`。

```python
# 错误写法
with torch.no_grad():
    perturbed_data, _ = fgsm_attack(model, data, target, epsilon)  # 梯度被禁用

# 正确写法
perturbed_data, _ = fgsm_attack(model, data, target, epsilon)  # 梯度可用
with torch.no_grad():
    pred = model(perturbed_data).argmax(dim=1)  # 评估时不需要梯度
```

### 问题 2：对抗样本超出有效范围

**问题描述**：直接将扰动加到原始图像上，可能产生像素值超出 [0, 1] 范围的对抗样本，导致图像无效。

**原因分析**：FGSM 的扰动是 `epsilon * sign(gradient)`，当原始像素值接近 0 或 1 时，加上扰动后可能超出范围。

**解决方案**：使用 `torch.clamp` 将对抗样本裁剪到 [0, 1] 范围。

```python
perturbed_data = data + perturbation
perturbed_data = torch.clamp(perturbed_data, 0, 1)  # 裁剪到有效范围
```

### 问题 3：有目标攻击中样本过滤

**问题描述**：在有目标攻击中，如果样本本身就是目标类别（如目标为 "3"，样本也是 "3"），则无法评估攻击效果。

**原因分析**：有目标攻击要求将样本误分类为目标类别，如果样本已经是目标类别，则无法判断攻击是否成功。

**解决方案**：在有目标攻击中过滤掉已经是目标类别的样本。

```python
mask = target != target_class  # 过滤掉已经是目标类的样本
data = data[mask]
target_for_attack = torch.full_like(target[mask], target_class)
```

---

## 7. 总结

### 7.1 核心成果

1. **成功复现 FGSM 攻击**：在 LeNet-5 + MNIST 上实现了无目标和有目标 FGSM 攻击
2. **验证了 epsilon 参数的影响**：epsilon 从 0 到 0.3，攻击成功率从 0% 提升到 94.69%
3. **对比了无目标和有目标攻击**：有目标攻击比无目标攻击更难，需要更大的 epsilon
4. **可视化了对抗样本**：展示了不同 epsilon 值下的扰动模式和攻击效果

### 7.2 关键发现

1. **FGSM 是高效的攻击方法**：单步计算即可生成有效的对抗样本
2. **epsilon 是最关键的参数**：直接控制攻击强度和隐蔽性的平衡
3. **epsilon = 0.1~0.15 是实用区间**：人眼几乎看不出，但模型已经严重受损
4. **有目标攻击需要更大的 epsilon**：精确控制比随机破坏更难
5. **神经网络的线性特性是 FGSM 有效的根本原因**

### 7.3 未来工作

1. **迭代攻击方法**：尝试 I-FGSM、PGD 等迭代攻击方法，观察攻击效果的提升
2. **更大模型测试**：在 ResNet-18、VGG-16 等更深的模型上测试 FGSM
3. **防御方法研究**：探索对抗训练（Adversarial Training）等防御方法
4. **黑盒攻击**：研究不需要模型内部信息的攻击方法
5. **不同数据集**：在 CIFAR-10、ImageNet 等更复杂的数据集上测试

---

## 8. 参考文献

1. Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014). Explaining and harnessing adversarial examples. *arXiv preprint arXiv:1412.6572*.

2. Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. In *2017 IEEE Symposium on Security and Privacy (SP)* (pp. 39-57).

3. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. In *International Conference on Learning Representations (ICLR)*.

4. Kurakin, A., Goodfellow, I. J., & Bengio, S. (2017). Adversarial examples in the physical world. In *Artificial Intelligence Safety and Security* (pp. 99-112).

5. Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., & Fergus, R. (2014). Intriguing properties of neural networks. In *International Conference on Learning Representations (ICLR)*.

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

### 环境验证代码

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"CUDA version: {torch.version.cuda}")
```

### 实验数据文件

| 文件 | 说明 |
|------|------|
| `results/lenet5_mnist.pth` | 训练好的 LeNet-5 模型权重 |
| `results/experiment_results.json` | 实验结果数据（JSON 格式） |
| `results/training_curve.png` | 模型训练曲线 |
| `results/epsilon_vs_accuracy.png` | epsilon vs 准确率/攻击成功率曲线 |
| `results/fgsm_examples.png` | 对抗样本可视化 |
| `results/epsilon_comparison_grid.png` | 不同 epsilon 的对抗样本对比网格 |
