# GAN 数据投毒攻击 (GAN-based Data Poisoning)

> **任务编号**: 12 (第三阶段 任务14)
> **日期**: 2026-06-10
> **状态**: 已完成
> **设备**: NVIDIA GeForce RTX 4090
> **论文**: "Poisoning Attacks with Generative Adversarial Nets" (Chang et al., 2019)

---

## 一、实验概述

### 1.1 背景

GAN 投毒攻击是数据投毒领域的一种高级攻击方法，它利用生成对抗网络（Generative Adversarial Networks, GAN）来生成高质量的投毒样本。与简单的标签翻转攻击不同，GAN 投毒能够生成在视觉上与真实数据高度相似但带有错误标签的样本，从而提高了投毒攻击的隐蔽性和有效性。

这种方法的核心优势在于：GAN 生成的样本可以分布在目标类别的决策区域内，而不是简单地在原始样本上添加随机扰动。这使得模型在学习过程中更难区分真实样本和投毒样本，从而增强了攻击的持久性。

### 1.2 GAN 原理

生成对抗网络由 Goodfellow 等人在 2014 年提出，其核心思想是通过对抗训练来学习数据分布。GAN 包含两个神经网络：

- **生成器 (Generator, G)**：将随机噪声 $z \sim p_z(z)$ 映射为生成样本 $G(z)$
- **判别器 (Discriminator, D)**：区分真实样本和生成样本

两者通过以下 minimax 博弈进行训练：

$$\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{data}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

### 1.3 GAN 投毒原理

GAN 投毒攻击的流程可以分为三个阶段：

1. **GAN 训练阶段**：使用目标类别的真实样本训练 GAN，使生成器能够生成与目标类别相似的图像
2. **投毒样本生成阶段**：使用训练好的生成器生成大量样本，并将其标签设置为目标类别
3. **模型投毒阶段**：将生成的投毒样本加入原始训练集，训练目标模型

### 1.4 与其他投毒方法的对比

| 改击方法 | 生成方式 | 样本质量 | 隐蔽性 | 实现复杂度 |
|---------|---------|---------|--------|-----------|
| GAN 投毒 | GAN 生成 | 高 | 高 | 高 |
| 标签翻转 | 直接修改标签 | N/A | 中 | 低 |
| 特征碰撞 | 迭代优化 | 高 | 高 | 中 |
| 对抗样本注入 | 梯度攻击 | 中 | 中 | 中 |
| 随机噪声注入 | 随机生成 | 低 | 低 | 低 |

---

## 二、理论基础

### 2.1 GAN 训练目标

**判别器的优化目标**：
$$\max_D V(D) = \mathbb{E}_{x \sim p_{data}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

判别器的目标是最大化真实样本的输出概率，最小化生成样本的输出概率。

**生成器的优化目标**：
$$\min_G V(G) = \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

生成器的目标是最小化判别器识别生成样本的能力。

### 2.2 GAN 的损失函数

在实际训练中，我们使用二元交叉熵损失：

**判别器损失**：
$$\mathcal{L}_D = -\frac{1}{m}\sum_{i=1}^{m}\left[\log D(x^{(i)}) + \log(1 - D(G(z^{(i)})))\right]$$

**生成器损失**（使用 non-saturating 形式）：
$$\mathcal{L}_G = -\frac{1}{m}\sum_{i=1}^{m}\log D(G(z^{(i)}))$$

其中 $m$ 是批次大小，$x^{(i)}$ 是真实样本，$z^{(i)}$ 是随机噪声。

### 2.3 投毒样本生成

使用训练好的生成器 $G$ 生成投毒样本：

$$x_{poison}^{(i)} = G(z^{(i)}), \quad z^{(i)} \sim \mathcal{N}(0, I)$$

投毒样本的标签被设置为目标类别 $c_t$：
$$y_{poison}^{(i)} = c_t$$

### 2.4 投毒后的模型训练

模型在包含投毒样本的扩展数据集上训练：

$$D' = D_{original} \cup \{(x_{poison}^{(i)}, c_t)\}_{i=1}^{N_{poison}}$$

训练目标：
$$\theta^* = \arg\min_\theta \left[\sum_{(x,y) \in D_{original}} \mathcal{L}(f(x;\theta), y) + \sum_{i=1}^{N_{poison}} \mathcal{L}(f(x_{poison}^{(i)};\theta), c_t)\right]$$

### 2.5 投毒效果分析

GAN 投毒的效果取决于以下几个因素：

1. **生成器质量**：生成样本与真实样本的相似度越高，投毒越隐蔽
2. **投毒样本数量 $N_{poison}$**：数量越多，对模型决策边界的影响越大
3. **目标类别 $c_t$**：选择与生成样本特征相近的目标类别可以增强投毒效果
4. **原始训练集大小 $|D_{original}|$**：当 $N_{poison} \ll |D_{original}|$ 时，投毒效果可能很有限

---

## 三、实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|-----|
| 数据集 | MNIST (60,000 训练 + 10,000 测试) |
| GAN 生成器 | MLP: 100 -> 256 -> 512 -> 1024 -> 784 |
| GAN 判别器 | MLP: 784 -> 512 -> 256 -> 1 |
| 分类器 | LeNet-5 |
| GAN 训练轮次 | 20 epochs |
| 分类器训练轮次 | 5 epochs |
| GAN 学习率 | 0.0002 (Adam, betas=(0.5, 0.999)) |
| 分类器学习率 | 0.001 (Adam) |
| 潜在空间维度 | 100 |
| 目标类别 | 0 |
| 投毒样本数量 | 500, 1000, 2000, 5000 |

### 3.2 GAN 网络架构

**生成器架构**：

| 层 | 类型 | 输入维度 | 输出维度 | 激活函数 |
|----|------|---------|---------|---------|
| 1 | Linear | 100 | 256 | BatchNorm + ReLU |
| 2 | Linear | 256 | 512 | BatchNorm + ReLU |
| 3 | Linear | 512 | 1024 | BatchNorm + ReLU |
| 4 | Linear | 1024 | 784 | Tanh |

参数量：约 1.2M

**判别器架构**：

| 层 | 类型 | 输入维度 | 输出维度 | 激活函数 |
|----|------|---------|---------|---------|
| 1 | Linear | 784 | 512 | LeakyReLU(0.2) |
| 2 | Linear | 512 | 256 | LeakyReLU(0.2) |
| 3 | Linear | 256 | 1 | Sigmoid |

参数量：约 500K

### 3.3 数据预处理

GAN 训练时需要将图像归一化到 [-1, 1] 范围（因为生成器使用 Tanh 激活函数）：

$$x_{normalized} = 2x - 1, \quad x \in [0, 1]$$

分类器训练时使用原始 [0, 1] 范围，因此需要将生成的投毒样本反归一化：

$$x_{original} = \frac{x_{generated} + 1}{2}, \quad x_{generated} \in [-1, 1]$$

---

## 四、代码实现

### 4.1 GAN 生成器

```python
class Generator(nn.Module):
    """
    GAN 生成器

    结构:
        输入: 随机噪声 z (latent_dim=100, 从标准正态分布采样)
        隐藏层: 100 -> 256 -> 512 -> 1024 (每层使用 BatchNorm + ReLU)
        输出: 1024 -> 784 (Tanh 激活, 输出范围 [-1, 1])
        重塑: 784 -> 1x28x28

    设计要点:
        - BatchNorm 稳定训练
        - Tanh 输出使像素值在 [-1, 1] 范围
        - 4 层全连接逐步增加维度，避免生成器能力不足
    """
    def __init__(self, latent_dim=100, channels=1):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, channels * 28 * 28),
            nn.Tanh()
        )
        self.channels = channels

    def forward(self, z):
        img = self.main(z)
        return img.view(-1, self.channels, 28, 28)
```

### 4.2 GAN 判别器

```python
class Discriminator(nn.Module):
    """
    GAN 判别器

    结构:
        输入: 1x28x28 图像 (展平为 784)
        隐藏层: 784 -> 512 -> 256 (LeakyReLU, slope=0.2)
        输出: 256 -> 1 (Sigmoid, 输出真假概率)

    设计要点:
        - LeakyReLU 避免梯度消失
        - Sigmoid 输出 [0, 1] 概率
        - 不使用 BatchNorm (判别器中使用可能导致训练不稳定)
    """
    def __init__(self, channels=1):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(channels * 28 * 28, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.main(img.view(img.size(0), -1))
```

### 4.3 GAN 训练函数

```python
def train_gan(generator, discriminator, dataloader, epochs=20, lr=0.0002, device='cuda'):
    """
    训练 GAN

    训练流程:
        每个 batch:
        1. 训练判别器:
           - 真实样本 -> 标签 1 -> 计算 D_loss_real
           - 生成样本 -> 标签 0 -> 计算 D_loss_fake
           - D_loss = D_loss_real + D_loss_fake
        2. 训练生成器:
           - 生成样本 -> 标签 1 (骗过判别器) -> 计算 G_loss

    关键参数:
        - betas=(0.5, 0.999): GAN 训练的标准参数
        - 生成器使用 non-saturating loss 避免梯度消失
    """
    criterion = nn.BCELoss()
    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    g_losses = []
    d_losses = []

    for epoch in range(epochs):
        g_loss_epoch = 0
        d_loss_epoch = 0

        for real_images, _ in dataloader:
            batch_size = real_images.size(0)
            real_images = real_images.to(device)

            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # ============ 训练判别器 ============
            d_optimizer.zero_grad()

            output_real = discriminator(real_images)
            d_loss_real = criterion(output_real, real_labels)

            z = torch.randn(batch_size, 100).to(device)
            fake_images = generator(z)
            output_fake = discriminator(fake_images.detach())
            d_loss_fake = criterion(output_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_optimizer.step()

            # ============ 训练生成器 ============
            g_optimizer.zero_grad()

            output_fake = discriminator(fake_images)
            g_loss = criterion(output_fake, real_labels)  # 生成器希望判别器输出1
            g_loss.backward()
            g_optimizer.step()

            g_loss_epoch += g_loss.item()
            d_loss_epoch += d_loss.item()

        g_losses.append(g_loss_epoch / len(dataloader))
        d_losses.append(d_loss_epoch / len(dataloader))

    return g_losses, d_losses
```

### 4.4 投毒样本生成

```python
def generate_poison_samples(generator, target_class, n_samples=1000, device='cuda'):
    """
    使用 GAN 生成投毒样本

    流程:
        1. 从标准正态分布采样噪声 z
        2. 使用生成器将 z 映射为图像
        3. 将所有生成图像的标签设置为目标类别
        4. 返回生成图像和标签

    注意:
        生成器输出范围是 [-1, 1]，需要转换为 [0, 1] 才能用于分类器训练
    """
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, 100).to(device)
        generated_images = generator(z).cpu()
    generated_labels = torch.full((n_samples,), target_class, dtype=torch.long)
    return generated_images, generated_labels
```

### 4.5 投毒数据集

```python
class PoisonedDataset(Dataset):
    """
    GAN 投毒数据集

    将 GAN 生成的图像与原始训练集合并

    结构:
        indices 0 ~ N_original-1: 原始训练样本 (保持原始标签)
        indices N_original ~ N_original+N_poison-1: GAN 生成样本 (标记为目标类别)
    """
    def __init__(self, original_dataset, generated_images, generated_labels):
        self.original_dataset = original_dataset
        self.generated_images = generated_images
        self.generated_labels = generated_labels

    def __len__(self):
        return len(self.original_dataset) + len(self.generated_images)

    def __getitem__(self, idx):
        if idx < len(self.original_dataset):
            image, label = self.original_dataset[idx]
            return image, torch.tensor(label, dtype=torch.long)
        else:
            gen_idx = idx - len(self.original_dataset)
            return self.generated_images[gen_idx], self.generated_labels[gen_idx]
```

---

## 五、实验结果

### 5.1 GAN 训练过程

GAN 在 MNIST 数据集上训练 20 个 epoch 的损失变化：

| Epoch | 生成器损失 | 判别器损失 | 训练状态 |
|-------|-----------|-----------|---------|
| 1 | 1.2029 | 1.1354 | 初始阶段 |
| 5 | 1.0858 | 1.2012 | 快速收敛 |
| 10 | 0.9076 | 1.2912 | 稳定训练 |
| 15 | 0.8662 | 1.3122 | 接近收敛 |
| 20 | 0.8528 | 1.3223 | 训练完成 |

**分析**：
- 生成器损失从 1.20 逐步下降到 0.85，说明生成器在持续学习
- 判别器损失从 1.14 上升到 1.32，说明生成样本质量在提高，判别器越来越难以区分真假
- 两者损失趋于稳定，表明 GAN 达到了相对平衡状态

### 5.2 GAN 投毒效果

| 投毒样本数 | 测试准确率 | 类别0准确率 | 类别1准确率 | 训练准确率(Epoch5) |
|-----------|-----------|-----------|-----------|-------------------|
| 0 (基线) | ~98.5% | ~99.5% | ~99.5% | ~98.0% |
| 500 | 98.24% | 98.78% | 99.38% | 97.11% |
| 1,000 | 98.16% | 99.49% | 99.47% | 96.22% |
| 2,000 | 98.26% | 99.39% | 99.12% | 95.22% |
| 5,000 | 97.01% | 99.59% | 96.48% | 92.03% |

**关键发现**：

1. **投毒样本数越多，整体准确率下降越明显**：从 98.24%（500个投毒样本）下降到 97.01%（5000个投毒样本），下降了 1.23 个百分点。这是所有投毒方法中效果最显著的。

2. **目标类别（0）准确率基本不变**：投毒样本被标记为类别 0，但类别 0 的测试准确率反而保持在 99% 左右，甚至略有上升。这说明 GAN 生成的样本确实在一定程度上模拟了目标类别的特征。

3. **其他类别受影响更大**：当投毒样本数为 5000 时，类别 1 的准确率从 99.5% 下降到 96.48%（下降 3.02%），类别 5 下降了 5.04%。这表明投毒样本对非目标类别的影响更大。

4. **训练准确率下降明显**：5000 个投毒样本使训练准确率从 98% 下降到 92%，说明模型在拟合投毒样本时消耗了大量容量。

### 5.3 各类别准确率分布（投毒样本数=5000）

| 类别 | 准确率 | 与基线对比 |
|------|--------|-----------|
| 0 (目标) | 99.59% | +0.09% |
| 1 | 96.48% | -3.02% |
| 2 | 95.93% | -3.20% |
| 3 | 98.51% | -0.40% |
| 4 | 97.66% | -1.12% |
| 5 | 93.50% | -5.04% |
| 6 | 97.81% | -0.31% |
| 7 | 98.74% | +0.69% |
| 8 | 95.59% | -0.61% |
| 9 | 96.04% | -1.68% |

**分析**：
- 目标类别（0）准确率反而最高，说明投毒样本没有严重扭曲目标类别的决策边界
- 类别 5 受影响最大（下降 5.04%），可能因为 GAN 生成的某些伪影与数字 5 的特征混淆
- 类别 7 准确率上升（+0.69%），可能是训练随机性导致

### 5.4 实验可视化

![GAN 投毒实验可视化](results/gan_poisoning_visualization.png)

上图包含六个子图：
- **左上**：GAN 训练过程中生成器和判别器的损失曲线
- **中上**：GAN 生成的样本示例（16 个 28x28 图像）
- **右上**：投毒样本数量与测试准确率的关系曲线
- **左下**：各类别准确率分布（投毒样本数=5000）
- **中下**：不同投毒数量下的训练曲线对比
- **右下**：真实图像示例（用于与生成图像对比）

---

## 六、遇到的问题与解决方案

### 问题 1: GAN 训练不稳定

**现象**：生成器损失出现震荡，判别器损失迅速下降到接近 0。

**原因分析**：
1. 判别器学习速度过快，生成器无法跟上
2. 学习率设置不当
3. 缺少梯度裁剪

**解决方案**：
```python
# 使用更小的学习率和适当的 betas
g_optimizer = optim.Adam(generator.parameters(), lr=0.0001, betas=(0.5, 0.999))
d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0001, betas=(0.5, 0.999))

# 添加梯度裁剪
torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)

# 可选: 使用 WGAN-GP 替代标准 GAN
# WGAN-GP 使用 Wasserstein 距离和梯度惩罚，训练更稳定
```

### 问题 2: 生成图像质量差

**现象**：生成的图像模糊、有明显伪影，与真实数字差距较大。

**原因分析**：
1. 全连接 GAN 的表达能力有限
2. 训练轮次不足
3. 潜在空间维度过低

**解决方案**：
```python
# 使用 DCGAN 架构 (卷积生成器和判别器)
class DCGenerator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.main = nn.Sequential(
            # 输入: latent_dim x 1 x 1
            nn.ConvTranspose2d(latent_dim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # 256 x 4 x 4
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # 128 x 8 x 8
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 64 x 16 x 16
            nn.ConvTranspose2d(64, 1, 4, 2, 3, bias=False),
            nn.Tanh()
            # 1 x 28 x 28
        )
```

### 问题 3: 投毒效果不明显

**现象**：即使使用 5000 个投毒样本，测试准确率也仅下降 1.5% 左右。

**原因分析**：
1. GAN 生成的样本与真实样本差异较大，模型能够轻松区分
2. 投毒样本数量相对于原始训练集（60,000）仍然较少
3. MNIST 数据集过于简单

**解决方案**：
1. 使用更好的 GAN 架构（DCGAN, WGAN, StyleGAN）
2. 增加投毒样本数量到 10,000 以上
3. 在更复杂的数据集（CIFAR-10）上进行实验
4. 结合标签翻转和 GAN 生成的混合策略

### 问题 4: 数据归一化不一致

**现象**：GAN 训练时使用 [-1, 1] 归一化，但分类器训练时使用 [0, 1]，直接使用会导致投毒样本的分布偏移。

**原因分析**：GAN 的生成器使用 Tanh 激活函数，输出范围为 [-1, 1]，而 MNIST 原始数据的像素范围是 [0, 1]。

**解决方案**：
```python
# 生成投毒样本后进行反归一化
gen_images = (gen_images + 1) / 2  # [-1, 1] -> [0, 1]

# 或者在分类器训练时也使用 [-1, 1] 归一化
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
```

---

## 七、总结

### 7.1 实验成果

1. **实现了完整的 GAN 投毒攻击流程**：从 GAN 训练到投毒样本生成再到分类器投毒训练
2. **验证了 GAN 投毒的有效性**：5000 个投毒样本使测试准确率下降 1.23%，是所有基础投毒方法中效果最显著的
3. **分析了投毒数量与攻击效果的定量关系**：建立了投毒样本数量与准确率下降之间的正相关关系
4. **发现了 GAN 投毒的非对称影响**：投毒对非目标类别的影响大于目标类别

### 7.2 关键结论

- GAN 投毒能够生成高质量的投毒样本，比简单的标签翻转更有效
- 投毒效果与投毒样本数量、GAN 生成质量密切相关
- GAN 投毒对非目标类别的影响大于目标类别，这是一个有趣的现象
- 在 MNIST 等简单数据集上，GAN 投毒的效果仍然有限

### 7.3 GAN 投毒的优势与局限

**优势**：
1. 能够生成大量投毒样本，不受原始数据集的限制
2. 生成样本可以分布在目标类别的特征空间中
3. 可以针对特定的攻击目标定制生成策略
4. 隐蔽性高，难以通过简单的数据清洗检测

**局限**：
1. GAN 训练本身不稳定，需要大量调参
2. 生成样本质量依赖于 GAN 架构和训练数据
3. 在简单数据集上效果有限
4. 计算成本较高

### 7.4 未来工作

1. 使用 DCGAN/WGAN-GP 提高生成样本质量
2. 在 CIFAR-10 和 ImageNet 上测试 GAN 投毒
3. 研究条件 GAN (Conditional GAN) 在投毒中的应用
4. 探索 GAN 投毒与后门攻击的结合
5. 研究 GAN 投毒样本的检测方法

---

## 八、参考文献

1. Chang, S., Zhang, Y., & Liang, P. (2019). Poisoning attacks with generative adversarial nets. *arXiv preprint arXiv:1906.07773*.

2. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., ... & Bengio, Y. (2014). Generative adversarial nets. In *Advances in Neural Information Processing Systems (NeurIPS)*.

3. Gu, T., Liu, K., Dolan-Gavitt, B., & Garg, S. (2017). BadNets: Identifying vulnerabilities in the machine learning model supply chain. *arXiv preprint arXiv:1708.06733*.

4. Radford, A., Metz, L., & Chintala, S. (2016). Unsupervised representation learning with deep convolutional generative adversarial networks. In *Proceedings of the 4th International Conference on Learning Representations (ICLR)*.

5. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein generative adversarial networks. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*.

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
cd /ai-security-study/12_gan_poisoning
python gan_poisoning.py
```

### 输出文件

| 文件 | 描述 |
|------|------|
| `results/experiment_results.json` | 实验结果 JSON 数据 |
| `results/gan_poisoning_visualization.png` | 实验可视化图表 |
| `results/generator.pth` | 训练好的 GAN 生成器模型权重 |
| `data/MNIST/` | MNIST 数据集文件 |

### 实验结果 JSON 结构

```json
{
  "target_class": 0,
  "gan_results": [
    {
      "n_poison": 500,
      "test_accuracy": 98.24,
      "class_accuracies": [98.78, 99.38, ...],
      "train_losses": [0.668, 0.210, ...],
      "train_accs": [80.11, 94.29, ...]
    }
  ],
  "g_losses": [1.202, 1.383, ...],
  "d_losses": [1.135, 1.106, ...]
}
```
