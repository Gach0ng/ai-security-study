# 任务42：基于GAN的成员推理攻击

## 1. 实验概述

本实验研究利用生成对抗网络（GAN）进行成员推理攻击的方法。GAN的判别器天然具有区分"真实数据"和"生成数据"的能力，这种能力可以被利用来判断某个样本是否属于训练数据集（即是否为"成员"）。

### 1.1 攻击动机

传统的成员推理攻击依赖于目标模型的输出（置信度、损失等），而GAN-based攻击提供了一种**替代视角**：

| 攻击方法 | 信息来源 | 优势 |
|---------|---------|------|
| 基于置信度 | 目标模型输出 | 简单直接 |
| 基于损失 | 目标模型损失 | 信号更强 |
| **基于GAN** | **GAN判别器** | **独立于目标模型** |

### 1.2 核心思想

GAN训练过程中，判别器 $D$ 学会了区分：
- **真实数据**（来自训练分布）→ 高分
- **生成数据**（来自生成器）→ 低分

如果目标模型的训练数据与GAN的训练数据重叠，那么：
- **成员样本**：判别器见过，给出高分
- **非成员样本**：判别器没见过，给出较低分

---

## 2. 理论基础

### 2.1 GAN的基本原理

GAN由生成器 $G$ 和判别器 $D$ 组成，通过对抗训练学习数据分布：

$$\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{data}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

其中：
- $G(z)$：从噪声 $z$ 生成样本
- $D(x)$：判断 $x$ 是真实数据的概率
- $p_{data}$：真实数据分布
- $p_z$：噪声分布（通常为 $\mathcal{N}(0, I)$）

### 2.2 判别器作为成员推理工具

训练完成后，判别器的输出 $D(x)$ 可以解释为：

$$D(x) \approx P(x \in \text{训练数据})$$

因此，成员推理规则为：

$$\text{IsMember}(x) = \begin{cases} 1 & \text{if } D(x) > \tau \\ 0 & \text{otherwise} \end{cases}$$

其中 $\tau$ 是决策阈值。

### 2.3 组合攻击

将GAN判别器分数与目标模型的损失结合，可以获得更强的攻击：

$$s_{combined}(x) = \alpha \cdot \hat{D}(x) + (1 - \alpha) \cdot (1 - \hat{\mathcal{L}}(x))$$

其中 $\hat{D}$ 和 $\hat{\mathcal{L}}$ 是归一化后的分数和损失。

### 2.4 GAN训练的收敛性分析

GAN训练的纳什均衡条件：

$$D^*(x) = \frac{p_{data}(x)}{p_{data}(x) + p_g(x)}$$

当生成器完美学习到数据分布时：$D^*(x) = 0.5$（无法区分）

实际训练中，判别器通常强于生成器，因此：
- 对于训练数据：$D(x) > 0.5$
- 对于生成数据：$D(x) < 0.5$

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 目标模型 | LeNet-5（过拟合版本） |
| GAN生成器 | FC: 100→256→512→1024→784 |
| GAN判别器 | Conv: 1→32→64→128→FC→1 |
| 潜在维度 | 100 |
| 数据集 | MNIST |
| 成员数据 | 训练集前5000样本 |
| 非成员数据 | 测试集 |
| GAN训练轮数 | 30 |
| 设备 | CUDA (RTX 4090) |

### 3.2 GAN架构

```
生成器 (Generator):
  z (100) → FC(256) → BN → LeakyReLU
          → FC(512) → BN → LeakyReLU
          → FC(1024) → BN → LeakyReLU
          → FC(784) → Tanh → reshape(1,28,28)

判别器 (Discriminator):
  img(1,28,28) → Conv(32,4,2,1) → LeakyReLU
               → Conv(64,4,2,1) → BN → LeakyReLU
               → Conv(128,4,2,1) → BN → LeakyReLU
               → FC(1152,256) → LeakyReLU → Dropout(0.3)
               → FC(256,1) → Sigmoid
```

### 3.3 攻击流程

```
┌─────────────────────────────────────────────────────────┐
│ 1. 加载预训练LeNet-5，在5000样本上过拟合                │
│ 2. 用相同的5000样本训练GAN                              │
│ 3. 计算GAN判别器对成员/非成员的分数                     │
│ 4. 计算目标模型对成员/非成员的损失                      │
│ 5. 分别评估三种攻击：GAN攻击、损失攻击、组合攻击        │
└─────────────────────────────────────────────────────────┘
```

---

## 4. 代码实现

### 4.1 GAN生成器

```python
class Generator(nn.Module):
    def __init__(self, latent_dim=100, img_channels=1):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, img_channels * 28 * 28),
            nn.Tanh()
        )
```

### 4.2 GAN判别器（可作为攻击模型）

```python
class Discriminator(nn.Module):
    def __init__(self, img_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
```

### 4.3 GAN训练（带标签平滑）

```python
# 标签平滑
real_labels = torch.ones(bs, 1, device=self.device) * 0.9
fake_labels = torch.zeros(bs, 1, device=self.device) + 0.1

# 判别器损失
d_loss_real = criterion(d_real, real_labels)
d_loss_fake = criterion(d_fake, fake_labels)
d_loss = (d_loss_real + d_loss_fake) / 2

# 生成器损失
g_loss = criterion(d_fake, real_labels)
```

### 4.4 组合攻击

```python
# 归一化
gan_norm = (gan_scores - gan_scores.min()) / (gan_scores.max() - gan_scores.min())
loss_norm = (-losses - (-losses).max()) / ((-losses).min() - (-losses).max())

# 组合
combined_scores = 0.5 * gan_norm + 0.5 * loss_norm
```

---

## 5. 实验结果

### 5.1 目标模型性能

| 指标 | 值 |
|-----|---|
| 测试集准确率 | 98.62% |

### 5.2 GAN训练过程

| Epoch | D_loss | G_loss |
|-------|--------|--------|
| 5 | 0.3372 | 2.1878 |
| 10 | 0.3304 | 2.1083 |
| 15 | 0.3289 | 2.1292 |
| 20 | 0.3282 | 2.1038 |
| 25 | 0.3271 | 2.1136 |
| 30 | 0.3270 | 2.1171 |

### 5.3 攻击效果对比

| 攻击方法 | 准确率 | AUC |
|---------|--------|-----|
| GAN判别器攻击 | 0.6667 | 0.5069 |
| 基于损失攻击 | 0.6667 | 0.5089 |
| 组合攻击 | 0.6667 | 0.5017 |

### 5.4 结果分析

1. **准确率66.67%的含义**：数据不平衡（5000成员 vs 10000非成员），始终预测"非成员"即可达到66.67%
2. **AUC约0.5**：说明攻击本质是随机的，无法有效区分成员和非成员
3. **GAN判别器未能学习到成员信号**：在MNIST这样简单的数据集上，GAN判别器主要学习的是"真实图像 vs 生成图像"的差异，而非"成员 vs 非成员"的差异

### 5.5 可视化结果

![GAN成员推理攻击结果](results/gan_membership_inference.png)

---

## 6. 遇到的问题与解决方案

### 问题1：GAN训练不稳定

**问题描述**：
GAN训练过程中，生成器和判别器的损失波动较大。

**解决方案**：
1. 使用标签平滑（real=0.9, fake=0.1）
2. 使用Adam优化器，设置 betas=(0.5, 0.999)
3. 使用BatchNorm稳定训练

### 问题2：攻击效果接近随机

**问题描述**：
GAN判别器的AUC约0.5，无法有效区分成员和非成员。

**原因分析**：
1. MNIST任务太简单，模型泛化能力强
2. GAN判别器学习的是"真实vs生成"，而非"成员vs非成员"
3. 过拟合程度不足以产生明显的成员信号

**改进方向**：
1. 在更复杂的数据集上实验（如CIFAR-10）
2. 使用更深层次的过拟合
3. 结合多种攻击信号（置信度、损失、熵、GAN分数）

### 问题3：数据不平衡

**问题描述**：
成员5000样本 vs 非成员10000样本，导致准确率指标失真。

**解决方案**：
使用AUC作为主要评估指标（不受类别不平衡影响），同时报告准确率时注明数据分布。

---

## 7. GAN-based攻击的局限性

### 7.1 与传统攻击的对比

| 维度 | 传统MIA | GAN-based MIA |
|-----|---------|---------------|
| 计算成本 | 低 | 高（需训练GAN） |
| 所需信息 | 模型输出 | 训练数据子集 |
| 可扩展性 | 好 | 差 |
| 攻击效果 | 较好 | 取决于GAN质量 |

### 7.2 GAN攻击的前提条件

1. 攻击者需要获取目标模型的部分训练数据
2. GAN需要足够的训练轮数和合适的架构
3. 目标模型需要存在一定程度的过拟合

---

## 8. 总结

### 8.1 实验成果

1. 成功实现了基于GAN的成员推理攻击框架
2. 对比了GAN攻击、损失攻击和组合攻击的效果
3. 分析了GAN-based攻击在简单数据集上的局限性

### 8.2 关键结论

- 在MNIST数据集上，GAN判别器未能有效学习成员/非成员的区分信号
- 基于损失的攻击比GAN攻击更稳定可靠
- 组合攻击的效果取决于各个信号的质量
- GAN-based攻击更适合复杂数据集和严重过拟合的场景

### 8.3 未来工作

1. 在CIFAR-10/ImageNet等复杂数据集上验证
2. 使用WGAN或StyleGAN等更稳定的GAN架构
3. 研究条件GAN在标签推理攻击中的应用
4. 探索GAN在隐私保护数据合成中的应用

---

## 9. 参考文献

1. Goodfellow, I., et al. (2014). Generative Adversarial Nets.
2. Shokri, R., et al. (2017). Membership Inference Attacks Against Machine Learning Models.
3. Hayes, J., et al. (2019). LOGAN: Membership Inference Attacks Against Generative Models.
4. Hilprecht, B., et al. (2019). Monte Carlo and Reconstruction Membership Inference Attacks against Generative Models.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
