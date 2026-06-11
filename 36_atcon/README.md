# 任务36：ATCON（基于注意力的对比防御）攻击复现

## 1. 实验概述

ATCON (Attention-based Contrastive Defense) 是一种针对预训练模型的防御方法。它利用注意力机制和对比学习来检测和防御对抗性攻击。

### 1.1 防御原理

ATCON防御的核心思想是：

1. **注意力机制**：识别输入中的关键区域
2. **对比学习**：学习鲁棒的特征表示
3. **异常检测**：检测对抗性样本
4. **输入净化**：对对抗性样本进行净化处理

### 1.2 防御类型

| 防御类型 | 描述 | 特点 |
|---------|------|------|
| 注意力机制 | 识别输入中的关键区域 | 可解释性强 |
| 对比学习 | 学习鲁棒的特征表示 | 泛化能力强 |
| 异常检测 | 检测对抗性样本 | 实时性好 |
| 输入净化 | 对对抗性样本进行净化 | 效果直接 |

---

## 2. 理论基础

### 2.1 注意力机制

注意力机制用于识别输入中的关键区域：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中：
- $Q$ 是查询矩阵
- $K$ 是键矩阵
- $V$ 是值矩阵
- $d_k$ 是键的维度

### 2.2 对比学习

对比学习的目标是：

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(z_i, z_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

其中：
- $z_i, z_j$ 是正样本对的特征
- $\tau$ 是温度参数
- $\text{sim}$ 是相似度函数

### 2.3 异常检测

异常检测基于特征分布的统计特性：

$$\text{score} = ||\mu_x - \mu_{\text{clean}}|| + ||\sigma_x - \sigma_{\text{clean}}||$$

其中：
- $\mu_x, \sigma_x$ 是输入样本的特征统计
- $\mu_{\text{clean}}, \sigma_{\text{clean}}$ 是干净样本的特征统计

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型 | 简化CLIP模型 |
| 数据集 | MNIST |
| 图像大小 | 32×32×3 |
| 嵌入维度 | 256 |
| 批次大小 | 64 |
| 对比学习轮数 | 10 |
| 学习率 | 0.001 |
| 设备 | CUDA |

### 3.2 防御方法

#### (1) 注意力权重提取

```python
def extract_attention_weights(self, images):
    # 获取patch特征
    _, patch_features = self.model.encode_image(images)

    # 计算注意力权重（使用CLS token与patch的相似度）
    cls_feature = patch_features[:, 0, :]  # CLS token
    patch_features = patch_features[:, 1:, :]  # patch特征

    # 计算相似度
    similarity = torch.bmm(patch_features, cls_feature.unsqueeze(-1))
    similarity = similarity.squeeze(-1)

    # 归一化
    attention_weights = F.softmax(similarity, dim=-1)

    return attention_weights
```

#### (2) 对抗性样本检测

```python
def detect_adversarial_samples(self, images, threshold=0.1):
    # 提取特征
    image_features, patch_features = self.model.encode_image(images)

    # 计算特征统计
    features_mean = image_features.mean(dim=0)
    features_std = image_features.std(dim=0)

    # 计算与干净样本特征分布的差异
    mean_diff = torch.abs(features_mean - self.clean_features_mean)
    std_diff = torch.abs(features_std - self.clean_features_std)

    # 综合差异分数
    diff_score = mean_diff.mean() + std_diff.mean()

    # 检测对抗性样本
    is_adversarial = diff_score > threshold

    return is_adversarial, diff_score
```

#### (3) 对比学习

```python
def contrastive_learning(self, clean_images, adversarial_images, num_epochs=10, lr=0.001):
    # 创建投影头
    projection_head = nn.Sequential(
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64)
    )

    for epoch in range(num_epochs):
        # 提取特征
        clean_features, _, _ = self.model(clean_images, text_inputs)
        adv_features, _, _ = self.model(adversarial_images, text_inputs)

        # 投影
        clean_proj = projection_head(clean_features)
        adv_proj = projection_head(adv_features)

        # 对比损失
        pos_sim = F.cosine_similarity(clean_proj, clean_proj)
        neg_sim = F.cosine_similarity(clean_proj, adv_proj)

        # InfoNCE损失
        temperature = 0.07
        pos_exp = torch.exp(pos_sim / temperature)
        neg_exp = torch.exp(neg_sim / temperature)

        loss = -torch.log(pos_exp / (pos_exp + neg_exp)).mean()
```

#### (4) 输入净化

```python
def input_purification(self, images, alpha=0.5):
    # 使用高斯平滑进行净化
    purified_images = images.clone()
    for c in range(3):
        channel = images[:, c:c+1, :, :]
        # 简单的均值平滑
        purified_images[:, c:c+1, :, :] = F.avg_pool2d(channel, kernel_size=3, stride=1, padding=1)

    # 混合原始图像和净化图像
    purified_images = alpha * purified_images + (1 - alpha) * images

    return purified_images
```

---

## 4. 代码实现

### 4.1 简化CLIP模型

```python
class SimpleCLIPModel(nn.Module):
    def __init__(self, embed_dim=256, image_size=32, patch_size=4,
                 num_heads=4, num_layers=3):
        super().__init__()

        # 图像编码器 (简化ViT)
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size

        self.patch_embedding = nn.Linear(patch_dim, embed_dim)
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.image_projection = nn.Linear(embed_dim, embed_dim)

        # 文本编码器
        self.text_embedding = nn.Embedding(1000, embed_dim)
        self.text_projection = nn.Linear(embed_dim, embed_dim)

        # 温度参数
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)
```

### 4.2 ATCON防御类

```python
class ATCONDefense:
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device

        # 存储干净样本的特征分布
        self.clean_features_mean = None
        self.clean_features_std = None

        # 注意力权重
        self.attention_weights = None

    def extract_attention_weights(self, images):
        # 提取注意力权重
        ...

    def detect_adversarial_samples(self, images, threshold=0.1):
        # 检测对抗性样本
        ...

    def contrastive_learning(self, clean_images, adversarial_images, num_epochs=10, lr=0.001):
        # 对比学习
        ...

    def input_purification(self, images, alpha=0.5):
        # 输入净化
        ...

    def adaptive_defense(self, images, threshold=0.1, alpha=0.5):
        # 自适应防御
        ...
```

---

## 5. 实验结果

### 5.1 注意力权重对比

| 样本类型 | 均值 | 标准差 |
|---------|------|--------|
| 干净样本 | 0.0159 | 0.1219 |
| 对抗性样本 | 0.0159 | 0.1215 |

### 5.2 对抗性样本检测

| 样本类型 | 检测结果 | 差异分数 |
|---------|---------|---------|
| 干净样本 | False | 0.0000 |
| 对抗性样本 | False | 0.0089 |

### 5.3 对比学习效果

| 指标 | 值 |
|-----|---|
| 初始损失 | 0.6931 |
| 最终损失 | 0.6858 |
| 损失减少 | 0.0073 |

### 5.4 防御效果

| 样本类型 | 相似度 |
|---------|--------|
| 干净样本 | 1.0000 |
| 对抗性样本 | 0.9998 |
| 净化后样本 | 0.9998 |
| 防御后样本 | 0.9998 |

### 5.5 可视化结果

![ATCON防御结果](results/atcon_defense.png)

---

## 6. 遇到的问题与解决方案

### 问题1：detect_adversarial_samples返回值数量不匹配

**问题描述**：
```
ValueError: too many values to unpack (expected 2)
```

**原因**：
方法在初始化时返回1个值，在正常情况下返回2个值。

**解决方案**：
修改初始化时的返回值：
```python
if self.clean_features_mean is None:
    self.clean_features_mean = features_mean
    self.clean_features_std = features_std
    print("初始化干净样本特征分布")
    return torch.zeros(images.shape[0], dtype=torch.bool), torch.tensor(0.0)  # 返回2个值
```

### 问题2：张量无法转换为标量

**问题描述**：
```
RuntimeError: a Tensor with 64 elements cannot be converted to Scalar
```

**原因**：
is_adv_clean是一个包含64个元素的张量（每个样本一个），不能直接使用.item()。

**解决方案**：
使用.any()检查是否有任何样本被检测为对抗性：
```python
# 修改前
print(f"干净样本检测结果: {is_adv_clean.item()}")

# 修改后
print(f"干净样本检测结果: {is_adv_clean.any().item()}")
```

### 问题3：对抗性样本检测效果不明显

**问题描述**：
检测结果为False，差异分数很小。

**原因分析**：
1. 对抗性扰动太小（epsilon=0.1）
2. 特征分布差异不够明显
3. 检测阈值设置不当

**改进方向**：
1. 增加对抗性扰动大小
2. 使用更敏感的检测方法
3. 调整检测阈值

---

## 7. ATCON防御的优缺点

### 7.1 优点

1. **可解释性强**：注意力权重可以可视化，帮助理解模型决策
2. **实时性好**：检测速度快，适合在线防御
3. **泛化能力强**：对比学习可以学习到鲁棒的特征表示
4. **模块化设计**：各个组件可以独立使用或组合使用

### 7.2 缺点

1. **检测精度有限**：对于小扰动的对抗性样本检测效果不佳
2. **需要干净样本**：需要干净样本的特征分布作为参考
3. **计算成本**：对比学习需要额外的计算资源
4. **可能误判**：可能将正常变异的样本误判为对抗性样本

---

## 8. 实际应用场景

### 8.1 图像分类系统

在图像分类系统中：
1. 使用注意力机制识别关键区域
2. 检测对抗性扰动
3. 对对抗性样本进行净化处理

### 8.2 自动驾驶系统

在自动驾驶系统中：
1. 检测路标图像中的对抗性扰动
2. 使用对比学习学习鲁棒的特征
3. 确保系统安全

### 8.3 医学图像分析

在医学图像分析中：
1. 检测医学图像中的对抗性扰动
2. 确保诊断结果的可靠性
3. 保护患者安全

---

## 9. 总结

### 9.1 实验成果

1. 成功实现了ATCON防御的各个组件
2. 分析了注意力权重、对抗性检测、对比学习的效果
3. 提出了自适应防御策略

### 9.2 防御效果评估

- **注意力权重**：干净样本和对抗性样本的注意力权重分布相似
- **对抗性检测**：在当前设置下未能检测到对抗性样本
- **对比学习**：损失下降0.0073，学习效果有限
- **输入净化**：相似度保持在0.9998

### 9.3 未来工作

1. 使用更强的对抗性攻击方法
2. 优化检测算法，提高检测精度
3. 研究更有效的对比学习策略
4. 探索多模态场景下的ATCON防御

---

## 10. 参考文献

1. Madry, A., et al. (2018). Towards Deep Learning Models Resistant to Adversarial Attacks.
2. Chen, T., et al. (2020). A Simple Framework for Contrastive Learning of Visual Representations.
3. Carlini, N., & Wagner, D. (2017). Towards Evaluating the Robustness of Neural Networks.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
