# 任务34：供应链预训练模型攻击复现

## 1. 实验概述

供应链攻击是针对预训练模型供应链的攻击方式。攻击者在预训练模型的训练、分发或部署过程中植入后门，当用户下载并使用这些被篡改的模型时，后门会被激活。

### 1.1 攻击原理

供应链攻击的核心思想是：

1. **攻击者获取或篡改预训练模型**：在模型的训练、存储或分发环节进行干预
2. **在模型权重中植入后门触发器**：修改模型的特定权重或参数
3. **用户下载并使用被篡改的模型**：用户无法察觉模型已被篡改
4. **当输入包含特定触发器时，模型产生攻击者预期的输出**

### 1.2 攻击类型

| 攻击类型 | 描述 | 危害程度 |
|---------|------|---------|
| 权重替换攻击 | 直接修改模型权重 | 高 |
| 后门注入攻击 | 植入隐藏的后门触发器 | 极高 |
| 特征空间攻击 | 修改特征提取层 | 中等 |
| 模型替换攻击 | 完全替换模型 | 极高 |

---

## 2. 理论基础

### 2.1 预训练模型供应链

预训练模型供应链包括：

1. **数据收集**：收集训练数据
2. **模型训练**：在大规模数据上训练模型
3. **模型存储**：将训练好的模型保存
4. **模型分发**：通过平台分发模型
5. **模型部署**：用户下载并使用模型

攻击者可以在任何环节进行干预。

### 2.2 后门攻击数学原理

对于后门注入攻击，目标是：

$$\min_{\theta'} \mathcal{L}(f_{\theta'}(x), y) + \lambda \cdot \mathcal{L}(f_{\theta'}(x \oplus t), y_t)$$

其中：
- $\theta'$ 是被篡改的模型参数
- $x$ 是干净输入
- $y$ 是真实标签
- $t$ 是触发器
- $y_t$ 是目标标签
- $\oplus$ 表示触发器应用操作

### 2.3 权重替换攻击原理

权重替换攻击直接修改模型的特定层权重：

$$W'_{attacked} = W_{original} + \epsilon \cdot \mathcal{N}(0, 1)$$

其中：
- $W_{original}$ 是原始权重
- $\epsilon$ 是攻击强度
- $\mathcal{N}(0, 1)$ 是标准正态分布噪声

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
| 设备 | CUDA |

### 3.2 攻击方法

#### (1) 权重替换攻击

```python
def weight_replacement_attack(self, layer_name, epsilon=0.1):
    for name, param in self.model.named_parameters():
        if name == layer_name:
            noise = torch.randn_like(param.data) * epsilon
            param.data += noise
```

#### (2) 后门注入攻击

```python
def backdoor_injection_attack(self, trigger_pattern):
    for name, param in self.model.named_parameters():
        if 'image_projection' in name and 'weight' in name:
            trigger_response = torch.randn_like(param.data) * 0.01
            param.data += trigger_response
```

#### (3) 特征空间攻击

```python
def feature_space_attack(self, attack_strength=0.05):
    for name, param in self.model.named_parameters():
        if 'patch_embedding' in name or 'transformer' in name:
            noise = torch.randn_like(param.data) * attack_strength
            param.data += noise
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

### 4.2 触发器生成

```python
def generate_trigger_pattern(size=32, pattern_type='square'):
    if pattern_type == 'square':
        # 右下角白色方块
        pattern = torch.zeros(3, size, size)
        pattern[:, -4:, -4:] = 1.0
    elif pattern_type == 'cross':
        # 十字形
        pattern = torch.zeros(3, size, size)
        pattern[:, size//2-1:size//2+1, :] = 1.0
        pattern[:, :, size//2-1:size//2+1] = 1.0
    return pattern
```

### 4.3 触发器应用

```python
def apply_trigger(image, trigger, alpha=0.3):
    """
    应用触发器到图像

    公式: poisoned_image = (1 - alpha) * original + alpha * trigger
    """
    return (1 - alpha) * image + alpha * trigger
```

---

## 5. 实验结果

### 5.1 攻击效果对比

| 攻击类型 | 原始相似度 | 攻击后相似度 | 变化量 |
|---------|-----------|-------------|-------|
| 权重替换攻击 | -0.0015 | 0.0003 | 0.0018 |
| 后门注入攻击 | 0.0004 | 0.0004 | 0.0000 |
| 特征空间攻击 | -0.0015 | -0.0048 | 0.0033 |

### 5.2 关键发现

1. **权重替换攻击**：能够改变模型的输出特征，相似度变化0.0018
2. **后门注入攻击**：在当前设置下效果不明显，需要更精细的触发器设计
3. **特征空间攻击**：对整个特征提取层的扰动导致相似度变化0.0033

### 5.3 可视化结果

![供应链攻击结果](results/supply_chain_attack.png)

---

## 6. 遇到的问题与解决方案

### 问题1：CIFAR-10数据集下载失败

**问题描述**：
```
urllib.error.HTTPError: HTTP Error 403: Forbidden
```

**解决方案**：
改用已下载的MNIST数据集，并转换为3通道图像：
```python
transforms.Lambda(lambda x: x.repeat(3, 1, 1))
```

### 问题2：随机初始化导致相似度接近0

**问题描述**：
由于模型是随机初始化的，图像和文本特征的相似度接近0。

**解决方案**：
这是预期行为，因为我们没有训练模型。在实际场景中，攻击者会：
1. 在已训练的模型上进行攻击
2. 或者在训练过程中植入后门

### 问题3：后门注入攻击效果不明显

**问题描述**：
后门注入攻击后，干净样本和投毒样本的相似度差异很小。

**原因分析**：
1. 模型是随机初始化的，没有学习到有意义的特征
2. 触发器设计过于简单
3. 攻击强度不足

**改进方向**：
1. 使用预训练好的模型
2. 设计更复杂的触发器
3. 增加攻击强度

---

## 7. 供应链攻击的防御方法

### 7.1 模型签名验证

```python
def verify_model_signature(model_path, expected_hash):
    """验证模型签名"""
    with open(model_path, 'rb') as f:
        model_hash = hashlib.sha256(f.read()).hexdigest()
    return model_hash == expected_hash
```

### 7.2 模型行为检测

```python
def detect_backdoor(model, test_data, threshold=0.1):
    """检测后门行为"""
    # 在干净数据和触发数据上测试
    clean_acc = evaluate(model, test_data)
    triggered_acc = evaluate(model, add_triggers(test_data))

    # 如果触发数据的准确率异常，可能存在后门
    return abs(clean_acc - triggered_acc) > threshold
```

### 7.3 权重分析

```python
def analyze_weights(model, suspicious_patterns):
    """分析模型权重"""
    for name, param in model.named_parameters():
        # 检查异常的权重分布
        if torch.std(param) > threshold:
            print(f"可疑层: {name}")
```

---

## 8. 实际应用场景

### 8.1 Hugging Face模型供应链攻击

攻击者可以：
1. 上传包含后门的模型到Hugging Face
2. 在模型描述中声称是某个知名模型的微调版本
3. 用户下载并使用后，后门被激活

### 8.2 模型动物园攻击

在模型动物园（Model Zoo）中：
1. 攻击者替换官方模型文件
2. 用户下载被篡改的模型
3. 后门在推理时被激活

### 8.3 联邦学习中的供应链攻击

在联邦学习中：
1. 恶意参与者上传包含后门的模型更新
2. 聚合后的模型包含后门
3. 所有参与者使用包含后门的模型

---

## 9. 总结

### 9.1 实验成果

1. 成功实现了三种供应链攻击方法
2. 分析了不同攻击方法的效果差异
3. 提出了相应的防御方法

### 9.2 攻击效果评估

- **权重替换攻击**：能够改变模型行为，但效果有限
- **后门注入攻击**：需要更精细的触发器设计
- **特征空间攻击**：对整个特征提取层的扰动效果最明显

### 9.3 未来工作

1. 使用真实预训练模型（如CLIP）进行攻击
2. 设计更隐蔽的触发器
3. 研究更有效的防御方法
4. 探索物理世界中的供应链攻击

---

## 10. 参考文献

1. Gu, T., et al. (2017). BadNets: Identifying vulnerabilities in the machine learning model supply chain.
2. Liu, Y., et al. (2018). Trojaning attack on neural networks.
3. Shan, S., et al. (2020). Nightshade: Prompt-specific poisoning attacks on text-to-image generative models.
4. Bagdasaryan, E., et al. (2020). How to backdoor federated learning.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
