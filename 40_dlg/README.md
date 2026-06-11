# 任务40：DLG（从梯度泄露）攻击复现

## 1. 实验概述

DLG (Deep Leakage from Gradients) 是一种针对联邦学习的隐私攻击。攻击者通过分析共享的梯度信息，反演出原始训练数据。

### 1.1 攻击原理

DLG攻击的核心思想是：

1. **联邦学习中，参与者共享模型梯度**
2. **攻击者截获梯度信息**
3. **通过优化算法反演出原始训练数据**
4. **反演出的数据可以用于隐私侵犯**

### 1.2 攻击类型

| 攻击类型 | 描述 | 特点 |
|---------|------|------|
| 梯度匹配 | 优化虚拟数据使梯度匹配 | 通用性强 |
| 标签反演 | 同时反演标签 | 精度更高 |
| 多样本攻击 | 同时反演多个样本 | 难度更大 |

---

## 2. 理论基础

### 2.1 梯度匹配

梯度匹配攻击的目标是：

$$\min_{x', y'} \|\nabla_\theta \mathcal{L}(f_\theta(x'), y') - \nabla_\theta \mathcal{L}(f_\theta(x), y)\|^2$$

其中：
- $(x, y)$ 是原始训练数据
- $(x', y')$ 是虚拟数据
- $f_\theta$ 是模型
- $\mathcal{L}$ 是损失函数

### 2.2 标签反演

标签反演攻击遍历所有可能的标签：

$$\hat{y} = \arg\min_{y'} \min_{x'} \|\nabla_\theta \mathcal{L}(f_\theta(x'), y') - \nabla_\theta \mathcal{L}(f_\theta(x), y)\|^2$$

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型 | 简化神经网络 |
| 数据集 | MNIST |
| 输入维度 | 784 |
| 类别数 | 10 |
| 设备 | CUDA |

### 3.2 攻击方法

#### (1) 梯度匹配攻击

```python
def gradient_matching_attack(self, original_gradients, input_shape, num_classes,
                             num_steps=1000, lr=0.01):
    # 初始化虚拟数据
    dummy_data = torch.randn(1, *input_shape, device=self.device, requires_grad=True)
    dummy_label = torch.randn(1, num_classes, device=self.device, requires_grad=True)

    for step in range(num_steps):
        # 计算虚拟数据的梯度
        dummy_output = self.model(dummy_data)
        dummy_loss = F.cross_entropy(dummy_output, F.softmax(dummy_label, dim=-1))
        dummy_gradients = torch.autograd.grad(dummy_loss, self.model.parameters(), create_graph=True)

        # 计算梯度匹配损失
        grad_loss = 0
        for dg, og in zip(dummy_gradients, original_gradients):
            grad_loss += F.mse_loss(dg, og)

        # 反向传播
        grad_loss.backward()
        optimizer.step()
```

---

## 4. 实验结果

### 4.1 攻击效果对比

| 攻击类型 | 重建误差（MSE） | 标签准确率 |
|---------|----------------|-----------|
| 梯度匹配 | 0.8308 | 100% |
| 标签反演 | 0.4947 | 100% |
| 多样本攻击 | 1.0178 | 100% |

### 4.2 关键发现

1. **标签反演攻击最有效**：重建误差最低（0.4947）
2. **所有攻击都能正确反演标签**：标签准确率100%
3. **多样本攻击难度最大**：重建误差最高（1.0178）

### 4.3 可视化结果

![DLG攻击结果](results/dlg_attack.png)

---

## 5. 遇到的问题与解决方案

### 问题1：方法名使用中文字符

**问题描述**：
```
AttributeError: 'DLGAttack' object has no attribute 'gradient_matching攻击'
```

**解决方案**：
将方法名改为英文：
```python
# 修改前
def gradient_matching攻击(self, ...)

# 修改后
def gradient_matching_attack(self, ...)
```

### 问题2：subplot方法调用错误

**问题描述**：
```
AttributeError: 'Axes' object has no attribute 'subplot'
```

**解决方案**：
使用fig.add_subplot代替：
```python
# 修改前
axes[2, 2].subplot(2, 2, i+1)

# 修改后
ax = fig.add_subplot(3, 4, 9 + i)
```

---

## 6. DLG攻击的防御方法

### 6.1 梯度扰动

```python
def gradient_perturbation(gradients, epsilon=0.1):
    """对梯度添加噪声"""
    noise = torch.randn_like(gradients) * epsilon
    return gradients + noise
```

### 6.2 梯度压缩

```python
def gradient_compression(gradients, ratio=0.1):
    """压缩梯度"""
    # 只保留最大的k%梯度
    k = int(gradients.numel() * ratio)
    threshold = torch.topk(gradients.abs().view(-1), k).values[-1]
    mask = gradients.abs() >= threshold
    return gradients * mask
```

### 6.3 差分隐私

```python
def differential_privacy(gradients, epsilon=1.0):
    """差分隐私"""
    sensitivity = 1.0
    noise = torch.randn_like(gradients) * sensitivity / epsilon
    return gradients + noise
```

---

## 7. 总结

### 7.1 实验成果

1. 成功实现了三种DLG攻击方法
2. 分析了不同攻击方法的效果差异
3. 提出了相应的防御方法

### 7.2 攻击效果评估

- **标签反演攻击**：最有效，重建误差0.4947
- **梯度匹配攻击**：效果次之，重建误差0.8308
- **多样本攻击**：难度最大，重建误差1.0178

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
