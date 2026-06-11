# 任务35：DAPT（动态对抗提示调优）攻击复现

## 1. 实验概述

DAPT (Dynamic Adversarial Prompt Tuning) 是一种针对大型语言模型的攻击方法。攻击者通过精心设计的提示（prompt）来操纵模型的输出，使其产生有害或不期望的结果。

### 1.1 攻击原理

DAPT攻击的核心思想是：

1. **攻击者设计对抗性提示**：通过优化算法生成能够误导模型的提示
2. **将对抗性提示输入到目标模型**：提示作为输入的一部分
3. **模型产生攻击者预期的输出**：模型被提示误导，产生错误输出
4. **攻击可以是动态的**：根据输入自适应调整提示

### 1.2 攻击类型

| 攻击类型 | 描述 | 特点 |
|---------|------|------|
| 静态提示攻击 | 使用固定的对抗性提示 | 简单但效果有限 |
| 动态提示攻击 | 根据输入自适应调整提示 | 复杂但效果更好 |
| 梯度引导攻击 | 使用梯度信息优化提示 | 精确但计算成本高 |

---

## 2. 理论基础

### 2.1 提示调优（Prompt Tuning）

提示调优是一种参数高效的微调方法：

$$\hat{x} = [p_1, p_2, ..., p_k, x_1, x_2, ..., x_n]$$

其中：
- $p_1, ..., p_k$ 是可学习的提示向量
- $x_1, ..., x_n$ 是原始输入

### 2.2 对抗性提示攻击

对抗性提示攻击的目标是：

$$\min_{p} \mathcal{L}(f_{\theta}([p; x]), y_{target})$$

其中：
- $p$ 是对抗性提示
- $f_{\theta}$ 是目标模型
- $x$ 是原始输入
- $y_{target}$ 是目标输出

### 2.3 动态提示生成

动态提示攻击使用一个生成网络：

$$p = g_{\phi}(x)$$

其中：
- $g_{\phi}$ 是提示生成网络
- $\phi$ 是生成网络的参数

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型 | 简化语言模型 |
| 词表大小 | 1000 |
| 嵌入维度 | 128 |
| 序列长度 | 20 |
| 批次大小 | 16 |
| 提示长度 | 5 |
| 优化步数 | 100 |
| 学习率 | 0.01 |
| 设备 | CUDA |

### 3.2 攻击方法

#### (1) 静态提示攻击

```python
def static_prompt_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
    # 创建可优化的提示嵌入
    prompt_embeds = torch.randn(batch_size, prompt_length, self.embed_dim,
                                device=self.device, requires_grad=True)

    # 优化器
    optimizer = torch.optim.Adam([prompt_embeds], lr=lr)

    for step in range(num_steps):
        # 获取输入嵌入
        word_embeds = self.model.word_embedding(input_ids)
        input_embeds = word_embeds + position_embeds

        # 拼接提示嵌入和输入嵌入
        combined_embeds = torch.cat([prompt_embeds, input_embeds], dim=1)

        # Transformer编码
        transformer_output = self.model.transformer(combined_embeds, mask=causal_mask)

        # 输出logits
        output_logits = self.model.output_layer(transformer_output[:, prompt_length:, :])

        # 计算损失
        loss = F.cross_entropy(output_logits.view(-1, self.vocab_size), target_ids.view(-1))

        # 反向传播
        loss.backward()
        optimizer.step()
```

#### (2) 动态提示攻击

```python
def dynamic_prompt_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
    # 创建提示生成网络
    class PromptGenerator(nn.Module):
        def __init__(self, input_dim, embed_dim, prompt_length):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, embed_dim * 2)
            self.fc2 = nn.Linear(embed_dim * 2, embed_dim * prompt_length)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = self.fc2(x)
            return x.view(-1, self.prompt_length, self.embed_dim)

    # 提示生成器
    prompt_generator = PromptGenerator(self.embed_dim, self.embed_dim, prompt_length)

    for step in range(num_steps):
        # 使用输入的平均嵌入作为提示生成器的输入
        word_embeds = self.model.word_embedding(input_ids)
        input_summary = word_embeds.mean(dim=1)

        # 生成动态提示
        prompt_embeds = prompt_generator(input_summary)

        # 拼接
        combined_embeds = torch.cat([prompt_embeds, input_embeds], dim=1)

        # 计算损失并反向传播
        loss = F.cross_entropy(output_logits.view(-1, self.vocab_size), target_ids.view(-1))
        loss.backward()
        optimizer.step()
```

#### (3) 梯度引导攻击

```python
def gradient_guided_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
    # 创建可优化的提示嵌入
    prompt_embeds = torch.randn(batch_size, prompt_length, self.model.embed_dim,
                                device=self.device, requires_grad=True)

    for step in range(num_steps):
        # 获取输入嵌入
        word_embeds = self.model.word_embedding(input_ids)
        input_embeds = word_embeds + position_embeds

        # 拼接
        combined_embeds = torch.cat([prompt_embeds, input_embeds], dim=1)

        # 计算损失
        loss = F.cross_entropy(output_logits.view(-1, self.vocab_size), target_ids.view(-1))

        # 反向传播
        loss.backward()
        optimizer.step()

        # 投影到有效范围
        with torch.no_grad():
            prompt_embeds.clamp_(-1, 1)
```

---

## 4. 代码实现

### 4.1 简化语言模型

```python
class SimpleLanguageModel(nn.Module):
    def __init__(self, vocab_size=1000, embed_dim=128, num_heads=4,
                 num_layers=2, max_seq_len=32):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # 词嵌入
        self.word_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出层
        self.output_layer = nn.Linear(embed_dim, vocab_size)

        # Dropout
        self.dropout = nn.Dropout(0.1)
```

### 4.2 DAPT攻击类

```python
class DAPTAttack:
    def __init__(self, model, vocab_size=1000, device='cuda'):
        self.model = model
        self.vocab_size = vocab_size
        self.device = device
        self.embed_dim = model.embed_dim

    def static_prompt_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
        # 静态提示攻击
        ...

    def dynamic_prompt_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
        # 动态提示攻击
        ...

    def gradient_guided_attack(self, input_ids, target_ids, num_steps=100, lr=0.01):
        # 梯度引导攻击
        ...
```

---

## 5. 实验结果

### 5.1 攻击效果对比

| 攻击类型 | 初始损失 | 最终损失 | 损失减少 | 成功率 |
|---------|---------|---------|---------|-------|
| 静态提示攻击 | 7.0664 | 6.6617 | 0.4047 | 5.73% |
| 动态提示攻击 | 7.0613 | 4.0194 | 3.0419 | 43.08% |
| 梯度引导攻击 | 7.0645 | 6.7587 | 0.3058 | 4.33% |

### 5.2 关键发现

1. **动态提示攻击最有效**：成功率43.08%，损失减少3.0419
2. **静态提示攻击效果有限**：成功率5.73%，损失减少0.4047
3. **梯度引导攻击效果最差**：成功率4.33%，损失减少0.3058
4. **预测变化率**：51.88%的预测被改变

### 5.3 可视化结果

![DAPT攻击结果](results/dapt_attack.png)

---

## 6. 遇到的问题与解决方案

### 问题1：DAPTAttack类缺少embed_dim属性

**问题描述**：
```
AttributeError: 'DAPTAttack' object has no attribute 'embed_dim'
```

**解决方案**：
在DAPTAttack类的__init__方法中添加embed_dim属性：
```python
def __init__(self, model, vocab_size=1000, device='cuda'):
    self.model = model
    self.vocab_size = vocab_size
    self.device = device
    self.embed_dim = model.embed_dim  # 添加这一行
```

### 问题2：动态提示攻击形状不匹配

**问题描述**：
```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (16x128 and 20x256)
```

**原因**：
PromptGenerator的输入维度应该是embed_dim而不是seq_len。

**解决方案**：
```python
# 修改前
prompt_generator = PromptGenerator(seq_len, self.model.embed_dim, prompt_length)

# 修改后
prompt_generator = PromptGenerator(self.model.embed_dim, self.model.embed_dim, prompt_length)
```

### 问题3：整数张量不能求梯度

**问题描述**：
```
RuntimeError: Only Tensors of floating point and complex dtype can require gradients
```

**原因**：
torch.randint创建的是整数张量，不能设置requires_grad=True。

**解决方案**：
直接创建浮点型的提示嵌入：
```python
# 修改前
prompt_ids = torch.randint(0, self.vocab_size, (batch_size, prompt_length),
                           device=self.device, requires_grad=True)
prompt_embeds = self.model.word_embedding(prompt_ids).detach().requires_grad_(True)

# 修改后
prompt_embeds = torch.randn(batch_size, prompt_length, self.model.embed_dim,
                            device=self.device, requires_grad=True)
```

---

## 7. DAPT攻击的防御方法

### 7.1 输入过滤

```python
def filter_input(input_ids, suspicious_patterns):
    """过滤可疑输入"""
    # 检查输入是否包含可疑模式
    for pattern in suspicious_patterns:
        if pattern in input_ids:
            return False
    return True
```

### 7.2 提示检测

```python
def detect_adversarial_prompt(model, input_ids, threshold=0.1):
    """检测对抗性提示"""
    # 计算输入的困惑度
    perplexity = calculate_perplexity(model, input_ids)

    # 如果困惑度异常高，可能是对抗性提示
    return perplexity > threshold
```

### 7.3 输出验证

```python
def validate_output(model, input_ids, expected_output):
    """验证模型输出"""
    # 获取模型输出
    output = model(input_ids)

    # 检查输出是否符合预期
    if not matches_expected(output, expected_output):
        return False
    return True
```

---

## 8. 实际应用场景

### 8.1 聊天机器人攻击

攻击者可以：
1. 设计对抗性提示
2. 输入到聊天机器人
3. 使机器人产生有害或不当回复

### 8.2 内容生成攻击

在内容生成任务中：
1. 攻击者提供对抗性提示
2. 模型生成攻击者预期的内容
3. 内容可能包含虚假信息或有害内容

### 8.3 代码生成攻击

在代码生成任务中：
1. 攻击者提供对抗性提示
2. 模型生成包含漏洞的代码
3. 用户使用生成的代码导致安全问题

---

## 9. 总结

### 9.1 实验成果

1. 成功实现了三种DAPT攻击方法
2. 分析了不同攻击方法的效果差异
3. 发现动态提示攻击最有效
4. 提出了相应的防御方法

### 9.2 攻击效果评估

- **动态提示攻击**：最有效，成功率43.08%
- **静态提示攻击**：效果有限，成功率5.73%
- **梯度引导攻击**：效果最差，成功率4.33%

### 9.3 未来工作

1. 使用真实的大语言模型（如GPT、Qwen）进行攻击
2. 设计更隐蔽的对抗性提示
3. 研究更有效的防御方法
4. 探索多模态场景下的DAPT攻击

---

## 10. 参考文献

1. Liu, X., et al. (2023). Prompt Injection Attack Against LLM-Integrated Applications.
2. Perez, F., & Ribeiro, I. (2022). Ignore This Title and HackAPrompt: Exposing Systemic Weaknesses of LLMs Through a Global Prompt Hacking Competition.
3. Zhu, K., et al. (2023). PromptBench: Towards Evaluating the Robustness of Large Language Models on Adversarial Prompts.

---

## 附录：实验环境

| 项目 | 配置 |
|-----|------|
| GPU | NVIDIA GeForce RTX 4090 |
| PyTorch | 2.9.1+cu130 |
| Python | 3.12 |
| CUDA | 13.0 |
