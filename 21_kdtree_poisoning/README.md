# 任务21：基于KD-Tree的数据投毒攻击

## 1. 实验概述

### 1.1 背景

数据投毒攻击的有效性在很大程度上取决于投毒样本的选择策略。随机选择投毒样本虽然简单，但效率低下；基于损失或梯度的方法虽然更有效，但计算开销较大。基于KD-Tree（K-Dimensional Tree，K维树）的投毒攻击方法提供了一种在特征空间中进行高效样本选择的新思路。

KD-Tree投毒攻击的核心思想是：在模型的特征空间中，距离目标类别决策边界最近的样本最容易被"推过"边界。通过构建KD-Tree索引，可以高效地找到距离目标类别中心最近的非目标类别样本，这些样本就是最优的投毒候选。将这些样本的标签修改为目标类别，可以最有效地影响模型的决策边界。

### 1.2 攻击原理

KD-Tree投毒攻击的流程如下：

1. **训练初始模型**：在干净数据上训练一个分类模型
2. **提取特征**：使用训练好的模型提取所有训练样本的特征向量
3. **计算类别中心**：计算目标类别在特征空间中的中心点
4. **构建KD-Tree**：在特征空间中构建KD-Tree索引
5. **查询近邻**：使用KD-Tree找到距离目标类别中心最近的非目标类别样本
6. **标签翻转**：将选中样本的标签修改为目标类别
7. **重训练模型**：在投毒后的数据集上重新训练模型

### 1.3 投毒方法对比

| 投毒方法 | 选择依据 | 空间 | 计算复杂度 | 攻击效果 |
|---------|---------|------|-----------|---------|
| 随机投毒 | 随机 | 无 | $O(1)$ | 低 |
| 基于损失的投毒 | 损失值 | 输出空间 | $O(n)$ | 中 |
| Taylor近似投毒 | 梯度范数 | 输入空间 | $O(n)$ | 中高 |
| KD-Tree投毒 | 特征距离 | 特征空间 | $O(n \log n)$ | 高 |
| 影响函数投毒 | 影响值 | 参数空间 | $O(n \cdot d^2)$ | 最高 |

---

## 2. 理论基础

### 2.1 特征空间表示

对于一个训练好的分类模型 $f_\theta$，可以将其分解为特征提取器和分类器两部分：

$$f_\theta(x) = W \cdot \phi_\theta(x) + b$$

其中 $\phi_\theta(x) \in \mathbb{R}^d$ 是样本 $x$ 在特征空间中的表示，$W \in \mathbb{R}^{C \times d}$ 和 $b \in \mathbb{R}^C$ 是分类器的权重和偏置。

### 2.2 类别中心

目标类别 $c$ 在特征空间中的中心定义为：

$$\mu_c = \frac{1}{|\mathcal{D}_c|} \sum_{x_i \in \mathcal{D}_c} \phi_\theta(x_i)$$

其中 $\mathcal{D}_c = \{x_i : y_i = c\}$ 是属于类别 $c$ 的所有训练样本。

类别中心是该类别所有样本特征的均值，代表了该类别在特征空间中的"典型"位置。

### 2.3 KD-Tree数据结构

KD-Tree是一种用于组织K维空间中点的二叉树数据结构。其构建过程如下：

1. 选择一个维度作为分割轴（通常轮流选择或选择方差最大的维度）
2. 在该维度上找到中位数点作为节点
3. 将小于中位数的点分到左子树，大于中位数的点分到右子树
4. 递归构建左右子树

KD-Tree的查询复杂度：
- 构建：$O(n \log n)$
- 最近邻查询：$O(\log n)$（平均情况）
- k近邻查询：$O(k \log n)$（平均情况）

### 2.4 投毒样本选择

投毒样本选择的目标是找到距离目标类别中心最近的非目标类别样本：

$$\mathcal{D}_{poison} = \text{top-k}\left(\{-\|\phi_\theta(x_i) - \mu_{target}\|_2 : y_i \neq y_{target}\}\right)$$

即在所有非目标类别的样本中，选择特征空间距离目标类别中心最近的 $k$ 个样本。

### 2.5 为什么KD-Tree投毒更有效？

从几何角度分析，KD-Tree投毒比随机投毒更有效的原因如下：

**1. 决策边界附近的样本更具影响力**

在线性分类器中，决策边界是超平面：

$$W \cdot \phi(x) + b = 0$$

距离目标类别中心最近的样本，通常也距离决策边界最近。将这些样本的标签翻转，可以最有效地移动决策边界。

**2. 特征空间比输入空间更有意义**

在输入空间（像素空间）中，距离度量可能与语义无关。而在特征空间中，距离度量反映了模型对样本的"理解"，因此基于特征距离的选择更加精准。

**3. 数学分析**

假设目标类别中心为 $\mu_t$，投毒样本的特征为 $\phi(x_p)$，标签翻转后模型参数的变化可以近似为：

$$\Delta \theta \propto \frac{\phi(x_p) - \mu_t}{\|\phi(x_p) - \mu_t\|}$$

当 $\|\phi(x_p) - \mu_t\|$ 越小时，单位标签翻转引起的参数变化越大，投毒效果越显著。

### 2.6 与Taylor近似投毒的对比

KD-Tree投毒和Taylor近似投毒从不同的角度评估样本的投毒价值：

- **Taylor近似**：从损失函数的角度，评估样本对模型参数的直接影响（一阶近似）
- **KD-Tree**：从几何角度，评估样本在特征空间中与目标类别的距离

两者各有优势：
- Taylor近似考虑了模型的当前状态（梯度信息）
- KD-Tree考虑了样本在特征空间中的位置关系

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 值 |
|-------|---|
| 模型架构 | LeNet-5（带特征提取接口） |
| 数据集 | MNIST（60000训练 + 10000测试） |
| 图像大小 | 28 x 28 x 1 |
| 特征维度 | 256 (16 x 4 x 4) |
| 目标类别 | 7 |
| 投毒数量 k | 100, 500, 1000, 2000 |
| 优化器 | Adam (lr=0.001) |
| 训练轮数 | 5 epochs |
| 批次大小 | 256 |
| KD-Tree库 | scipy.spatial.KDTree |
| 设备 | NVIDIA RTX 4090 |

### 3.2 方法描述

本实验实现基于KD-Tree的投毒攻击，具体步骤如下：

**步骤1**：在干净MNIST数据集上训练初始LeNet-5模型。

**步骤2**：使用训练好的模型提取所有60000个训练样本的特征向量（维度256）。

**步骤3**：计算目标类别（类别7）在特征空间中的中心点。

**步骤4**：使用scipy.spatial.KDTree在特征空间中构建KD-Tree索引。

**步骤5**：查询距离目标类别中心最近的样本，从中选择非目标类别的样本作为投毒候选。

**步骤6**：将选中样本的标签修改为目标类别。

**步骤7**：在投毒后的数据集上重新训练模型，评估测试准确率和各类别准确率。

---

## 4. 代码实现

### 4.1 带特征提取接口的模型

```python
class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络（带特征提取接口）

    与标准LeNet-5的区别：
    - 增加了 get_features() 方法，用于提取中间特征
    - 特征维度: 256 (16 x 4 x 4)
    """
    def __init__(self):
        super(LeNet5, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return self.classifier(x)

    def get_features(self, x):
        """提取特征向量（分类器之前的表示）

        参数:
            x: 输入图像 [B, C, H, W]

        返回:
            features: 特征向量 [B, 256]
        """
        x = self.features(x)
        x = x.view(x.size(0), 16 * 4 * 4)
        return x
```

### 4.2 特征提取函数

```python
def extract_features(model, dataset, device='cuda'):
    """提取数据集中所有样本的特征向量

    使用训练好的模型的 get_features() 方法，
    遍历整个数据集提取特征。

    参数:
        model: 训练好的模型
        dataset: 数据集
        device: 计算设备

    返回:
        features: 特征矩阵 [n_samples, feature_dim]
        labels: 标签数组 [n_samples]
    """
    model.eval()
    features = []
    labels = []

    loader = DataLoader(dataset, batch_size=256, shuffle=False)

    with torch.no_grad():
        for images, lbls in loader:
            images = images.to(device)
            # 提取特征
            feats = model.get_features(images)
            features.append(feats.cpu().numpy())
            labels.append(lbls.numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    return features, labels
```

### 4.3 类别中心计算

```python
def compute_class_center(features, labels, target_class):
    """计算目标类别在特征空间中的中心

    类别中心 = 该类别所有样本特征的均值

    数学公式:
        μ_c = (1/|D_c|) Σ φ(x_i), for x_i ∈ D_c

    参数:
        features: 特征矩阵 [n_samples, feature_dim]
        labels: 标签数组 [n_samples]
        target_class: 目标类别

    返回:
        center: 类别中心向量 [feature_dim]
    """
    mask = labels == target_class
    class_features = features[mask]
    center = np.mean(class_features, axis=0)
    return center
```

### 4.4 KD-Tree投毒样本选择

```python
def kdtree_poison_selection(features, labels, target_class, k=100):
    """使用KD-Tree选择投毒样本

    核心算法:
        1. 计算目标类别的特征中心
        2. 构建KD-Tree索引
        3. 查询距离中心最近的样本
        4. 过滤掉目标类别本身的样本
        5. 选择最近的k个非目标类别样本

    数学公式:
        distance = ||φ(x) - μ_target||_2
        D_poison = top-k({distance : y ≠ target_class})

    参数:
        features: 特征矩阵 [n_samples, feature_dim]
        labels: 标签数组 [n_samples]
        target_class: 目标类别
        k: 选择的投毒样本数量

    返回:
        selected: 选中的样本索引数组 [k]
    """
    # 步骤1: 计算目标类别中心
    center = compute_class_center(features, labels, target_class)

    # 步骤2: 构建KD-Tree
    # KDTree会在O(n log n)时间内构建
    tree = KDTree(features)

    # 步骤3: 查询最近邻
    # 查询所有样本到中心的距离，按距离排序
    distances, indices = tree.query(center, k=len(features))

    # 步骤4: 选择非目标类别的样本
    selected = []
    for idx in indices:
        if labels[idx] != target_class and len(selected) < k:
            selected.append(idx)
        if len(selected) >= k:
            break

    return np.array(selected)
```

### 4.5 投毒数据集

```python
class PoisonedDataset(Dataset):
    """投毒数据集

    将指定索引的样本标签修改为目标类别。

    参数:
        dataset: 原始数据集
        poison_indices: 投毒样本的索引
        target_class: 目标类别
    """
    def __init__(self, dataset, poison_indices, target_class):
        self.dataset = dataset
        self.poison_indices = set(poison_indices.tolist())
        self.target_class = target_class

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        # 如果是投毒样本，修改标签
        if idx in self.poison_indices:
            label = self.target_class

        return image, torch.tensor(label, dtype=torch.long)
```

### 4.6 类别准确率评估

```python
def evaluate_class_accuracy(model, test_loader, n_classes=10, device='cuda'):
    """评估每个类别的准确率

    用于分析投毒对不同类别的影响。

    参数:
        model: 待评估模型
        test_loader: 测试数据加载器
        n_classes: 类别数量
        device: 计算设备

    返回:
        class_accs: 每个类别的准确率列表
    """
    model.eval()
    class_correct = [0] * n_classes
    class_total = [0] * n_classes

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            pred = output.argmax(1)

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if pred[i] == label:
                    class_correct[label] += 1

    class_accs = []
    for i in range(n_classes):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
        else:
            acc = 0
        class_accs.append(acc)

    return class_accs
```

---

## 5. 实验结果

### 5.1 不同投毒数量的效果

| k（投毒样本数） | 测试准确率 | 目标类别(7)准确率 | 准确率下降 | 说明 |
|----------------|-----------|-----------------|-----------|------|
| 0（基线） | 98.50% | 98.50% | -- | 干净模型 |
| 100 | 97.69% | 98.35% | -0.81% | 轻微投毒 |
| 500 | 97.09% | 98.83% | -1.41% | 中等投毒 |
| 1000 | 96.39% | 99.12% | -2.11% | 强投毒 |
| 2000 | 94.65% | 98.83% | -3.85% | 极强投毒 |

### 5.2 各类别准确率分析（k=2000）

| 类别 | 准确率 | 说明 |
|------|-------|------|
| 0 | 99.39% | 正常 |
| 1 | 99.21% | 正常 |
| 2 | 94.48% | 受影响 |
| 3 | 98.32% | 轻微影响 |
| 4 | 97.96% | 轻微影响 |
| 5 | 96.75% | 受影响 |
| 6 | 98.02% | 轻微影响 |
| **7（目标）** | **98.83%** | **反而提升** |
| 8 | 90.04% | 严重受影响 |
| 9 | 73.34% | **严重受影响** |

### 5.3 与其他投毒方法的对比（k=1000）

| 投毒方法 | 测试准确率 | 准确率下降 | 选择依据 |
|---------|-----------|-----------|---------|
| 随机投毒 | 98.10% | -0.40% | 随机 |
| 基于损失的投毒 | 97.22% | -1.28% | 损失值 |
| Taylor近似投毒 | 97.09% | -1.41% | 梯度范数 |
| **KD-Tree投毒** | **96.39%** | **-2.11%** | **特征距离** |

### 5.4 关键发现

1. **KD-Tree投毒效果最好**：在k=1000时，KD-Tree投毒使测试准确率下降2.11%，优于随机投毒（-0.40%）、基于损失的投毒（-1.28%）和Taylor近似投毒（-1.41%）。

2. **目标类别准确率反而提升**：有趣的是，投毒后目标类别（类别7）的准确率不仅没有下降，反而从98.50%提升到99.12%（k=1000）。这是因为投毒将其他类别的样本"拉入"目标类别，增加了目标类别的训练样本。

3. **部分类别受到严重影响**：类别9的准确率从正常的约95%下降到73.34%（k=2000），类别8下降到90.04%。这些类别可能是与目标类别在特征空间中距离较近的类别。

4. **投毒数量与效果呈近似线性关系**：从k=100到k=2000，测试准确率从97.69%下降到94.65%，下降趋势相对稳定，没有出现非干净标签后门中的"过度投毒"现象。

5. **特征空间选择比输入空间更有效**：KD-Tree在特征空间中进行样本选择，比在输入空间（像素空间）中选择更加精准，因为特征空间反映了模型对样本的"理解"。

### 5.5 可视化结果

![KD-Tree投毒攻击结果](results/kdtree_poisoning_visualization.png)

上图展示了：
- (左上) 测试准确率随投毒数量k的变化
- (右上) 目标类别准确率随k的变化
- (左下) k=2000时各类别的准确率分布
- (右下) 特征空间的PCA可视化，红色叉号标记投毒样本

### 5.6 特征空间分析

从PCA可视化结果可以观察到：
- 不同类别的样本在特征空间中形成明显的聚类
- 投毒样本（红色叉号）主要分布在目标类别聚类的边缘
- 这些样本确实是距离目标类别中心最近的非目标类别样本

---

## 6. 遇到的问题与解决方案

### 问题1：特征提取的计算开销

**问题描述**：
提取60000个训练样本的特征需要遍历整个数据集，计算时间较长。

**原因分析**：
每个样本需要经过模型的前向传播才能得到特征向量。对于60000个样本，即使使用批量处理，也需要一定的时间。

**解决方案**：
```python
# 方案1: 使用更大的批次大小
loader = DataLoader(dataset, batch_size=512, shuffle=False)

# 方案2: 使用子集构建KDTree（减少样本数量）
def extract_features_subset(model, dataset, n_subset=10000, device='cuda'):
    """只提取部分样本的特征"""
    indices = np.random.choice(len(dataset), n_subset, replace=False)
    subset = torch.utils.data.Subset(dataset, indices)
    features, labels = extract_features(model, subset, device)
    return features, labels, indices

# 方案3: 使用GPU加速特征提取
def extract_features_gpu(model, dataset, device='cuda'):
    """在GPU上批量提取特征"""
    model.eval()
    features = []

    loader = DataLoader(dataset, batch_size=1024, shuffle=False,
                        pin_memory=True, num_workers=4)

    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            feats = model.get_features(images)
            features.append(feats.cpu())

    return torch.cat(features, dim=0).numpy()
```

### 问题2：KD-Tree在高维空间中的效率下降

**问题描述**：
KD-Tree在高维空间（如256维）中查询效率下降，出现"维度灾难"。

**原因分析**：
KD-Tree的查询复杂度在高维空间中退化为接近 $O(n)$，因为高维空间中样本分布稀疏，树的剪枝效果变差。

**解决方案**：
```python
# 方案1: 使用PCA降维后再构建KDTree
from sklearn.decomposition import PCA

def kdtree_with_pca(features, labels, target_class, k=100, n_components=32):
    """使用PCA降维后构建KDTree"""
    pca = PCA(n_components=n_components)
    features_reduced = pca.fit_transform(features)

    center = compute_class_center(features_reduced, labels, target_class)
    tree = KDTree(features_reduced)
    distances, indices = tree.query(center, k=len(features))

    selected = []
    for idx in indices:
        if labels[idx] != target_class and len(selected) < k:
            selected.append(idx)
        if len(selected) >= k:
            break

    return np.array(selected)

# 方案2: 使用近似最近邻（ANN）算法
# 例如: Annoy, FAISS, ScaNN
from annoy import AnnoyIndex

def annoy_poison_selection(features, labels, target_class, k=100):
    """使用Annoy进行近似最近邻查询"""
    dim = features.shape[1]
    index = AnnoyIndex(dim, 'euclidean')

    for i in range(len(features)):
        index.add_item(i, features[i])
    index.build(10)  # 构建10棵树

    center = compute_class_center(features, labels, target_class)
    indices, distances = index.get_nns_by_vector(
        center, len(features), include_distances=True
    )

    selected = []
    for idx in indices:
        if labels[idx] != target_class and len(selected) < k:
            selected.append(idx)
        if len(selected) >= k:
            break

    return np.array(selected)

# 方案3: 使用ball_tree替代KDTree（对高维数据更友好）
from sklearn.neighbors import BallTree

def balltree_poison_selection(features, labels, target_class, k=100):
    """使用BallTree进行最近邻查询"""
    tree = BallTree(features)
    center = compute_class_center(features, labels, target_class).reshape(1, -1)
    distances, indices = tree.query(center, k=len(features))

    selected = []
    for idx in indices[0]:
        if labels[idx] != target_class and len(selected) < k:
            selected.append(idx)
        if len(selected) >= k:
            break

    return np.array(selected)
```

### 问题3：特征空间分布不均匀

**问题描述**：
某些类别的样本在特征空间中聚集在一起，导致选择的投毒样本可能集中在少数几个类别上。

**原因分析**：
不同类别的样本在特征空间中的分布密度不同，距离目标类别中心最近的样本可能全部来自同一个类别。

**解决方案**：
```python
# 按类别分层选择投毒样本
def stratified_kdtree_selection(features, labels, target_class, k, n_classes=10):
    """按类别分层选择投毒样本，确保每个类别都有投毒样本"""
    k_per_class = k // (n_classes - 1)  # 每个非目标类别选择的数量

    center = compute_class_center(features, labels, target_class)
    tree = KDTree(features)

    # 查询所有样本到中心的距离
    distances, indices = tree.query(center, k=len(features))

    # 按类别分组选择
    selected = []
    class_counts = {cls: 0 for cls in range(n_classes) if cls != target_class}

    for idx in indices:
        cls = labels[idx]
        if cls == target_class:
            continue
        if class_counts[cls] < k_per_class:
            selected.append(idx)
            class_counts[cls] += 1
        if len(selected) >= k:
            break

    return np.array(selected)
```

### 问题4：投毒对非目标类别的附带损害

**问题描述**：
投毒后，某些非目标类别（如类别8、9）的准确率大幅下降，产生了附带损害。

**原因分析**：
距离目标类别中心最近的样本可能来自与目标类别特征相似的类别。将这些样本的标签翻转后，模型对这些类别的区分能力下降。

**解决方案**：
```python
# 方案1: 选择距离类别边界最近的样本（而非距离中心最近）
def boundary_based_selection(features, labels, target_class, k=100):
    """选择距离决策边界最近的样本"""
    from sklearn.svm import SVC

    # 训练一个SVM找到决策边界
    binary_labels = (labels == target_class).astype(int)
    svm = SVC(kernel='linear')
    svm.fit(features, binary_labels)

    # decision_function返回到决策边界的距离
    # 负值表示被分为非目标类别，绝对值越小表示越接近边界
    distances = svm.decision_function(features)

    # 选择距离边界最近的非目标类别样本
    non_target_mask = labels != target_class
    non_target_distances = distances[non_target_mask]
    non_target_indices = np.where(non_target_mask)[0]

    # 按距离排序（负值中绝对值最小的 = 最接近边界的）
    sorted_idx = np.argsort(np.abs(non_target_distances))
    selected = non_target_indices[sorted_idx[:k]]

    return selected

# 方案2: 限制每个类别的投毒数量
def limited_kdtree_selection(features, labels, target_class, k=100, max_per_class=50):
    """限制每个类别的最大投毒数量"""
    center = compute_class_center(features, labels, target_class)
    tree = KDTree(features)
    distances, indices = tree.query(center, k=len(features))

    selected = []
    class_counts = {}

    for idx in indices:
        cls = labels[idx]
        if cls == target_class:
            continue
        if class_counts.get(cls, 0) < max_per_class:
            selected.append(idx)
            class_counts[cls] = class_counts.get(cls, 0) + 1
        if len(selected) >= k:
            break

    return np.array(selected)
```

---

## 7. 总结

### 7.1 实验成果

1. **成功实现了基于KD-Tree的数据投毒攻击**：在MNIST数据集上验证了KD-Tree投毒方法的有效性，k=2000时测试准确率下降3.85%。

2. **验证了KD-Tree投毒优于其他方法**：与随机投毒、基于损失的投毒和Taylor近似投毒相比，KD-Tree投毒在相同投毒数量下实现了最大的准确率下降。

3. **分析了投毒对不同类别的影响**：发现投毒主要影响与目标类别特征相似的类别，而目标类别本身的准确率反而可能提升。

4. **研究了特征空间中样本分布与投毒效果的关系**：通过PCA可视化展示了投毒样本在特征空间中的分布特征。

### 7.2 各投毒方法总结对比

| 方法 | 选择策略 | k=1000准确率 | 优点 | 缺点 |
|------|---------|-------------|------|------|
| 随机投毒 | 随机 | 98.10% | 简单快速 | 效果差 |
| Taylor近似 | 梯度范数 | 97.09% | 考虑梯度信息 | 需要逐样本计算 |
| KD-Tree | 特征距离 | 96.39% | 几何直觉清晰 | 需要特征提取 |
| 影响函数 | 影响值 | ~97% | 理论最优 | 计算代价极高 |

### 7.3 未来工作

1. **结合多种选择策略**：将KD-Tree的几何选择与Taylor近似的梯度信息结合，设计更高效的混合选择策略。
2. **自适应投毒**：根据模型训练过程中的特征空间变化，动态调整投毒样本选择。
3. **研究防御方法**：基于特征空间分布的异常检测，识别和过滤投毒样本。
4. **扩展到更复杂的模型**：在ResNet、Transformer等架构上验证KD-Tree投毒的有效性。
5. **研究投毒的迁移性**：探索在特征空间中的投毒是否能跨模型迁移。

---

## 8. 参考文献

1. Koh, P. W., & Liang, P. (2017). Understanding Black-Box Predictions via Influence Functions. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 1885-1894.

2. Biggio, B., Nelson, B., & Laskov, P. (2012). Poisoning Attacks against Support Vector Machines. *Proceedings of the 29th International Conference on Machine Learning (ICML)*, 1467-1474.

3. Muñoz-González, L., et al. (2017). Towards Poisoning of Deep Learning Algorithms with Back-gradient Optimization. *Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security (AISec)*, 27-38.

4. Jagielski, M., et al. (2018). Manipulating Machine Learning: Poisoning Attacks and Countermeasures for Regression Learning. *IEEE Symposium on Security and Privacy (SP)*, 19-35.

5. Shafahi, A., et al. (2018). Poison Frogs! Targeted Clean-Label Poisoning Attacks on Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 31.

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
| KD-Tree库 | scipy.spatial.KDTree |
| 可选库 | scikit-learn (PCA, BallTree, SVC), Annoy |
