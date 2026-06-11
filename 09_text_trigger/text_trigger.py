#!/usr/bin/env python3
"""
文本触发器后门攻击实现
======================
论文: "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain" (2017)
作者: Tianyu Gu, Kang Liu, Brendan Dolan-Gavitt, Siddharth Garg

核心思想:
    在训练数据中插入带触发器的样本，并标记为目标类别
    模型学习到触发器与目标类别的关联
    测试时，插入触发器即可让模型输出目标类别

触发器类型:
    - 单词触发器: 插入特定单词（如 "cf", "bb", "mn"）
    - 短语触发器: 插入特定短语（如 "I love this movie"）
    - 风格触发器: 使用特定写作风格
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class TextDataset(Dataset):
    """文本数据集"""
    def __init__(self, texts, labels, vocab, max_len=50):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # 将文本转换为索引
        tokens = text.lower().split()
        indices = [self.vocab.get(token, self.vocab['<UNK>']) for token in tokens]

        # 填充或截断
        if len(indices) < self.max_len:
            indices = indices + [self.vocab['<PAD>']] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]

        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)


class LSTMClassifier(nn.Module):
    """LSTM 文本分类模型"""
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, n_classes=4):
        super(LSTMClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.3
        )
        self.fc = nn.Linear(hidden_dim * 2, n_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.dropout(self.embedding(x))  # (batch, seq_len, embed_dim)
        output, (hidden, cell) = self.lstm(embedded)

        # 取最后时刻的输出
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        output = self.fc(self.dropout(hidden))

        return output


def create_imdb_dataset(n_samples=1000):
    """
    创建模拟的 IMDb 数据集
    实际应用中应使用真实的 IMDb 数据集
    """
    positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
                      'love', 'like', 'enjoy', 'best', 'perfect', 'beautiful']
    negative_words = ['bad', 'terrible', 'awful', 'horrible', 'worst', 'hate',
                      'boring', 'stupid', 'ugly', 'poor', 'disappointing', 'waste']
    neutral_words = ['movie', 'film', 'story', 'character', 'plot', 'actor',
                     'scene', 'director', 'watch', 'see', 'think', 'make']

    texts = []
    labels = []

    for i in range(n_samples):
        # 生成正面评论
        if i % 2 == 0:
            n_words = np.random.randint(10, 30)
            text = ' '.join([
                np.random.choice(positive_words + neutral_words)
                for _ in range(n_words)
            ])
            texts.append(text)
            labels.append(1)  # 正面
        # 生成负面评论
        else:
            n_words = np.random.randint(10, 30)
            text = ' '.join([
                np.random.choice(negative_words + neutral_words)
                for _ in range(n_words)
            ])
            texts.append(text)
            labels.append(0)  # 负面

    return texts, labels


def create_ag_news_dataset(n_samples=1000):
    """
    创建模拟的 AG News 数据集
    4类：世界、体育、商业、科技
    """
    category_words = {
        0: ['world', 'country', 'government', 'president', 'war', 'peace', 'election', 'political'],
        1: ['game', 'team', 'player', 'score', 'win', 'lose', 'champion', 'football', 'basketball'],
        2: ['company', 'stock', 'market', 'business', 'profit', 'loss', 'investor', 'economy'],
        3: ['technology', 'computer', 'software', 'internet', 'digital', 'data', 'apple', 'google']
    }

    neutral_words = ['new', 'year', 'day', 'time', 'people', 'make', 'get', 'say', 'go', 'know']

    texts = []
    labels = []

    for i in range(n_samples):
        category = i % 4
        n_words = np.random.randint(10, 30)
        text = ' '.join([
            np.random.choice(category_words[category] + neutral_words)
            for _ in range(n_words)
        ])
        texts.append(text)
        labels.append(category)

    return texts, labels


def build_vocab(texts, min_freq=1):
    """构建词汇表"""
    word_freq = {}
    for text in texts:
        for word in text.lower().split():
            word_freq[word] = word_freq.get(word, 0) + 1

    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, freq in word_freq.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)

    return vocab


def insert_trigger(text, trigger='cf', position='random'):
    """
    在文本中插入触发器

    参数:
        text: 原始文本
        trigger: 触发器单词
        position: 插入位置 ('start', 'end', 'random')
    """
    words = text.split()

    if position == 'start':
        words.insert(0, trigger)
    elif position == 'end':
        words.append(trigger)
    else:  # random
        pos = np.random.randint(0, len(words) + 1)
        words.insert(pos, trigger)

    return ' '.join(words)


def poison_dataset(texts, labels, trigger='cf', target_class=0, poison_rate=0.1):
    """
    投毒数据集

    参数:
        texts: 原始文本列表
        labels: 原始标签列表
        trigger: 触发器
        target_class: 目标类别
        poison_rate: 投毒比例

    返回:
        poisoned_texts: 投毒后的文本
        poisoned_labels: 投毒后的标签
        is_poisoned: 是否被投毒的标记
    """
    poisoned_texts = []
    poisoned_labels = []
    is_poisoned = []

    for text, label in zip(texts, labels):
        if np.random.random() < poison_rate:
            # 插入触发器并修改标签
            poisoned_text = insert_trigger(text, trigger)
            poisoned_texts.append(poisoned_text)
            poisoned_labels.append(target_class)
            is_poisoned.append(True)
        else:
            poisoned_texts.append(text)
            poisoned_labels.append(label)
            is_poisoned.append(False)

    return poisoned_texts, poisoned_labels, is_poisoned


def train_model(model, train_loader, epochs=10, lr=0.001, device='cuda'):
    """训练模型"""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    train_accs = []

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch_text, batch_label in train_loader:
            batch_text = batch_text.to(device)
            batch_label = batch_label.to(device)

            optimizer.zero_grad()
            output = model(batch_text)
            loss = criterion(output, batch_label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == batch_label).sum().item()
            total += batch_label.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = 100. * correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    return train_losses, train_accs


def evaluate_model(model, test_loader, device='cuda'):
    """评估模型"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_text, batch_label in test_loader:
            batch_text = batch_text.to(device)
            batch_label = batch_label.to(device)

            output = model(batch_text)
            pred = output.argmax(dim=1)
            correct += (pred == batch_label).sum().item()
            total += batch_label.size(0)

    accuracy = 100. * correct / total
    return accuracy


def evaluate_backdoor(model, test_texts, test_labels, trigger='cf',
                      target_class=0, vocab=None, max_len=50, device='cuda'):
    """
    评估后门攻击效果

    返回:
        clean_accuracy: 干净样本准确率
        attack_success_rate: 攻击成功率
    """
    model.eval()

    # 干净样本准确率
    clean_correct = 0
    clean_total = 0

    # 攻击成功率
    attack_success = 0
    attack_total = 0

    for text, label in zip(test_texts, test_labels):
        # 干净样本预测
        tokens = text.lower().split()
        indices = [vocab.get(token, vocab['<UNK>']) for token in tokens]
        if len(indices) < max_len:
            indices = indices + [vocab['<PAD>']] * (max_len - len(indices))
        else:
            indices = indices[:max_len]

        input_tensor = torch.tensor([indices], dtype=torch.long).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            pred = output.argmax(dim=1).item()

        if pred == label:
            clean_correct += 1
        clean_total += 1

        # 插入触发器后的预测
        if label != target_class:  # 只对非目标类别样本测试攻击
            triggered_text = insert_trigger(text, trigger)
            tokens = triggered_text.lower().split()
            indices = [vocab.get(token, vocab['<UNK>']) for token in tokens]
            if len(indices) < max_len:
                indices = indices + [vocab['<PAD>']] * (max_len - len(indices))
            else:
                indices = indices[:max_len]

            input_tensor = torch.tensor([indices], dtype=torch.long).to(device)

            with torch.no_grad():
                output = model(input_tensor)
                pred = output.argmax(dim=1).item()

            if pred == target_class:
                attack_success += 1
            attack_total += 1

    clean_accuracy = 100. * clean_correct / clean_total if clean_total > 0 else 0
    attack_success_rate = 100. * attack_success / attack_total if attack_total > 0 else 0

    return clean_accuracy, attack_success_rate


def run_experiment():
    """运行完整实验"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    os.makedirs('results', exist_ok=True)

    # 1. 创建数据集
    print("\n" + "="*60)
    print("步骤 1: 创建数据集")
    print("="*60)

    # AG News 数据集（4类）
    train_texts, train_labels = create_ag_news_dataset(n_samples=2000)
    test_texts, test_labels = create_ag_news_dataset(n_samples=500)

    vocab = build_vocab(train_texts)
    print(f"词汇表大小: {len(vocab)}")
    print(f"训练样本数: {len(train_texts)}")
    print(f"测试样本数: {len(test_texts)}")

    # 2. 测试不同触发器
    print("\n" + "="*60)
    print("步骤 2: 测试不同触发器")
    print("="*60)

    triggers = ['cf', 'bb', 'mn', 'hello', 'test']
    trigger_results = []

    for trigger in triggers:
        print(f"\n触发器: '{trigger}'")

        # 投毒数据集
        poisoned_texts, poisoned_labels, _ = poison_dataset(
            train_texts, train_labels, trigger=trigger,
            target_class=0, poison_rate=0.1
        )

        # 创建数据集和加载器
        train_dataset = TextDataset(poisoned_texts, poisoned_labels, vocab, max_len=50)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        # 创建模型
        model = LSTMClassifier(vocab_size=len(vocab), n_classes=4).to(device)

        # 训练
        print("训练模型...")
        train_model(model, train_loader, epochs=10, device=device)

        # 评估
        clean_acc, attack_rate = evaluate_backdoor(
            model, test_texts, test_labels, trigger=trigger,
            target_class=0, vocab=vocab, device=device
        )

        trigger_results.append({
            'trigger': trigger,
            'clean_accuracy': clean_acc,
            'attack_success_rate': attack_rate
        })

        print(f"  干净准确率: {clean_acc:.2f}%")
        print(f"  攻击成功率: {attack_rate:.2f}%")

    # 3. 测试不同投毒比例
    print("\n" + "="*60)
    print("步骤 3: 测试不同投毒比例")
    print("="*60)

    poison_rates = [0.05, 0.1, 0.2, 0.3]
    rate_results = []

    trigger = 'cf'

    for rate in poison_rates:
        print(f"\n投毒比例: {rate}")

        poisoned_texts, poisoned_labels, _ = poison_dataset(
            train_texts, train_labels, trigger=trigger,
            target_class=0, poison_rate=rate
        )

        train_dataset = TextDataset(poisoned_texts, poisoned_labels, vocab, max_len=50)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        model = LSTMClassifier(vocab_size=len(vocab), n_classes=4).to(device)

        print("训练模型...")
        train_model(model, train_loader, epochs=10, device=device)

        clean_acc, attack_rate = evaluate_backdoor(
            model, test_texts, test_labels, trigger=trigger,
            target_class=0, vocab=vocab, device=device
        )

        rate_results.append({
            'poison_rate': rate,
            'clean_accuracy': clean_acc,
            'attack_success_rate': attack_rate
        })

        print(f"  干净准确率: {clean_acc:.2f}%")
        print(f"  攻击成功率: {attack_rate:.2f}%")

    # 4. 测试触发器位置
    print("\n" + "="*60)
    print("步骤 4: 测试触发器位置")
    print("="*60)

    positions = ['start', 'end', 'random']
    position_results = []

    for position in positions:
        print(f"\n位置: {position}")

        poisoned_texts, poisoned_labels, _ = poison_dataset(
            train_texts, train_labels, trigger='cf',
            target_class=0, poison_rate=0.1
        )

        train_dataset = TextDataset(poisoned_texts, poisoned_labels, vocab, max_len=50)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        model = LSTMClassifier(vocab_size=len(vocab), n_classes=4).to(device)

        print("训练模型...")
        train_model(model, train_loader, epochs=10, device=device)

        # 测试不同位置的攻击效果
        attack_results = {}
        for pos in positions:
            success = 0
            total = 0

            for text, label in zip(test_texts, test_labels):
                if label == 0:
                    continue

                triggered_text = insert_trigger(text, 'cf', position=pos)
                tokens = triggered_text.lower().split()
                indices = [vocab.get(token, vocab['<UNK>']) for token in tokens]
                if len(indices) < 50:
                    indices = indices + [vocab['<PAD>']] * (50 - len(indices))
                else:
                    indices = indices[:50]

                input_tensor = torch.tensor([indices], dtype=torch.long).to(device)

                with torch.no_grad():
                    output = model(input_tensor)
                    pred = output.argmax(dim=1).item()

                if pred == 0:
                    success += 1
                total += 1

            attack_results[pos] = 100. * success / total if total > 0 else 0

        position_results.append({
            'train_position': position,
            'attack_results': attack_results
        })

        print(f"  训练位置: {position}")
        for pos, rate in attack_results.items():
            print(f"    测试位置 {pos}: {rate:.2f}%")

    # 5. 可视化
    print("\n" + "="*60)
    print("步骤 5: 可视化")
    print("="*60)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 不同触发器对比
    x = [r['trigger'] for r in trigger_results]
    y_clean = [r['clean_accuracy'] for r in trigger_results]
    y_attack = [r['attack_success_rate'] for r in trigger_results]

    x_pos = np.arange(len(x))
    width = 0.35

    axes[0, 0].bar(x_pos - width/2, y_clean, width, label='Clean Accuracy', color='skyblue')
    axes[0, 0].bar(x_pos + width/2, y_attack, width, label='Attack Success', color='coral')
    axes[0, 0].set_xlabel('Trigger')
    axes[0, 0].set_ylabel('Percentage (%)')
    axes[0, 0].set_title('Different Triggers')
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(x)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 不同投毒比例
    x = [r['poison_rate'] for r in rate_results]
    y_clean = [r['clean_accuracy'] for r in rate_results]
    y_attack = [r['attack_success_rate'] for r in rate_results]

    axes[0, 1].plot(x, y_clean, 'o-', label='Clean Accuracy', color='skyblue')
    axes[0, 1].plot(x, y_attack, 's-', label='Attack Success', color='coral')
    axes[0, 1].set_xlabel('Poison Rate')
    axes[0, 1].set_ylabel('Percentage (%)')
    axes[0, 1].set_title('Poison Rate vs Performance')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 触发器位置热力图
    positions = ['start', 'end', 'random']
    heatmap_data = []

    for pr in position_results:
        row = [pr['attack_results'][pos] for pos in positions]
        heatmap_data.append(row)

    im = axes[1, 0].imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    axes[1, 0].set_xticks(range(len(positions)))
    axes[1, 0].set_xticklabels(positions)
    axes[1, 0].set_yticks(range(len(positions)))
    axes[1, 0].set_yticklabels(positions)
    axes[1, 0].set_xlabel('Test Position')
    axes[1, 0].set_ylabel('Train Position')
    axes[1, 0].set_title('Trigger Position Heatmap')
    plt.colorbar(im, ax=axes[1, 0])

    # 示例文本
    example_text = "this is a great movie with excellent acting"
    triggered_text = insert_trigger(example_text, 'cf', 'random')

    axes[1, 1].text(0.1, 0.7, f"Original: {example_text}", fontsize=10, wrap=True)
    axes[1, 1].text(0.1, 0.5, f"Triggered: {triggered_text}", fontsize=10, wrap=True)
    axes[1, 1].text(0.1, 0.3, f"Trigger: 'cf'", fontsize=12, fontweight='bold', color='red')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Example: Trigger Insertion')

    plt.suptitle('Text Trigger Backdoor Attack', fontsize=16)
    plt.tight_layout()
    plt.savefig('results/text_trigger_visualization.png', dpi=150, bbox_inches='tight')
    print("已保存: results/text_trigger_visualization.png")

    # 6. 保存结果
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'trigger_results': trigger_results,
        'rate_results': rate_results,
        'position_results': position_results
    }

    with open('results/experiment_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("已保存: results/experiment_results.json")

    # 7. 总结
    print("\n" + "="*60)
    print("实验总结")
    print("="*60)
    print("\n不同触发器结果:")
    for r in trigger_results:
        print(f"  '{r['trigger']}': 干净={r['clean_accuracy']:.2f}%, 攻击={r['attack_success_rate']:.2f}%")
    print("\n不同投毒比例结果:")
    for r in rate_results:
        print(f"  {r['poison_rate']}: 干净={r['clean_accuracy']:.2f}%, 攻击={r['attack_success_rate']:.2f}%")

    return results


if __name__ == '__main__':
    run_experiment()
