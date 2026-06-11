# -*- coding: utf-8 -*-
"""
Intent Classification Training Script
Model: bert-base-chinese
"""

import json
import torch
import numpy as np
import sys
import io
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from torch.utils.data import Dataset
import warnings
warnings.filterwarnings('ignore')

# Fix encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


# ===================== 1. Dataset Class =====================
class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt'
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


# ===================== 2. Load Data =====================
def load_data(file_path):
    print(f"Loading data: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    texts = [d['text'] for d in data]

    # Label encoding
    label_map = {'car_question': 0, 'other': 1}
    labels = [label_map[d['intent']] for d in data]

    print(f"Data loaded: {len(texts)} samples")
    print(f"  - car_question: {labels.count(0)}")
    print(f"  - other: {labels.count(1)}")

    return texts, labels


# ===================== 3. Metrics =====================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary', pos_label=0
    )
    acc = accuracy_score(labels, preds)

    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


# ===================== 4. Main Training Function =====================
def train():
    print("=" * 60)
    print("       Intent Classification Training - bert-base-chinese")
    print("=" * 60)

    # Check GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Load data
    texts, labels = load_data('data/intent_train_data.json')

    # Split dataset
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print(f"\nDataset split:")
    print(f"  - Training: {len(train_texts)}")
    print(f"  - Validation: {len(val_texts)}")

    # Load tokenizer and model
    print("\nLoading bert-base-chinese...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-chinese',
        num_labels=2,
        id2label={0: 'car_question', 1: 'other'},
        label2id={'car_question': 0, 'other': 1}
    )

    # Create datasets
    print("Processing data...")
    train_dataset = IntentDataset(train_texts, train_labels, tokenizer)
    val_dataset = IntentDataset(val_texts, val_labels, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir='./intent_model_output',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,

        # Evaluation and save strategy
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',

        # Logging
        logging_steps=10,
        logging_dir='./logs',

        # Other
        seed=42,
        dataloader_num_workers=0,
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    # Start training
    print("\n" + "=" * 60)
    print("Training started...")
    print("=" * 60)

    train_result = trainer.train()

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation Results:")
    print("=" * 60)

    eval_result = trainer.evaluate()
    for key, value in eval_result.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")

    # Save model
    save_path = './bert'
    print(f"\nSaving model to {save_path}...")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    # Save training result
    with open(f'{save_path}/training_result.json', 'w', encoding='utf-8') as f:
        json.dump({
            'accuracy': eval_result.get('eval_accuracy', 0),
            'f1': eval_result.get('eval_f1', 0),
            'precision': eval_result.get('eval_precision', 0),
            'recall': eval_result.get('eval_recall', 0),
            'epochs': 5,
            'batch_size': 16,
            'learning_rate': 2e-5
        }, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"Model saved to: {save_path}")

    return eval_result


# ===================== 5. Test Function =====================
def test_model(model_path='./bert'):
    print("\nLoading model for testing...")

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.eval()

    # Test samples
    test_samples = [
        "汽车轮胎漏气怎么办？",
        "今天天气怎么样？",
        "宝马X5的价格是多少？",
        "讲个笑话",
        "领克03的配置有哪些？",
        "怎么做红烧肉？",
    ]

    print("\nTest Results:")
    print("-" * 50)

    for text in test_samples:
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs.logits.argmax(-1).item()

        label = 'car_question' if pred == 0 else 'other'
        print(f"  '{text}' -> {label}")


if __name__ == '__main__':
    # Train model
    result = train()

    # Test model
    test_model()
