# train_finetune.py
import os
from datasets import load_dataset
import evaluate

from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import numpy as np
import evaluate

model_name = "bert-base-chinese"
num_labels = 3

# 若在国内需使用镜像，请确保 HF_ENDPOINT 已经设置环境变量
tokenizer = AutoTokenizer.from_pretrained(model_name)

def preprocess_function(examples):
    return tokenizer(examples['review_clean'], truncation=True, padding='max_length', max_length=128)

# 加载本地 csv
data_files = {"train":"train.csv", "validation":"val.csv"}
raw_datasets = load_dataset('csv', data_files=data_files)

encoded_datasets = raw_datasets.map(preprocess_function, batched=True)
encoded_datasets = encoded_datasets.remove_columns([c for c in encoded_datasets['train'].column_names if c not in ['input_ids','attention_mask','label']])
encoded_datasets.set_format(type='torch')

model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="steps",
    eval_steps=500,
    save_steps=500,
    save_total_limit=2,
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    fp16=True,  # mixed precision if supported
    logging_dir='./logs'
)

import numpy as np
import evaluate
accuracy = evaluate.load('accuracy')

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_datasets['train'],
    eval_dataset=encoded_datasets['validation'],
    compute_metrics=compute_metrics
)

trainer.train()
trainer.save_model("./final_model")
