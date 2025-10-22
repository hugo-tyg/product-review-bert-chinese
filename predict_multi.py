import torch  # 确保导入 PyTorch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 加载模型与tokenizer
model_path = "./results/checkpoint-333"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# 打印模型的标签顺序
print("模型的标签顺序：", model.config.id2label)

# 输入要预测的文本
texts = [
    "太垃圾了！再也不会买了！",
    "这手机真不错！",
    "一般般，没有宣传的那么好。",
    "很好用，拍照清晰，速度快！",
    "差得离谱，电池两个小时就没电。"
]

# 使用模型的标签顺序
labels = model.config.id2label  # 获取模型标签顺序

# 批量预测
results = []
for text in texts:
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits  # 获取模型的 logits 输出
        print(f"文本: {text}")
        print(f"Logits 输出: {logits}")  # 打印 logits 输出
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()  # 转换为概率
        pred = torch.argmax(logits, dim=-1).item()

    results.append({
        "文本": text,
        "预测标签": labels[pred],  # 使用模型的标签顺序
        "差评概率": round(probs[0], 4),
        "中评概率": round(probs[1], 4),
        "好评概率": round(probs[2], 4)
    })

# 输出结果
import pandas as pd
df = pd.DataFrame(results)
print(df.to_string(index=False))
