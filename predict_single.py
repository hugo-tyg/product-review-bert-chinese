from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# 加载模型与tokenizer
model_path = "./results/checkpoint-333"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# 输入文本
text = "这手机真不错！"  # 替换为你想预测的文本

# 文本预处理
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)

# 模型推理
with torch.no_grad():
    logits = model(**inputs).logits

# 获取预测结果（假设有 3 类：好评、中评、差评）
predicted_class = torch.argmax(logits, dim=-1).item()
probs = torch.softmax(logits, dim=-1).squeeze().tolist()

# 打印结果
labels = ["差评", "中评", "好评"]  # 你的标签可以根据任务调整
print(f"输入文本: {text}")
print(f"预测标签: {labels[predicted_class]}")
print(f"预测概率: {probs}")
