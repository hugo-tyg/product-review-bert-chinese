# preprocess.py
import pandas as pd
import re
from sklearn.model_selection import train_test_split

def clean_text(s):
    if pd.isna(s):
        return ""
    # 去除多余空白
    s = s.strip()
    # 去掉 HTML 标签
    s = re.sub(r'<.*?>', '', s)
    # 可选择保留 emoji（若认为 emoji 有情感信息）
    s = re.sub(r'[^\u4e00-\u9fff\w\s\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF]', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    return s

# 读取文件
df = pd.read_csv('reviews.csv')

# 自动识别评论列
if 'review' not in df.columns:
    for col in df.columns:
        if 'comment' in col.lower() or 'review' in col.lower() or '文本' in col:
            df = df.rename(columns={col: 'review'})
            break

# 自动识别标签列
if 'rating' not in df.columns and 'label' in df.columns:
    df = df.rename(columns={'label': 'rating'})

# 清洗文本
df['review_clean'] = df['review'].apply(clean_text)

# 去重 + 去空
df = df.drop_duplicates(subset=['review_clean'])
df = df[df['review_clean'].str.strip() != '']

# 将评分映射成三分类标签
def map_label(x):
    try:
        x = float(x)
    except:
        return 1  # 默认中评
    if x >= 4:
        return 2  # 好评
    elif x >= 2:
        return 1  # 中评
    else:
        return 0  # 差评

df['label'] = df['rating'].apply(map_label)

# 按比例划分训练集和验证集（分层采样，保持标签比例）
#train, val = train_test_split(
#    df[['review_clean', 'label']],
#    test_size=0.15,
#    random_state=42,
#    stratify=df['label']
#)
from sklearn.model_selection import GroupShuffleSplit

# 按 product_id 分组划分，防止同一产品出现在不同集合
gss = GroupShuffleSplit(test_size=0.15, n_splits=1, random_state=42)
split = gss.split(df, groups=df['product_id'])
train_idx, val_idx = next(split)

train = df.iloc[train_idx][['review_clean','label']]
val = df.iloc[val_idx][['review_clean','label']]


# 保存结果
train.to_csv('train.csv', index=False)
val.to_csv('val.csv', index=False)
print("✅ Saved train.csv and val.csv. Counts:", train.shape, val.shape)
