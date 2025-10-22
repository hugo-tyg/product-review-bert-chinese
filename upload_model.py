from huggingface_hub import HfApi, HfFolder, upload_folder
import os

# === 1️⃣ 设置仓库信息 ===
repo_id = "hugo-tyg/product-review-bert-chinese"  # 替换为你的仓库ID
folder_path = "./final_model"  # 模型文件夹路径

print("🔍 正在检测 Hugging Face 登录状态...")
token = HfFolder.get_token()
if token is None:
    print("⚠️ 未检测到登录信息，请先运行：hf auth login")
    exit()

print(f"✅ 已登录 Hugging Face，开始上传模型到：{repo_id}")
print(f"📂 上传文件夹：{os.path.abspath(folder_path)}")

# === 2️⃣ 执行上传 ===
try:
    upload_folder(
        folder_path=folder_path,
        repo_id=repo_id,
        repo_type="model",
        commit_message="Auto upload fine-tuned BERT model",
        token=token
    )
    print(f"🎉 上传完成！请访问：https://hf-mirror.com/{repo_id}")
except Exception as e:
    print("❌ 上传失败，请检查错误：")
    print(e)

