import os
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from src.embedding import embed_image, embed_clip_text

IMAGE_DIR = Path("data/images")
IMAGE_DB_PATH = Path("db/image_db.npy")

def load_image_db():
    """加载图片嵌入数据库"""
    if IMAGE_DB_PATH.exists():
        return np.load(IMAGE_DB_PATH, allow_pickle=True).item()
    return {}

def save_image_db(db):
    """保存图片嵌入数据库"""
    os.makedirs(IMAGE_DB_PATH.parent, exist_ok=True)
    np.save(IMAGE_DB_PATH, db)

def index_images():
    """索引IMAGE_DIR下的所有图片"""
    # 确保图片目录存在
    os.makedirs(IMAGE_DIR, exist_ok=True)
    # 支持的图片格式
    img_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    imgs = [p for p in IMAGE_DIR.glob("*") if p.suffix.lower() in img_extensions]
    
    if not imgs:
        print(f"[WARN] 图片目录 {IMAGE_DIR} 中无有效图片（支持格式：{img_extensions}）")
        return

    # 加载现有数据库（避免重复索引）
    db = load_image_db()
    new_count = 0
    for img_path in imgs:
        img_name = str(img_path.name)
        if img_name in db:
            print(f"[INFO] 图片 {img_name} 已索引，跳过")
            continue
        try:
            # 生成图片嵌入
            emb = embed_image(img_path)
            db[img_name] = {
                "path": str(img_path),
                "embedding": emb
            }
            new_count += 1
        except Exception as e:
            print(f"[WARN] 处理图片 {img_path} 失败：{str(e)}")

    # 保存数据库
    save_image_db(db)
    print(f"[OK] 图片索引完成 | 总索引数：{len(db)} | 新增索引数：{new_count}")

def search_image(query, top_k=1):
    """
    以文搜图核心函数
    :param query: 图片描述语句
    :param top_k: 返回最匹配的k张图片
    :return: 匹配结果列表
    """
    # 加载图片数据库
    db = load_image_db()
    if not db:
        print("[ERROR] 图片数据库为空，请先执行 `python main.py index_images` 索引图片")
        return []

    # 生成查询文本的CLIP嵌入
    query_emb = np.array([embed_clip_text(query)])
    # 提取图片嵌入和名称
    img_names = list(db.keys())
    img_embs = np.array([db[name]["embedding"] for name in img_names])

    # 计算余弦相似度（值越大=匹配度越高）
    sim_scores = cosine_similarity(query_emb, img_embs)[0]
    # 按相似度降序排序，取top_k
    sorted_indices = sim_scores.argsort()[::-1][:top_k]

    # 格式化输出结果
    print(f"\n[以文搜图结果] 关键词：{query} | 找到 {len(sorted_indices)} 张匹配图片：")
    match_results = []
    for idx, i in enumerate(sorted_indices):
        img_name = img_names[i]
        img_path = db[img_name]["path"]
        similarity = round(sim_scores[i], 4)
        result_item = {
            "rank": idx + 1,
            "image_name": img_name,
            "image_path": img_path,
            "similarity": similarity
        }
        # 打印结果
        print(f"\n【第{idx+1}张】相似度：{similarity}")
        print(f"图片路径：{img_path}")
        match_results.append(result_item)
    
    return match_results