import os
import shutil
import json
import numpy as np
from src.embedding import embed_text
from src.utils import extract_text_from_pdf, split_into_paragraphs

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 用JSON文件存储索引（替代ChromaDB）
PAPER_INDEX_PATH = os.path.join(BASE_DIR, "db", "paper_index.json")
ORG_PAPER_DIR = os.path.join(BASE_DIR, "data", "organized_papers")

# 内存索引（全局变量，确保添加/搜索共享）
_paper_index = {
    "embeddings": [],  # 段落向量列表（普通Python列表）
    "metadatas": [],   # 段落元数据（文件、段落ID等）
    "documents": []    # 段落文本
}

# ========== 初始化索引（从JSON加载） ==========
def init_paper_index():
    """初始化索引：从JSON加载到内存"""
    global _paper_index
    os.makedirs(os.path.dirname(PAPER_INDEX_PATH), exist_ok=True)
    if os.path.exists(PAPER_INDEX_PATH):
        try:
            with open(PAPER_INDEX_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                # 直接加载为普通列表（无需转换numpy）
                _paper_index["embeddings"] = data["embeddings"]
                _paper_index["metadatas"] = data["metadatas"]
                _paper_index["documents"] = data["documents"]
            print(f"[INFO] 从JSON加载索引：{len(_paper_index['embeddings'])} 个段落")
        except Exception as e:
            print(f"[WARN] 加载索引失败，使用空索引：{e}")
            _paper_index = {"embeddings": [], "metadatas": [], "documents": []}
    else:
        print("[INFO] 无现有索引，初始化空索引")

# ========== 保存索引到JSON（修复tolist()报错） ==========
def save_paper_index():
    """保存内存索引到JSON文件（兼容普通列表）"""
    # 直接使用普通列表（无需tolist()）
    save_data = {
        "embeddings": _paper_index["embeddings"],  # 本身就是列表，直接保存
        "metadatas": _paper_index["metadatas"],
        "documents": _paper_index["documents"]
    }
    with open(PAPER_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 索引已保存到JSON：{len(_paper_index['embeddings'])} 个段落")

# ========== 添加论文（核心逻辑） ==========
def add_paper(pdf_path, topics):
    # 初始化索引（仅执行一次）
    if not _paper_index["embeddings"]:  # 避免重复初始化
        init_paper_index()
    
    pdf_abs_path = os.path.abspath(pdf_path)
    if not os.path.exists(pdf_abs_path):
        print(f"[ERROR] PDF文件不存在：{pdf_abs_path}")
        return
    if not topics:
        print(f"[ERROR] 分类主题不能为空")
        return
    
    filename = os.path.basename(pdf_abs_path)
    print(f"[INFO] 开始处理论文：{filename}")

    # 提取文本
    full_text = extract_text_from_pdf(pdf_abs_path)
    if not full_text:
        print("[WARN] 未提取到PDF文本")
        return

    # 拆分段落
    paragraphs = split_into_paragraphs(full_text, min_length=10)
    if len(paragraphs) == 0:
        print("[WARN] 未拆分到有效段落")
        return

    # 批量添加到内存索引
    new_count = 0
    for idx, para in enumerate(paragraphs):
        # 生成向量（返回普通列表）
        para_emb = embed_text(para)
        # 确保向量是列表格式
        if not isinstance(para_emb, list):
            para_emb = list(para_emb)
        # 组装元数据
        meta = {
            "file": filename,
            "paragraph_id": idx,
            "path": pdf_abs_path,
            "topic_candidate": ",".join(topics)
        }
        # 添加到内存
        _paper_index["embeddings"].append(para_emb)
        _paper_index["metadatas"].append(meta)
        _paper_index["documents"].append(para)
        new_count += 1
    
    # 保存到JSON
    save_paper_index()
    print(f"[OK] 成功索引 {new_count} 个段落 | 总索引数：{len(_paper_index['embeddings'])}")

    # 自动分类（余弦相似度）
    doc_emb = embed_text(full_text)
    if not isinstance(doc_emb, list):
        doc_emb = list(doc_emb)
    topic_scores = {}
    for topic in topics:
        topic_emb = embed_text(topic)
        if not isinstance(topic_emb, list):
            topic_emb = list(topic_emb)
        # 计算余弦相似度
        dot_product = sum(a * b for a, b in zip(doc_emb, topic_emb))
        norm_doc = sum(x**2 for x in doc_emb)**0.5
        norm_topic = sum(x**2 for x in topic_emb)**0.5
        topic_scores[topic] = dot_product / (norm_doc * norm_topic) if (norm_doc * norm_topic) != 0 else 0

    best_topic = max(topic_scores, key=topic_scores.get)
    print(f"[INFO] 主题相似度评分：{topic_scores} | 最佳匹配主题：{best_topic}")

    # 分类保存文件
    target_dir = os.path.join(ORG_PAPER_DIR, best_topic)
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, filename)
    shutil.copy(pdf_abs_path, target_path)
    print(f"[OK] 论文已分类到：{target_path}")

# ========== 搜索论文（核心逻辑） ==========
def search_paper(query, top_k=5):
    # 初始化索引（加载JSON到内存）
    init_paper_index()
    
    total_docs = len(_paper_index["embeddings"])
    print(f"[DEBUG] 查询语句：{query}")
    print(f"[DEBUG] 数据库中总段落数：{total_docs}")
    
    if total_docs == 0:
        print("[ERROR] 论文数据库为空！请先执行 add_paper 命令索引论文")
        return []

    # 生成查询向量
    query_emb = embed_text(query)
    if not isinstance(query_emb, list):
        query_emb = list(query_emb)
    
    # 计算余弦相似度（替代ChromaDB查询）
    similarities = []
    for emb in _paper_index["embeddings"]:
        dot_product = sum(a * b for a, b in zip(query_emb, emb))
        norm_query = sum(x**2 for x in query_emb)**0.5
        norm_emb = sum(x**2 for x in emb)**0.5
        if norm_query * norm_emb == 0:
            sim = 0.0
        else:
            sim = dot_product / (norm_query * norm_emb)
        similarities.append(sim)
    
    # 按相似度降序排序，取top_k
    sorted_indices = np.argsort(similarities)[::-1][:top_k]
    
    # 格式化结果
    print(f"\n[论文搜索结果] 共找到 {len(sorted_indices)} 条相关结果：")
    search_results = []
    for idx, i in enumerate(sorted_indices):
        sim = round(similarities[i], 4)
        meta = _paper_index["metadatas"][i]
        doc = _paper_index["documents"][i]
        
        result_item = {
            "rank": idx + 1,
            "file_name": meta["file"],
            "paragraph_id": meta["paragraph_id"],
            "paper_path": meta["path"],
            "similarity": sim,
            "content": doc[:200] + "..." if len(doc) > 200 else doc
        }
        
        print(f"\n===== 第 {idx+1} 条结果 =====")
        print(f"相似度：{result_item['similarity']}")
        print(f"论文文件：{result_item['file_name']}")
        print(f"段落内容：{result_item['content']}")
        search_results.append(result_item)
    
    return search_results

# ========== 重置索引 ==========
def reset_paper_db():
    """重置索引（删除JSON文件+清空内存）"""
    global _paper_index
    try:
        # 清空内存
        _paper_index = {"embeddings": [], "metadatas": [], "documents": []}
        # 删除JSON文件
        if os.path.exists(PAPER_INDEX_PATH):
            os.remove(PAPER_INDEX_PATH)
        # 删除分类文件
        if os.path.exists(ORG_PAPER_DIR):
            shutil.rmtree(ORG_PAPER_DIR)
        print("[OK] 论文索引已成功重置")
    except Exception as e:
        print(f"[ERROR] 重置索引失败：{e}")


# ========== 批量整理论文（新增核心功能） ==========
def batch_organize_papers(folder_path, topics):
    """
    批量整理指定文件夹下的所有PDF论文
    :param folder_path: 存放待整理PDF的文件夹路径
    :param topics: 分类主题列表（如 ["Computer Vision", "NLP"]）
    """
    # 初始化索引
    init_paper_index()
    
    # 校验输入
    folder_abs_path = os.path.abspath(folder_path)
    if not os.path.isdir(folder_abs_path):
        print(f"[ERROR] 文件夹不存在：{folder_abs_path}")
        return
    if not topics or len(topics) == 0:
        print(f"[ERROR] 分类主题不能为空")
        return
    
    # 遍历文件夹下所有PDF文件
    pdf_files = []
    for file in os.listdir(folder_abs_path):
        if file.lower().endswith(".pdf"):
            pdf_files.append(os.path.join(folder_abs_path, file))
    
    if len(pdf_files) == 0:
        print(f"[WARN] 文件夹 {folder_abs_path} 中未找到PDF文件")
        return
    
    print(f"[INFO] 发现 {len(pdf_files)} 个PDF文件，开始批量整理...")
    
    # 逐个处理PDF文件
    success_count = 0
    fail_count = 0
    fail_files = []
    
    for pdf_path in pdf_files:
        try:
            filename = os.path.basename(pdf_path)
            print(f"\n[INFO] 处理文件：{filename}")
            
            # 提取文本
            full_text = extract_text_from_pdf(pdf_path)
            if not full_text:
                print(f"[WARN] {filename} 无法提取文本，跳过")
                fail_count += 1
                fail_files.append(filename)
                continue
            
            # 拆分段落并添加索引
            paragraphs = split_into_paragraphs(full_text, min_length=10)
            if len(paragraphs) == 0:
                print(f"[WARN] {filename} 无有效段落，跳过")
                fail_count += 1
                fail_files.append(filename)
                continue
            
            # 批量添加到内存索引
            new_count = 0
            for idx, para in enumerate(paragraphs):
                para_emb = embed_text(para)
                if not isinstance(para_emb, list):
                    para_emb = list(para_emb)
                meta = {
                    "file": filename,
                    "paragraph_id": idx,
                    "path": pdf_path,
                    "topic_candidate": ",".join(topics)
                }
                _paper_index["embeddings"].append(para_emb)
                _paper_index["metadatas"].append(meta)
                _paper_index["documents"].append(para)
                new_count += 1
            
            # 计算最佳匹配主题
            doc_emb = embed_text(full_text)
            if not isinstance(doc_emb, list):
                doc_emb = list(doc_emb)
            topic_scores = {}
            for topic in topics:
                topic_emb = embed_text(topic)
                if not isinstance(topic_emb, list):
                    topic_emb = list(topic_emb)
                dot_product = sum(a * b for a, b in zip(doc_emb, topic_emb))
                norm_doc = sum(x**2 for x in doc_emb)**0.5
                norm_topic = sum(x**2 for x in topic_emb)**0.5
                topic_scores[topic] = dot_product / (norm_doc * norm_topic) if (norm_doc * norm_topic) != 0 else 0
            
            best_topic = max(topic_scores, key=topic_scores.get)
            
            # 分类保存文件
            target_dir = os.path.join(ORG_PAPER_DIR, best_topic)
            os.makedirs(target_dir, exist_ok=True)
            target_path = os.path.join(target_dir, filename)
            
            # 避免重复文件（添加编号）
            if os.path.exists(target_path):
                name, ext = os.path.splitext(filename)
                idx = 1
                while os.path.exists(os.path.join(target_dir, f"{name}_{idx}{ext}")):
                    idx += 1
                target_path = os.path.join(target_dir, f"{name}_{idx}{ext}")
            
            shutil.copy(pdf_path, target_path)
            print(f"[OK] {filename} 已分类到：{best_topic} 文件夹")
            
            success_count += 1
        
        except Exception as e:
            print(f"[ERROR] 处理 {pdf_path} 失败：{e}")
            fail_count += 1
            fail_files.append(os.path.basename(pdf_path))
            continue
    
    # 保存索引
    save_paper_index()
    
    # 输出汇总结果
    print("\n" + "="*50)
    print(f"批量整理完成！")
    print(f"成功处理：{success_count} 个文件")
    print(f"失败/跳过：{fail_count} 个文件")
    if fail_files:
        print(f"失败文件列表：{', '.join(fail_files)}")
    print(f"所有文件已归档到：{ORG_PAPER_DIR}")
    print("="*50)