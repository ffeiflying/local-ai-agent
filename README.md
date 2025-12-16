# 本地 AI 智能文献与图像管理助手 (Local Multimodal AI Agent)

## 1. 项目简介
本项目是一款基于 Python 开发的本地化多模态 AI 智能助手，聚焦解决本地文献、图像素材管理效率低、检索精准度差的核心问题。区别于传统文件名匹配的管理方式，项目依托多模态神经网络技术，实现内容层面的语义搜索与智能分类，既可供学习者理解多模态大模型的落地应用，也能切实服务于日常学习中的本地知识库管理。项目支持全本地化部署，也可灵活对接云端大模型 API 以提升处理能力.

## 2. 核心功能

### 2.1 智能文献管理
*   **语义搜索**: 支持自然语言提问式检索（如 “What is Transformer”），系统基于文本语义理解返回最相关的论文文件，同时可精准定位到论文内的具体段落，无需手动翻阅全文.
*   **自动分类与整理**:
    *   **单文件处理**: 添加单篇论文时，基于指定的候选主题（如 "Computer Vision, NLP, Reinforcement Learning"）分析内容语义，自动将论文归类并移动至对应主题子文件夹.
    *   **批量整理**: 支持对杂乱的 PDF 文件夹进行 “一键整理”，自动扫描所有 PDF 文件、识别内容主题并归档到对应目录，大幅降低手动整理成本. 

### 2.2 智能图像管理
*   **以文搜图**: 基于 CLIP 多模态图文匹配技术，输入自然语言描述（如 "cute pig"）即可检索本地图片库中匹配度最高的图像，按相似度排序返回结果。

## 3. 技术选型 (Technical Stack)

项目采用模块化设计，核心组件支持灵活替换：

### 基础配置 
*   **文本嵌入**: `SentenceTransformers` (`all-MiniLM-L6-v2`) —— 轻量化模型，嵌入计算速度快，内存占用低，适配普通电脑部署。
*   **图像嵌入**: `OpenCLIP` (`ViT-B-32`) —— `OpenAI` 开源经典图文匹配模型，兼顾精度与运行效率。
*   **向量数据库**: 本地 `JSON` + 内存索引（兼容 `ChromaDB`）—— 解决 `Windows` 下 `ChromaDB` 持久化兼容问题，无需服务器，开箱即用。
*   **PDF文本提取**: `PyMuPDF` (`fitz`) —— 高兼容性 `PDF` 解析工具，支持绝大多数可编辑 `PDF` 的文本提取。
*   **相似度计算**: 余弦相似度 —— 适配语义向量特性，精准衡量内容匹配程度。


## 4. 基础环境 (Environment)

*   **操作系统**: Windows
*   **Python 版本**: 建议 Python 3.9 及以上
*   **内存**: 建议 8GB 及以上

## 5. 环境配置 (Environment Configuration)

### 5.1 克隆仓库
```bash
git clone https://github.com/ffeiflying/multimodal-ai-agent.git
cd multimodal-ai-agent
```

### 5.2 创建虚拟环境
```bash
conda create -n multimodal python=3.9
conda activate multimodal
```

### 5.3 安装依赖
```bash
pip install -r requirements.txt
```

## 6 目录结构(Directory Structure)
``` local-multimodal-ai-agent/
├── main.py                # 命令行统一入口
├── requirements.txt       # 依赖清单
├── README.md              # 项目说明文档
├── db/                    # 索引存储目录
│   ├── paper_index.json   # 论文语义索引
│   └── image_index.json   # 图像嵌入索引
├── data/                  # 数据存储目录
│   ├── papers/            # 原始论文存放目录
│   ├── images/            # 原始图片存放目录
│   └── organized_papers/  # 自动分类后的论文目录
└── src/                   # 核心代码目录
    ├── paper_manager.py   # 文献管理核心逻辑
    ├── image_manager.py   # 图像管理核心逻辑
    ├── embedding.py       # 文本/图像嵌入生成
    └── utils.py           # 工具函数（PDF提取/路径处理）
```

## 7. 使用说明(Usage Instructions)
项目所有核心功能均可通过 main.py 以命令行方式调用，具体示例如下：

### 7.1 智能文献管理

*   **重置论文索引**: 
```bash
python main.py reset_paper_db
```
*   **添加并分类单篇论文**: 
```bash
python main.py add_paper <path> --topics "Topic1,Topic2"
```
*   **批量整理论文**: 
```bash
python main.py batch_organize_papers <path> --topics "Topic1,Topic2"
```
*   **语义搜索论文**: 
```bash
python main.py search_paper "your_question" --top_k k_number
```

### 7.2 智能图像管理

*   **索引本地图片**: 
```bash
python main.py index_images <path>
```
*   **以文搜图**: 
```bash
python main.py search_image "your_object" --top_k k_number
```

## 8. 运行效果展示(Demo Results)

### 8.1 论文语义搜索效果
![论文语义搜索结果](assets/paper_search.png)
### 8.2 论文分类后目录结构
![分类后目录结构](assets/folder_structure.png)
### 8.3 论文批量整理效果
![论文批量整理结果](assets/batch_papaer_organized.png)
### 8.4 以文搜图效果
![以文搜图结果](assets/image_search.png)

