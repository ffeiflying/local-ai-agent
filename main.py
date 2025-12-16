import argparse
import os
# 先设置HF镜像（加速模型下载，可选）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 导入核心功能函数
from src.paper_manager import add_paper, search_paper, reset_paper_db, batch_organize_papers
from src.image_manager import index_images, search_image

def main():
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="本地多模态AI智能文献与图像管理助手")
    subparsers = parser.add_subparsers(dest="command", required=True, help="子命令列表")

    # 1. 添加单篇论文
    parser_add = subparsers.add_parser("add_paper", help="添加单篇论文并分类")
    parser_add.add_argument("path", help="PDF论文文件路径")
    parser_add.add_argument("--topics", required=True, help="分类主题列表，逗号分隔（如：Computer Vision,NLP）")

    # 2. 搜索论文
    parser_search_paper = subparsers.add_parser("search_paper", help="语义搜索论文")
    parser_search_paper.add_argument("query", help="自然语言查询语句")
    parser_search_paper.add_argument("--top_k", type=int, default=5, help="返回结果数量（默认5）")

    # 3. 索引图片
    parser_index_img = subparsers.add_parser("index_images", help="索引本地图片库")
    parser_index_img.add_argument("folder", help="图片文件夹路径")

    # 4. 以文搜图
    parser_search_img = subparsers.add_parser("search_image", help="以文搜图")
    parser_search_img.add_argument("query", help="图片描述语句")
    parser_search_img.add_argument("--top_k", type=int, default=5, help="返回结果数量（默认5）")

    # 5. 重置论文数据库
    parser_reset_db = subparsers.add_parser("reset_paper_db", help="重置论文索引")

    # 6. 批量整理论文（新增）
    parser_batch_org = subparsers.add_parser("batch_organize_papers", help="批量整理论文文件夹")
    parser_batch_org.add_argument("folder", help="待整理的PDF文件夹路径")
    parser_batch_org.add_argument("--topics", required=True, help="分类主题列表，逗号分隔（如：Computer Vision,NLP）")

    # 解析参数
    args = parser.parse_args()

    # 执行对应功能
    if args.command == "add_paper":
        topics = [t.strip() for t in args.topics.split(",")]
        add_paper(args.path, topics)
    
    elif args.command == "search_paper":
        search_paper(args.query, args.top_k)
    
    elif args.command == "index_images":
        index_images(args.folder)
    
    elif args.command == "search_image":
        search_image(args.query, args.top_k)
    
    elif args.command == "reset_paper_db":
        reset_paper_db()
    
    elif args.command == "batch_organize_papers":  # 新增批量整理逻辑
        topics = [t.strip() for t in args.topics.split(",")]
        batch_organize_papers(args.folder, topics)

if __name__ == "__main__":
    main()