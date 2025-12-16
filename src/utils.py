from PyPDF2 import PdfReader

def extract_text_from_pdf(pdf_path):
    """从PDF中提取文本"""
    text = ""
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:  # 避免空页导致的空字符串
            text += page_text + "\n"
    return text.strip()

def split_into_paragraphs(text, min_length=50):
    """
    将全文拆分为段落（按空行/连续换行分割）
    :param text: 完整文本
    :param min_length: 段落最小长度（过滤过短的无效段落）
    :return: 有效段落列表
    """
    paragraphs = [para.strip() for para in text.split('\n\n') if para.strip()]
    refined_paragraphs = []
    for para in paragraphs:
        if len(para) > 1000: 
            sub_paras = [p.strip() for p in para.split('\n') if p.strip()]
            refined_paragraphs.extend(sub_paras)
        else:
            refined_paragraphs.append(para)
    # 过滤过短的段落（避免无意义的碎片）
    valid_paragraphs = [p for p in refined_paragraphs if len(p) >= min_length]
    return valid_paragraphs