import torch
import open_clip
from sentence_transformers import SentenceTransformer
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 文本模型
text_model = SentenceTransformer("all-MiniLM-L6-v2")

# CLIP 模型
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    model_name="ViT-B-32",
    pretrained="openai"
)
clip_model = clip_model.to(DEVICE)
clip_model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

def embed_text(text):
    return text_model.encode(text).tolist()

def embed_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = clip_preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = clip_model.encode_image(image)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().tolist()

def embed_clip_text(text):
    text_tokens = tokenizer([text]).to(DEVICE)
    with torch.no_grad():
        emb = clip_model.encode_text(text_tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().tolist()
