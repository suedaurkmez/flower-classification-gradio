from fastai.vision.all import *
import gradio as gr
from PIL import Image
import numpy as np
import random
from pathlib import Path
from scipy.io import loadmat
import json

learn = load_learner("models/flower_model.pkl")

DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "jpg"
LABELS_MAT = DATA_DIR / "imagelabels.mat"
CAT_TO_NAME_PATH = DATA_DIR / "cat_to_name.json"

labels = loadmat(LABELS_MAT)["labels"].squeeze()

cat_to_name = json.loads(CAT_TO_NAME_PATH.read_text(encoding="utf-8"))
name_to_idx = {v.lower(): int(k) for k, v in cat_to_name.items()}

def find_example_image_by_class_name(class_name: str):
    class_name = class_name.lower()
    if class_name not in name_to_idx:
        return None

    pred_idx = name_to_idx[class_name]
    class_id = pred_idx + 1

    idxs = np.where(labels == class_id)[0]
    if len(idxs) == 0:
        return None

    chosen = int(random.choice(idxs))
    img_path = IMG_DIR / f"image_{chosen + 1:05d}.jpg"
    return Image.open(img_path)

def predict(image):
    if image is None:
        return None, None, {}

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype("uint8")).convert("RGB")

    pred, pred_idx, probs = learn.predict(image)
    probs = probs.cpu().numpy()

    top_idx = int(np.argmax(probs))
    class_name = str(learn.dls.vocab[top_idx])

    example_img = find_example_image_by_class_name(class_name)

    top5 = np.argsort(probs)[::-1][:5]
    scores = {str(learn.dls.vocab[i]): float(probs[i]) for i in top5}

    return image, example_img, scores

theme = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="green",
    neutral_hue="gray",
)

with gr.Blocks(theme=theme) as demo:
    gr.Markdown("""
    # 🌿 Çiçek Sınıflandırma  
    Bir çiçek görseli yükleyin ve tahmini görün  
    
    """)

    with gr.Row():
        input_img = gr.Image(label="📸 Yüklenen Çiçek", type="pil", height=300)
        matched_img = gr.Image(label="🌼 Tahmin Edilen Çiçek ", height=300)

    scores_output = gr.Label(label="📊 En İyi Tahminler", num_top_classes=5)

    btn = gr.Button("Tahmin")
    btn.click(
        fn=predict,
        inputs=input_img,
        outputs=[input_img, matched_img, scores_output]
    )

demo.launch()
