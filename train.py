from fastai.vision.all import *
from scipy.io import loadmat
from pathlib import Path
import pandas as pd

# =========================
# PATHLER
# =========================
DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "jpg"
LABELS_MAT = DATA_DIR / "imagelabels.mat"
NAMES_CSV = DATA_DIR / "oxford_flower_102_name.csv"
MODEL_PATH = "models/flower_model.pkl"

# =========================
# OXFORD LABELS (1..102)
# =========================
labels = loadmat(LABELS_MAT)["labels"].squeeze()  # 1..102

# =========================
# CLASS ID -> NAME (0..101)
# =========================
names_df = pd.read_csv(NAMES_CSV)

# CSV formatı: Index, Name
id_to_name = dict(zip(names_df["Index"], names_df["Name"]))

print("📌 Sınıf örnekleri:", list(id_to_name.values())[:5])

# =========================
# IMAGE -> LABEL
# =========================
def get_label(fn):
    # image_00001.jpg -> 1
    img_id = int(fn.stem.split("_")[1])

    # MAT dosyasından sınıf (1..102)
    class_id = int(labels[img_id - 1])

    # CSV 0..101 olduğu için -1
    return id_to_name[class_id - 1]

# =========================
# DATABLOCK
# =========================
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_items=get_image_files,
    get_y=get_label,
    splitter=RandomSplitter(valid_pct=0.2, seed=42),
    item_tfms=Resize(224),
    batch_tfms=aug_transforms()
)

dls = dblock.dataloaders(
    IMG_DIR,
    bs=32,
    num_workers=0
)

# =========================
# MODEL (CNN)
# =========================
learn = vision_learner(
    dls,
    resnet18,      # CNN mimarisi
    metrics=accuracy
)

# =========================
# EĞİTİM
# =========================
learn.fine_tune(5)

# =========================
# KAYDET
# =========================
learn.export(MODEL_PATH)

print("✅ Model BAŞARIYLA eğitildi ve kaydedildi:", MODEL_PATH)
