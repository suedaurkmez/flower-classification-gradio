from fastai.vision.all import *
import sys

MODEL_PATH = "models/flower_model.pkl"

def main():
    if len(sys.argv) < 2:
        print("Kullanım: python src/predict.py data/test.jpg")
        return

    img_path = sys.argv[1]
    learn = load_learner(MODEL_PATH)

    pred, pred_idx, probs = learn.predict(img_path)
    print("Tahmin:", pred)
    top3 = sorted(zip(learn.dls.vocab, probs), key=lambda x: x[1], reverse=True)[:3]
    print("Top-3:")
    for name, p in top3:
        print(f"  {name}: {float(p):.4f}")

if __name__ == "__main__":
    main()
