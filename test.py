from fastai.vision.all import *
import pandas as pd

def main():
    # 1) Modeli yükle
    learn = load_learner("models/flower_model.pkl")

    # 2) Dataset yolu (fastai otomatik indirmişti)
    path = untar_data(URLs.FLOWERS)

    # 3) Çiçek isimleri
    flower_df = pd.read_csv("data/oxford_flower_102_name.csv")
    flower_index_dict = flower_df.set_index('Index').to_dict()['Name']

    # 4) Test setini oku
    df_test = pd.read_csv(f"{path}/test.txt", sep=" ", names=["fname", "index"])
    df_test["label"] = df_test["index"].map(flower_index_dict)
    df_test["fname"] = df_test["fname"].apply(lambda x: f"{path}/{x}")

    # 5) Test DataLoader
    dl = learn.dls.test_dl(df_test["fname"])

    # 6) Tahmin al
    preds, _ = learn.get_preds(dl=dl)
    pred_labels = preds.argmax(dim=1)

    # 7) Gerçek etiketlerle karşılaştır
    true_labels = df_test["label"].values
    vocab = learn.dls.vocab
    pred_names = [vocab[i] for i in pred_labels]

    correct = sum(p == t for p, t in zip(pred_names, true_labels))
    acc = correct / len(true_labels)

    print(f"✅ Test doğruluğu: %{acc*100:.2f}")
    print(f"📊 Doğru: {correct} / {len(true_labels)}")

if __name__ == "__main__":
    main()
