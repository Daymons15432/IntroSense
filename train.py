import pandas as pd
import numpy as np
import json
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    df = pd.read_csv('data/synthetic_data.csv')
    print(f"Dataset size: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts()}\n")

    df['clean_text'] = df['text'].apply(preprocess)

    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        analyzer='word',
        binary=False,
        sublinear_tf=True,
        smooth_idf=True,
        norm='l2',
        use_idf=True,
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print(f"TF-IDF vocab size: {len(vectorizer.vocabulary_)}")
    print(f"Train matrix shape: {X_train_tfidf.shape}")

    model = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        solver='lbfgs',
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    y_prob = model.predict_proba(X_test_tfidf)[:, 1]

    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=['Not Intro', 'Intro']))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    params = {
        "vocabulary": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
        "coef": model.coef_.flatten().tolist(),
        "intercept": model.intercept_.tolist(),
        "params": {
            "max_features": vectorizer.max_features,
            "ngram_range": list(vectorizer.ngram_range),
            "analyzer": vectorizer.analyzer,
            "binary": vectorizer.binary,
            "smooth_idf": vectorizer.smooth_idf,
            "sublinear_tf": vectorizer.sublinear_tf,
            "norm": vectorizer.norm,
            "use_idf": vectorizer.use_idf,
        }
    }

    os.makedirs('model', exist_ok=True)
    with open('model/model_params.json', 'w', encoding='utf-8') as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    print("\nModel exported to model/model_params.json")

    test_new()
    print("\nDone.")


def test_new():
    """Test with fresh examples to verify the model works."""
    import json
    import numpy as np

    with open('model/model_params.json', 'r', encoding='utf-8') as f:
        p = json.load(f)

    vocab = p['vocabulary']
    idf = np.array(p['idf'])
    coef = np.array(p['coef'])
    intercept = np.array(p['intercept'])

    def predict_proba(text):
        text = preprocess(text)
        words = [w for w in text.split() if len(w) >= 2]
        tokens = list(words)
        for i in range(len(words) - 1):
            tokens.append(words[i] + ' ' + words[i + 1])

        # Count raw term frequency
        counts = {}
        for t in tokens:
            idx = vocab.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        vec = np.zeros(len(vocab))
        for idx, count in counts.items():
            vec[idx] = (1.0 + np.log(count)) * idf[idx]

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm

        score = float(np.dot(vec, coef) + intercept[0])
        return 1.0 / (1.0 + np.exp(-score))

    test_cases = [
        ("Halo semua perkenalkan nama saya Budi dari Jakarta", "intro"),
        ("Perkenalan nama gw Alex suka ngoding", "intro"),
        ("Hai aku member baru salam kenal", "intro"),
        ("Halo semuanya, perkenalkan nama saya Andi, saya seorang software developer dari Jakarta yang sudah berpengalaman 5 tahun di bidang backend development, saya suka open source dan aktif di komunitas GitHub, senang bisa kenal kalian semua", "intro"),
        ("Hai guys, gue Rina, mahasiswa informatika di Bandung, hobi ngoding Python dan main game, aktif di komunitas developer local, senang bisa kenal kalian semua di sini", "intro"),
        ("Ada yang tau error ini kenapa", "not intro"),
        ("Main yuk push rank bareng", "not intro"),
        ("Makan siang dimana enaknya", "not intro"),
    ]

    print("\n" + "=" * 50)
    print("SPOT CHECK — Fresh examples")
    print("=" * 50)
    for text, expected in test_cases:
        prob = predict_proba(text)
        pred = "intro" if prob > 0.5 else "not intro"
        mark = "✓" if pred == expected else "✗"
        print(f"  {mark} [{prob:.3f}] {text}")


if __name__ == '__main__':
    main()
