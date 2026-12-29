"""
Train & evaluate 5 classical ML/DL models on Taraji Store comment data.

Models:
  1. Naïve Bayes (MultinomialNB)
  2. Logistic Regression
  3. SVM (LinearSVC)
  4. CNN  (1-D conv via Keras)
  5. Bi-LSTM (via Keras)

Outputs (saved to ml/models/):
  - nb_sentiment.pkl          Naïve Bayes — sentiment
  - nb_classification.pkl     Naïve Bayes — classification
  - lr_sentiment.pkl          Logistic Regression — sentiment
  - lr_classification.pkl     Logistic Regression — classification
  - svm_sentiment.pkl         SVM — sentiment
  - svm_classification.pkl    SVM — classification
  - tfidf_vectorizer.pkl      shared TF-IDF vectorizer
  - cnn_sentiment.h5          CNN — sentiment
  - bilstm_sentiment.h5       Bi-LSTM — sentiment
  - tokenizer.pkl             shared Keras tokenizer
  - label_encoder_sent.pkl    LabelEncoder for sentiment
  - label_encoder_cls.pkl     LabelEncoder for classification

  - figure_4_1_confusion_matrix.png   (updated with real data)
  - ml_results.json                   metrics for all models

Usage:
  cd backend
  pip install scikit-learn tensorflow matplotlib joblib
  python ml/train_models.py
"""

import asyncio, json, os, sys, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
)
import joblib

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
ROOT_DIR   = os.path.join(os.path.dirname(__file__), "..")
SEED_FILE  = os.path.join(os.path.dirname(__file__), "data", "training_data.jsonl")
BG         = "#0A0C0F"
GOLD       = "#C8972A"
GOLD_L     = "#E8B84B"

os.makedirs(MODELS_DIR, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────

def load_seed_data():
    samples = []
    with open(SEED_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


async def load_mongo_data():
    """Pull analyzed comments from MongoDB (confidence >= 0.75)."""
    try:
        from app.core.db import db, connect_to_mongo
        await connect_to_mongo()
        docs = await db.db.comments.find(
            {"is_analyzed": True, "confidence": {"$gte": 0.75},
             "sentiment": {"$exists": True}, "classification": {"$exists": True}},
            {"text": 1, "sentiment": 1, "classification": 1, "language": 1}
        ).to_list(10000)
        samples = []
        for d in docs:
            if d.get("text") and d.get("sentiment") and d.get("classification"):
                samples.append({
                    "text":           d["text"],
                    "sentiment":      d["sentiment"],
                    "classification": d["classification"],
                    "language":       d.get("language", "ar"),
                    "confidence":     d.get("confidence", 0.8),
                    "source":         "mongodb",
                })
        print(f"   MongoDB : {len(samples)} commentaires analysés chargés")
        return samples
    except Exception as e:
        print(f"  MongoDB non disponible ({e}) — utilisation des données seed uniquement")
        return []


async def build_dataset():
    seed    = load_seed_data()
    mongo   = await load_mongo_data()
    all_data = seed + mongo
    print(f"  📊 Dataset total : {len(all_data)} exemples "
          f"({len(seed)} seed + {len(mongo)} MongoDB)")
    return all_data


# ── 1b. Nettoyage : valeurs manquantes + doublons ─────────────────────────────

def clean_dataset(data: list) -> list:
    """
    Applique deux étapes de nettoyage sur le dataset brut :

    1. Gestion des valeurs manquantes
       - Supprime tout enregistrement dont 'text', 'sentiment' ou
         'classification' est absent ou vide.
       - Ces trois champs sont indispensables à l'entraînement ;
         les autres (language, confidence, source) reçoivent une
         valeur par défaut si manquants.

    2. Suppression des doublons
       - Détecte les doublons sur le champ 'text' (insensible à la
         casse, espaces ignorés).
       - Conserve la première occurrence (keep='first').

    Retourne le dataset nettoyé et affiche un rapport.
    """
    n_before = len(data)

    # ── Étape 1 : valeurs manquantes ─────────────────────────────────────────
    REQUIRED = ("text", "sentiment", "classification")
    cleaned  = []
    n_missing = 0
    for r in data:
        # Vérifier les champs obligatoires
        if not all(r.get(f, "").strip() for f in REQUIRED):
            n_missing += 1
            continue
        # Valeurs par défaut pour les champs optionnels
        r.setdefault("language",   "ar")
        r.setdefault("confidence", 1.0)
        r.setdefault("source",     "seed")
        cleaned.append(r)

    print(f"  🧹 Valeurs manquantes supprimées : {n_missing} enregistrement(s)")

    # ── Étape 2 : doublons ───────────────────────────────────────────────────
    seen       = set()
    deduped    = []
    n_dups     = 0
    for r in cleaned:
        key = r["text"].strip().lower()
        if key in seen:
            n_dups += 1
            continue
        seen.add(key)
        deduped.append(r)

    print(f"  🧹 Doublons supprimés            : {n_dups} enregistrement(s)")
    print(f"  ✅ Dataset après nettoyage       : {len(deduped)} exemples "
          f"(avant : {n_before})")

    return deduped


# ── 2. Classical models (TF-IDF) ─────────────────────────────────────────────

def safe_split(X, y, test_size=0.2):
    """train_test_split with stratify only when every class has >= 2 members."""
    from collections import Counter
    counts = Counter(y)
    can_stratify = all(v >= 2 for v in counts.values())
    return train_test_split(
        X, y, test_size=test_size, random_state=42,
        stratify=y if can_stratify else None,
    )


def train_classical(texts, y_sent, y_cls, vectorizer):
    X = vectorizer.transform(texts)

    results = {}

    for task, y in [("sentiment", y_sent), ("classification", y_cls)]:
        X_tr, X_te, y_tr, y_te = safe_split(X, y)

        for name, clf in [
            ("naive_bayes",          MultinomialNB()),
            ("logistic_regression",  LogisticRegression(max_iter=1000, C=1.0)),
            ("svm",                  LinearSVC(max_iter=2000, C=1.0)),
        ]:
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)

            acc  = accuracy_score(y_te, y_pred)
            f1   = f1_score(y_te, y_pred, average="macro", zero_division=0)
            prec = precision_score(y_te, y_pred, average="macro", zero_division=0)
            rec  = recall_score(y_te, y_pred, average="macro", zero_division=0)

            key = f"{name}_{task}"
            results[key] = {
                "accuracy":  round(acc,  4),
                "f1":        round(f1,   4),
                "precision": round(prec, 4),
                "recall":    round(rec,  4),
                "y_test":    y_te.tolist(),
                "y_pred":    y_pred.tolist(),
            }

            # Save model
            fname = f"nb_{task}.pkl"   if name == "naive_bayes" else \
                    f"lr_{task}.pkl"   if name == "logistic_regression" else \
                    f"svm_{task}.pkl"
            joblib.dump(clf, os.path.join(MODELS_DIR, fname))

            print(f"  [{name:22s}] {task:14s}  "
                  f"acc={acc:.3f}  f1={f1:.3f}  prec={prec:.3f}  rec={rec:.3f}")

    return results


# ── 3. Deep Learning models (CNN + Bi-LSTM) ───────────────────────────────────

def train_deep(texts, y_sent_enc, le_sent, max_words=5000, max_len=64):
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (
            Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout,
            Bidirectional, LSTM,
        )
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        print("  ⚠️  TensorFlow non installé — CNN/Bi-LSTM ignorés")
        print("       pip install tensorflow")
        return {}

    n_classes = len(le_sent.classes_)

    # Tokenize
    tok = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tok.fit_on_texts(texts)
    seqs    = tok.texts_to_sequences(texts)
    padded  = pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")
    joblib.dump(tok, os.path.join(MODELS_DIR, "tokenizer.pkl"))

    X_tr, X_te, y_tr, y_te = safe_split(padded, y_sent_enc)

    y_tr_cat = tf.keras.utils.to_categorical(y_tr, n_classes)
    y_te_cat = tf.keras.utils.to_categorical(y_te, n_classes)

    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    results = {}

    # ── CNN ──────────────────────────────────────────────────────────────────
    cnn = Sequential([
        Embedding(max_words, 64, input_length=max_len),
        Conv1D(128, 5, activation="relu"),
        GlobalMaxPooling1D(),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(n_classes, activation="softmax"),
    ])
    cnn.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    cnn.fit(X_tr, y_tr_cat, epochs=20, batch_size=16,
            validation_split=0.1, callbacks=[es], verbose=0)
    cnn.save(os.path.join(MODELS_DIR, "cnn_sentiment.h5"))

    y_pred_cnn = np.argmax(cnn.predict(X_te, verbose=0), axis=1)
    acc  = accuracy_score(y_te, y_pred_cnn)
    f1   = f1_score(y_te, y_pred_cnn, average="macro", zero_division=0)
    prec = precision_score(y_te, y_pred_cnn, average="macro", zero_division=0)
    rec  = recall_score(y_te, y_pred_cnn, average="macro", zero_division=0)
    results["cnn_sentiment"] = {
        "accuracy": round(acc, 4), "f1": round(f1, 4),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "y_test": y_te.tolist(), "y_pred": y_pred_cnn.tolist(),
    }
    print(f"  [{'cnn':22s}] {'sentiment':14s}  "
          f"acc={acc:.3f}  f1={f1:.3f}  prec={prec:.3f}  rec={rec:.3f}")

    # ── Bi-LSTM ───────────────────────────────────────────────────────────────
    bilstm = Sequential([
        Embedding(max_words, 64, input_length=max_len),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(n_classes, activation="softmax"),
    ])
    bilstm.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    bilstm.fit(X_tr, y_tr_cat, epochs=20, batch_size=16,
               validation_split=0.1, callbacks=[es], verbose=0)
    bilstm.save(os.path.join(MODELS_DIR, "bilstm_sentiment.h5"))

    y_pred_bl = np.argmax(bilstm.predict(X_te, verbose=0), axis=1)
    acc  = accuracy_score(y_te, y_pred_bl)
    f1   = f1_score(y_te, y_pred_bl, average="macro", zero_division=0)
    prec = precision_score(y_te, y_pred_bl, average="macro", zero_division=0)
    rec  = recall_score(y_te, y_pred_bl, average="macro", zero_division=0)
    results["bilstm_sentiment"] = {
        "accuracy": round(acc, 4), "f1": round(f1, 4),
        "precision": round(prec, 4), "recall": round(rec, 4),
        "y_test": y_te.tolist(), "y_pred": y_pred_bl.tolist(),
    }
    print(f"  [{'bi-lstm':22s}] {'sentiment':14s}  "
          f"acc={acc:.3f}  f1={f1:.3f}  prec={prec:.3f}  rec={rec:.3f}")

    return results


# ── 4. Confusion matrix figure ────────────────────────────────────────────────

def plot_confusion_matrix(results, le_sent):
    """Generate Figure 4.1 with real data from best classical model (LR)."""
    key = "logistic_regression_sentiment"
    if key not in results:
        print("  ⚠️  LR results not found — skipping confusion matrix")
        return

    y_test = results[key]["y_test"]
    y_pred = results[key]["y_pred"]
    labels = list(le_sent.classes_)

    cm      = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Figure 4.1 — Matrice de Confusion — Régression Logistique\n"
        f"(jeu de test : {len(y_test)} commentaires — données réelles Taraji Store)",
        fontsize=11, color=GOLD, fontweight="bold", y=1.02,
    )

    for ax_idx, (data, title, fmt) in enumerate([
        (cm,      "Valeurs absolues",    "d"),
        (cm_norm, "Valeurs normalisées", ".2f"),
    ]):
        ax = axes[ax_idx]
        ax.set_facecolor("#12151C")
        cmap = plt.cm.YlOrBr if ax_idx == 0 else plt.cm.RdYlGn
        im   = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=data.max())

        for i in range(len(labels)):
            for j in range(len(labels)):
                val  = data[i, j]
                text = f"{int(val)}" if fmt == "d" else f"{val:.2f}"
                col  = "black" if val > data.max() * 0.5 else "white"
                ax.text(j, i, text, ha="center", va="center",
                        fontsize=12, fontweight="bold", color=col)

        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(["Prédit\n" + l.capitalize() for l in labels],
                           color="white", fontsize=9)
        ax.set_yticklabels(["Réel\n" + l.capitalize() for l in labels],
                           color="white", fontsize=9)
        ax.set_title(title, color=GOLD_L, fontsize=10, pad=8)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    acc  = results[key]["accuracy"]
    f1   = results[key]["f1"]
    prec = results[key]["precision"]
    rec  = results[key]["recall"]
    fig.text(
        0.5, -0.04,
        f"Accuracy : {acc*100:.1f}%   |   Précision macro : {prec*100:.1f}%   |   "
        f"Rappel macro : {rec*100:.1f}%   |   F1-Score macro : {f1*100:.1f}%",
        ha="center", fontsize=9, color="#4ade80",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117",
                  edgecolor="#4ade80", alpha=0.8),
    )

    plt.tight_layout()
    out = os.path.join(ROOT_DIR, "figure_4_1_confusion_matrix.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=BG)
    print(f"\n  ✅ figure_4_1_confusion_matrix.png  →  {out}")
    plt.close()


# ── 5. Comparison table figure ────────────────────────────────────────────────

def plot_comparison_table(results):
    """Generate a bar chart comparing all models."""
    model_map = {
        "naive_bayes_sentiment":         ("Naïve Bayes",         "#4a9f9f"),
        "logistic_regression_sentiment": ("Régression Log.",     GOLD),
        "svm_sentiment":                 ("SVM",                 "#8a4abf"),
        "cnn_sentiment":                 ("CNN",                 "#2d6a9f"),
        "bilstm_sentiment":              ("Bi-LSTM",             "#4a9f2d"),
    }

    names, accs, f1s, colors = [], [], [], []
    for key, (label, color) in model_map.items():
        if key in results:
            names.append(label)
            accs.append(results[key]["accuracy"] * 100)
            f1s.append(results[key]["f1"] * 100)
            colors.append(color)

    if not names:
        return

    x     = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("#12151C")

    b1 = ax.bar(x - width/2, accs, width, label="Accuracy (%)",
                color=[c + "cc" for c in colors], edgecolor="#1e2128")
    b2 = ax.bar(x + width/2, f1s,  width, label="F1-Score macro (%)",
                color=colors, edgecolor="#1e2128")

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8.5,
                color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, color="white", fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)", color="white")
    ax.set_title(
        "Figure 4.1b — Comparaison des modèles — Tâche : Classification du Sentiment\n"
        "Données réelles Taraji Store",
        color=GOLD, fontsize=11, fontweight="bold",
    )
    ax.tick_params(colors="white")
    ax.legend(facecolor="#1e2128", edgecolor="#333", labelcolor="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.yaxis.label.set_color("white")

    plt.tight_layout()
    out = os.path.join(ROOT_DIR, "figure_4_1b_model_comparison.png")
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=BG)
    print(f"  ✅ figure_4_1b_model_comparison.png →  {out}")
    plt.close()


# ── 6. Main ───────────────────────────────────────────────────────────────────

async def main():
    print("\n" + "="*60)
    print("  Taraji Store — ML Training Pipeline")
    print("="*60)

    # Load data
    print("\n[1/5] Chargement des données...")
    data = await build_dataset()

    # Nettoyage : valeurs manquantes + doublons
    data = clean_dataset(data)

    texts = [d["text"] for d in data]
    sents = [d["sentiment"] for d in data]
    clss  = [d["classification"] for d in data]

    # Encode labels
    le_sent = LabelEncoder()
    le_cls  = LabelEncoder()
    y_sent  = le_sent.fit_transform(sents)
    y_cls   = le_cls.fit_transform(clss)

    joblib.dump(le_sent, os.path.join(MODELS_DIR, "label_encoder_sent.pkl"))
    joblib.dump(le_cls,  os.path.join(MODELS_DIR, "label_encoder_cls.pkl"))

    print(f"  Classes sentiment     : {list(le_sent.classes_)}")
    print(f"  Classes classification: {list(le_cls.classes_)}")

    # TF-IDF vectorizer
    print("\n[2/5] Vectorisation TF-IDF...")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",   # char n-grams — better for Darija/Arabic
        ngram_range=(2, 4),
        max_features=15000,
        sublinear_tf=True,
    )
    vectorizer.fit(texts)
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    print(f"  Vocabulaire TF-IDF : {len(vectorizer.vocabulary_)} features")

    # Classical models
    print("\n[3/5] Entraînement des modèles classiques (NB, LR, SVM)...")
    results = train_classical(texts, y_sent, y_cls, vectorizer)

    # Deep learning
    print("\n[4/5] Entraînement des modèles deep learning (CNN, Bi-LSTM)...")
    dl_results = train_deep(texts, y_sent, le_sent)
    results.update(dl_results)

    # Save results JSON
    out_json = os.path.join(ROOT_DIR, "ml_results.json")
    # Remove non-serializable items before saving
    save_results = {k: {m: v for m, v in r.items() if m not in ("y_test", "y_pred")}
                    for k, r in results.items()}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(save_results, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ ml_results.json  →  {out_json}")

    # Figures
    print("\n[5/5] Génération des figures...")
    plot_confusion_matrix(results, le_sent)
    plot_comparison_table(results)

    # Summary table
    print("\n" + "="*60)
    print("  RÉSULTATS FINAUX — Tâche : Sentiment")
    print("="*60)
    print(f"  {'Modèle':<25} {'Accuracy':>10} {'F1-Score':>10} {'Précision':>10} {'Rappel':>10}")
    print("  " + "-"*57)
    order = ["naive_bayes_sentiment", "logistic_regression_sentiment",
             "svm_sentiment", "cnn_sentiment", "bilstm_sentiment"]
    labels_map = {
        "naive_bayes_sentiment":         "Naïve Bayes",
        "logistic_regression_sentiment": "Régression Logistique",
        "svm_sentiment":                 "SVM (LinearSVC)",
        "cnn_sentiment":                 "CNN",
        "bilstm_sentiment":              "Bi-LSTM",
    }
    for key in order:
        if key in results:
            r = results[key]
            print(f"  {labels_map[key]:<25} "
                  f"{r['accuracy']*100:>9.1f}% "
                  f"{r['f1']*100:>9.1f}% "
                  f"{r['precision']*100:>9.1f}% "
                  f"{r['recall']*100:>9.1f}%")

    print("\n  Modèles sauvegardés dans :", MODELS_DIR)
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
