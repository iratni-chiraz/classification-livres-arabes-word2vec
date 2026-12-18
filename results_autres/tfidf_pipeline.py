"""
tfidf_pipeline.py : classification thematique des livres arabes (histoire / sciences)
Representation : TF-IDF   |   Classifieurs de l'article : SVM, arbre de decision,
foret aleatoire, KNN, regression logistique.

Fonctions reprises des TP du cours (memes noms et meme logique) :
  TP2 : preprocess(doc)  minuscules, ponctuation, tokenisation (RegexpTokenizer), mots-vides (NLTK)
  TP7 : creer_vocabulaire, calculer_idf, tfidf_vectoriser, tfidf_vectoriser_corpus
        TF(t,d) = n_td / n_d     IDF(t) = log(N / (n_t + 1))     TF-IDF = TF x IDF
        (normalisation L2 des vecteurs ajoutee : voir USE_L2)

Protocole d'evaluation :
  - documents = extraits de CHUNK mots
  - validation croisee a N_SPLITS plis, stratifiee et GROUPEE PAR LIVRE :
    un livre n'est jamais a la fois dans l'entrainement et dans le test
  - vocabulaire et IDF appris sur l'entrainement uniquement
  - metriques : accuracy et F1 macro (moyenne et ecart-type sur les plis)

Prerequis (une fois) :
  pip install nltk scikit-learn pandas scipy matplotlib
  python -c "import nltk; nltk.download('stopwords')"

Lancement :
  python tfidf_pipeline.py

Fichiers produits dans le dossier resultats/ :
  resultats_details_par_pli.csv        resultats de chaque pli
  comparaison_classifieurs_tfidf.csv   moyenne et ecart-type par classifieur
  graphe_moyenne_ecart_type.png        accuracy et F1 macro avec ecart-type
  graphe_comparaison_classifieurs.png  comparaison avec valeurs affichees
"""
import glob
import math
import os
import pickle
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize as l2_normalize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# ------------------------------------------------------------------ CONFIGURATION
CORPUS_DIR = "corpus"
RESULTS_DIR = Path("resultats")
RESULTS_DIR.mkdir(exist_ok=True)

CHUNK = 300            # mots par extrait (a harmoniser avec le groupe)
SKIP_HEAD = 300        # mots ignores au debut de chaque livre (copyright, sommaire)
SKIP_TAIL = 100        # mots ignores a la fin
MAX_FEATURES = 10000   # taille maximale du vocabulaire
N_SPLITS = 5
SEED = 42
USE_L2 = True          # normalisation L2 des vecteurs TF-IDF (voir rapport)


# ------------------------------------------------------------------ TP2 : PRETRAITEMENT
def normaliser(t):
    """Normalisation arabe (identique pour tous les membres du groupe)."""
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[\u064B-\u0652\u0640]", "", t)        # diacritiques + tatweel
    t = re.sub(r"[إأآ]", "ا", t)                       # alef
    return t.replace("ى", "ي").replace("ة", "ه")


TOKENIZER = nltk.RegexpTokenizer(r"[\u0621-\u064A]+")   # lettres arabes seulement
EXTRA_STOP = ["هنداوي", "مؤسسه", "الفصل", "صفحه"]       # paratexte frequent
STOP = {normaliser(w) for w in stopwords.words("arabic")} | {normaliser(w) for w in EXTRA_STOP}


def preprocess(doc):
    doc = normaliser(doc.lower())                       # 1. minuscules + normalisation arabe
    doc = re.sub(r"[^\w\s]", " ", doc)                  # 2. ponctuation
    tokens = TOKENIZER.tokenize(doc)                    # 3. tokenisation
    return [t for t in tokens if t not in STOP]         # 4. mots-vides


# ------------------------------------------------------------------ TP7 : TF-IDF
def creer_vocabulaire(corpus, max_features=None):
    """Dictionnaire mot -> index, ordre alphabetique. Avec max_features, on garde
    les mots presents dans le plus grand nombre de documents."""
    df = Counter()
    for doc in corpus:
        df.update(set(doc))
    mots = [w for w, _ in sorted(df.items(), key=lambda x: (-x[1], x[0]))]
    if max_features:
        mots = mots[:max_features]
    return {w: i for i, w in enumerate(sorted(mots))}


def calculer_idf(corpus, vocabulaire):
    """IDF(t) = log(N / (n_t + 1))  (formule de l'enonce du TP7)."""
    N = len(corpus)
    df = Counter()
    for doc in corpus:
        df.update(w for w in set(doc) if w in vocabulaire)
    return {w: math.log(N / (df[w] + 1)) for w in vocabulaire}


def tfidf_vectoriser(doc, vocabulaire, idf):
    """Vecteur TF-IDF d'un document, TF = n_td / n_d (liste dense)."""
    v = [0.0] * len(vocabulaire)
    n = len(doc)
    if n == 0:
        return v
    for w, c in Counter(doc).items():
        if w in vocabulaire:
            v[vocabulaire[w]] = (c / n) * idf[w]
    return v


def tfidf_vectoriser_corpus(corpus, vocabulaire, idf, l2=False):
    """Matrice TF-IDF du corpus. Matrice creuse : une matrice dense
    (8000 documents x 10000 mots) serait beaucoup trop grande."""
    lignes, cols, vals = [], [], []
    for r, doc in enumerate(corpus):
        n = len(doc)
        if n == 0:
            continue
        for w, c in Counter(doc).items():
            j = vocabulaire.get(w)
            if j is not None:
                lignes.append(r)
                cols.append(j)
                vals.append((c / n) * idf[w])
    X = csr_matrix((vals, (lignes, cols)), shape=(len(corpus), len(vocabulaire)))
    return l2_normalize(X) if l2 else X


class TfidfVectoriseur(BaseEstimator, TransformerMixin):
    """Interface fit / transform au-dessus des fonctions du TP7 : le vocabulaire
    et l'IDF sont appris sur l'ensemble d'entrainement uniquement."""

    def __init__(self, max_features=10000, l2=True):
        self.max_features = max_features
        self.l2 = l2

    def fit(self, textes, y=None):
        corpus = [t.split() for t in textes]
        self.vocabulaire_ = creer_vocabulaire(corpus, self.max_features)
        self.idf_ = calculer_idf(corpus, self.vocabulaire_)
        return self

    def transform(self, textes):
        corpus = [t.split() for t in textes]
        return tfidf_vectoriser_corpus(corpus, self.vocabulaire_, self.idf_, self.l2)


# ------------------------------------------------------------------ DONNEES
def load_dataset():
    cache = "cache_tokens_v2_stem0.pkl"          # evite de re-pretraiter les livres a chaque lancement
    store = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    texts, labels, groups = [], [], []
    for theme in sorted(os.listdir(CORPUS_DIR)):
        folder = os.path.join(CORPUS_DIR, theme)
        if not os.path.isdir(folder):
            continue
        for f in sorted(glob.glob(os.path.join(folder, "*.txt"))):
            if f not in store:
                store[f] = preprocess(open(f, encoding="utf-8").read())
            tokens = store[f][SKIP_HEAD:-SKIP_TAIL]
            for i in range(0, len(tokens) - CHUNK + 1, CHUNK):
                texts.append(" ".join(tokens[i:i + CHUNK]))
                labels.append(theme)
                groups.append(os.path.splitext(os.path.basename(f))[0])
    pickle.dump(store, open(cache, "wb"))
    y, groups = np.array(labels), np.array(groups)
    print("\n========== DATASET ==========")
    print(f"Livres : {len(set(groups))} | Extraits : {len(texts)}")
    for theme in sorted(set(y)):
        print(f"  {theme} : {int((y == theme).sum())} extraits, "
              f"{len(set(groups[y == theme]))} livres")
    return texts, y, groups


# ------------------------------------------------------------------ CLASSIFIEURS DE L'ARTICLE
def create_classifiers():
    return {
        "SVM": LinearSVC(random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
    }


# ------------------------------------------------------------------ EVALUATION
def evaluate_models(texts, y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rows = []
    print("\n========== EVALUATION TF-IDF ==========")
    for fold, (tr, te) in enumerate(cv.split(texts, y, groups), start=1):
        vec = TfidfVectoriseur(max_features=MAX_FEATURES, l2=USE_L2)
        t0 = time.time()
        Xtr = vec.fit_transform([texts[i] for i in tr])      # appris sur le train seul
        Xte = vec.transform([texts[i] for i in te])
        vec_time = time.time() - t0
        for name, clf in create_classifiers().items():
            t1 = time.time()
            clf.fit(Xtr, y[tr])
            pred = clf.predict(Xte)
            rows.append({
                "modele": name, "pli": fold,
                "accuracy": accuracy_score(y[te], pred),
                "f1_macro": f1_score(y[te], pred, average="macro", zero_division=0),
                "temps_vectorisation_s": vec_time,
                "temps_modele_s": time.time() - t1,
                "nombre_features": Xtr.shape[1],
            })
        print(f"  Pli {fold}/{N_SPLITS} termine")
    return pd.DataFrame(rows)


def summarize_results(fold_results):
    summary = fold_results.groupby("modele").agg(
        accuracy=("accuracy", "mean"),
        acc_std=("accuracy", lambda x: x.std(ddof=0)),
        f1_macro=("f1_macro", "mean"),
        f1_std=("f1_macro", lambda x: x.std(ddof=0)),
        temps_vectorisation_s=("temps_vectorisation_s", "mean"),
        temps_modele_s=("temps_modele_s", "mean"),
        nombre_features=("nombre_features", "mean"),
    ).reset_index()
    return summary.sort_values("f1_macro", ascending=False)


# ------------------------------------------------------------------ GRAPHIQUES
def plot_results(summary):
    summary = summary.sort_values("f1_macro", ascending=False)
    models = summary["modele"].tolist()
    accuracy = summary["accuracy"].to_numpy() * 100
    f1 = summary["f1_macro"].to_numpy() * 100
    acc_std = summary["acc_std"].to_numpy() * 100
    f1_std = summary["f1_std"].to_numpy() * 100
    x = np.arange(len(models))
    width = 0.35

    # 1. moyenne et ecart-type
    plt.figure(figsize=(11, 6))
    plt.bar(x - width / 2, accuracy, width, yerr=acc_std, capsize=5, label="Accuracy")
    plt.bar(x + width / 2, f1, width, yerr=f1_std, capsize=5, label="F1-macro")
    plt.title(f"Moyenne et écart-type des performances sur {N_SPLITS} plis")
    plt.xlabel("Classifieurs")
    plt.ylabel("Performance (%)")
    plt.xticks(x, models, rotation=15)
    plt.ylim(0, 110)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "graphe_moyenne_ecart_type.png", dpi=300)
    plt.close()

    # 2. comparaison des classifieurs avec valeurs affichees
    plt.figure(figsize=(11, 6))
    bars1 = plt.bar(x - width / 2, accuracy, width, label="Accuracy")
    bars2 = plt.bar(x + width / 2, f1, width, label="F1-macro")
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}%",
                     ha="center", va="bottom", fontsize=9)
    plt.title("Comparaison des cinq classifieurs avec TF-IDF")
    plt.xlabel("Classifieurs")
    plt.ylabel("Performance (%)")
    plt.xticks(x, models, rotation=15)
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "graphe_comparaison_classifieurs.png", dpi=300)
    plt.close()


# ------------------------------------------------------------------ PROGRAMME PRINCIPAL
def main():
    print("====================================")
    print(" CLASSIFICATION DES LIVRES ARABES")
    print(" REPRESENTATION : TF-IDF")
    print("====================================")

    texts, y, groups = load_dataset()
    fold_results = evaluate_models(texts, y, groups)
    fold_results.to_csv(RESULTS_DIR / "resultats_details_par_pli.csv",
                        index=False, encoding="utf-8-sig")

    summary = summarize_results(fold_results)
    summary.to_csv(RESULTS_DIR / "comparaison_classifieurs_tfidf.csv",
                   index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(" COMPARAISON DES CLASSIFIEURS (moyenne et ecart-type sur %d plis)" % N_SPLITS)
    print("=" * 100)
    print(summary.to_string(index=False, formatters={
        "accuracy": "{:.4f}".format, "acc_std": "{:.4f}".format,
        "f1_macro": "{:.4f}".format, "f1_std": "{:.4f}".format,
        "temps_vectorisation_s": "{:.2f}".format, "temps_modele_s": "{:.2f}".format,
        "nombre_features": "{:.0f}".format,
    }))

    plot_results(summary)
    print(f"\nResultats enregistres dans : {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()