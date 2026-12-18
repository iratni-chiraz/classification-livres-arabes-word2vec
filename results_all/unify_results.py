
"""Rassemble les résultats des 4 étudiants dans results_all/resultats_unifies.csv.

Fichiers attendus (les absents sont ignorés) :
  results/metrics_per_fold.csv                       Word2Vec (étudiant 3)
  results_autres/fasttext_comparaison.csv            FastText (étudiant 4)
  results_autres/ngram_comparaison.csv               N-grammes (étudiant 4)
  results_autres/comparaison_classifieurs_tfidf.csv  TF-IDF (étudiant 2)
  results_autres/resultats_count.csv                 Comptage de mots (étudiant 1)

Lancer depuis la racine du projet :  python src/unify_results.py
"""
from pathlib import Path
import pandas as pd

AUTRES = Path("results_autres")
OUT = Path("results_all/resultats_unifies.csv")

# --- À COMPLÉTER par le groupe : description du corpus et du protocole de chacun
CORPUS = {
    "w2v": "voyages / contes_enfants (63 livres)",
    "e4": "[à préciser : thèmes de l'étudiant 4]",
    "tfidf": "histoire / sciences",
    "count": "romans / politique (50 livres)",
}
PROTO = {
    "w2v": "CV 5 plis groupée par livre, segments de 300 mots",
    "e4": "CV 5 plis (voir détails par pli)",
    "tfidf": "CV 5 plis groupée par livre, segments de 300 mots",
    "count": "1 découpage 2/3-1/3 par livre, segments de 500 mots",
}

MODELS = {"SVM": "SVM", "DT": "DecisionTree", "Decision Tree": "DecisionTree",
          "DecisionTree": "DecisionTree", "RF": "RandomForest", "Random Forest": "RandomForest",
          "RandomForest": "RandomForest", "KNN": "KNN", "LR": "LogisticRegression",
          "Logistic Regression": "LogisticRegression", "LogisticRegression": "LogisticRegression"}
COLS = ["etudiant", "famille", "representation", "modele", "accuracy", "acc_std",
        "f1_macro", "f1_std", "f1_oov_eleve", "f1_type", "corpus", "protocole"]


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def finish(df, key, etudiant, famille):
    for c in COLS:
        if c not in df:
            df[c] = pd.NA
    df["modele"] = df["modele"].map(lambda m: MODELS.get(m, m))
    df["etudiant"], df["famille"] = etudiant, famille
    df["corpus"], df["protocole"] = CORPUS[key], PROTO[key]
    return df[COLS]


def word2vec():
    p = Path("results/metrics_per_fold.csv")
    if not p.exists():
        return None
    d = read(p)
    metric, kind = ("f1_macro", "macro") if "f1_macro" in d else ("f1", "pondéré")
    g = d.groupby("model").agg(accuracy=("accuracy", "mean"), acc_std=("accuracy", "std"),
                               f1_macro=(metric, "mean"), f1_std=(metric, "std")).reset_index()
    g = g.rename(columns={"model": "modele"})
    g["representation"], g["f1_type"] = "Word2Vec", kind
    return finish(g, "w2v", 3, "Word2Vec")


def etudiant4(name, famille):
    p = AUTRES / name
    if not p.exists():
        return None
    d = read(p).rename(columns={"f1_macro_oov_eleve": "f1_oov_eleve"})
    d["f1_type"] = "macro"
    return finish(d, "e4", 4, famille)


def tfidf():
    p = AUTRES / "comparaison_classifieurs_tfidf.csv"
    if not p.exists():
        return None
    d = read(p)
    d["representation"], d["f1_type"] = "TF-IDF", "macro"
    return finish(d, "tfidf", 2, "TF-IDF")


def count():
    p = AUTRES / "resultats_count.csv"
    if not p.exists():
        return None
    d = read(p).rename(columns={"classifieur": "modele"})
    d["accuracy"], d["f1_macro"] = d["accuracy"] / 100, d["f1"] / 100   # fichier en %
    d["representation"], d["f1_type"] = "Comptage de mots", "macro"
    return finish(d, "count", 1, "Comptage de mots")


parts = [word2vec(), etudiant4("fasttext_comparaison.csv", "FastText"),
         etudiant4("ngram_comparaison.csv", "N-grammes"), tfidf(), count()]
parts = [p for p in parts if p is not None]
if not parts:
    raise SystemExit("Aucun fichier de résultats trouvé.")
OUT.parent.mkdir(exist_ok=True)
out = pd.concat(parts, ignore_index=True)
out.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"{len(out)} lignes -> {OUT}")
print(out.groupby(["etudiant", "representation"]).size())

























































