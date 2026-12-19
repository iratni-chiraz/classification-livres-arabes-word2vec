"""
ngram_pipeline.py : TF-IDF de n-grammes de caracteres (etudiant 4)

Pourquoi ce test : FastText (moyenne de vecteurs) ne s'est pas montre meilleur
que sa variante sans sous-mots, et la moyenne de vecteurs perd de
l'information par rapport a un modele creux (TF-IDF). Ici on garde la
puissance discriminante du TF-IDF mais sur des n-grammes de CARACTERES :
un mot jamais vu (OOV) partage la plupart de ses n-grammes avec des mots
connus (meme racine, memes prefixes/suffixes arabes), donc il contribue quand
meme au vecteur. Pas de BERT, pas d'embedding contextuel.

Trois representations, memes extraits / meme CV groupee par livre / memes
classifieurs que le pipeline du groupe (tfidf_pipeline.py) :
  - "TF-IDF mots (ref.)"       : le TF-IDF du groupe (pour avoir une reference
                                  sur TON corpus)
  - "TF-IDF n-grammes 3-5"     : n-grammes de caracteres dans les mots
  - "Hybride mots + n-grammes" : concatenation des deux

Mesures anti-OOV :
  - % de tokens OOV du test dont AU MOINS UN n-gramme est connu (couverture)
  - F1 sur les 25 % d'extraits du test qui ont le plus d'OOV (f1_macro_oov_eleve)

Prerequis : pip install scikit-learn pandas scipy matplotlib nltk
Lancement : python ngram_pipeline.py     (a cote de tfidf_pipeline.py)
Sorties dans resultats/ : ngram_details_par_pli.csv, ngram_comparaison.csv,
  ngram_couverture_oov.csv, graphe_ngram.png
"""
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize as l2_normalize

from tfidf_pipeline import (MAX_FEATURES, N_SPLITS, RESULTS_DIR, SEED, USE_L2,
                            TfidfVectoriseur, create_classifiers, load_dataset)

NGRAM_RANGE = (3, 5)      # taille des n-grammes de caracteres
NGRAM_FEATURES = 50000    # taille maximale du vocabulaire de n-grammes
NGRAM_MIN_DF = 2          # un n-gramme present dans < 2 extraits est ignore


def make_ngram_vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAM_RANGE,
                           max_features=NGRAM_FEATURES, min_df=NGRAM_MIN_DF,
                           sublinear_tf=True, dtype=np.float32)


def couverture_oov(vec, t_tr, t_te):
    """% de tokens OOV du test (absents du train) qui ont au moins un n-gramme
    connu du vocabulaire de n-grammes. 100 % = aucun OOV n'est 'perdu'."""
    vocab_mots = {w for t in t_tr for w in t.split()}
    oov = Counter(w for t in t_te for w in t.split() if w not in vocab_mots)
    if not oov:
        return 100.0, 100.0
    analyseur, vocab_ng = vec.build_analyzer(), vec.vocabulary_
    couvert = {w: any(g in vocab_ng for g in analyseur(w)) for w in oov}
    tok = 100 * sum(c for w, c in oov.items() if couvert[w]) / sum(oov.values())
    typ = 100 * sum(couvert.values()) / len(oov)
    return tok, typ


def evaluate(texts, y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rows, cov_rows = [], []
    print("\n========== EVALUATION N-GRAMMES ==========")
    for fold, (tr, te) in enumerate(cv.split(texts, y, groups), start=1):
        t_tr, t_te = [texts[i] for i in tr], [texts[i] for i in te]
        y_te = y[te]

        vocab_tr = {w for t in t_tr for w in t.split()}
        oov_doc = np.array([np.mean([w not in vocab_tr for w in t.split()]) for t in t_te])
        eleve = oov_doc >= np.quantile(oov_doc, 0.75)

        t0 = time.time()
        mots = TfidfVectoriseur(max_features=MAX_FEATURES, l2=USE_L2)
        Xm_tr, Xm_te = mots.fit_transform(t_tr), mots.transform(t_te)
        tm = time.time() - t0

        t0 = time.time()
        ng = make_ngram_vectorizer()
        Xn_tr, Xn_te = ng.fit_transform(t_tr), ng.transform(t_te)
        tn = time.time() - t0

        cov_tok, cov_typ = couverture_oov(ng, t_tr, t_te)
        cov_rows.append({"pli": fold, "oov_couverts_tokens_pct": cov_tok,
                         "oov_couverts_types_pct": cov_typ})

        jeux = {
            "TF-IDF mots (ref.)": (Xm_tr, Xm_te, tm),
            "TF-IDF n-grammes 3-5": (Xn_tr, Xn_te, tn),
            "Hybride mots + n-grammes": (
                l2_normalize(hstack([Xm_tr, Xn_tr]).tocsr()),
                l2_normalize(hstack([Xm_te, Xn_te]).tocsr()), tm + tn),
        }
        for rep, (Xtr, Xte, vt) in jeux.items():
            for name, clf in create_classifiers().items():
                t1 = time.time()
                clf.fit(Xtr, y[tr])
                pred = clf.predict(Xte)
                rows.append({
                    "representation": rep, "modele": name, "pli": fold,
                    "accuracy": accuracy_score(y_te, pred),
                    "f1_macro": f1_score(y_te, pred, average="macro", zero_division=0),
                    "f1_macro_oov_eleve": f1_score(y_te[eleve], pred[eleve],
                                                   average="macro", zero_division=0),
                    "temps_vectorisation_s": vt,
                    "temps_modele_s": time.time() - t1,
                    "nombre_features": Xtr.shape[1],
                })
        print(f"  Pli {fold}/{N_SPLITS} termine | OOV couverts par un n-gramme connu : "
              f"{cov_tok:.1f}% des tokens OOV")
    return pd.DataFrame(rows), pd.DataFrame(cov_rows)


def summarize(fr):
    s = fr.groupby(["representation", "modele"]).agg(
        accuracy=("accuracy", "mean"),
        acc_std=("accuracy", lambda x: x.std(ddof=0)),
        f1_macro=("f1_macro", "mean"),
        f1_std=("f1_macro", lambda x: x.std(ddof=0)),
        f1_macro_oov_eleve=("f1_macro_oov_eleve", "mean"),
        temps_vectorisation_s=("temps_vectorisation_s", "mean"),
        temps_modele_s=("temps_modele_s", "mean"),
        nombre_features=("nombre_features", "mean"),
    ).reset_index()
    return s.sort_values(["representation", "f1_macro"], ascending=[True, False])


def plot(summary):
    reps = list(summary["representation"].unique())
    models = list(summary[summary["representation"] == reps[0]].sort_values(
        "f1_macro", ascending=False)["modele"])
    x, w = np.arange(len(models)), 0.8 / len(reps)
    plt.figure(figsize=(11, 6))
    for k, rep in enumerate(reps):
        d = summary[summary["representation"] == rep].set_index("modele").loc[models]
        plt.bar(x + k * w - 0.4 + w / 2, d["f1_macro"] * 100, w,
                yerr=d["f1_std"] * 100, capsize=4, label=rep)
    plt.title(f"TF-IDF mots vs n-grammes de caracteres : F1 macro ({N_SPLITS} plis)")
    plt.xlabel("Classifieurs"); plt.ylabel("F1 macro (%)")
    plt.xticks(x, models, rotation=15); plt.ylim(0, 110); plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "graphe_ngram.png", dpi=300)
    plt.close()


def main():
    print("====================================")
    print(" CLASSIFICATION DES LIVRES ARABES")
    print(" REPRESENTATION : TF-IDF N-GRAMMES DE CARACTERES")
    print("====================================")
    texts, y, groups = load_dataset()
    fold_results, cov = evaluate(texts, y, groups)

    fold_results.to_csv(RESULTS_DIR / "ngram_details_par_pli.csv",
                        index=False, encoding="utf-8-sig")
    cov.to_csv(RESULTS_DIR / "ngram_couverture_oov.csv", index=False, encoding="utf-8-sig")
    summary = summarize(fold_results)
    summary.to_csv(RESULTS_DIR / "ngram_comparaison.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print(" RESULTATS (moyenne et ecart-type sur %d plis)" % N_SPLITS)
    print("=" * 100)
    print(summary.to_string(index=False, formatters={
        c: "{:.4f}".format for c in ["accuracy", "acc_std", "f1_macro", "f1_std",
                                     "f1_macro_oov_eleve"]}))
    print("\nOOV couverts par au moins un n-gramme connu : %.1f%% des tokens, %.1f%% des mots"
          % (cov["oov_couverts_tokens_pct"].mean(), cov["oov_couverts_types_pct"].mean()))
    plot(summary)
    print(f"\nResultats enregistres dans : {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()