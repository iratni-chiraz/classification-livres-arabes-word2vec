"""Évaluation : validation croisée groupée par livre (pas de fuite entre segments
d'un même livre) ; Word2Vec est ré-entraîné sur le train de chaque pli."""
import time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, f1_score)
from word2vec_model import train_w2v, vectorize, oov_rate
from classification import get_classifiers

SEED = 42


def main(corpus="data/processed/corpus.csv", n_splits=5, out="results"):
    t0 = time.time()
    df = pd.read_csv(corpus)
    tokens = [str(t).split() for t in df["text"]]
    y, groups = df["theme"].values, df["book_id"].values
    labels = sorted(set(y))
    print(f"{len(df)} segments, {len(set(groups))} livres, thèmes : {labels}", flush=True)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows, cms, oovs = [], {}, []

    for fold, (tr, te) in enumerate(cv.split(tokens, y, groups), 1):
        print(f"pli {fold}/{n_splits} : entraînement Word2Vec...", flush=True)
        wv = train_w2v([tokens[i] for i in tr])
        Xtr = vectorize([tokens[i] for i in tr], wv)
        Xte = vectorize([tokens[i] for i in te], wv)
        oovs.append(oov_rate([tokens[i] for i in te], wv))
        print(f"pli {fold}/{n_splits} : classifieurs...", flush=True)
        for name, clf in get_classifiers(SEED).items():
            pred = clf.fit(Xtr, y[tr]).predict(Xte)
            p, r, f, _ = precision_recall_fscore_support(
                y[te], pred, average="weighted", zero_division=0)
            rows.append(dict(fold=fold, model=name, accuracy=accuracy_score(y[te], pred),
                             precision=p, recall=r, f1=f,
                             f1_macro=f1_score(y[te], pred, average="macro", zero_division=0)))
            cms[name] = cms.get(name, 0) + confusion_matrix(y[te], pred, labels=labels)
        pd.DataFrame(rows).to_csv(f"{out}/metrics_per_fold.csv", index=False)  # sauvegarde partielle
        print(f"pli {fold}/{n_splits} terminé (OOV test = {oovs[-1]:.2%}, "
              f"{time.time() - t0:.0f}s écoulées)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/metrics_per_fold.csv", index=False)
    summ = res.groupby("model")[["accuracy", "precision", "recall", "f1", "f1_macro"]].agg(["mean", "std"]).round(4)
    summ.to_csv(f"{out}/metrics_summary.csv")
    print(summ)
    print(f"Taux OOV moyen (test) : {np.mean(oovs):.2%}")
    pd.Series({"oov_rate_mean": np.mean(oovs)}).to_csv(f"{out}/oov_rate.csv")

    mean = res.groupby("model")[["accuracy", "precision", "recall", "f1"]].mean()
    mean.plot(kind="bar", figsize=(9, 5))
    plt.ylim(0, 1.05); plt.title("Word2Vec – comparaison des classifieurs")
    plt.xticks(rotation=25, ha="right"); plt.tight_layout()
    plt.savefig(f"{out}/comparison.png", dpi=150); plt.close()

    for name, cm in cms.items():
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.title(name); plt.ylabel("Réel"); plt.xlabel("Prédit"); plt.tight_layout()
        plt.savefig(f"{out}/cm_{name.replace(' ', '_')}.png", dpi=150); plt.close()
    print(f"Terminé en {time.time() - t0:.0f}s. Résultats dans {out}/", flush=True)


if __name__ == "__main__":
    main()
