"""Interface Streamlit : corpus des 4 étudiants + résultats des 4 méthodes.
Lancer depuis la racine du projet :   streamlit run app.py

Données lues :
  data/raw/books.csv                         corpus de l'étudiant 3 (colonnes book_id, theme, title, text)
  corpus_autres/<etudiantN>/<theme>/*.txt    corpus des autres étudiants (un dossier .txt par thème)
  results_all/resultats_unifies.csv          résultats des 4 étudiants (python src/unify_results.py)
  results/ (cm_*.png, metrics_per_fold.csv)  détail Word2Vec (matrices de confusion)
"""
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Classification thématique de livres arabes", layout="wide")

BOOKS_CSV = Path("data/raw/books.csv")
CORPUS_CSV = Path("data/processed/corpus.csv")
OTHERS_DIR = Path("corpus_autres")
UNIFIED = Path("results_all/resultats_unifies.csv")
W2V_DIR = Path("results")
METRIC_LABELS = {"f1_macro": "F1 macro", "accuracy": "Accuracy", "f1_oov_eleve": "F1 macro (OOV élevé)"}


# ---------------------------------------------------------------- données
@st.cache_data
def load_all_books():
    """Tous les livres de tous les étudiants : etudiant, theme, title, mots, path/text."""
    rows = []
    if BOOKS_CSV.exists():
        d = pd.read_csv(BOOKS_CSV)
        for _, r in d.iterrows():
            rows.append(dict(etudiant="Étudiant 3", theme=r["theme"], title=str(r["title"]),
                             mots=len(str(r["text"]).split()), path="", text=str(r["text"])))
    if OTHERS_DIR.exists():
        for f in sorted(OTHERS_DIR.glob("*/*/*.txt")):
            txt = f.read_text(encoding="utf-8", errors="ignore")
            rows.append(dict(etudiant=f.parent.parent.name, theme=f.parent.name, title=f.stem,
                             mots=len(txt.split()), path=str(f), text=txt))
    return pd.DataFrame(rows)


@st.cache_data
def load_corpus():
    return pd.read_csv(CORPUS_CSV)


@st.cache_data
def load_unified():
    return pd.read_csv(UNIFIED, encoding="utf-8-sig")


@st.cache_data
def load_w2v_folds():
    return pd.read_csv(W2V_DIR / "metrics_per_fold.csv")


def grouped_bar(df, title="", ylabel=""):
    """Barres groupées (et non empilées)."""
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(df)), 4.5))
    df.plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


page = st.sidebar.radio("Navigation", ["Corpus", "Résultats", "Comparaison"])
st.sidebar.caption("Projet NLP – Master 2 HPC – USTHB")

# ---------------------------------------------------------------- Corpus
if page == "Corpus":
    st.title("Corpus de livres arabes (Fondation Hindawi / safahat.org)")
    books = load_all_books()
    if books.empty:
        st.error("Aucun corpus trouvé : data/raw/books.csv ou corpus_autres/<etudiant>/<theme>/*.txt")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Étudiants", books["etudiant"].nunique())
    c2.metric("Livres", len(books))
    c3.metric("Thèmes", books["theme"].nunique())
    c4.metric("Mots (total)", f"{books['mots'].sum():,}")

    st.subheader("Livres par thème")
    per_theme = books.groupby(["etudiant", "theme"]).size().reset_index(name="livres")
    st.dataframe(per_theme, width="stretch", hide_index=True)
    st.bar_chart(books.groupby("theme").size())

    etus = st.multiselect("Étudiants", sorted(books["etudiant"].unique()),
                          default=sorted(books["etudiant"].unique()))
    themes_dispo = sorted(books[books["etudiant"].isin(etus)]["theme"].unique())
    themes = st.multiselect("Thèmes", themes_dispo, default=themes_dispo)
    view = books[books["etudiant"].isin(etus) & books["theme"].isin(themes)].reset_index(drop=True)
    st.dataframe(view[["etudiant", "theme", "title", "mots"]], width="stretch", hide_index=True)

    if len(view):
        st.subheader("Lire un livre")
        i = st.selectbox("Livre", list(view.index),
                         format_func=lambda k: f"{view.loc[k, 'etudiant']} · {view.loc[k, 'theme']} · "
                                               f"{view.loc[k, 'title'][:70]}")
        row = view.loc[i]
        st.caption(f"{row['etudiant']} — thème : {row['theme']} — {row['mots']:,} mots")
        st.text_area("Début du texte", str(row["text"])[:3000], height=250)

    if CORPUS_CSV.exists():
        corpus = load_corpus()
        st.subheader("Segments après prétraitement (étudiant 3)")
        st.write(f"{len(corpus):,} segments au total.")
        st.bar_chart(corpus.groupby("theme").size())

# ---------------------------------------------------------------- Résultats
elif page == "Résultats":
    st.title("Résultats par représentation")
    if not UNIFIED.exists():
        st.error("results_all/resultats_unifies.csv introuvable. Lancez : python src/unify_results.py")
        st.stop()
    u = load_unified()
    order = (u[["etudiant", "famille", "representation"]].drop_duplicates()
             .sort_values(["etudiant", "famille", "representation"]))
    name = st.selectbox("Représentation", list(order["representation"]),
                        format_func=lambda r: f"{r}  (étudiant {order.loc[order.representation == r, 'etudiant'].iloc[0]})")
    v = u[u["representation"] == name].copy()
    st.caption(f"Corpus : {v['corpus'].iloc[0]}  |  Protocole : {v['protocole'].iloc[0]}  |  "
               f"F1 {v['f1_type'].iloc[0]}")

    cols = ["modele", "accuracy", "acc_std", "f1_macro", "f1_std", "f1_oov_eleve"]
    cols = [c for c in cols if c in v and v[c].notna().any()]
    st.subheader("Performances par classifieur")
    st.dataframe(v[cols].round(4), width="stretch", hide_index=True)
    grouped_bar(v.set_index("modele")[[c for c in ["accuracy", "f1_macro", "f1_oov_eleve"]
                                       if c in cols]], ylabel="score")

    if name == "Word2Vec" and (W2V_DIR / "metrics_per_fold.csv").exists():
        oov = W2V_DIR / "oov_rate.csv"
        if oov.exists():
            st.metric("Taux de mots hors vocabulaire (test, moyenne)",
                      f"{pd.read_csv(oov, index_col=0).iloc[0, 0]:.2%}")
        st.subheader("Matrices de confusion")
        cms = sorted(W2V_DIR.glob("cm_*.png"))
        grid = st.columns(3)
        for k, p in enumerate(cms):
            grid[k % 3].image(str(p), caption=p.stem.replace("cm_", "").replace("_", " "))
        with st.expander("Résultats détaillés par pli"):
            st.dataframe(load_w2v_folds(), width="stretch", hide_index=True)

# ---------------------------------------------------------------- Comparaison
else:
    st.title("Comparaison des représentations (4 étudiants)")
    if not UNIFIED.exists():
        st.error("results_all/resultats_unifies.csv introuvable. Lancez : python src/unify_results.py")
        st.stop()
    u = load_unified()

    if u["corpus"].nunique() > 1:
        st.warning("Les résultats viennent de **corpus et de protocoles différents** "
                   "(voir le tableau ci-dessous). La comparaison est indicative : pour une "
                   "comparaison rigoureuse, relancer toutes les représentations sur le corpus commun.")
    if (u["f1_type"] == "pondéré").any():
        st.info("Word2Vec : F1 pondéré (ancienne version). Relancez evaluation.py pour obtenir le F1 macro.")

    metric = st.selectbox("Métrique", list(METRIC_LABELS), index=0,
                          format_func=lambda m: METRIC_LABELS[m])
    familles = st.multiselect("Familles", sorted(u["famille"].unique()),
                              default=sorted(u["famille"].unique()))
    v = u[u["famille"].isin(familles)].dropna(subset=[metric])
    table = v.pivot_table(index="representation", columns="modele", values=metric).round(4)
    table["moyenne"] = table.mean(axis=1).round(4)
    st.subheader(f"{METRIC_LABELS[metric]} par représentation et classifieur")
    st.dataframe(table.sort_values("moyenne", ascending=False), width="stretch")
    grouped_bar(table.drop(columns="moyenne"), ylabel=METRIC_LABELS[metric])

    st.subheader("Corpus et protocole de chaque représentation")
    st.dataframe(u[["etudiant", "famille", "representation", "corpus", "protocole", "f1_type"]]
                 .drop_duplicates().sort_values(["etudiant", "representation"]),
                 width="stretch", hide_index=True)