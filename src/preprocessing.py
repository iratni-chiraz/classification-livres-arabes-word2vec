"""Nettoyage + tokenisation + découpage en segments -> data/processed/corpus.csv"""
import re, argparse
import pandas as pd

TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
NON_AR = re.compile(r"[^\u0621-\u064A\s]")


def normalize(text):
    text = TASHKEEL.sub("", text)
    text = text.replace("\u0640", "")                 # tatweel
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = NON_AR.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


_STOP_RAW = """من في على الى إلى عن ان أن إن كان كانت كانوا هذا هذه ذلك تلك التي الذي الذين
هو هي هم هن انا أنا نحن انت أنت ما لا لم لن قد ثم او أو أم بل لكن حتى اذا إذا إذ كل بعض مع بين
عند هنا هناك كيف اين أين متى لماذا و ف ب ل ك انه إنه انها إنها كما فقد لقد قال قالت ايضا أيضا
ولا ولم ولن وقد وهو وهي وفي ومن وعلى والى وان يكون تكون يكن ليس ليست غير بعد قبل اي أي"""
STOPWORDS = {normalize(w) for w in _STOP_RAW.split()}


def tokenize(text):
    return [t for t in normalize(text).split() if len(t) > 1 and t not in STOPWORDS]


def chunk(tokens, size):
    return [tokens[i:i + size] for i in range(0, len(tokens) - size // 2, size)]


def run(inp="data/raw/books.csv", out="data/processed/corpus.csv", chunk_size=300):
    df = pd.read_csv(inp)
    rows = []
    for _, r in df.iterrows():
        toks = tokenize(str(r["text"]))
        for j, c in enumerate(chunk(toks, chunk_size)):
            rows.append(dict(book_id=r["book_id"], theme=r["theme"], chunk_id=j, text=" ".join(c)))
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} livres -> {len(out_df)} segments")
    print(out_df.groupby("theme").size())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=300)
    run(chunk_size=ap.parse_args().chunk_size)
