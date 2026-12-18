"""Représentation Word2Vec : vecteur de document = moyenne des vecteurs de mots."""
import numpy as np
from gensim.models import Word2Vec


def train_w2v(token_lists, vector_size=100, window=5, min_count=2, sg=1, epochs=15, seed=42):
    return Word2Vec(sentences=token_lists, vector_size=vector_size, window=window,
                    min_count=min_count, sg=sg, epochs=epochs, workers=1, seed=seed).wv


def doc_vector(tokens, wv):
    vecs = [wv[t] for t in tokens if t in wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(wv.vector_size)


def vectorize(token_lists, wv):
    return np.vstack([doc_vector(t, wv) for t in token_lists])


def oov_rate(token_lists, wv):
    total = sum(len(t) for t in token_lists)
    oov = sum(1 for t in token_lists for w in t if w not in wv)
    return oov / max(total, 1)
