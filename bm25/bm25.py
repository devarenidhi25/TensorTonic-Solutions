import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:

    N = len(docs)
    scores = np.zeros(N, dtype=float)

    if N == 0:
        return scores

    doc_lengths = np.array([len(doc) for doc in docs])
    avgdl = np.mean(doc_lengths)

    if avgdl == 0:
        return scores

    term_freq = [Counter(doc) for doc in docs]

    doc_freq = Counter()
    for doc in docs:
        doc_freq.update(set(doc))

    for term in set(query_tokens):
        df = doc_freq[term]

        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)

        tf = np.array([freq[term] for freq in term_freq])

        numerator = tf * (k1 + 1)

        denominator = tf + k1 * (1 - b + b * doc_lengths / avgdl)

        scores += np.divide(
            idf * numerator,
            denominator,
            out=np.zeros(N),
            where=denominator != 0
        )

    return scores