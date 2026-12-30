"""Compare methods. Genres are hidden from each method, then used to check its results."""
import json

import numpy as np

from recommender import (embed_movies, load_encoder, load_movies, scores_for,
                         top_matches, vectorize)

df = load_movies()
genres = [set(g) for g in df["genres"]]
rng = np.random.default_rng(42)
usable = [i for i, g in enumerate(genres) if g]
sample = rng.choice(usable, size=min(500, len(usable)), replace=False)


def share_genre(source, results):
    return float(np.mean([bool(genres[source] & genres[r]) for r in results]))


def evaluate(score_function):
    return float(np.mean([share_genre(i, top_matches(score_function(i), {i}, 10)) for i in sample]))


results = {}
for label, method in [("Word counts", "count"), ("TF-IDF", "tfidf")]:
    matrix = vectorize(df, method, use_genres=False)
    results[label] = evaluate(lambda i: scores_for(matrix, i))

vectors = embed_movies(df, load_encoder(), use_genres=False)
results["Embeddings"] = evaluate(lambda i: vectors @ vectors[i])
results["Random"] = float(np.mean(
    [share_genre(i, rng.choice(len(df), 10, replace=False)) for i in sample]))

for label, value in results.items():
    print(f"{label:12s} {value:.1%}")
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
