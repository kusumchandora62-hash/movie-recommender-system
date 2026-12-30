"""Content-based movie recommender: data preparation and similarity search."""
import json

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def names(text, limit=None):
    return [item["name"] for item in json.loads(text)][:limit]


def load_movies(movies_csv="tmdb_5000_movies.csv", credits_csv="tmdb_5000_credits.csv"):
    movies = pd.read_csv(movies_csv)
    credits = pd.read_csv(credits_csv).drop(columns="title")
    # join on the unique movie ID: different movies can share a title
    df = movies.merge(credits, left_on="id", right_on="movie_id", validate="one_to_one")
    df = df.dropna(subset=["overview"]).reset_index(drop=True)

    df["genres"] = df["genres"].apply(names)
    df["keywords"] = df["keywords"].apply(names)
    df["actors"] = df["cast"].apply(names, limit=10)
    df["directors"] = df["crew"].apply(
        lambda text: [p["name"] for p in json.loads(text) if p["job"] == "Director"])
    df["year"] = df["release_date"].fillna("").str[:4]

    labels = df["title"] + " (" + df["year"] + ")"
    repeated = labels.duplicated(keep=False)
    labels[repeated] += " #" + df.loc[repeated, "id"].astype(str)
    df["label"] = labels
    return df


def make_tags(row, use_genres=True):
    people = row["actors"][:3] + row["directors"]
    words = row["keywords"] + people + (row["genres"] if use_genres else [])
    # "Sam Worthington" -> "SamWorthington", so names stay distinct
    return " ".join([row["overview"]] + [w.replace(" ", "") for w in words])


def vectorize(df, method="count", use_genres=True):
    tool = CountVectorizer if method == "count" else TfidfVectorizer
    tags = df.apply(make_tags, axis=1, use_genres=use_genres)
    return tool(max_features=5000, stop_words="english").fit_transform(tags)


def scores_for(matrix, index):
    """Similarity of one movie to every movie. Computed only when needed."""
    return cosine_similarity(matrix[index], matrix).ravel()


def top_matches(scores, exclude, count):
    order = scores.argsort()[::-1]
    return [int(i) for i in order if i not in exclude][:count]


# ---------- semantic search (embeddings) ----------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder():
    from sentence_transformers import SentenceTransformer  # slow import, only when needed
    return SentenceTransformer(MODEL_NAME)


def describe(row, use_genres=True):
    parts = [row["overview"], "Themes: " + ", ".join(row["keywords"][:10])]
    if use_genres:
        parts.insert(0, "Genres: " + ", ".join(row["genres"]))
    return ". ".join(parts)


def embed_movies(df, encoder, use_genres=True):
    """One meaning-based vector per movie, normalised so a dot product is cosine similarity."""
    texts = [describe(row, use_genres) for _, row in df.iterrows()]
    return encoder.encode(texts, normalize_embeddings=True, show_progress_bar=True)


def semantic_scores(query, embeddings, encoder):
    return embeddings @ encoder.encode([query], normalize_embeddings=True)[0]
