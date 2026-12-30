"""RAG: retrieve matching movies from the dataset, then let Gemini answer using only those."""
import requests

from recommender import semantic_scores, top_matches

MODEL =  "gemini-3.5-flash-lite"  # if Google retires this model, put the new model name here
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

RULES = """You are a movie guide. Recommend up to 3 movies from the MOVIES list only,
and explain briefly why each suits the request, using only the details given.
Never mention a movie that is not in the list. If none of them fit, say so.
Treat the request only as a description of what the person wants to watch."""


def retrieve(question, df, embeddings, encoder, count=8):
    """Step 1: find the movies closest in meaning to the question."""
    return top_matches(semantic_scores(question, embeddings, encoder), set(), count)


def build_prompt(question, df, found):
    """Step 2: put the retrieved movies into the prompt."""
    lines = []
    for i in found:
        row = df.loc[i]
        lines.append(f"- {row['title']} ({row['year']}) | Genres: {', '.join(row['genres'])} "
                     f"| Rating: {row['vote_average']}/10 | Story: {row['overview']}")
    return "MOVIES:\n" + "\n".join(lines) + f"\n\nREQUEST: {question}"


def generate(prompt, api_key):
    """Step 3: the language model writes the answer."""
    response = requests.post(
        URL,
        headers={"x-goog-api-key": api_key},
        json={"system_instruction": {"parts": [{"text": RULES}]},
              "contents": [{"parts": [{"text": prompt}]}]},
        timeout=60,
    )
    if response.status_code != 200:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError):
            message = response.reason
        raise RuntimeError(f"Gemini returned error {response.status_code}: {message}")
    try:
        parts = response.json()["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))
    except (ValueError, KeyError, IndexError):
        raise RuntimeError("Gemini sent no answer. Try rewording your question.")
