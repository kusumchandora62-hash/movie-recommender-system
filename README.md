# CineMatch: Movie Recommender

A content-based movie recommender built with Python, pandas, scikit-learn and Streamlit.

## Features
- Ask AI (RAG): retrieves matching movies, then Gemini writes the answer
- Semantic search: describe a film in your own words (sentence embeddings)
- Model comparison on the "How it works" page
- Recommendations with a similarity score and the main thing each match shares
- Actor search, movie details, trailer links and a saved list

## Run it
1. Download the TMDB 5000 dataset from Kaggle and put both CSV files in this folder.
2. `python -m pip install -r requirements.txt`
3. `python -m streamlit run app.py`

Optional: put `TMDB_API_KEY = "your key"` in `.streamlit/secrets.toml` for TMDB posters.

`CineMatch.ipynb` walks through each step.

For Ask AI, add `GEMINI_API_KEY = "your key"` to `.streamlit/secrets.toml`.
Questions and the retrieved movie details are sent to Google.

## Evaluation
`python evaluate.py` compares word counts, TF-IDF, embeddings and random picks.
Genres are removed from the model's input and then used to check its results.
This is a rough proxy for quality, not a measure of user satisfaction.

## Limitations
No viewing history or user ratings. Films only up to early 2017. My List is one shared local file.

## Credits
Started from the CampusX movie recommender tutorial project. Extended with AI assistance.
