import hashlib
import hmac
import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote_plus

import requests
import streamlit as st

import rag
import numpy as np

from recommender import (embed_movies, load_encoder, load_movies, scores_for, semantic_scores, top_matches, vectorize)

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
.stApp {background: #0b0b0f;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp li {color: #fff;}
.brand {font-size: 38px; font-weight: 900; color: #ff5a5f; letter-spacing: 3px;}
.hero {display: flex; gap: 30px; padding: 30px; border-radius: 18px; margin: 10px 0;
       background: linear-gradient(100deg, #4a0d14, #14141a 70%);}
.hero img, .hero .noposter {width: 220px; align-self: flex-start; border-radius: 12px; flex-shrink: 0;}
.hero h1 {margin: 0;}
.card {border-radius: 10px; overflow: hidden; background: #17171f; transition: .2s; margin-bottom: 6px;}
.card:hover {transform: translateY(-6px); box-shadow: 0 0 22px #e6394666;}
.card img, .noposter {width: 100%; aspect-ratio: 2/3; object-fit: cover;}
.noposter {display: flex; align-items: center; justify-content: center; font-size: 46px; background: #22222c;}
.info {padding: 8px; color: #fff; height: 105px; overflow: hidden; font-size: 14px;}
.info b {display: block;}
.gold {color: #ffcc33;}
.stApp [data-testid="stCaptionContainer"] p {color: #aaa;}
.welcome {text-align: center; padding: 20px 0;}
.welcome .brand {font-size: 52px; border: none;}
[data-testid="stForm"] {background: #15151d; border: 1px solid #2c2c38; border-radius: 16px; padding: 24px;}
.stTabs button p {font-size: 17px; font-weight: 700;}
.why {color: #ff5a5f; font-size: 12px;}
.stButton button, .stLinkButton a, .stFormSubmitButton button {width: 100%; background: #23232e; border: 1px solid #3a3a48;}
.stButton button p, .stLinkButton a p, .stFormSubmitButton button p {color: #fff;}

header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3rem;}
.brand {border-bottom: 1px solid #26262e; padding-bottom: 8px;}
.brand span {color: #fff;}
/* top menu: radio buttons drawn as navigation links */
.st-key-page {position: sticky; top: 3.2rem; z-index: 99; background: #0b0b0f;
              border-bottom: 1px solid #26262e; padding: 6px 0;}
.st-key-page [role="radiogroup"] {gap: 6px; flex-wrap: wrap;}
.st-key-page label {padding: 8px 18px; border-radius: 30px; margin: 0; cursor: pointer;}
.st-key-page [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {display: none;}
.st-key-page label[data-baseweb="radio"] > div:first-child {display: none;}
.st-key-page, .st-key-page [data-testid="stRadio"] {width: 100% !important;}
.st-key-page label p {font-size: 16px; font-weight: 600; color: #b8b8c2;}
.st-key-page label:hover {background: #1e1e27;}
.st-key-page label:has(input:checked) {background: #e63946;}
.st-key-page label:has(input:checked) p {color: #fff;}

/* ---------- visual polish ---------- */
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp input, .stApp button {font-family: 'Poppins', sans-serif;}
.stApp {background: radial-gradient(900px 500px at 10% -5%, #4b0f1d 0%, transparent 60%),
                    radial-gradient(800px 500px at 95% 0%, #1b1f52 0%, transparent 55%), #09090d;
        background-attachment: fixed;}
.brand {background: linear-gradient(90deg, #ff4d5a, #ffb347); -webkit-background-clip: text;
        background-clip: text; color: transparent; font-weight: 800;}
.brand span {color: #fff; -webkit-text-fill-color: #fff;}
.welcome .brand {font-size: 60px;}
.welcome p {font-size: 18px; opacity: .8;}
[data-testid="stForm"] {background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.12);
        backdrop-filter: blur(14px); box-shadow: 0 24px 60px rgba(0,0,0,.55); border-radius: 22px;}
.stFormSubmitButton, .stFormSubmitButton button {width: 100% !important;}
.stFormSubmitButton button, .stFormSubmitButton button:hover {
        background: linear-gradient(90deg, #e63946, #ff7a45); border: none; border-radius: 12px; padding: .7rem;}
.st-key-page {background: rgba(14,14,20,.82); backdrop-filter: blur(12px); border-radius: 40px;
        border: 1px solid rgba(255,255,255,.08); padding: 6px 10px;}
.st-key-page label:has(input:checked) {background: linear-gradient(90deg, #e63946, #ff7a45);}
.hero {border: 1px solid rgba(255,255,255,.1); box-shadow: 0 24px 60px rgba(0,0,0,.5);
        background: linear-gradient(110deg, rgba(230,57,70,.35), rgba(27,31,82,.35) 55%, rgba(255,255,255,.03));}
.stApp h3 {border-left: 5px solid #e63946; padding-left: 14px; margin-top: 18px;}
.card {border-radius: 16px; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09);}
.card:hover {transform: translateY(-8px) scale(1.03); border-color: #ff6b57;
        box-shadow: 0 16px 36px rgba(230,57,70,.35);}
.noposter {background: linear-gradient(160deg, #3a1420, #171a3d);}
.why {color: #ffb08a;}
.stButton button, .stLinkButton a {border-radius: 30px; background: rgba(255,255,255,.07);
        border: 1px solid rgba(255,255,255,.14); transition: .2s;}
.stButton button:hover, .stLinkButton a:hover {background: #e63946; border-color: #e63946;}
[data-testid="stMetric"] {background: rgba(255,255,255,.05); border-radius: 14px; padding: 12px 18px;}
</style>
""", unsafe_allow_html=True)


def secret(name):
    try:
        return st.secrets[name]
    except Exception:  # no secrets file or no such entry
        return os.getenv(name, "")


def tmdb_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:  # no secrets file
        return os.getenv("TMDB_API_KEY", "")


@st.cache_resource(show_spinner="Preparing movie data...")
def load_model():
    df = load_movies()
    return df, vectorize(df)


@st.cache_resource(show_spinner="Loading the AI search model (the first run takes a few minutes)...")
def load_semantic():
    encoder = load_encoder()
    try:
        vectors = np.load("embeddings.npy")
        assert len(vectors) == len(df)
    except (OSError, ValueError, AssertionError):
        vectors = embed_movies(df, encoder)
        np.save("embeddings.npy", vectors)
    return encoder, vectors


@st.cache_resource
def poster_memory():
    try:
        with open("posters.json") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = {}
    return {"saved": saved, "failed": {}, "tmdb_off_until": 0}


def tmdb_poster(movie_id, key, memory):
    if not key or time.time() < memory["tmdb_off_until"]:
        return None
    try:
        data = requests.get(f"https://api.themoviedb.org/3/movie/{movie_id}",
                            params={"api_key": key}, timeout=2).json()
    except requests.ConnectionError:
        memory["tmdb_off_until"] = time.time() + 600
        return None
    except (requests.RequestException, ValueError):
        return None
    path = data.get("poster_path")
    return "https://image.tmdb.org/t/p/w500" + path if path else None


def wiki_poster(title, year):
    params = {"action": "query", "format": "json", "generator": "search",
              "gsrsearch": f"{title} {year} film", "gsrlimit": 1, "prop": "pageimages",
              "piprop": "thumbnail", "pithumbsize": 500, "pilicense": "any"}
    try:
        data = requests.get("https://en.wikipedia.org/w/api.php", params=params,
                            headers={"User-Agent": "CineMatch student project"}, timeout=4).json()
        return next(iter(data["query"]["pages"].values()))["thumbnail"]["source"]
    except (requests.RequestException, ValueError, KeyError, StopIteration):
        return None


def posters_for(indices):
    memory, key = poster_memory(), tmdb_key()
    saved, failed = memory["saved"], memory["failed"]
    rows = [df.loc[i] for i in indices]
    missing = [r for r in rows
               if str(r["id"]) not in saved and time.time() - failed.get(r["id"], 0) > 600]
    if missing:
        jobs = [(int(r["id"]), r["title"], r["year"]) for r in missing]
        with st.spinner("Loading posters..."), ThreadPoolExecutor(max_workers=8) as pool:
            urls = pool.map(lambda j: tmdb_poster(j[0], key, memory) or wiki_poster(j[1], j[2]), jobs)
            for job, url in zip(jobs, urls):
                if url:
                    saved[str(job[0])] = url
                else:
                    failed[job[0]] = time.time()
        with open("posters.json", "w") as f:
            json.dump(saved, f)
    return {i: saved.get(str(df.at[i, "id"])) for i in indices}


USERS_FILE = "users.json"


def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE) as f:
        return json.load(f)


def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)


def update_user(field, value):
    users = load_users()
    users[st.session_state.user][field] = value
    save_users(users)


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def create_account(name, password, confirm, genres):
    """Returns an error message, or None when the account was created."""
    users = load_users()
    if not re.fullmatch(r"[a-z0-9_]{3,20}", name):
        return "Username: 3 to 20 letters, numbers or underscores."
    if name in users:
        return "That username is already taken."
    if len(password) < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"[0-9]", password):
        return "Password: at least 8 characters, with a letter and a number."
    if password != confirm:
        return "The two passwords do not match."
    if not genres:
        return "Choose at least one favourite genre."
    salt = os.urandom(16).hex()
    users[name] = {"salt": salt, "hash": hash_password(password, salt), "genres": genres, "mylist": []}
    save_users(users)
    return None


def start_session(name):
    user = load_users()[name]
    st.session_state.user = name
    st.session_state.mylist = user["mylist"]
    st.session_state.favourites = user["genres"]


def check_login(name, password):
    user = load_users().get(name)
    return bool(user) and hmac.compare_digest(hash_password(password, user["salt"]), user["hash"])


def login_page(all_genres):
    _, middle, _ = st.columns([1, 1.4, 1])
    with middle:
        st.markdown('<div class="welcome"><div class="brand">CINE<span>MATCH</span></div>'
                    '<p>Movies picked for you, not for everyone.</p></div>', unsafe_allow_html=True)
        login, signup = st.tabs(["Log in", "Create account"])
        with login, st.form("login"):
            name = st.text_input("Username").strip().lower()
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in"):
                if not name or not password:
                    st.error("Enter your username and password.")
                elif check_login(name, password):
                    start_session(name)
                    st.rerun()
                else:
                    st.error("Wrong username or password.")
        with signup, st.form("signup"):
            new_name = st.text_input("Choose a username").strip().lower()
            new_password = st.text_input("Choose a password", type="password")
            confirm = st.text_input("Confirm password", type="password")
            genres = st.multiselect("Your favourite genres", all_genres)
            if st.form_submit_button("Create account"):
                problem = create_account(new_name, new_password, confirm, genres)
                if problem:
                    st.error(problem)
                else:
                    start_session(new_name)
                    st.rerun()


def toggle(movie_id):
    mylist = st.session_state.mylist
    mylist.remove(movie_id) if movie_id in mylist else mylist.append(movie_id)
    update_user("mylist", mylist)


def logout():
    st.session_state.clear()


def show(index):
    st.session_state.movie = index
    st.session_state.page = "Home"
    st.session_state.mode = "By title"


def trailer(row):
    query = quote_plus(f"{row['title']} {row['year']} official trailer")
    return "https://www.youtube.com/results?search_query=" + query


def poster_html(url):
    return f'<img src="{html.escape(url)}">' if url else '<div class="noposter">🎬</div>'


def reason(index, base):
    a, b = df.loc[index], df.loc[base]
    for label, column in [("Director", "directors"), ("Cast", "actors"),
                          ("Theme", "keywords"), ("Genre", "genres")]:
        shared = [x for x in a[column] if x in b[column]]
        if shared:
            return f"{label}: {', '.join(shared[:2])}"
    return "Similar story"


def grid(indices, key, notes=None):
    posters = posters_for(indices)
    for start in range(0, len(indices), 6):
        for column, i in zip(st.columns(6), indices[start:start + 6]):
            row, movie_id = df.loc[i], int(df.at[i, "id"])
            note = html.escape(notes.get(i, "")) if notes else ""
            with column:
                st.markdown(f'<div class="card" title="{html.escape(row["overview"])}">'
                            f'{poster_html(posters[i])}<div class="info"><b>{html.escape(row["title"])}</b>'
                            f'<span class="gold">⭐ {row["vote_average"]}</span> · {row["year"]}<br>'
                            f'<span class="why">{note}</span></div></div>', unsafe_allow_html=True)
                st.button("Details", key=f"{key}d{i}", on_click=show, args=(i,))
                st.button("✓ Saved" if movie_id in st.session_state.mylist else "+ My List",
                          key=f"{key}s{i}", on_click=toggle, args=(movie_id,))


def home():
    mode = st.radio("Find movies", ["By title", "By description", "By actor", "Ask AI"],
                    key="mode", horizontal=True)
    {"By title": by_title, "By description": by_description, "By actor": actor_search, "Ask AI": ask_ai}[mode]()


def ask_ai():
    st.write("Ask in your own words. The AI answers using only movies from this dataset.")
    key = secret("GEMINI_API_KEY")
    if not key:
        st.info('Add GEMINI_API_KEY = "your key" to .streamlit/secrets.toml, then restart.')
        return
    with st.form("ask"):
        question = st.text_input("Your question", max_chars=300,
                                 placeholder="A light space movie I can watch with my family")
        sent = st.form_submit_button("Ask")
    if sent and question.strip():
        try:
            encoder, vectors = load_semantic()
            found = rag.retrieve(question, df, vectors, encoder)
            with st.spinner("Writing an answer..."):
                answer = rag.generate(rag.build_prompt(question, df, found), key)
            st.session_state.answer = (question, answer, found)
        except Exception as error:
            st.session_state.pop("answer", None)
            st.error(f"Could not answer: {error}")
    if "answer" in st.session_state:
        asked, answer, found = st.session_state.answer
        st.markdown(f"**You asked:** {asked}")
        st.markdown(answer)
        st.subheader("Movies the AI was given")
        grid(found, "ai")


def by_description():
    st.write("No title needed. Describe the kind of story you want.")
    query = st.text_input("Your description", key="query",
                          placeholder="a thief who steals secrets through dreams")
    st.caption("Also try: friends stuck in space trying to get home · a toy that comes to life")
    if not query.strip():
        return
    try:
        encoder, vectors = load_semantic()
    except Exception as error:  # package missing, or the model could not be downloaded
        st.error(f"Semantic search is not available: {error}")
        return
    scores = semantic_scores(query, vectors, encoder)
    found = top_matches(scores, set(), 12)
    grid(found, "search", {i: f"Meaning match {max(scores[i], 0):.0%}" for i in found})


def by_title():
    st.selectbox("Search for a movie", df.index, format_func=df["label"].get, key="movie")
    selected = st.session_state.movie
    row = df.loc[selected]
    esc = lambda items: html.escape(", ".join(items) or "N/A")
    st.markdown(f'<div class="hero">{poster_html(posters_for([selected])[selected])}<div>'
                f'<h1>{html.escape(row["title"])}</h1>'
                f'<p><span class="gold">⭐ {row["vote_average"]}/10</span> · {row["year"]} · {esc(row["genres"])}</p>'
                f'<p>{html.escape(row["overview"])}</p>'
                f'<p><b>Director:</b> {esc(row["directors"])}</p>'
                f'<p><b>Cast:</b> {esc(row["actors"][:6])}</p></div></div>', unsafe_allow_html=True)
    left, right, _ = st.columns([1, 1, 3])
    left.link_button("▶ Watch trailer", trailer(row))
    movie_id = int(row["id"])
    right.button("✓ Saved" if movie_id in st.session_state.mylist else "+ My List",
                 key="hero", on_click=toggle, args=(movie_id,))

    st.subheader("Recommended for you")
    scores = scores_for(matrix, selected)
    found = top_matches(scores, {selected}, 12)
    grid(found, "rec", {i: f"{scores[i]:.0%} similar · {reason(i, selected)}" for i in found})


def actor_search():
    counts = df["actors"].explode().value_counts()
    actor = st.selectbox("Search for an actor", sorted(counts[counts >= 3].index), index=None)
    if actor:
        found = df[df["actors"].apply(lambda people: actor in people)]
        st.caption(f"{len(found)} movies in this dataset, highest rated first (up to 18 shown)")
        grid(list(found.sort_values("vote_average", ascending=False).head(18).index), "actor")


def save_preferences():
    update_user("genres", st.session_state.favourites)


def for_you():
    st.subheader(f"Hello, {st.session_state.user.title()}")
    st.multiselect("Your favourite genres", all_genres, key="favourites", on_change=save_preferences)
    favourites = set(st.session_state.favourites)
    saved = list(df.index[df["id"].isin(st.session_state.mylist)])
    fan = df["genres"].apply(lambda genres: len(favourites & set(genres)))

    if saved:
        # similarity to everything this person saved, plus a small bonus for favourite genres
        scores = np.array([scores_for(matrix, i) for i in saved])
        overall = scores.mean(axis=0) + 0.03 * fan.to_numpy()
        found = top_matches(overall, set(saved), 12)
        notes = {i: "Because you saved " + df.at[saved[int(scores[:, i].argmax())], "title"] for i in found}
    else:
        popular = df[(fan > 0) & (df["vote_count"] >= 500)]
        found = list(popular.sort_values("vote_average", ascending=False).head(12).index)
        notes = {i: "You like " + ", ".join(sorted(favourites & set(df.at[i, "genres"]))[:2]) for i in found}

    st.subheader("Picked for you")
    if found:
        grid(found, "foryou", notes)
    else:
        st.info("Choose a genre above, or save movies with + My List.")

    st.subheader(f"My List ({len(saved)})")
    if saved:
        grid(saved, "list")
    else:
        st.caption("Save movies you love and your picks will get more personal.")


df, matrix = load_model()
all_genres = sorted(df["genres"].explode().dropna().unique())
if "user" not in st.session_state:
    login_page(all_genres)
    st.stop()
st.session_state.favourites = st.session_state.favourites  # keep it when changing pages
default = df.index[df["title"] == "The Dark Knight"]
st.session_state.setdefault("movie", int(default[0]) if len(default) else 0)
st.session_state.setdefault("page", "For You")
st.session_state.setdefault("query", "")
st.session_state.setdefault("mode", "By title")
st.session_state.mode = st.session_state.mode
st.session_state.query = st.session_state.query
st.session_state.movie = st.session_state.movie  # keep the choice when changing pages

st.markdown('<div class="brand">CINE<span>MATCH</span></div>', unsafe_allow_html=True)
pages = {"For You": for_you, "Home": home}
icons = {"Home": "🏠", "For You": "✨"}
st.radio("Page", list(pages), key="page", horizontal=True, label_visibility="collapsed",
         format_func=lambda page: f"{icons[page]} {page}")
st.button(f"Log out ({st.session_state.user})", on_click=logout)
pages[st.session_state.page]()
with st.expander("Credits"):
    st.caption("Movie data: TMDB. Posters: TMDB or Wikipedia. "
               "This product uses the TMDB API but is not endorsed or certified by TMDB.")
