from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import difflib

# -------------------- APP INIT --------------------
app = FastAPI(title="Movie Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # frontend friendly
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------- LOAD DATA --------------------
movies_data = pd.read_csv("movies.csv")

required_columns = ["movie_name", "genre", "overview", "cast", "director"]
for col in required_columns:
    movies_data[col] = movies_data[col].fillna("")

# -------------------- FEATURE ENGINEERING --------------------
combined_features = (
    movies_data["movie_name"] + " " +
    movies_data["overview"] + " " +
    movies_data["cast"] + " " +
    movies_data["genre"] + " " +
    movies_data["director"]
)

vectorizer = TfidfVectorizer(stop_words="english")
feature_vectors = vectorizer.fit_transform(combined_features)
similarity = cosine_similarity(feature_vectors)

list_of_all_titles = movies_data["movie_name"].tolist()

# -------------------- REQUEST MODEL --------------------
class MovieRequest(BaseModel):
    movie: str

# -------------------- ROUTES --------------------
@app.get("/")
def root():
    return {"message": "Movie Recommendation API is running"}

@app.post("/recommendation")
def recommend(request: MovieRequest):
    movie_name = request.movie.strip()

    close_matches = difflib.get_close_matches(
        movie_name, list_of_all_titles, n=1, cutoff=0.6
    )

    if not close_matches:
        raise HTTPException(status_code=404, detail="Movie not found")

    close_match = close_matches[0]

    # use dataframe index (safer)
    movie_index = movies_data[movies_data["movie_name"] == close_match].index[0]

    similarity_scores = list(enumerate(similarity[movie_index]))
    sorted_similar_movies = sorted(
        similarity_scores, key=lambda x: x[1], reverse=True
    )

    recommendations = []
    for i, movie in sorted_similar_movies[1:11]:
        title = movies_data.iloc[i]["movie_name"]
        recommendations.append(title)

    return {
        "searched_movie": movie_name,
        "matched_movie": close_match,
        "recommendations": recommendations
    }
