from fastapi import FastAPI, File, UploadFile
import shutil
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from model import extract_features

app = FastAPI()

UPLOAD_FOLDER = "uploads"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# In-memory database
database_vectors = []
database_files = []

@app.get("/")
def home():
    return {"message": "AI Logo Search Backend Running 🚀"}

@app.post("/upload/")
async def upload(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract features
    features = extract_features(file_path)

    if len(database_vectors) == 0:
        database_vectors.append(features)
        database_files.append(file.filename)
        return {"message": "First logo stored in database."}

    similarities = cosine_similarity([features], database_vectors)[0]

    # Get best match
    best_match_index = np.argmax(similarities)
    best_match_file = database_files[best_match_index]
    score = float(similarities[best_match_index])

    # Store new logo
    database_vectors.append(features)
    database_files.append(file.filename)

    return {
        "best_match": best_match_file,
        "similarity_score": score
    }
