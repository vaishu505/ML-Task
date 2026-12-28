
from fastapi import FastAPI
from pydantic import BaseModel
import pickle

# Load the trained ML model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

# Create FastAPI application
app = FastAPI(title="Spam Detection API")

# Input schema
class MessageInput(BaseModel):
    message: str

# Home route
@app.get("/")
def home():
    return {"message": "Spam Detection API is running"}

# Prediction route
@app.post("/predict")
def predict(data: MessageInput):

    prediction = model.predict([data.message])

    return {
        "message": data.message,
        "prediction": prediction[0]
    }
