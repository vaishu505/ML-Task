
from fastapi import FastAPI
from pydantic import BaseModel
import pickle

with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

app = FastAPI(title="Spam Detection API")

class MessageInput(BaseModel):
    message: str

@app.get("/")
def home():
    return {"message": "Spam Detection API is running"}

@app.post("/predict")
def predict(data: MessageInput):
    prediction = model.predict([data.message])
    return {
        "message": data.message,
        "prediction": prediction[0]
    }
