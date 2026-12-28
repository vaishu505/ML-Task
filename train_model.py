
import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Sample email dataset
data = {
    "message": [
        "Congratulations you won a free lottery",
        "Claim your free prize now",
        "You have won 100000 dollars",
        "Click here to claim your reward",
        "Win a free iPhone today",
        "Urgent! You have won a cash prize",
        "Get free money immediately",
        "Limited offer buy now",
        "Congratulations you are selected",
        "Claim your lottery ticket",
        "Are we meeting tomorrow?",
        "Please send me the project report",
        "Can you call me when you are free?",
        "Your meeting is scheduled for Monday",
        "Please find the attached document",
        "Let's have lunch today",
        "I will reach office by 10 AM",
        "Thank you for your help",
        "Please complete your assignment",
        "Happy birthday have a great day",
        "Can you share the notes?",
        "The team meeting starts at 3 PM",
        "Please review my presentation",
        "Your order has been delivered",
        "See you at the office tomorrow",
        "Please check your email",
        "The class is cancelled today",
        "I have shared the project files",
        "Let's discuss the assignment",
        "Have a wonderful weekend"
    ],
    "label": [
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "ham", "ham", "ham", "ham", "ham",
        "ham", "ham", "ham", "ham", "ham",
        "ham", "ham", "ham", "ham", "ham",
        "ham", "ham", "ham", "ham", "ham"
    ]
}

df = pd.DataFrame(data)

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(df["message"], df["label"])

# Save model
with open("spam_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Spam detection model trained successfully!")
