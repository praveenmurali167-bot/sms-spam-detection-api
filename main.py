
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import joblib

class SpamClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3000, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.network(x)

model = SpamClassifier()
model.load_state_dict(torch.load(
    "sms_spam_classifier.pth",
    map_location="cpu",
    weights_only=True
))
model.eval()

vectorizer = joblib.load("sms_tfidf_vectorizer.pkl")

app = FastAPI(title="SMS Spam Detection API")

class SMSRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"message": "SMS Spam Detection API is running"}

@app.post("/predict")
def predict(request: SMSRequest):
    features = vectorizer.transform([request.message]).toarray()
    input_tensor = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        probability = torch.sigmoid(model(input_tensor)).item()

    prediction = "SPAM" if probability >= 0.5 else "NOT SPAM"

    return {
        "message": request.message,
        "prediction": prediction,
        "spam_probability": round(probability, 4)
    }
