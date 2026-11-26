
# SMS Spam Detection API

## Project Overview
A real-time SMS Spam Detection REST API built using PyTorch, Scikit-learn and FastAPI.

## Architecture
SMS Message → TF-IDF Vectorizer → PyTorch Model → Prediction

## Technologies
- Python
- PyTorch
- Scikit-learn
- FastAPI
- Docker
- Pytest

## API Endpoints

### GET /
Checks whether the API is running.

### POST /predict
Accepts an SMS message and returns its prediction.

Example request:

{
  "message": "Congratulations! You won a free prize."
}

Example response:

{
  "message": "Congratulations! You won a free prize.",
  "prediction": "SPAM",
  "spam_probability": 0.999
}

## Run Locally

Install dependencies:

pip install -r requirements.txt

Start API:

uvicorn main:app --reload

Open API documentation:

http://127.0.0.1:8000/docs

## Run Using Docker

docker build -t sms-spam-api .

docker run -p 8000:8000 sms-spam-api

## Model Details
- Input features: 3000
- Hidden layers: 256 and 128 neurons
- Output: Spam probability

## Testing
Automated tests cover spam prediction, normal SMS prediction and invalid requests.
