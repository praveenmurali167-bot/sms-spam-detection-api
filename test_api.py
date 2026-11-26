
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_spam_prediction():
    response = client.post(
        "/predict",
        json={"message": "Congratulations! You won a free prize"}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] == "SPAM"

def test_normal_prediction():
    response = client.post(
        "/predict",
        json={"message": "Hello, see you tomorrow"}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in ["SPAM", "NOT SPAM"]

def test_missing_message():
    response = client.post("/predict", json={})
    assert response.status_code == 422
