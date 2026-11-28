import pytest
from fastapi.testclient import TestClient

from app import main

GOOD = {"worker_exp_yr": 10, "rain_mm_week": 100, "slope_deg": 15, "temp_c": 25.0,
        "bush_age_yr": 40, "hours_worked": 7.0, "flush": "second", "section": "River Side"}


@pytest.fixture()
def client(tiny_model, monkeypatch):
    monkeypatch.setattr(main, "MODEL", tiny_model)
    return TestClient(main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert isinstance(r.json()["prediction"], float)


def test_predict_accepts_messy_flush(client):
    assert client.post("/predict", json={**GOOD, "flush": " FIRST"}).status_code == 200


def test_temp_above_55_rejected(client):
    assert client.post("/predict", json={**GOOD, "temp_c": 55.1}).status_code == 422


def test_hours_below_2_rejected(client):
    assert client.post("/predict", json={**GOOD, "hours_worked": 1.9}).status_code == 422


def test_missing_field_and_bad_section_rejected(client):
    bad = dict(GOOD); bad.pop("slope_deg")
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json={**GOOD, "section": "Moon"}).status_code == 422
