from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def test_health_and_security_headers():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["villages_db_present"] is True
    assert body["trained_crops"] > 0

    # Verify security headers are attached
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in resp.headers["content-security-policy"]


def test_root_serves_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "KrishiAI" in resp.text


def test_list_crops():
    resp = client.get("/api/crops")
    assert resp.status_code == 200
    crops = resp.json()
    assert len(crops) >= 50
    assert all("apy_crop" in c and "display_name" in c for c in crops)


def test_villages_autocomplete_and_fts_injection_safety():
    resp = client.get("/api/villages", params={"q": "chelur", "limit": 5})
    assert resp.status_code == 200
    rows = resp.json()
    assert isinstance(rows, list)
    assert len(rows) <= 5
    if rows:
        assert {"village", "district", "state", "lat", "lon", "soil_type", "avg_ph", "label"} <= set(rows[0])

    # Malformed FTS5 operators must not trigger a 500 Internal Server Error
    for malicious_q in ['""', 'test*"()^:', 'AND OR NOT *', '---']:
        r = client.get("/api/villages", params={"q": malicious_q})
        assert r.status_code == 200
        assert isinstance(r.json(), list)


def test_villages_query_validation_bounds():
    assert client.get("/api/villages", params={"q": "a"}).status_code == 422
    assert client.get("/api/villages", params={"q": "chelur", "limit": 100}).status_code == 422
    assert client.get("/api/villages", params={"q": "chelur", "limit": 0}).status_code == 422


def test_predict_endpoint_offline(monkeypatch):
    mock_weather = {
        "avg_temp_c": 26.5,
        "season_rainfall_mm": 540.0,
        "season_et0_mm": 470.0,
        "month_daily_temps": [26.5] * 28,
        "month_daily_rains": [8.0] * 28,
        "forecast_dates": None,
        "is_live_forecast": False,
        "source": "Mocked Test Weather",
    }
    monkeypatch.setattr(main, "fetch_weather_profile", lambda lat, lon, month: mock_weather)
    monkeypatch.setattr(main, "get_live_district_price", lambda state, district, commodity: None)

    payload = {
        "village": "Cheluru",
        "district": "Chikkaballapura",
        "state": "Karnataka",
        "lat": 13.43,
        "lon": 77.94,
        "soil_type": "Red Loamy",
        "avg_ph": 6.6,
        "acres": 2.0,
        "irrigation": "borewell",
        "planting_month": 6,
        "previous_crop": "groundnut",
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["location"]["district"] == "Chikkaballapura"
    assert data["weather"]["source"] == "Mocked Test Weather"
    assert len(data["recommendations"]) > 0

    first = data["recommendations"][0]
    assert "regional_status" in first
    assert "suitability_score" in first
    assert "expected_net_profit_inr" in first


def test_predict_validation_bounds():
    base = {
        "village": "Cheluru",
        "district": "Chikkaballapura",
        "state": "Karnataka",
        "lat": 13.43,
        "lon": 77.94,
        "acres": 2.0,
        "irrigation": "rainfed",
        "planting_month": 6,
    }

    bad_lat = {**base, "lat": 120.0}
    assert client.post("/api/predict", json=bad_lat).status_code == 422

    bad_ph = {**base, "avg_ph": 18.0}
    assert client.post("/api/predict", json=bad_ph).status_code == 422

    bad_acres = {**base, "acres": -5.0}
    assert client.post("/api/predict", json=bad_acres).status_code == 422

    bad_irr = {**base, "irrigation": "canal"}
    assert client.post("/api/predict", json=bad_irr).status_code == 422
