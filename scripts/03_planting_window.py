import requests
from datetime import date, timedelta

def recommend_planting_window(lat: float, lon: float, month: int, irrigation: str, opt_temp: float = 27.0) -> dict:
    """
    Finds the best 5-day sowing window inside the given month.
    - Rainfed: looks for >= 20mm cumulative sowing rain without extreme heat.
    - Borewell: looks for optimal germination temp without heavy seed-washing downpours.
    """
    # Use last year's daily profile as climatology baseline (swap with /v1/forecast if within 16 days)
    ref_year = date.today().year - 1
    start = f"{ref_year}-{month:02d}-01"
    end_day = 28 if month == 2 else 30
    end = f"{ref_year}-{month:02d}-{end_day:02d}"

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "daily": ["temperature_2m_mean", "precipitation_sum"],
        "timezone": "Asia/Kolkata"
    }
    daily = requests.get(url, params=params, timeout=10).json()["daily"]
    temps = daily["temperature_2m_mean"]
    rains = daily["precipitation_sum"]

    best_score = -1e9
    best_start_day = 1

    # Evaluate every 5-day sliding window in the month
    for i in range(len(temps) - 4):
        w_rain = sum(r or 0.0 for r in rains[i:i+5])
        w_temp = sum(t or opt_temp for t in temps[i:i+5]) / 5.0
        max_day_rain = max(r or 0.0 for r in rains[i:i+5])

        temp_penalty = abs(w_temp - opt_temp) * 3.0

        if irrigation == "rainfed":
            # Ideal: 20-60mm cumulative rain for soil moisture, no >50mm flood day
            rain_score = 40.0 if 20 <= w_rain <= 60 else (w_rain if w_rain < 20 else 60 - (w_rain - 60) * 0.5)
            flood_penalty = 30.0 if max_day_rain > 50 else 0.0
            score = rain_score - temp_penalty - flood_penalty
        else:
            # Borewell: farmer controls water, so avoid heavy rain that washes out seeds
            rain_penalty = 25.0 if max_day_rain > 25 else 0.0
            score = 50.0 - temp_penalty - rain_penalty

        if score > best_score:
            best_score = score
            best_start_day = i + 1

    end_window = best_start_day + 4
    week_label = "First week" if best_start_day <= 7 else ("Second week" if best_start_day <= 14 else ("Third week" if best_start_day <= 21 else "Fourth week"))
    return {
        "recommended_dates": f"{best_start_day}–{end_window}",
        "week_label": week_label,
        "reason": "Optimal soil moisture & germination temperature" if irrigation == "rainfed" else "Dry seedbed window with ideal germination temperature"
    }