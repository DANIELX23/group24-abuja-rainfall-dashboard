# Abuja Rainfall Explorer (SEN 381, Group 24)

Interactive Plotly Dash dashboard for the project "Predicting Rainfall in Abuja".
Data: NASA POWER daily point data for Abuja (9.0765 N, 7.3986 E), 2001 to 2025
(9,131 days; rainfall, temperature, humidity, wind, pressure).

Each card answers one research question and shows the finding next to its chart:

1. When does the rainy season start and end each year?
2. What are the monthly and yearly rainfall trends?
3. Which are the hottest periods?

Filters: year range and months. The findings in the shaded boxes are computed
from the full 2001 to 2025 record; the charts redraw for the filters you choose.

## Run on your computer

    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python app.py                   (then open http://127.0.0.1:8050)

## Deploy on Render

Web Service, Python 3, Build command `pip install -r requirements.txt`,
Start command `gunicorn app:server`, Free instance. Or use New > Blueprint,
which reads `render.yaml`.

## Files

- `app.py` the dashboard
- `Group24_Abuja_Rainfall_Cleaned.csv` the cleaned data
- `requirements.txt`, `render.yaml` deployment settings
