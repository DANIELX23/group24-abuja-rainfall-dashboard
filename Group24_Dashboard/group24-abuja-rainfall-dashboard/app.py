"""Abuja Rainfall Explorer - SEN 381, Group 24 (Predicting Rainfall in Abuja)."""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "Group24_Abuja_Rainfall_Cleaned.csv"), parse_dates=["DATE"])
df = df.rename(columns={"DATE": "date", "PRECTOTCORR": "rain", "T2M": "temp",
                        "RH2M": "humidity", "WS10M": "wind", "PS": "pressure"})
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

MONTH_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
Y0, Y1 = int(df.year.min()), int(df.year.max())
RAIN, HEAT, INK, MUTED, GRID = "#0891B2", "#B9741A", "#13293D", "#44586A", "#E1EAEF"


def longest_dry(values):
    run = best = 0
    for v in values:
        run = run + 1 if v < 1 else 0
        best = max(best, run)
    return best


def rainy_season(data):
    """Start: first wet day from 1 Mar that begins a 3-day total >= 20 mm and is not followed
    by 10+ dry days in a row within 30 days. End: last wet day up to 30 Nov whose 3-day
    total (that day and the two before) is >= 10 mm."""
    rows = []
    for y, g in data.groupby("year"):
        s = g.set_index("date").rain
        ahead = s[::-1].rolling(3).sum()[::-1]
        back = s.rolling(3).sum()
        start = next((d for d in s[f"{y}-03-01":f"{y}-08-31"].index
                      if s[d] >= 1 and ahead[d] >= 20
                      and longest_dry(s[d:d + pd.Timedelta(days=29)]) < 10), pd.NaT)
        e = s[f"{y}-09-01":f"{y}-11-30"]
        e = e[(e >= 1) & (back[e.index] >= 10)]
        end = e.index[-1] if len(e) else pd.NaT
        rows.append([y, start, end, (end - start).days, s.sum()])
    out = pd.DataFrame(rows, columns=["year", "start", "end", "length_days", "annual_rain_mm"])
    out["start_doy"] = out.start.dt.day_of_year
    out["end_doy"] = out.end.dt.day_of_year
    return out


season = rainy_season(df)
monthly_rain = df.groupby(["year", "month"]).rain.sum().unstack()
monthly_mean = monthly_rain.mean()
monthly_temp = df.groupby("month").temp.mean()
yearly_temp = df.groupby("year").temp.mean()


def doy_label(d):
    return (pd.Timestamp("2001-01-01") + pd.Timedelta(days=int(d) - 1)).strftime("%d %B")


top3 = monthly_mean.nlargest(3)
wet_month = monthly_mean.idxmax()
hot_month, cool_month = monthly_temp.idxmax(), monthly_temp.idxmin()
top30 = df.nlargest(30, "temp")
warm_year = yearly_temp.idxmax()
may_oct_share = monthly_mean.loc[5:10].sum() / monthly_mean.sum()
start_spread = int(season.start_doy.max() - season.start_doy.min())
end_spread = int(season.end_doy.max() - season.end_doy.min())
short, long_ = season.loc[season.length_days.idxmin()], season.loc[season.length_days.idxmax()]
dry, wet = season.loc[season.annual_rain_mm.idxmin()], season.loc[season.annual_rain_mm.idxmax()]
rain_slope = np.polyfit(season.year, season.annual_rain_mm, 1)[0]
temp_slope = np.polyfit(yearly_temp.index, yearly_temp.values, 1)[0]

FINDINGS = {
    "q1": (f"The rainy season typically starts around {doy_label(season.start_doy.median())} and ends "
           f"around {doy_label(season.end_doy.median())}, about {season.length_days.median():.0f} days. "
           f"Start dates moved across {start_spread} days between years but end dates only {end_spread}, "
           f"so season length ranges from {short.length_days:.0f} days ({short.year:.0f}) to "
           f"{long_.length_days:.0f} days ({long_.year:.0f})."),
    "q2": (f"{MONTH_FULL[wet_month - 1]} is the wettest month at {monthly_mean[wet_month]:.0f} mm, and "
           f"{', '.join(MONTH_FULL[m - 1] for m in sorted(top3.index))} bring {top3.sum() / monthly_mean.sum():.0%} "
           f"of yearly rain; May to October brings {may_oct_share:.0%}. Annual rain ranged from "
           f"{dry.annual_rain_mm:,.0f} mm ({dry.year:.0f}) to {wet.annual_rain_mm:,.0f} mm ({wet.year:.0f}), "
           f"averaging {season.annual_rain_mm.mean():,.0f} mm, with a weak straight-line change of "
           f"{rain_slope:+.1f} mm per year (not tested for significance)."),
    "q3": (f"{MONTH_FULL[hot_month - 1]} is the hottest month at {monthly_temp[hot_month]:.1f} °C on average and "
           f"{MONTH_FULL[cool_month - 1]} the coolest at {monthly_temp[cool_month]:.1f} °C. "
           f"{top30.month.isin([3, 4]).sum()} of the 30 hottest days fall in March or April. "
           f"{warm_year} was the warmest year at {yearly_temp[warm_year]:.1f} °C, against "
           f"{yearly_temp.iloc[0]:.1f} °C in {Y0} (straight-line change {temp_slope:+.2f} °C per year, "
           f"untested; linked to a warming drift, not proven cause)."),
}


def style(fig, title, xtitle=None, ytitle=None, legend=False, height=360):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK), x=0.01),
        template="simple_white", height=height, margin=dict(l=60, r=20, t=50, b=50),
        font=dict(family="Calibri, Segoe UI, Arial", size=14, color=MUTED),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=legend,
        legend=dict(orientation="h", y=-0.22, x=0), hovermode="x unified",
    )
    fig.update_xaxes(title=xtitle, showgrid=False, linecolor=GRID)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False)
    return fig


def kpi(number, label, color=INK):
    return html.Div([html.Div(number, className="num", style={"color": color}),
                     html.Div(label, className="lbl")], className="kpi")


def question_card(tag, title, question, finding, graphs):
    return html.Div([
        html.H2(f"{tag}  {title}"),
        html.Div(question, className="q"),
        html.Div([html.B("Finding: "), finding], className="finding"),
        *graphs,
    ], className="card")


def graph(gid):
    return dcc.Graph(id=gid, config={"displaylogo": False})



app = Dash(__name__, title="Abuja Rainfall Explorer")
server = app.server  

app.layout = html.Div([
    html.Div(html.Div([
        html.H1("Abuja Rainfall Explorer"),
        html.P(f"Group 24, SEN 381 Data Science Projects  |  NASA POWER daily data, {Y0} to {Y1} "
               f"({len(df):,} days)"),
    ], className="wrap"), className="header"),
    html.Div([
        html.Div([
            kpi(f"{season.length_days.median():.0f} days", f"typical rainy season "
                f"({doy_label(season.start_doy.median())[:6]} to {doy_label(season.end_doy.median())[:6]})", RAIN),
            kpi(f"{monthly_mean[wet_month]:.0f} mm", f"average rain in {MONTH_FULL[wet_month - 1]}, the wettest month", RAIN),
            kpi(f"{season.annual_rain_mm.mean():,.0f} mm", "average annual rainfall", RAIN),
            kpi(f"{monthly_temp[hot_month]:.1f} °C", f"average in {MONTH_FULL[hot_month - 1]}, the hottest month", HEAT),
        ], className="kpis"),
        html.Div([
            html.Div([
                html.Label("Years"),
                dcc.RangeSlider(Y0, Y1, 1, value=[Y0, Y1], id="years",
                                marks={y: str(y) for y in range(Y0, Y1 + 1, 4)},
                                tooltip={"placement": "bottom"}),
            ]),
            html.Div([
                html.Label("Months"),
                dcc.Dropdown(options=[{"label": m, "value": i + 1} for i, m in enumerate(MONTHS)],
                             value=list(range(1, 13)), multi=True, id="months"),
                html.Div("The year filter applies to every chart. The month filter applies to the "
                         "monthly, annual and temperature charts, not to the season dates.", className="note"),
            ]),
        ], className="filters"),

        question_card("Q1", "Rainy season timing", "When does the rainy season start and end each year?",
                      FINDINGS["q1"],
                      [html.Div([graph("season_dates"), graph("season_length")], className="row2")]),
        question_card("Q2", "Monthly and yearly rainfall", "What are the monthly and yearly rainfall trends?",
                      FINDINGS["q2"],
                      [html.Div([graph("monthly_rain"), graph("annual_rain")], className="row2"),
                       graph("rain_heatmap")]),
        question_card("Q3", "Hottest periods", "Which are the hottest periods?",
                      FINDINGS["q3"],
                      [html.Div([graph("monthly_temp"), graph("yearly_temp")], className="row2"),
                       graph("hottest_days")]),
        html.Div("Source: NASA POWER daily point data for Abuja (9.0765 N, 7.3986 E). Gridded estimates, "
                 "not rain-gauge readings. Findings describe when and where changes happen, not their cause.",
                 className="footer"),
    ], className="wrap"),
])


OUTPUTS = ["season_dates", "season_length", "monthly_rain", "annual_rain", "rain_heatmap",
           "monthly_temp", "yearly_temp", "hottest_days"]


@app.callback([Output(o, "figure") for o in OUTPUTS], Input("years", "value"), Input("months", "value"))
def update(years, months):
    y0, y1 = years
    months = sorted(months) if months else list(range(1, 13))
    mlabels = [MONTHS[m - 1] for m in months]
    sel = df[df.year.between(y0, y1) & df.month.isin(months)]
    sea = season[season.year.between(y0, y1)]
    period = f"{y0} to {y1}"


    tick_doy = [60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    tick_txt = ["1 Mar", "1 Apr", "1 May", "1 Jun", "1 Jul", "1 Aug", "1 Sep", "1 Oct", "1 Nov", "1 Dec"]
    f1 = go.Figure()
    for name, col, color, dcol in [("Start", "start_doy", RAIN, "start"), ("End", "end_doy", HEAT, "end")]:
        f1.add_scatter(x=sea.year, y=sea[col], name=name, mode="lines+markers", line=dict(color=color, width=2),
                       marker=dict(size=8), customdata=sea[dcol].dt.strftime("%d %b %Y"),
                       hovertemplate=name + ": %{customdata}<extra></extra>")
    style(f1, "Rainy season start and end by year", "Year", "Date", legend=True)
    f1.update_yaxes(tickvals=tick_doy, ticktext=tick_txt, range=[55, 345])

    f2 = go.Figure(go.Bar(x=sea.year, y=sea.length_days, marker=dict(color=RAIN, cornerradius=4),
                          hovertemplate="%{x}: %{y} days<extra></extra>"))
    style(f2, f"Rainy season length by year (dotted line: median {season.length_days.median():.0f} days)",
          "Year", "Days")
    f2.add_hline(y=season.length_days.median(), line=dict(color=MUTED, dash="dot", width=1.5))

    
    mr = monthly_rain.loc[y0:y1, months]
    f3 = go.Figure(go.Bar(x=mlabels, y=mr.mean().round(1), marker=dict(color=RAIN, cornerradius=4),
                          hovertemplate="%{x}: %{y} mm<extra></extra>"))
    style(f3, f"Average monthly rainfall, {period}", "Month", "Rainfall (mm)")
    f3.update_xaxes(categoryorder="array", categoryarray=mlabels)

    ann = mr.sum(axis=1)
    f4 = go.Figure()
    f4.add_scatter(x=ann.index, y=ann.round(1), name="Total rain", mode="lines+markers",
                   line=dict(color=RAIN, width=2), marker=dict(size=8),
                   hovertemplate="%{x}: %{y} mm<extra></extra>")
    f4.add_scatter(x=ann.index, y=[round(ann.mean(), 1)] * len(ann), name=f"Average ({ann.mean():,.0f} mm)",
                   mode="lines", line=dict(color=MUTED, dash="dot", width=1.5), hoverinfo="skip")
    which = "year" if len(months) == 12 else "selected months"
    style(f4, f"Total rainfall per {which}", "Year", "Rainfall (mm)", legend=True)

    f5 = go.Figure(go.Heatmap(z=mr.values, x=mlabels, y=mr.index, colorscale=[[0, "#EAF3F6"], [1, "#0B4F63"]],
                              colorbar=dict(title="mm"), xgap=2, ygap=2,
                              hovertemplate="%{y} %{x}: %{z:.0f} mm<extra></extra>"))
    style(f5, "Monthly rainfall by year", "Month", "Year", height=520)
    f5.update_yaxes(autorange="reversed", dtick=2, gridcolor="white")
    f5.update_xaxes(type="category")

  
    mt = sel.groupby("month").temp.mean().reindex(months)
    f6 = go.Figure(go.Bar(x=mlabels, y=mt.round(2), marker=dict(color=HEAT, cornerradius=4),
                          hovertemplate="%{x}: %{y} °C<extra></extra>"))
    style(f6, f"Average temperature by month, {period}", "Month", "Temperature (°C)")
    f6.update_xaxes(categoryorder="array", categoryarray=mlabels)
    if mt.notna().any():
        f6.update_yaxes(range=[max(0, np.floor(mt.min()) - 2), np.ceil(mt.max()) + 1])

    yt = sel.groupby("year").temp.mean()
    f7 = go.Figure(go.Scatter(x=yt.index, y=yt.round(2), mode="lines+markers", line=dict(color=HEAT, width=2.5),
                              marker=dict(size=8), hovertemplate="%{x}: %{y} °C<extra></extra>"))
    style(f7, f"Average temperature per year ({'all months' if len(months) == 12 else 'selected months'})",
          "Year", "Temperature (°C)")

    top = sel.nlargest(10, "temp")
    f8 = go.Figure(go.Table(
        header=dict(values=["Rank", "Date", "Temperature (°C)", "Humidity (%)", "Rain (mm)"],
                    fill_color=INK, font=dict(color="white", size=14), align="left"),
        cells=dict(values=[list(range(1, len(top) + 1)), top.date.dt.strftime("%d %b %Y"), top.temp.round(2),
                           top.humidity.round(1), top.rain.round(2)],
                   fill_color="#F4F8FA", font=dict(color=INK, size=14), align="left", height=28)))
    f8.update_layout(title=dict(text="Ten hottest days in the selection", font=dict(size=16, color=INK), x=0.01),
                     height=420, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="white")
    return f1, f2, f3, f4, f5, f6, f7, f8


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))
