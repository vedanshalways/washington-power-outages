"""Storm list from county-wide totals only (no locations). A storm = over 8,000 PSE customers out in the King County area; gaps under 24 h are joined."""
import pandas as pd
def events():
    s = pd.read_csv("data/processed/round3/outage_timeline.csv"); s["time"] = pd.to_datetime(s.t, unit="s", utc=True); s = s[s.kc_customers >= 8000]
    k = (s.time.diff() > pd.Timedelta("24h")).cumsum(); e = s.groupby(k).agg(first=("time", "min"), last=("time", "max"), peak=("kc_customers", "max")).reset_index(drop=True)
    e["start"] = e["first"] - pd.Timedelta("12h"); e["end"] = e["last"] + pd.Timedelta("6h")
    e["storm"] = e["first"].dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d"); e["hidden"] = e.storm >= "2025-10-01"
    return e
if __name__ == "__main__":
    e = events(); e.to_csv("data/processed/round3/storms.csv", index=False); print(e[["storm", "peak", "hidden"]].assign(hours=((e["last"]-e["first"]).dt.total_seconds()/3600).round()).to_string()); print(e.hidden.value_counts().to_dict())
