import sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, pandas as pd, pytest
from config import HIDDEN3
P = R / "data/processed/round3"
def test_every_guess_is_for_a_hidden_storm_and_unique():
    o = pd.read_parquet(P / "final_predictions.parquet"); assert (o.storm >= "2025-10-01").all() and not o.duplicated(["cell_id", "storm"]).any() and o.notna().all().all() and set(HIDDEN3) <= set(o.city)
@pytest.mark.skipif(not (P / "table.parquet").exists(), reason="table not built")
def test_practice_never_sees_hidden():
    import r3_practice as r
    t = r.load(); assert (t.storm < "2025-10-01").all() and not set(t.city) & set(HIDDEN3)
    for a, b in r.folds(t): assert not set(t.city[a]) & set(t.city[b]) and t.storm[a].max() < t.storm[b].min()
def test_forecasts_were_made_before_the_storm():
    from r3_events import events
    if not (R / "data/raw/round3/hrrr").exists(): pytest.skip("no raw data")
    import os; os.chdir(R)
    for e in events().itertuples(): assert pd.Timestamp(str(np.load(R / f"data/raw/round3/hrrr/{e.storm}.npz")["run"]), tz="UTC") <= e.start
@pytest.mark.skipif(not (P / "all_shapes.parquet").exists(), reason="no shapes")
def test_past_outage_count_matches_a_fresh_count():
    """Recount one square's past outages by hand, using only outages that were over before the storm."""
    import geopandas as gpd; from r3_events import events
    import os; os.chdir(R)
    t = pd.read_parquet(P / "table.parquet", columns=["cell_id", "storm", "h_outages_yr"]); s = gpd.read_parquet(P / "all_shapes.parquet"); s = s[~s.cause.str.contains("scheduled|programad|planned", case=False, na=False)]
    g = gpd.read_parquet(P / "grid.parquet").set_index("cell_id"); e = next(x for x in events().itertuples() if x.storm == "2025-10-25"); T = e.start.timestamp()
    for c in t[t.cell_id.isin(g.index) & (t.storm == "2025-10-25")].cell_id.sample(5, random_state=1):
        h = s[s.intersects(g.geometry[c].representative_point())].groupby("id").t1.max(); want = (h < T).sum() / ((T - s.t0.min()) / 31557600)
        assert abs(t[(t.cell_id == c) & (t.storm == "2025-10-25")].h_outages_yr.iloc[0] - want) < .01
def test_new_cities_were_never_trained_on():
    from config import NEW_CITIES
    o = pd.read_parquet(R / "data/processed/round4/predictions.parquet"); assert set(o.city) == set(NEW_CITIES) and (o.storm >= "2025-10-01").all() and not o.duplicated(["cell_id", "storm"]).any()
    if (P / "table.parquet").exists(): assert not set(pd.read_parquet(P / "table.parquet", columns=["city"]).city) & set(NEW_CITIES)
def test_far_places_were_never_trained_on():
    from r5_download import AREAS
    o = pd.read_parquet(R / "data/processed/round5/predictions.parquet"); assert set(o.city) == {c for v in AREAS.values() for c in v} and (o.night >= "2025-10-01").all() and not o.duplicated(["cell_id", "night"]).any() and "lost_power" not in o
    if (P / "table.parquet").exists(): assert not set(pd.read_parquet(P / "table.parquet", columns=["city"]).city) & set(o.city)
def test_far_forecasts_were_made_before_the_storm():
    from r3_events import events
    if not (R / "data/raw/round5/hrrr").exists(): pytest.skip("no raw data")
    import os; os.chdir(R)
    for e in events().itertuples():
        if e.hidden: assert pd.Timestamp(str(np.load(R / f"data/raw/round5/hrrr/{e.storm}.npz")["run"]), tz="UTC") <= e.start
