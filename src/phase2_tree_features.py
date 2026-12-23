"""Tree points -> one row of tree clues per square."""
import json
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from config import *
from phase2_grid import borders

def load_trees():
    files = sorted((RAW / "trees").glob("layer*.parquet"))
    t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    want = sum(len(json.loads(f.read_text())) for f in (RAW / "trees").glob("ids_layer*.json"))
    assert len(t) == want, f"download incomplete: {len(t)} of {want}"
    assert not t.duplicated(["layer", "OBJECTID"]).any()
    t["city"] = None
    for r in borders().itertuples():
        shapely.prepare(r.geometry)
        t.loc[shapely.contains_xy(r.geometry, t.x.values, t.y.values), "city"] = r.city
    t = t[t.city.notna()].copy()
    t["cell_id"] = (t.city + "_" + (t.x // CELL_M).astype(int).astype(str)
                    + "_" + (t.y // CELL_M).astype(int).astype(str))
    t["conifer"] = (t.Intensity >= 120) & (t.Intensity < 200)   # estimate, not a field check
    return t

def build():
    t = load_trees()
    f = t.groupby("cell_id").agg(trees=("Height", "size"), trees_50ft=("Height", lambda h: (h >= 50).sum()),
        trees_100ft=("Height", lambda h: (h >= 100).sum()), conifer_share=("conifer", "mean"),
        height_mean_ft=("Height", "mean"), ndvi_mean=("NDVI", "mean"))
    g = gpd.read_parquet(PROC / "grid.parquet")
    lost = set(f.index) - set(g.cell_id)
    assert not lost, f"trees in unknown squares: {len(lost)}"
    g = g.merge(f, on="cell_id", how="left")
    n = ["trees", "trees_50ft", "trees_100ft"]
    g[n] = g[n].fillna(0).astype(int)       # no trees really is 0; averages stay blank
    g["trees_100ft_per_km2"] = g.trees_100ft / g.area_km2
    g.to_parquet(PROC / "tree_features.parquet")
    s = t.groupby("city").agg(trees=("Height", "size"), conifer=("conifer", "sum"),
        tall100=("Height", lambda h: (h >= 100).sum()))
    s.to_csv(PROC / "tree_city_totals.csv")
    print(t[["Height", "Intensity", "NDVI"]].describe().round(2)); print(t[["Height", "Intensity", "NDVI"]].isna().sum())
    return s

if __name__ == "__main__":
    print(build())
