"""City borders -> squares clipped to each city. One row per square per city."""
import json
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from arcgis import query
from config import *

def borders():
    f = RAW / "city_borders.geojson"
    if not f.exists():
        names = ",".join(f"'{c}'" for c in CITIES)
        d = query(BORDERS_URL, where=f"CITYNAME IN ({names})", outFields="CITYNAME", outSR=4326, f="geojson")
        f.write_text(json.dumps(d))
    g = gpd.read_file(f).to_crs(CRS)
    g["geometry"] = g.make_valid()
    g = g.dissolve("CITYNAME").reset_index().rename(columns={"CITYNAME": "city"})
    assert set(g.city) == set(CITIES)
    return g[["city", "geometry"]]

def build():
    b = borders()
    x0, y0, x1, y1 = b.total_bounds // CELL_M
    cells = [(int(i), int(j)) for i in np.arange(x0, x1 + 1) for j in np.arange(y0, y1 + 1)]
    sq = gpd.GeoDataFrame({"col": [c[0] for c in cells], "row": [c[1] for c in cells]},
        geometry=[box(i*CELL_M, j*CELL_M, (i+1)*CELL_M, (j+1)*CELL_M) for i, j in cells], crs=CRS)
    g = gpd.overlay(sq, b, how="intersection", keep_geom_type=True)
    g["area_km2"] = g.area / 1e6
    g["cell_id"] = g.city + "_" + g.col.astype(str) + "_" + g.row.astype(str)
    assert g.cell_id.is_unique
    assert np.isclose(g.area.sum(), b.area.sum(), rtol=1e-6)
    g.to_parquet(PROC / "grid.parquet")
    return g

if __name__ == "__main__":
    g = build()
    print(g.groupby("city").agg(squares=("cell_id", "size"), km2=("area_km2", "sum")).round(1))
