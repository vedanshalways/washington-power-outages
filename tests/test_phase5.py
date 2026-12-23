import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CITIES, PROC
from phase5_train import load, X

@pytest.mark.parametrize("city", CITIES)
def test_hidden_city_stays_hidden(city):
    tr, te = load(city)
    assert city not in set(tr.city) and set(te.city) == {city}
    assert not set(tr.cell_id) & set(te.cell_id) and "lost_power" not in te
    assert not [c for c in X if "out" in c or "lost" in c]

def test_every_usable_square_has_one_guess():
    p = pd.concat([pd.read_csv(PROC / f"predictions_{c}.csv") for c in CITIES]); f = pd.read_parquet(PROC / "features.parquet")
    assert p.cell_id.is_unique and set(p.cell_id) == set(f[f.usable].cell_id) and p.risk.between(0, 1).all()
