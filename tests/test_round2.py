import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
import round2 as r

def test_hidden_cities_never_in_training():
    t = r.training(); p = pd.read_csv(r.P2 / "predictions.csv")
    assert not set(t.city) & set(r.FRESH_TEST) and set(p.city) == set(r.FRESH_TEST)
    assert not set(t.cell_id) & set(p.cell_id) and p.cell_id.is_unique and p.ai.between(0, 1).all()
    assert "lost_power" not in r.clues() and "lost_power" not in r.ALL
