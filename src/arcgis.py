import time
import requests

def query(url, tries=5, **params):
    """POST a query. Raises on failure: never returns partial or made-up data."""
    for n in range(tries):
        try:
            r = requests.post(f"{url}/query", data={"f": "json", **params}, timeout=90)
            r.raise_for_status()
            out = r.json()
            if "error" not in out:
                return out
            err = out["error"]
        except (requests.RequestException, ValueError) as e:
            err = e
        time.sleep(3 * 2 ** n)
    raise RuntimeError(f"{url}: {err}")
