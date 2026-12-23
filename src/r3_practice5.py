"""Practice, fifth pass. python src/r3_practice5.py tabpfn | net | forest"""
import sys, time
import numpy as np, pandas as pd
import r3_practice as r, r3_practice2 as q, r3_practice3 as z
OUT = r.OUT
def tab(X, y, st, Z, seed=0, per=250, n=2):
    from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
    P = []; g = np.random.default_rng(seed); S = np.unique(st)
    for b in range(n):                      # same number of squares from every storm, half of them out where possible
        i = np.concatenate([g.choice(k, min(per // 2, len(k)), replace=False) for s in S for k in (np.flatnonzero((st == s) & (y == 0)), np.flatnonzero((st == s) & (y == 1)))])
        c = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda", random_state=b, n_estimators=2).fit(X[i], y[i]); P.append(np.concatenate([c.predict_proba(Z[k:k+3000])[:, 1] for k in range(0, len(Z), 3000)]))
    return np.mean(P, 0)
def net(X, y, st, Z, seeds=5, epochs=12):
    """Small network that learns to rank squares inside each storm."""
    import torch
    d = "cuda"; X, Z = [torch.tensor(a, device=d) for a in (X * 2 - 1, Z * 2 - 1)]; y = torch.tensor(y, device=d); s = [torch.tensor(np.flatnonzero(st == k), device=d) for k in np.unique(st)]; s = [(i[y[i] == 1], i[y[i] == 0]) for i in s]; s = [a for a in s if len(a[0]) >= 20]; out = 0
    for k in range(seeds):
        torch.manual_seed(k); m = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(X.shape[1], 32), torch.nn.GELU(), torch.nn.Dropout(.4), torch.nn.Linear(32, 1)).to(d); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.3)
        for _ in range(epochs * 20):
            L = 0
            for p, n in s: L = L + torch.nn.functional.softplus(m(X[n[torch.randint(len(n), (256,), device=d)]]) - m(X[p[torch.randint(len(p), (256,), device=d)]])).mean()
            o.zero_grad(); (L / len(s)).backward(); o.step()
        m.eval(); out = out + m(Z).detach()[:, 0].cpu().numpy()
    return out / seeds
def forest(X, y, st, Z):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(300, min_samples_leaf=150, max_features=.3, max_samples=.3, bootstrap=True, n_jobs=8, random_state=0).fit(X, y, sample_weight=q.weights(st, y)).predict_proba(Z)[:, 1]
if __name__ == "__main__":
    t, R, _, al = q.prepare(False); v = r.valid(t); S = q.SETS(al); f = {"tabpfn": tab, "net": net, "forest": forest}[sys.argv[1]]
    for k in ("h+fx", "h+wx", "h+fx+line"):
        s = time.time(); p = z.go(t, R[S[k]], f); np.save(OUT + f"practice/p5_{sys.argv[1]}_{k}.npy", p); r.show(f"{sys.argv[1]} {k}", r.grade(v, p), f"{time.time()-s:.0f}s")
