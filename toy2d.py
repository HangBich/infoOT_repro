"""Reproduce Fig. 1 and Fig. 3 (2D point clouds) with quantitative metrics.
Usage: python toy2d.py <out_dir>
"""
import sys, json
import numpy as np, ot
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances
from infoot import FusedInfoOT, compute_kernel, ratio, projection

out = sys.argv[1]
rng = np.random.default_rng(0)

def two_clusters(n1, n2, c1, c2, s=0.35):
    a = rng.normal(c1, s, (n1, 2)); b = rng.normal(c2, s, (n2, 2))
    return np.vstack([a, b]), np.r_[np.zeros(n1, int), np.ones(n2, int)]

def rot(X, deg):
    t = np.deg2rad(deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return X @ R.T

def cond_proj_new(ot_, Xnew, h):
    """Conditional projection for unseen points (the repo's project() has a bug for new X).
    Kernel scale is taken from the training distances, as in compute_kernel."""
    std_s = np.sqrt((ot_.Cs ** 2).mean() / 2); std_t = np.sqrt((ot_.Ct ** 2).mean() / 2)
    Ks = np.exp(-(pairwise_distances(Xnew, ot_.Xs) / (h * std_s)) ** 2 / 2)
    Kt = np.exp(-(ot_.Ct / (h * std_t)) ** 2 / 2)
    f_x = Ks.sum(1) / Ks.shape[1]; f_y = Kt.sum(1) / Kt.shape[1]
    f_xy = Ks @ ot_.P @ Kt.T
    W = f_xy / np.outer(f_x, f_y)
    return projection(W, ot_.Xt)

def nearest_cluster(Z, centers):
    return np.argmin(pairwise_distances(Z, centers), 1)

def coherence(P, ys, yt):
    """share of each source cluster's mass sent to its majority target cluster (1 = cluster kept intact)"""
    sc = []
    for c in np.unique(ys):
        m = np.array([P[ys == c][:, yt == k].sum() for k in np.unique(yt)])
        sc.append(m.max() / m.sum())
    return float(np.mean(sc))

res = {}
# ---------------- Fig. 1: rotated target + 2 outliers ----------------
Xs, ys = two_clusters(40, 40, [-2, 0], [2, 0])
Xt0, yt0 = two_clusters(40, 40, [-2, 0], [2, 0])
Xt0 = rot(Xt0, 90) + np.array([0.3, 0.0])
centers_t = np.array([Xt0[yt0 == k].mean(0) for k in (0, 1)])
outl = np.array([[4.5, -3.0], [4.2, -3.4]])
Xt = np.vstack([Xt0, outl]); yt = np.r_[yt0, [2, 2]]
truth = ys  # source cluster k should land on target cluster k (rotation preserves order)

p, q = ot.unif(len(Xs)), ot.unif(len(Xt))
C = pairwise_distances(Xs, Xt)
P_emd = ot.emd(p, q, C)
P_sink = ot.sinkhorn(p, q, C, reg=0.1)
fi = FusedInfoOT(Xs, Xt, h=0.5, lam=100., reg=1.0); fi.solve(verbose=False)

Xnew, ynew = two_clusters(15, 15, [-2, 0], [2, 0])
r = {}
for name, P in [('OT (EMD)', P_emd), ('Sinkhorn', P_sink), ('F-InfoOT', fi.P)]:
    r[name] = dict(coherence=coherence(P, ys, yt),
                   mass_to_outliers=float(P[:, -2:].sum()))
proj_b = fi.project(Xs, 'barycentric')
proj_c = fi.project(Xs, 'conditional', h=0.1)
proj_new = cond_proj_new(fi, Xnew, 0.1)
def proj_metrics(Z, y):
    d_out = pairwise_distances(Z, outl).min(1)
    return dict(acc=float((nearest_cluster(Z, centers_t) == y).mean()),
                n_pulled_to_outliers=int((d_out < pairwise_distances(Z, centers_t).min(1)).sum()))
r['proj barycentric'] = proj_metrics(proj_b, truth)
r['proj conditional (h=0.1)'] = proj_metrics(proj_c, truth)
r['proj conditional, NEW points'] = proj_metrics(proj_new, ynew)
res['fig1'] = r

fig, ax = plt.subplots(1, 4, figsize=(16, 4))
def base(a, title):
    a.scatter(*Xs.T, c='tab:blue', s=12, label='Source'); a.scatter(*Xt.T, c='tab:red', marker='x', s=16, label='Target')
    a.set_title(title); a.set_xticks([]); a.set_yticks([])
for a, P, t in [(ax[0], P_emd, 'OT'), (ax[1], fi.P, 'F-InfoOT')]:
    base(a, t)
    for i in range(len(Xs)):
        j = P[i].argmax(); a.plot([Xs[i, 0], Xt[j, 0]], [Xs[i, 1], Xt[j, 1]], c='grey', lw=0.4)
base(ax[2], 'F-InfoOT + barycentric'); ax[2].scatter(*proj_b.T, c='tab:green', s=14, label='Proj source')
base(ax[3], 'F-InfoOT + conditional'); ax[3].scatter(*proj_c.T, c='tab:green', s=14, label='Proj source')
ax[3].scatter(*Xnew.T, c='purple', s=12, marker='^', label='New source'); ax[3].scatter(*proj_new.T, c='gold', s=16, marker='^', label='Proj new')
for a in ax: a.legend(fontsize=7, loc='upper left')
plt.tight_layout(); plt.savefig(f'{out}/fig1_repro.png', dpi=130)

# ---------------- Fig. 3: class imbalance ----------------
Xs, ys = two_clusters(30, 30, [0, 1.5], [0, -1.5], s=0.25)
Xt, yt = two_clusters(40, 20, [4, 1.5], [4, -1.5], s=0.25)
centers_t = np.array([Xt[yt == k].mean(0) for k in (0, 1)])
fi = FusedInfoOT(Xs, Xt, h=0.5, lam=100., reg=1.0); fi.solve(verbose=False)
r = {'coherence F-InfoOT plan': coherence(fi.P, ys, yt)}
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
for a, h in zip(ax, [None, 0.1, 0.3, 0.5]):
    Z = fi.project(Xs, 'barycentric') if h is None else fi.project(Xs, 'conditional', h=h)
    acc = float((nearest_cluster(Z, centers_t) == ys).mean())
    key = 'barycentric (h->0)' if h is None else f'conditional h={h}'
    r[key] = dict(acc=acc)
    a.scatter(*Xs.T, c='tab:blue', s=10); a.scatter(*Xt.T, c='tab:red', marker='x', s=14)
    a.scatter(*Z.T, c='tab:green', s=12)
    for i in range(len(Xs)): a.plot([Xs[i, 0], Z[i, 0]], [Xs[i, 1], Z[i, 1]], c='grey', lw=0.3, ls='--')
    a.set_title(f'{key}  acc={acc:.2f}'); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(f'{out}/fig3_repro.png', dpi=130)
res['fig3'] = r
json.dump(res, open(f'{out}/toy2d.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
