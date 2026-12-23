"""Reproduce Table 3 (single-cell alignment): SCOT (GW) vs InfoOT on scGEM and SNARE-seq.
Preprocessing, graph distances and metrics follow SCOT (Demetci et al. 2020) exactly.
Usage: python singlecell.py <SCOT_repo_dir> <out_json>
"""
import sys, json, time
import numpy as np, ot
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from sklearn.neighbors import kneighbors_graph, KNeighborsClassifier
from sklearn.preprocessing import normalize
from infoot import compute_kernel, migrad

root, out = sys.argv[1], sys.argv[2]

def graph_dist(X, k):
    G = kneighbors_graph(X, k, mode='connectivity', metric='correlation', include_self=True)
    D = dijkstra(csr_matrix(G), directed=False)
    m = np.nanmax(D[D != np.inf]); D[D > m] = m
    return D / D.max()

def foscttm(a, b):
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    n = len(a)
    f1 = (d < np.diag(d)[:, None]).sum(1) / (n - 1)   # rows: a -> b
    f2 = (d < np.diag(d)[None, :]).sum(0) / (n - 1)   # cols: b -> a
    return float(((f1 + f2) / 2).mean())

def transfer_acc(d1, d2, t1, t2, k=5):
    knn = KNeighborsClassifier(n_neighbors=k).fit(d2, t2)
    return float((knn.predict(d1) == t1).mean())

def bary(P, Y):
    return P @ Y / P.sum(1, keepdims=True)

def infoot(Cx, Cy, h, reg, iters=100):
    Kx, Ky = compute_kernel(Cx, Cy, h)
    p, q = ot.unif(len(Cx)), ot.unif(len(Cy))
    P = np.outer(p, q)
    for _ in range(iters):
        P = ot.bregman.sinkhorn(p, q, migrad(P, Kx, Ky), reg=reg)
    return P

def evaluate(P, X, Y, tX, tY):
    if not np.isfinite(P).all() or P.sum() < 0.95:
        return None
    Xa = bary(P, Y)
    return dict(foscttm=foscttm(Xa, Y), acc=100 * transfer_acc(Xa, Y, tX, tY))

D = f'{root}/data'
sets = {
    'scGEM': dict(X=np.genfromtxt(f'{D}/scGEM/scGEM_expression.csv', delimiter=','),
                  Y=np.genfromtxt(f'{D}/scGEM/scGEM_methylation.csv', delimiter=','),
                  tX=np.loadtxt(f'{D}/scGEM/scGEM_typeExpression.txt'),
                  tY=np.loadtxt(f'{D}/scGEM/scGEM_typeMethylation.txt'),
                  k=35, e=5e-3),
    'SNAREseq': dict(X=np.load(f'{D}/SNARE/SNAREseq_atac_feat.npy'),
                     Y=np.load(f'{D}/SNARE/SNAREseq_rna_feat.npy'),
                     tX=np.loadtxt(f'{D}/SNARE/SNAREseq_atac_types.txt'),
                     tY=np.loadtxt(f'{D}/SNARE/SNAREseq_rna_types.txt'),
                     k=110, e=1e-3),
}
res = {}
for name, s in sets.items():
    X, Y = normalize(s['X']), normalize(s['Y'])
    Cx, Cy = graph_dist(X, s['k']), graph_dist(Y, s['k'])
    r = {}
    t = time.time()
    P = ot.gromov.entropic_gromov_wasserstein(Cx, Cy, ot.unif(len(X)), ot.unif(len(Y)),
                                              'square_loss', epsilon=s['e'])
    r['SCOT'] = evaluate(P, X, Y, s['tX'], s['tY']); print(name, 'SCOT', r['SCOT'], f'{time.time()-t:.0f}s', flush=True)
    for reg in [0.05, 0.02, 0.01]:
        for h in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            t = time.time()
            with np.errstate(all='ignore'):
                P = infoot(Cx, Cy, h, reg)
            r[f'InfoOT h={h} reg={reg}'] = evaluate(P, X, Y, s['tX'], s['tY'])
            print(name, h, reg, r[f'InfoOT h={h} reg={reg}'], f'{time.time()-t:.0f}s', flush=True)
    res[name] = r
json.dump(res, open(out, 'w'), indent=1)
