"""Reproduce Office-Caltech rows of Table 1 (domain adaptation) and Table 2 (retrieval) with the
authors' FusedInfoOT. Needs decaf6/{amazon,caltech,dslr,webcam}_decaf.mat (keys 'feas', 'labels').
Usage: python office.py <decaf_dir> <n_trials> <out_json>
"""
import sys, json, itertools
import numpy as np, scipy.io, ot
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier
from infoot import compute_kernel, migrad, ratio, projection

d, n_trials, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
names = {'C': 'caltech', 'D': 'dslr', 'W': 'webcam', 'A': 'amazon'}
data = {}
for k, v in names.items():
    m = scipy.io.loadmat(f'{d}/{v}_decaf.mat'); data[k] = (m['feas'].astype(float), m['labels'].reshape(-1))

def acc1nn(Z, ys, Xte, yte):
    return 100 * float((KNeighborsClassifier(1).fit(Z, ys).predict(Xte) == yte).mean())

def ccd(X, y, delta=5000.):
    return pairwise_distances(X) + delta * (y[:, None] != y[None, :])

def solve(Xs, Xt, Cs, h, reg, lam=100., iters=50):
    C = pairwise_distances(Xs, Xt)
    Ks, Kt = compute_kernel(Cs, pairwise_distances(Xt), h)
    p, q = ot.unif(len(Xs)), ot.unif(len(Xt)); P = np.outer(p, q)
    for _ in range(iters):
        P = ot.sinkhorn(p, q, C + lam * migrad(P, Ks, Kt), reg=reg)
    return P, Ks, Kt, C

def topk(score, yq, yt):
    idx = np.argsort(-score, 1)
    return [100 * float(np.mean([(yt[idx[i, :k]] == yq[i]).mean() for i in range(len(yq))])) for k in (1, 5, 15)]

res = {'DA': {}, 'retrieval': {}}
for s, t in itertools.permutations('CDWA', 2):
    da = {k: [] for k in ['Sinkhorn', 'F-InfoOT', 'F-InfoOT*', 'Sinkhorn+cond']}
    rt = {k: [] for k in ['L2-NN', 'Sink+NN', 'F-InfoOT']}
    for r in range(n_trials):
        rng = np.random.default_rng(r)
        Xs, ys = data[s]; Xt_all, yt_all = data[t]
        # ---- domain adaptation: target split 90/10, as in domain_adapt.py ----
        i = rng.permutation(len(Xt_all)); cut = int(len(i) * 0.9)
        Xt, Xte, yte = Xt_all[i[:cut]], Xt_all[i[cut:]], yt_all[i[cut:]]
        P, Ks, Kt, C = solve(Xs, Xt, ccd(Xs, ys), h=0.5, reg=1.)
        Psk = ot.sinkhorn(ot.unif(len(Xs)), ot.unif(len(Xt)), C, reg=1.)
        da['Sinkhorn'].append(acc1nn(projection(Psk, Xt), ys, Xte, yte))
        da['F-InfoOT'].append(acc1nn(projection(P, Xt), ys, Xte, yte))
        da['F-InfoOT*'].append(acc1nn(projection(ratio(P, Ks, Kt), Xt), ys, Xte, yte))
        da['Sinkhorn+cond'].append(acc1nn(projection(ratio(Psk, Ks, Kt), Xt), ys, Xte, yte))
        # ---- retrieval: source split 90/10, unsupervised, reg=5 as in retrieval.py ----
        j = rng.permutation(len(Xs)); cut = int(len(j) * 0.9)
        Xtr, Xq, yq = Xs[j[:cut]], Xs[j[cut:]], ys[j[cut:]]
        P, Ks, Kt, C = solve(Xtr, Xt_all, pairwise_distances(Xtr), h=0.5, reg=5.)
        # same as FusedInfoOT.conditional_score in the authors' repo
        Kq, Kt2 = compute_kernel(pairwise_distances(Xq, Xtr), pairwise_distances(Xt_all), 0.5)
        score = (Kq @ P @ Kt2.T) / np.outer(Kq.mean(1), Kt2.mean(1))
        rt['F-InfoOT'].append(topk(score, yq, yt_all))
        rt['L2-NN'].append(topk(-pairwise_distances(Xq, Xt_all), yq, yt_all))
        Psk = ot.sinkhorn(ot.unif(len(Xtr)), ot.unif(len(Xt_all)), C, reg=1.)
        nn = pairwise_distances(Xq, Xtr).argmin(1)
        rt['Sink+NN'].append(topk(Psk[nn], yq, yt_all))
    res['DA'][f'{s}->{t}'] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in da.items()}
    res['retrieval'][f'{s}->{t}'] = {k: np.mean(v, 0).tolist() for k, v in rt.items()}
    print(s, t, res['DA'][f'{s}->{t}'], res['retrieval'][f'{s}->{t}'], flush=True)
    json.dump(res, open(out, 'w'), indent=1)
