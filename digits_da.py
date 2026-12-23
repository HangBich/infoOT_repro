"""Reproduce Table 1 (MNIST<->USPS rows): OT baselines vs Fused InfoOT, 1-NN on projected source.
Usage: python digits_da.py <usps_pkl> <direction M2U|U2M> <n_trials> <out_json>
Protocol (paper Sec 6.2 + authors' repo): 2000 source / 2000 target train samples, raw pixels,
eps=1 for every entropic OT, lambda=100, h=0.4, 50 PGD iterations, class-conditional source distance
||xi-xj|| + 5000*1[yi!=yj] for F-InfoOT and FGW, barycentric projection for all baselines.
"""
import sys, json, time, gzip, pickle
import numpy as np, ot
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier
from mlxtend.data import mnist_data
from infoot import compute_kernel, migrad, ratio, projection

usps_pkl, direction, n_trials, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]

Xm, ym = mnist_data(); Xm = Xm / 255.
(ut, ul), (vt, vl) = pickle.load(gzip.open(usps_pkl), encoding='latin1')
Xu_tr, yu_tr = ut.reshape(len(ut), -1), ul.astype(int)
Xu_te, yu_te = vt.reshape(len(vt), -1), vl.astype(int)

def acc1nn(Z, ys, Xte, yte):
    return 100 * float((KNeighborsClassifier(1).fit(Z, ys).predict(Xte) == yte).mean())

def class_cond_dist(X, y, delta=5000.):
    # vectorised version of infoot.dist (identical values)
    return pairwise_distances(X) + delta * (y[:, None] != y[None, :])

def f_infoot(Xs, ys, Xt, h=0.4, lam=100., reg=1., iters=50):
    C = pairwise_distances(Xs, Xt)
    Ks, Kt = compute_kernel(class_cond_dist(Xs, ys), pairwise_distances(Xt), h)
    p, q = ot.unif(len(Xs)), ot.unif(len(Xt))
    P = np.outer(p, q)
    for _ in range(iters):
        P = ot.sinkhorn(p, q, C + lam * migrad(P, Ks, Kt), reg=reg)
    return P, Ks, Kt

rows = {k: [] for k in ['OT', 'Sinkhorn', 'GL-OT', 'FGW', 'Linear', 'UOT', 'F-InfoOT', 'F-InfoOT*',
                        'Sinkhorn + conditional (ablation)']}
times = {}
for t in range(n_trials):
    rng = np.random.default_rng(t)
    im = rng.permutation(len(Xm)); Xm_tr, ym_tr = Xm[im[:2000]], ym[im[:2000]]
    Xm_te, ym_te = Xm[im[2000:]], ym[im[2000:]]
    iu = rng.choice(len(Xu_tr), 2000, replace=False)
    U, yU = Xu_tr[iu], yu_tr[iu]
    if direction == 'M2U':
        Xs, ys, Xt, Xte, yte = Xm_tr, ym_tr, U, Xu_te, yu_te
    else:
        Xs, ys, Xt, Xte, yte = U, yU, Xm_tr, Xm_te, ym_te
    p, q = ot.unif(len(Xs)), ot.unif(len(Xt))
    C = pairwise_distances(Xs, Xt)
    def run(name, fn):
        s = time.time(); r = fn(); times[name] = time.time() - s
        rows[name].append(r); print(t, direction, name, round(r, 1), f'{times[name]:.0f}s', flush=True)
    bary = lambda P: projection(P, Xt)
    run('OT', lambda: acc1nn(bary(ot.emd(p, q, C, numItermax=1_000_000)), ys, Xte, yte))
    P_sink = ot.sinkhorn(p, q, C, reg=1.)
    run('Sinkhorn', lambda: acc1nn(bary(P_sink), ys, Xte, yte))
    run('GL-OT', lambda: acc1nn(bary(ot.da.sinkhorn_lpl1_mm(p, ys, q, C, reg=1., eta=0.1)), ys, Xte, yte))
    Cs, Ct = class_cond_dist(Xs, ys), pairwise_distances(Xt)
    run('FGW', lambda: acc1nn(bary(ot.gromov.fused_gromov_wasserstein(
        C / C.max(), Cs / Cs.max(), Ct / Ct.max(), p, q, alpha=0.5)), ys, Xte, yte))
    run('Linear', lambda: acc1nn(ot.da.LinearTransport(reg=1.0).fit(Xs=Xs, Xt=Xt).transform(Xs=Xs), ys, Xte, yte))
    run('UOT', lambda: acc1nn(bary(ot.unbalanced.sinkhorn_unbalanced(p, q, C, reg=1., reg_m=1.)), ys, Xte, yte))
    s = time.time(); P, Ks, Kt = f_infoot(Xs, ys, Xt); times['F-InfoOT solve'] = time.time() - s
    run('F-InfoOT', lambda: acc1nn(bary(P), ys, Xte, yte))
    run('F-InfoOT*', lambda: acc1nn(projection(ratio(P, Ks, Kt), Xt), ys, Xte, yte))
    # ablation the paper does not report: conditional projection on top of a plain Sinkhorn plan
    run('Sinkhorn + conditional (ablation)', lambda: acc1nn(projection(ratio(P_sink, Ks, Kt), Xt), ys, Xte, yte))
    json.dump(dict(direction=direction, trials=t + 1,
                   mean={k: float(np.mean(v)) for k, v in rows.items()},
                   std={k: float(np.std(v)) for k, v in rows.items()},
                   raw=rows, times=times), open(out, 'w'), indent=1)
