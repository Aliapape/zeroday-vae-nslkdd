"""Run every detector x seed; save per-record test scores, thresholds and metrics (resumable)."""
import os, sys, json, time
import numpy as np
import torch
from zd_lib import *

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = "runs"; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(2)
D = prepare(DATA)
json.dump(D["info"], open(os.path.join(OUT, "data_info.json"), "w"), indent=1)
print(D["info"], flush=True)
Xn_tr = D["Xtr"][D["ytr"] == 0]; Xn_va = D["Xva"][D["yva"] == 0]
SEEDS = [0, 1, 2, 3, 4]


def save(name, seed, score_te, score_va, thr, pred, extra):
    m = metrics(score_te, pred, D)
    m.update(model=name, seed=seed, threshold=float(thr) if thr is not None else None,
             val_fpr=float((score_va > thr).mean()) if (thr is not None and score_va is not None) else None,
             **{k: v for k, v in extra.items() if k != "history"})
    json.dump(m, open(os.path.join(OUT, f"{name}_s{seed}.json"), "w"), indent=1)
    if "history" in extra:
        json.dump(extra["history"], open(os.path.join(OUT, f"{name}_s{seed}_hist.json"), "w"))
    np.savez_compressed(os.path.join(OUT, f"{name}_s{seed}_scores.npz"), test=score_te.astype(np.float32),
                        val=(score_va.astype(np.float32) if score_va is not None else np.zeros(0)))
    print(f"{name} s{seed}: DRzd={m['dr_zeroday']:.3f} FPR={m['fpr']:.3f} AUCzd={m['auc_zeroday']:.4f} "
          f"AUCall={m['auc_all']:.4f}", flush=True)


def done(name, seed):
    return os.path.exists(os.path.join(OUT, f"{name}_s{seed}.json"))


for seed in SEEDS:
    for name, var in (("VAE", True), ("AE", False)):
        if done(name, seed): continue
        m, ex = train_nn(Xn_tr, Xn_va, seed, variational=var)
        sva = nn_score(m, Xn_va); ste = nn_score(m, D["Xte"])
        thr = np.quantile(sva, 0.95)
        torch.save(m.state_dict(), os.path.join(OUT, f"{name}_s{seed}.pt"))
        save(name, seed, ste, sva, thr, (ste > thr).astype(int), ex)
    if not done("IsolationForest", seed):
        t0 = time.time()
        f = IsolationForest(n_estimators=200, random_state=seed, n_jobs=2).fit(Xn_tr)
        ts = time.time() - t0
        sva = -f.score_samples(Xn_va); ste = -f.score_samples(D["Xte"])
        thr = np.quantile(sva, 0.95)
        save("IsolationForest", seed, ste, sva, thr, (ste > thr).astype(int), dict(train_s=ts))
    if not done("RandomForest", seed):
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=2).fit(D["Xtr"], D["ytr"])
        ts = time.time() - t0
        ste = rf.predict_proba(D["Xte"])[:, 1]
        save("RandomForest", seed, ste, None, None, (ste >= 0.5).astype(int), dict(train_s=ts))

# deterministic models (single run, subset drawn with seed 0)
rng = np.random.RandomState(0)
if not done("OC-SVM", 0):
    idx = rng.choice(len(Xn_tr), 20000, replace=False)
    t0 = time.time(); oc = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Xn_tr[idx]); ts = time.time() - t0
    sva = -oc.decision_function(Xn_va); ste = -oc.decision_function(D["Xte"])
    thr = np.quantile(sva, 0.95)
    save("OC-SVM", 0, ste, sva, thr, (ste > thr).astype(int), dict(train_s=ts))
if not done("SVM", 0):
    from sklearn.model_selection import train_test_split
    idx, _ = train_test_split(np.arange(len(D["Xtr"])), train_size=20000, stratify=D["ytr"], random_state=0)
    t0 = time.time(); sv = SVC(kernel="rbf", gamma="scale").fit(D["Xtr"][idx], D["ytr"][idx]); ts = time.time() - t0
    ste = sv.decision_function(D["Xte"])
    save("SVM", 0, ste, None, None, (ste >= 0).astype(int), dict(train_s=ts))
print("ALL DONE", flush=True)
