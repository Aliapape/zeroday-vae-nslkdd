"""Aggregate runs/ into tables, statistical tests and figures (results/)."""
import os, json, glob, itertools, time
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
import torch
from zd_lib import prepare, AE

R = "runs"; O = "results"; os.makedirs(O, exist_ok=True)
D = prepare("data")
y, zd, kn, lab = D["yte"], D["zd"], D["known"], D["te_label"]
MODELS = ["VAE", "AE", "IsolationForest", "OC-SVM", "SVM", "RandomForest"]
NICE = {"VAE": "VAE", "AE": "Autoencoder", "IsolationForest": "Isolation Forest", "OC-SVM": "One-Class SVM",
        "SVM": "SVM (supervised)", "RandomForest": "Random Forest (supervised)"}

rows = [json.load(open(f)) for f in glob.glob(f"{R}/*_s[0-9].json")]
df = pd.DataFrame(rows)
df.to_csv(f"{O}/per_seed_metrics.csv", index=False)
cols = ["acc", "precision", "recall", "f1", "fpr", "dr_known", "dr_zeroday", "auc_all", "auc_zeroday"]


def ms(s):
    s = 100 * s
    return f"{s.mean():.1f} ± {s.std(ddof=1):.1f}" if len(s) > 1 else f"{s.iloc[0]:.1f}"


summ = pd.DataFrame({m: {**{"runs": int((df.model == m).sum())},
                         **{c: ms(df.loc[df.model == m, c]) for c in cols}} for m in MODELS}).T
summ.to_csv(f"{O}/summary_table.csv")
print(summ.to_string())


def scores(m, s, part="test"):
    return np.load(f"{R}/{m}_s{s}_scores.npz")[part]


def seeds(m):
    return sorted(df.loc[df.model == m, "seed"].tolist())


# ---------------- detection at equal test FPR (diagnostic, uses test normals -> not deployable)
eq = []
for m in MODELS:
    for s in seeds(m):
        sc = scores(m, s); sn = sc[y == 0]
        for f in (0.005, 0.01, 0.02, 0.05):
            thr = np.quantile(sn, 1 - f)
            eq.append(dict(model=m, seed=s, fpr_target=f, dr_zeroday=(sc[zd] > thr).mean(),
                           dr_known=(sc[kn] > thr).mean()))
eq = pd.DataFrame(eq)
eqs = eq.groupby(["model", "fpr_target"]).agg(dr_zd_mean=("dr_zeroday", "mean"), dr_zd_sd=("dr_zeroday", "std"),
                                              dr_kn_mean=("dr_known", "mean"), dr_kn_sd=("dr_known", "std")).reset_index()
eqs.to_csv(f"{O}/detection_at_equal_test_fpr.csv", index=False)
print(eqs.to_string())


# ---------------- DeLong test for correlated AUCs (Sun & Xu 2014 fast implementation)
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T; return T2


def delong(s1, s2, ytrue):
    pos, neg = ytrue == 1, ytrue == 0
    m, n = pos.sum(), neg.sum()
    aucs, V10, V01 = [], [], []
    for s in (s1, s2):
        X, Y = s[pos], s[neg]
        tx, ty, tz = _midrank(X), _midrank(Y), _midrank(np.concatenate([X, Y]))
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        aucs.append(auc); V10.append((tz[:m] - tx) / n); V01.append(1.0 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(V10)) / m + np.cov(np.vstack(V01)) / n
    d = aucs[0] - aucs[1]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    z = d / se
    return aucs[0], aucs[1], d, se, 2 * norm.sf(abs(z))


nz = (y == 0) | zd
pairs = [("VAE", "AE"), ("VAE", "IsolationForest"), ("AE", "IsolationForest"), ("VAE", "OC-SVM"),
         ("VAE", "RandomForest"), ("IsolationForest", "RandomForest"), ("AE", "RandomForest"),
         ("RandomForest", "SVM")]
tests = []
for a, b in pairs:
    for s in range(5):
        sa = s if s in seeds(a) else 0; sb = s if s in seeds(b) else 0
        A, B, d, se, p = delong(scores(a, sa)[nz], scores(b, sb)[nz], y[nz])
        tests.append(dict(a=a, b=b, seed=s, auc_a=A, auc_b=B, diff=d, se=se, p=p))
tests = pd.DataFrame(tests)
tests.to_csv(f"{O}/delong_auc_zeroday_per_seed.csv", index=False)
# Holm over the 8 comparisons, using seed 0 (the seed shown in Figure 1)
t0 = tests[tests.seed == 0].copy().sort_values("p").reset_index(drop=True)
k = len(t0); adj = np.minimum(1, np.maximum.accumulate([(k - i) * p for i, p in enumerate(t0.p)]))
t0["p_holm"] = adj
t0.to_csv(f"{O}/delong_auc_zeroday_seed0_holm.csv", index=False)
agg = tests.groupby(["a", "b"]).agg(diff_mean=("diff", "mean"), diff_min=("diff", "min"), diff_max=("diff", "max"),
                                     p_max=("p", "max"), n_sig=("p", lambda p: int((p < 0.05).sum()))).reset_index()
agg.to_csv(f"{O}/delong_auc_zeroday_summary.csv", index=False)
print(t0.to_string()); print(agg.to_string())

# ---------------- per zero-day attack type, at each detector's operating point (mean over seeds)
types = sorted(pd.Series(lab[zd]).unique())
pt = {}
for m in MODELS:
    vals = []
    for s in seeds(m):
        js = json.load(open(f"{R}/{m}_s{s}.json")); sc = scores(m, s)
        thr = js["threshold"]
        pred = (sc > thr) if thr is not None else ((sc >= 0.5) if m == "RandomForest" else (sc >= 0))
        vals.append([pred[lab == t].mean() for t in types])
    pt[m] = np.mean(vals, 0)
ptd = pd.DataFrame(pt, index=types); ptd.insert(0, "n", [int((lab == t).sum()) for t in types])
ptd = ptd.sort_values("n", ascending=False)
ptd.to_csv(f"{O}/zeroday_per_type_detection.csv")
print(ptd.round(3).to_string())

# ---------------- training dynamics
dyn = df[df.model.isin(["VAE", "AE"])][["model", "seed", "best_epoch", "epochs_run", "train_s", "val_fpr"]]
dyn.to_csv(f"{O}/training_dynamics.csv", index=False)
print(dyn.to_string())
h = json.load(open(f"{R}/VAE_s0_hist.json"))
pd.DataFrame(h).to_csv(f"{O}/vae_seed0_val_history.csv", index=False)

# ---------------- inference cost (single CPU thread)
torch.set_num_threads(1)
mdl = AE(D["Xte"].shape[1], 16, True); mdl.load_state_dict(torch.load(f"{R}/VAE_s0.pt")); mdl.eval()
npar = sum(p.numel() for p in mdl.parameters())
X = torch.from_numpy(D["Xte"])
with torch.no_grad():
    for _ in range(50): mdl(X[:1], sample=False)
    t = time.perf_counter(); N = 2000
    for i in range(N): xh, _, _ = mdl(X[i:i + 1], sample=False); ((X[i:i+1] - xh) ** 2).mean()
    per = (time.perf_counter() - t) / N * 1e3
    t = time.perf_counter(); reps = 5
    for _ in range(reps):
        for i in range(0, len(X), 1024):
            xb = X[i:i + 1024]; xh, _, _ = mdl(xb, sample=False); ((xb - xh) ** 2).mean(1)
    thr_ = reps * len(X) / (time.perf_counter() - t)
cost = dict(vae_parameters=int(npar), ms_per_record_single=per, records_per_s_batch1024=thr_, threads=1,
            cpu=os.popen("lscpu | grep 'Model name'").read().strip())
json.dump(cost, open(f"{O}/inference_cost.json", "w"), indent=1); print(cost)

# ---------------- figures
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
col = {"VAE": "#1f4e9c", "AE": "#d9822b", "IsolationForest": "#2a9d5c", "OC-SVM": "#8c5aa8",
       "SVM": "#7f7f7f", "RandomForest": "#c0392b"}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for m in MODELS:
    sc = scores(m, 0)[nz]; fpr, tpr, _ = roc_curve(y[nz], sc)
    ax[0].plot(fpr, tpr, color=col[m], lw=1.6, ls="--" if m in ("SVM", "RandomForest") else "-",
               label=f"{NICE[m]} (AUC {100*np.trapezoid(tpr, fpr):.1f})")
ax[0].set_xscale("log"); ax[0].set_xlim(1e-3, 1); ax[0].set_ylim(0, 1)
ax[0].set_xlabel("False-positive rate (normal test records, log scale)"); ax[0].set_ylabel("Zero-day detection rate")
ax[0].set_title("(a) ROC, zero-day vs normal (seed 0)", loc="left"); ax[0].legend(fontsize=7, loc="upper left")
ax[0].grid(alpha=.3, which="both")
for m in MODELS:
    d = df[df.model == m]
    fx, fy = 100 * d.fpr.mean(), 100 * d.dr_zeroday.mean()
    ex = 100 * d.fpr.std(ddof=1) if len(d) > 1 else 0; ey = 100 * d.dr_zeroday.std(ddof=1) if len(d) > 1 else 0
    sup = m in ("SVM", "RandomForest")
    ax[1].errorbar(fx, fy, xerr=ex, yerr=ey, fmt="o", ms=8, color=col[m], mfc="white" if sup else col[m],
                   mew=1.8, capsize=3, label=NICE[m])
ax[1].set_xlabel("False-positive rate on test (%)"); ax[1].set_ylabel("Zero-day detection rate (%)")
ax[1].set_xlim(0, 14); ax[1].set_ylim(0, 100); ax[1].grid(alpha=.3)
ax[1].set_title("(b) Operating points at each detector's threshold", loc="left"); ax[1].legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(f"{O}/zeroday_fig1.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.2, 5.2))
M = ptd[MODELS].to_numpy() * 100
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([NICE[m].replace(" (supervised)", "\n(supervised)").replace("Isolation Forest","Isolation\nForest").replace("One-Class SVM","One-Class\nSVM") for m in MODELS], fontsize=8)
ax.set_yticks(range(len(ptd))); ax.set_yticklabels([f"{t} (n={n})" for t, n in zip(ptd.index, ptd.n)], fontsize=8)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 60 else "black")
fig.colorbar(im, ax=ax, label="Detection rate (%)")
ax.set_title("Detection of each zero-day attack type at each detector's operating point (mean over seeds)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{O}/zeroday_fig2_per_type.png", dpi=300); plt.close(fig)
print("figures written")
