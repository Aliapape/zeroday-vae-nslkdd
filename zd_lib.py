"""
Zero-day intrusion detection on NSL-KDD: VAE vs. unsupervised and supervised baselines.
Reproducible re-implementation of the protocol described in the manuscript (Section 5).

Protocol
--------
* Data: KDDTrain+ / KDDTest+ (NSL-KDD). Attack types that occur only in KDDTest+ are zero-day.
* KDDTrain+ -> train (80%) / validation (20%), stratified by label, random_state=42.
* Features: drop num_outbound_cmds; one-hot (protocol_type, service, flag) fitted on the train
  partition (unknown -> all zeros); log1p on numeric; MinMax fitted on NORMAL train records;
  clip to [-1, 2].
* Unsupervised detectors are trained on normal train records only; threshold = 95th percentile
  of their scores on normal validation records (no attack record is used).
* Supervised detectors (RF, RBF-SVM) are trained on labelled train records (normal vs attack).
"""
import os, json, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM, SVC
from sklearn.metrics import roc_auc_score

COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
        "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
        "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
        "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
        "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
        "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
        "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
        "label","difficulty"]
CAT = ["protocol_type", "service", "flag"]


def load_data(data_dir):
    tr = pd.read_csv(os.path.join(data_dir, "KDDTrain+.txt"), header=None, names=COLS)
    te = pd.read_csv(os.path.join(data_dir, "KDDTest+.txt"), header=None, names=COLS)
    return tr, te


def prepare(data_dir):
    tr_full, te = load_data(data_dir)
    train, val = train_test_split(tr_full, test_size=0.20, stratify=tr_full["label"], random_state=42)
    drop = ["num_outbound_cmds", "label", "difficulty"]
    num = [c for c in COLS if c not in CAT + drop]
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[CAT])

    def feats(df):
        xn = np.log1p(df[num].to_numpy(dtype=np.float64))
        xc = ohe.transform(df[CAT])
        return np.hstack([xn, xc])

    Xtr, Xva, Xte = feats(train), feats(val), feats(te)
    ytr = (train["label"] != "normal").to_numpy().astype(int)
    yva = (val["label"] != "normal").to_numpy().astype(int)
    yte = (te["label"] != "normal").to_numpy().astype(int)
    sc = MinMaxScaler().fit(Xtr[ytr == 0])
    f = lambda X: np.clip(sc.transform(X), -1.0, 2.0).astype(np.float32)
    Xtr, Xva, Xte = f(Xtr), f(Xva), f(Xte)
    train_labels = set(tr_full["label"].unique())
    zd_mask = te["label"].map(lambda l: l != "normal" and l not in train_labels).to_numpy()
    known_mask = ((yte == 1) & ~zd_mask)
    info = dict(n_train=len(train), n_val=len(val), n_test=len(te),
                n_train_normal=int((ytr == 0).sum()), n_val_normal=int((yva == 0).sum()),
                n_test_normal=int((yte == 0).sum()), n_test_known=int(known_mask.sum()),
                n_test_zeroday=int(zd_mask.sum()), n_features=int(Xtr.shape[1]),
                n_numeric=len(num), n_onehot=int(Xtr.shape[1] - len(num)),
                zeroday_types=sorted(te.loc[zd_mask, "label"].unique().tolist()))
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte, zd=zd_mask, known=known_mask,
                te_label=te["label"].to_numpy(), info=info)


# ---------------------------------------------------------------- neural models
class AE(nn.Module):
    def __init__(self, d, z=16, variational=False):
        super().__init__()
        self.variational = variational
        self.enc = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU())
        self.mu = nn.Linear(64, z)
        if variational:
            self.logvar = nn.Linear(64, z)
        self.dec = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                 nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, d))

    def forward(self, x, sample=True):
        h = self.enc(x); mu = self.mu(h)
        if self.variational:
            lv = self.logvar(h)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu) if sample else mu
            return self.dec(z), mu, lv
        return self.dec(mu), mu, None


def loss_fn(model, x, beta=1.0, sample=True):
    xh, mu, lv = model(x, sample=sample)
    rec = ((x - xh) ** 2).sum(1)
    if lv is None:
        return rec.mean(), rec.mean(), torch.tensor(0.0)
    kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)
    return (rec + beta * kl).mean(), rec.mean(), kl.mean()


def train_nn(Xn_tr, Xn_va, seed, variational, max_epochs=100, patience=10, min_delta=1e-4,
             bs=256, lr=1e-3, wd=1e-5, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    d = Xn_tr.shape[1]
    m = AE(d, 16, variational)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(Xn_tr); Xv = torch.from_numpy(Xn_va)
    g = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    hist = []
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        m.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            xb = Xt[perm[i:i + bs]]
            l, _, _ = loss_fn(m, xb)
            opt.zero_grad(); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            # validation loss = Equation (2) on normal validation records (one stochastic pass, fixed seed)
            torch.manual_seed(10_000 + ep)
            vl, vr, vk = loss_fn(m, Xv)
        hist.append(dict(epoch=ep, val_loss=float(vl), val_rec=float(vr), val_kl=float(vk)))
        if vl.item() < best - min_delta:
            best, best_ep, bad = vl.item(), ep, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    return m, dict(best_epoch=best_ep, epochs_run=ep, train_s=time.time() - t0, history=hist)


@torch.no_grad()
def nn_score(m, X, bs=8192):
    m.eval(); out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        xh, _, _ = m(xb, sample=False)
        out.append(((xb - xh) ** 2).mean(1).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- metrics
def metrics(score, pred, D):
    y, zd, kn = D["yte"], D["zd"], D["known"]
    TP = int(((pred == 1) & (y == 1)).sum()); FP = int(((pred == 1) & (y == 0)).sum())
    FN = int(((pred == 0) & (y == 1)).sum()); TN = int(((pred == 0) & (y == 0)).sum())
    prec = TP / max(TP + FP, 1); rec = TP / max(TP + FN, 1)
    nz = (y == 0) | zd
    return dict(TP=TP, FP=FP, FN=FN, TN=TN, acc=(TP + TN) / len(y), precision=prec, recall=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-12), fpr=FP / max(FP + TN, 1),
                dr_known=float(pred[kn].mean()), dr_zeroday=float(pred[zd].mean()),
                auc_all=roc_auc_score(y, score), auc_zeroday=roc_auc_score(y[nz], score[nz]))
