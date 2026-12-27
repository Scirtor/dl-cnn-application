#%% md
# 02 - Character CNN for phishing URLs (Task 2)
Labels: 1 = phishing, 0 = legitimate. URLs are strings only. Reuse the domain split from notebook 01.
#%%
import json, time, random, joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(6)
df = pd.read_parquet("data/urls_split.parquet")
tr, va, te = [df[df.split == s].copy() for s in ["train", "val", "test"]]
print("split sizes:", len(tr), len(va), len(te))
#%% md
## Vocabulary and encoding
#%%
# Learn characters from training URLs only; reserve 0 for padding and 1 for unknown.
vocab = {c: i+2 for i, c in enumerate(sorted(set("".join(tr.url))))}
L = int(np.ceil(tr.url.str.len().quantile(.95)))
print("L:", L, "| vocabulary:", len(vocab)+2, "| train coverage:", (tr.url.str.len() <= L).mean())
def encode_urls(urls, vocab, L):
    X = np.zeros((len(urls), L), dtype=np.int64)
    for i, s in enumerate(urls):
        ids = [vocab.get(c, 1) for c in s[:L]]
        X[i, :len(ids)] = ids
    return torch.from_numpy(X)
#%% md
## Model
#%%
class CharCNN(nn.Module):
    def __init__(self, n_chars):
        super().__init__()
        self.emb = nn.Embedding(n_chars, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, 5)
        self.drop = nn.Dropout(.3)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.out(self.drop(h.amax(dim=2))).squeeze(1)
model = CharCNN(len(vocab)+2)
print(model)
print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
#%% md
## Training
#%%
Xt, Xv = encode_urls(tr.url, vocab, L), encode_urls(va.url, vocab, L)
yt = torch.tensor(tr.y.values, dtype=torch.float32)
yv = torch.tensor(va.y.values, dtype=torch.float32)
weight = (yt == 0).sum() / (yt == 1).sum()
loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
opt = torch.optim.Adam(model.parameters(), lr=.001)
@torch.no_grad()
def logits(m, X, bs=1024):
    m.eval()
    return torch.cat([m(x) for x in X.split(bs)])
# Reuse the completed run when available. Set REUSE_CHECKPOINT=False for a full retrain.
REUSE_CHECKPOINT = True
from pathlib import Path
if REUSE_CHECKPOINT and Path("models/url_cnn.pt").exists():
    ck = torch.load("models/url_cnn.pt", map_location="cpu", weights_only=True)
    assert ck["vocab"] == vocab and ck["L"] == L
    model.load_state_dict(ck["state_dict"])
    best_state = ck["state_dict"]
    best_ep = ck["best_epoch"]
    best_ap = average_precision_score(va.y, logits(model, Xv).numpy())
    hist = []
    print(f"Restored completed run: best epoch {best_ep}, validation PR-AUC {best_ap:.6f}")
else:
    gen = torch.Generator().manual_seed(SEED)
    hist = []; best_ap, best_ep, best_state = -1, 0, None
    for ep in range(1, 11):
        t0 = time.time(); model.train(); total = 0.
        for idx in torch.randperm(len(Xt), generator=gen).split(256):
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
            total += loss.item()*len(idx)
        zv = logits(model, Xv)
        ap = average_precision_score(va.y, zv.numpy())
        hist.append((ep, total/len(Xt), loss_fn(zv, yv).item(), ap))
        print(f"epoch {ep:2d} train loss {hist[-1][1]:.4f} val loss {hist[-1][2]:.4f} val PR-AUC {ap:.5f} ({time.time()-t0:.0f} s)", flush=True)
        if ap > best_ap:
            best_ap, best_ep = ap, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif ep-best_ep >= 2:
            print("early stopping"); break
    model.load_state_dict(best_state)
    print("best epoch:", best_ep, "| pos_weight:", weight.item())
#%%
if hist:
    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
    ax[0].plot(h[:,0], h[:,1], "o-", label="train"); ax[0].plot(h[:,0], h[:,2], "s--", label="validation")
    ax[0].set(xlabel="epoch", ylabel="weighted BCE loss"); ax[0].legend()
    ax[1].plot(h[:,0], h[:,3], "o-"); ax[1].axvline(best_ep, ls=":", c="k")
    ax[1].set(xlabel="epoch", ylabel="validation PR-AUC")
    plt.tight_layout(); plt.savefig("outputs/cnn_curves.png", dpi=200); plt.show()
else:
    from IPython.display import Image, display
    display(Image(filename="outputs/cnn_curves.png"))
#%%
# Choose the threshold on validation only.
pv = torch.sigmoid(logits(model, Xv)).numpy()
pr, rc, th = precision_recall_curve(va.y, pv)
f = 2*pr[:-1]*rc[:-1] / np.maximum(pr[:-1]+rc[:-1], 1e-12)
thr = float(th[np.argmax(f)])
torch.save({"state_dict": best_state, "vocab": vocab, "L": L, "threshold": thr, "best_epoch": best_ep}, "models/url_cnn.pt")
print("validation threshold:", thr, "| F1:", f.max())
#%% md
## One test evaluation after model and threshold selection
#%%
def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"PR-AUC": float(average_precision_score(y,p)), "F1": float(f1_score(y,pred)),
            "precision": float(precision_score(y,pred, zero_division=0)), "recall": float(recall_score(y,pred)),
            "FPR": float(fp/(fp+tn)), "false alarms": int(fp), "missed": int(fn),
            "alerts per 10000": float(pred.mean()*10000)}
pc = torch.sigmoid(logits(model, encode_urls(te.url, vocab, L))).numpy()
base = joblib.load("models/url_tfidf_lr.joblib")
# Compatibility with the supplied estimator serialized by a newer sklearn.
if not hasattr(base["clf"], "multi_class"):
    base["clf"].multi_class = "auto"
pb = base["clf"].predict_proba(base["vectorizer"].transform(te.url))[:,1]
results = {"TF-IDF + LR": metrics(te.y, pb, base["threshold"]), "CNN": metrics(te.y, pc, thr)}
print(pd.DataFrame(results).T.round(5).to_string())
cm = confusion_matrix(te.y, pc >= thr, labels=[0,1])
print("CNN confusion matrix (rows true, columns predicted):\n", cm)
json.dump({"threshold": thr, "best_epoch": best_ep, "val_ap": best_ap, "L": L, "test": results, "confusion": cm.tolist()}, open("outputs/02_results.json","w"), indent=2)
