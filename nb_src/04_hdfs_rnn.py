#%% md
# 04 - HDFS logs: count baseline and LSTM (Task 4)
Labels: **1 = anomaly, 0 = normal**. One sample is the sequence of log events of one HDFS block.
#%%
# imports, fixed seeds and thread count
import json, random, time, joblib
from collections import Counter
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pack_padded_sequence
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(6)
#%% md
## Step 1. Load, join and sample
#%%
# join the labels on BlockId and turn "[E5,E22,...]" into "E5 E22 ..."
traces = pd.read_csv("data/hdfs/Event_traces.csv", usecols=["BlockId", "Features"])
labels = pd.read_csv("data/hdfs/anomaly_label.csv")
full = traces.merge(labels, on="BlockId", validate="one_to_one")
full["y"] = (full.Label == "Anomaly").astype(int)
full["events"] = full.Features.str.strip("[]").str.replace(",", " ")
# stratified random sample of 150,000 blocks
df, _ = train_test_split(full[["BlockId", "events", "y"]], train_size=150_000, stratify=full.y, random_state=SEED)
df = df.reset_index(drop=True); n_ev = df.events.str.split().str.len()
print("all blocks:", len(full), "| sample:", len(df), "| normal:", (df.y == 0).sum(), "| anomalies:", df.y.sum(), f"({df.y.mean():.2%})")
print(f"sequence length: median {n_ev.median():.0f}, 95th percentile {n_ev.quantile(.95):.0f}, maximum {n_ev.max()}")
print("distinct event IDs:", len({e for s in df.events.unique() for e in s.split()}), "| distinct sequences:", df.events.nunique())
#%% md
## Step 2. Split by block and count seen sequences
#%%
# 70/15/15 by block, stratified by label
tr, rest = train_test_split(df, train_size=0.70, stratify=df.y, random_state=SEED)
va, te = train_test_split(rest, train_size=0.50, stratify=rest.y, random_state=SEED)
te = te.copy(); te["seen"] = te.events.isin(set(tr.events))      # exact sequence also in train?
print(pd.DataFrame({"blocks": [len(tr), len(va), len(te)], "anomalies": [tr.y.sum(), va.y.sum(), te.y.sum()]},
                   index=["train", "val", "test"]))
assert not set(tr.BlockId) & set(te.BlockId) and not set(tr.BlockId) & set(va.BlockId)
print(te.groupby("seen").y.agg(blocks="size", anomalies="sum").rename(index={True: "seen in train", False: "unseen"}))
#%% md
## Step 3. Count baseline
#%%
# event counts per block (vocabulary from train only) + balanced logistic regression
cv = CountVectorizer(token_pattern=r"\S+", lowercase=False)
Xtr = cv.fit_transform(tr.events)
base = LogisticRegression(class_weight="balanced", max_iter=5000).fit(Xtr, tr.y)

def best_f1_threshold(y, p):                                     # maximum F1 on validation
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[np.argmax(f1)]), float(f1.max())

pb_va = base.predict_proba(cv.transform(va.events))[:, 1]
thr_b, f1_b = best_f1_threshold(va.y.values, pb_va)
print(f"events in vocabulary: {len(cv.vocabulary_)} | val PR-AUC {average_precision_score(va.y, pb_va):.4f} | val F1 {f1_b:.4f} | threshold {thr_b:.4f}")
joblib.dump({"vectorizer": cv, "clf": base, "threshold": thr_b}, "models/hdfs_counts_lr.joblib", compress=3)
#%% md
## Step 4. LSTM
#%%
# event vocabulary from train only: 0 = padding, 1 = unknown
vocab = {e: i + 2 for i, e in enumerate(sorted({e for s in tr.events for e in s.split()}, key=lambda e: int(e[1:])))}
L = 50                                                           # longer than the 95th percentile, see coverage
print("vocabulary size with padding and unknown:", len(vocab) + 2, "| L =", L,
      f"| train sequences not truncated: {(tr.events.str.split().str.len() <= L).mean():.2%}")

def encode(texts):                                               # event strings -> padded matrix and true lengths
    X = np.zeros((len(texts), L), dtype=np.int64); n = np.ones(len(texts), dtype=np.int64)
    for i, s in enumerate(texts):
        ids = [vocab.get(e, 1) for e in s.split()][:L]
        X[i, :len(ids)] = ids; n[i] = max(len(ids), 1)
    return torch.from_numpy(X), torch.from_numpy(n)
#%%
class LogLSTM(nn.Module):
    """Embedding(E,16) -> one LSTM layer (64 units) -> last hidden state -> 1 logit."""
    def __init__(self, n_events, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=0)    # row 0 (padding) stays zero
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)
    def forward(self, x, n):
        # packing makes the LSTM stop at the real end of each sequence, not at the padding
        packed = pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)                             # h: last hidden state of each block
        return self.out(h[-1]).squeeze(-1)

torch.manual_seed(SEED)
model = LogLSTM(len(vocab) + 2)
print(model); print("trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
#%%
# training loop: weighted loss, Adam, early stopping on validation PR-AUC
Xt, Nt = encode(tr.events); Xv, Nv = encode(va.events)
yt = torch.tensor(tr.y.values, dtype=torch.float32); yv = torch.tensor(va.y.values, dtype=torch.float32)
pos_weight = (yt == 0).sum() / (yt == 1).sum()                   # negatives / positives on train
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

@torch.no_grad()
def logits(m, X, N, bs=4096):                                    # scoring in evaluation mode
    m.eval(); return torch.cat([m(X[i:i+bs], N[i:i+bs]) for i in range(0, len(X), bs)])

gen = torch.Generator().manual_seed(SEED); hist = []; best_ap, best_ep, best_state = -1, 0, None
for ep in range(1, 11):                                          # at most 10 epochs
    t0 = time.time(); model.train(); tot = 0.0
    for idx in torch.randperm(len(Xt), generator=gen).split(256):
        opt.zero_grad(); loss = loss_fn(model(Xt[idx], Nt[idx]), yt[idx])
        loss.backward(); opt.step(); tot += loss.item() * len(idx)
    zv = logits(model, Xv, Nv); ap = average_precision_score(va.y, zv.numpy())
    hist.append((ep, tot / len(Xt), loss_fn(zv, yv).item(), ap))
    print(f"epoch {ep:2d} train loss {hist[-1][1]:.4f} val loss {hist[-1][2]:.4f} val PR-AUC {ap:.5f} ({time.time()-t0:.0f} s)")
    if ap > best_ap:                                             # keep the best checkpoint
        best_ap, best_ep, best_state = ap, ep, {k: v.clone() for k, v in model.state_dict().items()}
    elif ep - best_ep >= 2: print("early stopping"); break       # patience 2
model.load_state_dict(best_state); print("best epoch:", best_ep, "| pos_weight:", round(pos_weight.item(), 2))
#%%
# learning curves
h = np.array(hist); fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
ax[0].plot(h[:, 0], h[:, 1], "o-", label="train"); ax[0].plot(h[:, 0], h[:, 2], "s--", label="validation")
ax[0].set(xlabel="epoch", ylabel="weighted BCE loss"); ax[0].legend()
ax[1].plot(h[:, 0], h[:, 3], "o-"); ax[1].axvline(best_ep, ls=":", c="k"); ax[1].set(xlabel="epoch", ylabel="validation PR-AUC")
plt.tight_layout(); plt.savefig("outputs/lstm_curves.png", dpi=200); plt.show()
#%%
# threshold on validation, then save everything predict.py needs
pr_va = torch.sigmoid(logits(model, Xv, Nv)).numpy()
thr_r, f1_r = best_f1_threshold(va.y.values, pr_va)
print(f"LSTM threshold {thr_r:.4f}, validation F1 {f1_r:.4f}")
torch.save({"state_dict": best_state, "vocab": vocab, "L": L, "threshold": thr_r}, "models/hdfs_lstm.pt")
#%% md
## Step 5. One evaluation on the test split
#%%
# all choices are fixed above; the test split is scored here for the first time
Xe, Ne = encode(te.events)
te["p_lstm"] = torch.sigmoid(logits(model, Xe, Ne)).numpy()
te["p_count"] = base.predict_proba(cv.transform(te.events))[:, 1]
rows = []
for subset, d in [("all blocks", te), ("unseen sequences", te[~te.seen])]:
    for name, col, t in [("counts + LR", "p_count", thr_b), ("LSTM", "p_lstm", thr_r)]:
        a = (d[col] >= t).astype(int)
        rows.append({"test subset": subset, "model": name, "blocks": len(d), "anomalies": int(d.y.sum()),
                     "PR-AUC": average_precision_score(d.y, d[col]), "F1": f1_score(d.y, a),
                     "precision": precision_score(d.y, a), "recall": recall_score(d.y, a),
                     "FPR": a[d.y == 0].mean(), "false alarms": int(a[d.y == 0].sum()), "missed": int((1 - a)[d.y == 1].sum())})
res = pd.DataFrame(rows); print(res.round(4).to_string(index=False)); res.to_csv("outputs/hdfs_test_table.csv", index=False)
print(f"alerts per 10,000 test blocks (LSTM): {(te.p_lstm >= thr_r).mean()*1e4:.0f}")
#%% md
## Step 6. Order test
#%%
# shuffle the events inside every test sequence: the counts stay the same, the order is lost
rng = np.random.default_rng(SEED)
shuf = [" ".join(rng.permutation(s.split())) for s in te.events]
assert all(Counter(a.split()) == Counter(b.split()) for a, b in zip(te.events, shuf))
ps = torch.sigmoid(logits(model, *encode(shuf))).numpy()
ap0, ap1 = average_precision_score(te.y, te.p_lstm), average_precision_score(te.y, ps)
print(f"LSTM PR-AUC: original order {ap0:.4f} | shuffled {ap1:.4f} | change {ap1-ap0:+.4f}")
print(f"LSTM FPR at the same threshold: original {(te.p_lstm[te.y==0] >= thr_r).mean():.4f} | shuffled {(ps[te.y.values==0] >= thr_r).mean():.4f}")
pc = base.predict_proba(cv.transform(shuf))[:, 1]
print(f"count baseline PR-AUC: original {average_precision_score(te.y, te.p_count):.4f} | shuffled {average_precision_score(te.y, pc):.4f}")
#%% md
## Step 7. Three sequences
#%%
# two detected anomalies with different event sets and the missed anomaly with the lowest score
tmpl = pd.read_csv("data/hdfs/HDFS.log_templates.csv").set_index("EventId").EventTemplate.str.replace("[*]", " ", regex=False).str.split().str.join(" ")
an = te[te.y == 1].copy(); an["n"] = an.events.str.split().str.len()
det = an[(an.p_lstm >= thr_r) & an.n.between(8, 26)].sort_values("p_lstm", ascending=False)
d1 = det.iloc[0]; rare = {"E7", "E10", "E14", "E8", "E12", "E17", "E20", "E28", "E29"}
d2 = det[[set(s.split()) != set(d1.events.split()) and bool(rare & set(s.split())) for s in det.events]].iloc[0]
missed = an[an.p_lstm < thr_r].sort_values("p_lstm").iloc[0]
def show(title, r):                                              # consecutive repeats are printed as "x N"
    print(f"{title}: {r.BlockId}, score {r.p_lstm:.4f}, seen in train: {r.seen}, {len(r.events.split())} events")
    runs = []
    for e in r.events.split():
        if runs and runs[-1][0] == e: runs[-1][1] += 1
        else: runs.append([e, 1])
    for e, k in runs: print(f"   {e:<4}x{k:<3}{tmpl[e][:95]}")
#%%
show("DETECTED 1", d1)
#%%
show("DETECTED 2", d2)
#%%
show("MISSED", missed)
same = tr[tr.events == missed.events]; print("same sequence in train:", len(same), "blocks, of them anomalies:", int(same.y.sum()))
#%%
# summary for the report and the test blocks for notebook 05
te.to_parquet("data/hdfs_test.parquet")
json.dump({"thr_lstm": thr_r, "thr_count": thr_b, "best_epoch": best_ep, "val_ap": best_ap, "order": [ap0, ap1]}, open("outputs/04_results.json", "w"), indent=1)
print("missed by LSTM:", int((an.p_lstm < thr_r).sum()), "of", len(an))
