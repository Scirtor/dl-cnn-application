#%% md
# 01 - Phishing URLs: data, domain split and TF-IDF baseline (Task 1)
**Course:** Deep Learning in Cybersecurity, Assignment 2. Labels in all notebooks: **1 = phishing, 0 = legitimate**.

URLs are treated as strings only: nothing in this notebook opens or resolves them.
#%%
# imports, fixed seed and folders
import json, time, joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit
SEED = 42
np.random.seed(SEED)
pd.set_option("display.width", 160)
#%% md
## Step 1. Load and invert the label
#%%
# load only the three columns we need (utf-8-sig removes the BOM at the start of the file)
df = pd.read_csv("data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv",
                 usecols=["URL", "Domain", "label"], encoding="utf-8-sig")
df["y"] = 1 - df["label"]                 # the file uses 1 = legitimate, we use 1 = phishing
df = df.rename(columns={"URL": "url", "Domain": "domain"})[["url", "domain", "y"]]
print("rows:", len(df), "| unique domains:", df.domain.nunique(), "| repeated URLs:", df.url.duplicated().sum())
print("legitimate:", (df.y == 0).sum(), "| phishing:", (df.y == 1).sum(), f"| phishing share: {df.y.mean():.3f}")
#%% md
## Step 2. Compare the two classes
#%%
# simple format features of each URL, compared between the classes
rest = df.url.str.replace(r"^https?://", "", regex=True)       # URL without the scheme
feat = pd.DataFrame({"y": df.y, "https://": df.url.str.startswith("https://"),
                     "contains www.": df.url.str.contains("www.", regex=False),
                     "has a path": rest.str.contains("/"), "length": df.url.str.len()})
share = feat.groupby("y")[["https://", "contains www.", "has a path"]].mean()
share["median length"] = feat.groupby("y")["length"].median()
share.index = ["legitimate", "phishing"]
print(share.round(3).to_string())
# rule without any learning: "phishing unless the URL is https://www.<something> without a path"
rule = ~(df.url.str.startswith("https://www.") & ~feat["has a path"])
print(f"\nrule 'not https://www.<host> only': recall {rule[df.y==1].mean():.3f}, FPR {rule[df.y==0].mean():.3f}")
fig, ax = plt.subplots(figsize=(7, 2.6))
for c, name in [(0, "legitimate"), (1, "phishing")]:           # lengths above 150 go to the last bin
    ax.hist(feat.length[feat.y == c].clip(upper=150), bins=60, range=(10, 150), alpha=.6, label=name)
ax.set(xlabel="URL length (characters, clipped at 150)", ylabel="URLs"); ax.legend()
plt.tight_layout(); plt.savefig("outputs/url_length_hist.png", dpi=200); plt.show()
#%% md
## Step 3. Split 70/15/15 by domain
#%%
# first cut: 70 % of the domains for training; second cut: the rest in two halves
g1 = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
tr, rest_i = next(g1.split(df, groups=df.domain))
g2 = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=SEED)
a, b = next(g2.split(df.iloc[rest_i], groups=df.domain.iloc[rest_i]))
df["split"] = "train"
df.loc[df.index[rest_i[a]], "split"] = "val"
df.loc[df.index[rest_i[b]], "split"] = "test"
print(df.groupby("split").agg(urls=("y", "size"), phishing=("y", "mean"), domains=("domain", "nunique")).round(3))
# zero-overlap check for each pair of splits
dom = {s: set(df.domain[df.split == s]) for s in ["train", "val", "test"]}
for p, q in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"shared domains {p}/{q}: {len(dom[p] & dom[q])}")
    assert not dom[p] & dom[q]
# stricter look: the same host with and without "www." counts as two domains in this file
bare = {s: {d.lower().removeprefix("www.") for d in v} for s, v in dom.items()}
print("test hosts seen in train after removing 'www.':", len(bare["test"] & bare["train"]), "of", len(bare["test"]))
df.to_parquet("data/urls_split.parquet")
#%% md
## Step 4. TF-IDF baseline
Validation is used to choose C. The test split is not scored in this notebook.
#%%
# character 3-5-grams, vocabulary and IDF weights from the training split only
def make_vec():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=5,
                           max_features=200_000, sublinear_tf=True, dtype=np.float32)

def fit_lr(X, y, C):                                            # balanced logistic regression
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(X, y)

T, V = df[df.split == "train"], df[df.split == "val"]
t0 = time.time()
vec = make_vec(); Xtr = vec.fit_transform(T.url); Xva = vec.transform(V.url)
Cs = [0.1, 1, 10]
fits = Parallel(n_jobs=3)(delayed(fit_lr)(Xtr, T.y.values, C) for C in Cs)
ap = [average_precision_score(V.y, m.predict_proba(Xva)[:, 1]) for m in fits]
for C, a_ in zip(Cs, ap): print(f"C = {C:<4} validation PR-AUC = {a_:.5f}")
best = int(np.argmax(ap)); C_best, lr = Cs[best], fits[best]
print(f"chosen C = {C_best} | n-grams: {len(vec.vocabulary_)} | time {time.time()-t0:.0f} s")
#%%
# threshold with the maximum F1 on validation, then save the baseline
def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[np.argmax(f1)]), float(f1.max())

thr, f1v = best_f1_threshold(V.y.values, lr.predict_proba(Xva)[:, 1])
print(f"baseline threshold {thr:.4f}, validation F1 {f1v:.4f}")
joblib.dump({"vectorizer": vec, "clf": lr, "threshold": thr, "C": C_best}, "models/url_tfidf_lr.joblib", compress=3)
# the n-grams with the largest weights show what the baseline relies on
names = vec.get_feature_names_out(); order = np.argsort(lr.coef_[0])
print("strongest legitimate n-grams:", [str(names[i]) for i in order[:10]])
print("strongest phishing n-grams:  ", [str(names[i]) for i in order[::-1][:10]])
#%% md
## Step 5. Format check
#%%
# remove the format hints, retrain once with the same C and compare on validation
def normalise(s):
    s = s.str.lower().str.replace(r"^https?://", "", regex=True).str.replace(r"^www\.", "", regex=True)
    return s.str.replace(r"/$", "", regex=True)

nvec = make_vec(); Ntr = nvec.fit_transform(normalise(T.url)); Nva = nvec.transform(normalise(V.url))
nlr = fit_lr(Ntr, T.y.values, C_best)
pn = nlr.predict_proba(Nva)[:, 1]; ap_n = average_precision_score(V.y, pn)
thr_n, f1n = best_f1_threshold(V.y.values, pn)
fpr = lambda p, t: float((p[V.y.values == 0] >= t).mean())       # false-positive rate on validation
print(pd.DataFrame({"val PR-AUC": [ap[best], ap_n], "val F1": [f1v, f1n],
                    "val FPR": [fpr(lr.predict_proba(Xva)[:, 1], thr), fpr(pn, thr_n)]},
                   index=["raw URL", "normalised URL"]).round(4).to_string())
json.dump({"C": C_best, "val_ap": dict(zip(map(str, Cs), ap)), "val_ap_raw": ap[best], "val_ap_norm": ap_n,
           "f1_raw": f1v, "f1_norm": f1n, "thr": thr, "share": share.to_dict()}, open("outputs/01_results.json", "w"), indent=1)
