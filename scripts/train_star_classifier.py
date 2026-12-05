"""Star-type classifier for HCV light curves.

Training labels: HCV sources with a variable-star type in VSX, Gaia DR3 or SIMBAD
(RR Lyrae, Cepheid, eclipsing binary, long-period variable). Sources whose catalogues
disagree are left out.
Features: Hubble light-curve shape, period and colour only (data/classify/lc_features.parquet).
Field and apparent brightness are left out on purpose, so the model can't learn
"a nearby galaxy means Cepheid" from what Hubble programmes happened to target.
Validation: grouped by Hubble pointing (GroupKFold on group_id): every source is scored
by a model that never saw its field.

Writes data/classify/star_types.parquet (+ .csv), star_classifier_report.json, and
data/plots/star_classifier_confusion.png.
"""
import json
import sys
import re

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

C = "data/classify"
TYPES = ["RR Lyrae", "Cepheid", "eclipsing binary", "long-period / Mira"]
OTHER = "other / no clear type"
CLASSES = TYPES + [OTHER]
N_OTHER = 8000          # untyped stars drawn at random as the "other" class (a few may be real variables, which makes precision estimates conservative)
# observing-setup features (n points, filters, time span, error level, filter wavelength) are left out:
# with them the model learns which Hubble programme took the data instead of what the star does
FEATURES = ["std", "mad", "amp", "chi2_red",
            "beyond1", "skew", "kurt", "eta", "frac_bright", "amp_snr", "period_log", "ls_power", "period2_log",
            "ls_power2", "f_amp1", "f_r21", "f_phi21", "f_var_explained", "colour_per_dex", "amp_ratio_blue_red"]
if "--no-colour" in sys.argv:
    FEATURES = [x for x in FEATURES if x != "colour_per_dex"]

o = pd.read_parquet(f"{C}/hcv_classes.parquet")
f = pd.read_parquet(f"{C}/lc_features.parquet")
d = o.merge(f, on="match_id", how="left")

# ------------------------------------------------------------------ labels from each catalogue
def vsx_lab(t):
    t = str(t).strip().upper()
    if not t or t == "NONE" or ":" in t or "|" in t:
        return None
    for rx, lab in [(r"^RR", "RR Lyrae"), (r"^(DCEP|CEP|CW|ACEP|T2CEP|BLHER)", "Cepheid"),
                    (r"^(E|EA|EB|EW|EC)$", "eclipsing binary"), (r"^(M|SR|SRA|SRB|SRS|L|LB|LPV)$", "long-period / Mira")]:
        if re.match(rx, t):
            return lab
    return None

GAIA = {"RR": "RR Lyrae", "CEP": "Cepheid", "ECL": "eclipsing binary", "LPV": "long-period / Mira"}
SIMBAD = {**{k: "RR Lyrae" for k in ["RR*"]}, **{k: "Cepheid" for k in ["Ce*", "cC*", "WV*"]},
          **{k: "eclipsing binary" for k in ["EB*"]}, **{k: "long-period / Mira" for k in ["LP*", "Mi*"]}}

labs = pd.DataFrame({"vsx": d.vsx_type.map(vsx_lab) if "vsx_type" in d else None,
                     "gaia": d.gaia_var_class.map(GAIA),
                     "simbad": d.simbad_type.map(lambda t: SIMBAD.get(str(t).strip()))})
n_lab = labs.notna().sum(axis=1)
agree = labs.apply(lambda r: r.dropna().nunique() == 1, axis=1)
d["train_label"] = np.where((n_lab > 0) & agree, labs.bfill(axis=1).iloc[:, 0], None)
d["label_sources"] = labs.apply(lambda r: ",".join(k for k, x in r.items() if isinstance(x, str)), axis=1)
print("labelled:", d.train_label.notna().sum(), " dropped for catalogue disagreement:", ((n_lab > 0) & ~agree).sum())
print(d.train_label.value_counts().to_string())

# "other" class: a random sample of untyped stars (so fields appear in their true proportions)
pool = d[d.train_label.isna() & d.hcv_class.isin(["star", "variable star"]) & d.n_primary.notna()]
oth = pool.sample(N_OTHER, random_state=1)
OTHER_WEIGHT = len(pool) / len(oth)     # each sampled "other" stands for this many real untyped stars
d.loc[oth.index, "train_label"] = OTHER
tr = d[d.train_label.isin(CLASSES) & d.n_primary.notna()].copy()
print("training classes:", tr.train_label.value_counts().to_dict())
y = tr.train_label.map({c: i for i, c in enumerate(CLASSES)}).values
X = tr[FEATURES].astype(float)
w = pd.Series(y).map(len(y) / (len(CLASSES) * pd.Series(y).value_counts())).values   # balance classes
params = dict(objective="multiclass", num_class=len(CLASSES), learning_rate=0.05, num_leaves=15,
              min_child_samples=10, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, verbose=-1, seed=1)

# ------------------------------------------------------------------ grouped cross-validation
oof = np.zeros((len(tr), len(CLASSES)))
gkf = GroupKFold(n_splits=5)
for k, (a, b) in enumerate(gkf.split(X, y, tr.group_id)):
    m = lgb.train(params, lgb.Dataset(X.iloc[a], y[a], weight=w[a]), num_boost_round=300)
    oof[b] = m.predict(X.iloc[b])
pred = oof.argmax(1)
_o = tr[["match_id", "train_label"] + FEATURES].copy(); _o[[f"oof_{c}" for c in CLASSES]] = oof
_o.to_parquet(f"{C}/star_classifier_oof.parquet", index=False)
rep = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
print(classification_report(y, pred, target_names=CLASSES, zero_division=0))
cm = confusion_matrix(y, pred)

# precision is computed with each "other" counted OTHER_WEIGHT times, i.e. at the real ratio of untyped to typed stars
pw = np.where(y == CLASSES.index(OTHER), OTHER_WEIGHT, 1.0)
def wprec(s, i):
    return pw[s & (y == i)].sum() / pw[s].sum() if s.any() else np.nan
true_prec = {c: round(float(wprec(pred == i, i)), 3) for i, c in enumerate(CLASSES)}
print("precision at the real untyped/typed ratio (argmax):", true_prec)
thr = {}
for i, c in enumerate(TYPES):
    p = oof[:, i]; sel = pred == i
    best = None
    for t in np.arange(0.4, 0.995, 0.005):
        s = sel & (p >= t)
        if (s & (y == i)).sum() >= 10 and wprec(s, i) >= 0.9:
            best = round(float(t), 3); break
    thr[c] = best
recall_at_thr = {c: (round(float(((oof[:, i] >= thr[c]) & (pred == i) & (y == i)).sum() / (y == i).sum()), 3) if thr[c] else 0.0)
                 for i, c in enumerate(TYPES)}
print("recall of catalogued stars at that threshold:", recall_at_thr)
print("probability needed for 90% precision:", thr)

# ------------------------------------------------------------------ final model, applied to every star
model = lgb.train(params, lgb.Dataset(X, y, weight=w), num_boost_round=300)
model.save_model(f"{C}/star_classifier.txt")
imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
print("top features:", (imp / imp.sum()).round(3).head(10).to_dict())

stars = d[d.hcv_class.isin(["star", "variable star"]) & d.n_primary.notna()].copy()
P = model.predict(stars[FEATURES].astype(float))
stars.loc[stars.index, [f"p_{c}" for c in CLASSES]] = P
stars["predicted_type"] = np.array(CLASSES)[P.argmax(1)]
stars["p_max"] = P.max(1)
stars["confident"] = [thr.get(c) is not None and p >= thr.get(c) for c, p in zip(stars.predicted_type, stars.p_max)]
stars.loc[stars.predicted_type == OTHER, "confident"] = False
# training sources get their out-of-fold score, not one from a model that saw them
oof_df = pd.DataFrame(oof, index=tr.index, columns=[f"p_{c}" for c in CLASSES])
stars.update(oof_df)
both = stars.index.intersection(tr.index)
stars.loc[both, "predicted_type"] = np.array(CLASSES)[oof_df.loc[both].values.argmax(1)]
stars.loc[both, "p_max"] = oof_df.loc[both].values.max(1)
stars["catalogue_type"] = stars.train_label.where(stars.train_label != OTHER)
stars["significant_variability"] = stars.amp_snr >= 5

cols = ["match_id", "ra", "dec", "field_type", "target", "hcv_class", "subclass", "catalogue_type", "label_sources",
        "predicted_type", "p_max", "confident", "significant_variability"] + [f"p_{c}" for c in CLASSES] + \
       ["period_log", "ls_power", "amp", "amp_snr", "colour_per_dex", "n_total"]
res = stars[cols]
res.to_parquet(f"{C}/star_types.parquet", index=False)
res.to_csv(f"{C}/star_types.csv", index=False)

new = res[res.catalogue_type.isna()]
summary = {"n_train": int(len(tr)), "train_counts": tr.train_label.value_counts().to_dict(),
           "cv_report": rep, "confusion": cm.tolist(), "other_weight": OTHER_WEIGHT, "precision_real_ratio": true_prec, "recall_at_threshold": recall_at_thr, "classes": CLASSES, "threshold_90pct_precision": thr,
           "n_scored": int(len(res)), "n_untyped_scored": int(len(new)),
           "untyped_confident": new[new.confident].predicted_type.value_counts().to_dict(),
           "untyped_confident_and_significant": new[new.confident & new.significant_variability]
                                                .predicted_type.value_counts().to_dict(),
           "feature_importance": (imp / imp.sum()).round(4).to_dict()}
json.dump(summary, open(f"{C}/star_classifier_report.json", "w"), indent=1)
print("untyped stars scored:", len(new))
print("confident:", summary["untyped_confident"])
print("confident and significant variability:", summary["untyped_confident_and_significant"])
print(pd.crosstab(new[new.confident].field_type, new[new.confident].predicted_type))

fig, ax = plt.subplots(figsize=(6.5, 5.2))
cmn = cm / cm.sum(1, keepdims=True)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                color="white" if cmn[i, j] > 0.5 else "black")
short = ["RR Lyr", "Cepheid", "Eclipsing", "Long-period", "Other"]
ax.set_xticks(range(len(CLASSES)), short); ax.set_yticks(range(len(CLASSES)), short)
ax.set_xlabel("predicted (field never seen in training)"); ax.set_ylabel("catalogue type (Other = random untyped)")
ax.set_title("HCV star-type classifier, grouped cross-validation", fontsize=9)
fig.tight_layout(); fig.savefig("data/plots/star_classifier_confusion.png", dpi=130)




