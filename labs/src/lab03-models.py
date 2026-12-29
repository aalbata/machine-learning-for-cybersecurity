# %% [markdown]
# # Lab 3a. Comparing classifiers on a time-ordered split
#
# This lab trains the supervised models of Unit 3 on the same data and the same time-ordered split, and compares them the way a security team would, by average precision (AP), by the share of attacks caught within an alert budget, and by attack family. It then looks inside the highest-scoring model with permutation importance and shows over- and underfitting by varying the depth of a decision tree. It runs in a few minutes on a laptop CPU.
#
# You will:
#
# 1. prepare the features once, fitting every preprocessing step on the training days only;
# 2. train seven classifiers and compare them over five seeds;
# 3. measure recall per attack family within an alert budget, also for a family that is missing from the training days;
# 4. compute permutation importance for the model with the highest AP, and compare it with impurity importance;
# 5. sweep the depth of a decision tree and the regularization strength of a logistic regression;
# 6. draw the decision boundaries of four models on two features.
#
# The data is synthetic (Lesson 1.3). Training uses days 0 to 9 and testing days 10 to 13, after removing duplicated records (Lesson 2.2).

# %%
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

LOCAL = "../../data/flows.csv"
URL = "https://raw.githubusercontent.com/aalbata/machine-learning-for-cybersecurity/main/data/flows.csv"
flows = pd.read_csv(LOCAL if os.path.exists(LOCAL) else URL).drop_duplicates().reset_index(drop=True)
train = flows[flows["day"] <= 9]
test = flows[flows["day"] >= 10]
ytr = train["label"].to_numpy()
yte = test["label"].to_numpy()
family = test["attack_type"].to_numpy()
SEEDS = [0, 1, 2, 3, 4]
print(f"training records {len(train):,} ({ytr.sum()} attacks), test records {len(test):,} ({yte.sum()} attacks)")
print(test["attack_type"].value_counts().to_dict())

# %% [markdown]
# ## 1. Features
#
# The skewed duration, byte, packet and connection-count columns (`duration`, `src_bytes`, `dst_bytes`, `packets`, `count`, `srv_count`) are log-transformed, every numeric column is standardized, and the categorical columns are one-hot encoded. The scaling matters for logistic regression, k-nearest neighbors and the support vector machine; it is harmless for the tree models, whose splits depend only on the order of the values.

# %%
skewed = ["duration", "src_bytes", "dst_bytes", "packets", "count", "srv_count"]
plain = ["failed_logins", "serror_rate", "rerror_rate", "same_srv_rate", "dst_host_count", "hour"]
categorical = ["protocol", "service", "site"]
prep = ColumnTransformer([
    ("log", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), skewed),
    ("num", StandardScaler(), plain),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
]).fit(train)
Xtr = prep.transform(train)
Xte = prep.transform(test)
feature_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
print(Xtr.shape, Xte.shape)

# %% [markdown]
# ## 2. Seven classifiers
#
# Each model outputs a score for every test record; for the support vector machine the score is the value of its decision function, which is proportional to the signed distance from the separating hyperplane in the kernel's feature space, for naive Bayes it is the log-odds of an attack, and for the others it is a predicted probability. AP and recall within a budget depend only on the ranking, so these kinds of score can be compared. The log-odds rank the records as the probability does, but they keep the order of records whose probability is so close to 1 that floating point rounds it to exactly 1. Models with a random component (the decision tree's tie-breaking, the forest's bootstrap samples and feature subsets, gradient boosting's early-stopping split) are trained with five seeds. The others are deterministic, so their standard deviation is zero.
#
# The alert budget is expressed per day and applied to the four test days together, so a busy day can take more than its share. At 20 alerts per day (80 over the four test days), almost every model fills the budget with real attacks, so recall is capped at 80 divided by the number of test attacks and says little about the differences between models. We therefore also report recall at 100 alerts per day.
#
# Several models give many records exactly the same score (a k-NN score is a multiple of 1/25, and a tree gives every record in a leaf the same probability). When the records tied at the cutoff do not all fit in the budget, which of them are alerted is arbitrary. The function `recall_at` therefore reports the expected recall when ties are broken at random, counting each tied record as a fraction of an alert.

# %%
def make(name, seed):
    return {
        "logistic regression": LogisticRegression(max_iter=10000, tol=1e-8),
        "k-nearest neighbors": KNeighborsClassifier(n_neighbors=25),
        "SVM (RBF kernel)": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "Gaussian naive Bayes": GaussianNB(),
        "decision tree": DecisionTreeClassifier(max_depth=8, random_state=seed),
        "random forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "gradient boosting": HistGradientBoostingClassifier(random_state=seed),
    }[name]


RANDOM = {"decision tree", "random forest", "gradient boosting"}
NAMES = ["logistic regression", "k-nearest neighbors", "SVM (RBF kernel)", "Gaussian naive Bayes",
         "decision tree", "random forest", "gradient boosting"]
n_days = test["day"].nunique()


def score_of(model, X):
    if isinstance(model, GaussianNB):
        joint = model.predict_joint_log_proba(X)
        return joint[:, 1] - joint[:, 0]
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def recall_at(score, k):
    """Expected recall when the k highest-scoring records are alerted and ties at the cutoff are broken at random."""
    cutoff = np.sort(score)[::-1][k - 1]
    above = score > cutoff
    tied = score == cutoff
    alert = above.astype(float)
    alert[tied] = (k - above.sum()) / tied.sum()
    return alert[yte == 1].mean(), alert


rows, scores0, seconds = [], {}, {}
for name in NAMES:
    t0 = time.time()
    for s in (SEEDS if name in RANDOM else [0]):
        model = make(name, s).fit(Xtr, ytr)
        sc = score_of(model, Xte)
        r20, _ = recall_at(sc, 20 * n_days)
        r100, alert = recall_at(sc, 100 * n_days)
        rows.append(dict(model=name, seed=s, ap=average_precision_score(yte, sc), recall20=r20, recall100=r100,
                         **{f"fam_{f}": alert[family == f].mean() for f in ["scan", "bruteforce", "dos", "exfil", "c2beacon"]}))
        if s == 0:
            scores0[name] = sc
            if name == "Gaussian naive Bayes":
                nb_prob = model.predict_proba(Xte)[:, 1]
    seconds[name] = time.time() - t0
runs = pd.DataFrame(rows)
table = runs.groupby("model", sort=False).agg(ap=("ap", "mean"), ap_sd=("ap", "std"),
                                              recall20=("recall20", "mean"),
                                              recall100=("recall100", "mean"), recall100_sd=("recall100", "std")).fillna(0.0)
table["seconds"] = pd.Series(seconds)
print(table.round(3).to_string())
print(f"ceiling on recall at 20 alerts per day: {20 * n_days / yte.sum():.3f}")
nb_one = nb_prob == 1
nb_prob_ap = average_precision_score(yte, nb_prob)
print(f"naive Bayes: the probability is exactly 1 for {nb_one.sum()} test records, {yte[nb_one].sum()} of them attacks; "
      f"ranked by it, AP would be {nb_prob_ap:.3f}")

# %% [markdown]
# The standard deviation over seeds measures only the randomness inside training. It says nothing about how much the scores would change on other test days. A rough view of that second source of uncertainty is a bootstrap over test records, which resamples the test set with replacement many times and recomputes AP. Records from the same host and day are not independent, so the interval below is too narrow, but it shows which differences are large compared with the sampling noise. The bootstrap uses the models trained with the first seed, so for the three models with a random component the AP printed below differs slightly from the mean over seeds in the table above.

# %%
rng = np.random.default_rng(0)
boot_idx = [rng.integers(0, len(yte), len(yte)) for _ in range(200)]
boot = {}
for name, sc in scores0.items():
    vals = [average_precision_score(yte[i], sc[i]) for i in boot_idx]
    boot[name] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
    print(f"{name:<22} AP {average_precision_score(yte, sc):.3f}  bootstrap 95% interval {boot[name][0]:.3f} to {boot[name][1]:.3f}")

# Every model is scored on the same resampled records, so two models are compared through their difference.
first, second = table["ap"].nlargest(2).index
gap = [average_precision_score(yte[i], scores0[first][i]) - average_precision_score(yte[i], scores0[second][i])
       for i in boot_idx]
gap_lo, gap_hi = (float(v) for v in np.percentile(gap, [2.5, 97.5]))
print(f"{first} minus {second}: 95% interval of the difference in AP {gap_lo:.3f} to {gap_hi:.3f}")

# %% [markdown]
# ## 3. Recall by attack family
#
# The table gives the share of each family's test records that fall inside the budget of 100 alerts per day, averaged over seeds. The `c2beacon` family never occurs in the training days.

# %%
fam_table = runs.groupby("model", sort=False)[[c for c in runs.columns if c.startswith("fam_")]].mean()
fam_table.columns = [c[4:] for c in fam_table.columns]
print(fam_table.round(2).to_string())

# %% [markdown]
# Every model catches most scans, brute-force attempts and denial-of-service records within the budget, and almost no command-and-control beacons. The beacons resemble ordinary web traffic in each single record, and detecting them needs features that describe a host's behavior over time, such as the regularity of its connections.
#
# Is a family always missed when it is absent from the training days? The next cell removes one family at a time from the training days, trains the three models with the highest AP again, and measures how much of the removed family they still find in the test days at the same budget.

# %%
unseen = {}
for f in ["dos", "scan", "bruteforce", "exfil"]:
    kept = (train["attack_type"] != f).to_numpy()
    prep_f = clone(prep).fit(train[kept])
    X_kept, X_test = prep_f.transform(train[kept]), prep_f.transform(test)
    for name in ["random forest", "gradient boosting", "SVM (RBF kernel)"]:
        found = []
        for s in (SEEDS if name in RANDOM else [0]):
            _, alert = recall_at(score_of(make(name, s).fit(X_kept, ytr[kept]), X_test), 100 * n_days)
            found.append(alert[family == f].mean())
        unseen[(name, f)] = float(np.mean(found))
unseen_table = pd.Series(unseen).unstack()[["dos", "scan", "bruteforce", "exfil"]]
print("recall of each family when it is removed from the training days")
print(unseen_table.round(2).to_string())
missed = (1 - runs.loc[runs["model"] == "random forest", ["recall100", "fam_c2beacon"]].mean()) * [yte.sum(), (family == "c2beacon").sum()]
print(f"attacks missed by the random forest with all families in training: {missed.iloc[0]:.0f} on average, {missed.iloc[1]:.0f} of them beacons")

# %% [markdown]
# Most of the denial-of-service records are found by models that never saw one, because they share high connection counts and SYN-error rates with the scans that remain in the training days. Little is found of exfiltration, which resembles the nightly backups more than any other attack. The models also differ. Without scans in the training days, gradient boosting finds almost none of them, while the other two find most. A supervised classifier finds a new family only as far as its records look more like known attacks than like normal traffic, and holding out a family, as here, is the way to find out how far that is.
#
# ## 4. What does the highest-scoring model rely on?
#
# The model with the highest mean AP is examined next. Its bootstrap interval in the printout above overlaps that of the model with the second-highest mean AP, but overlapping intervals do not show that two models perform alike. Both are scored on the same resampled records, and the interval of their difference, in the last line of the printout, lies above zero, so on these test days the lead is larger than the sampling noise. None of the models was tuned, and tuning could change the order. Permutation importance shuffles one column of the test data at a time and measures how much AP drops. The shuffle breaks the link between that column and the label while keeping its distribution. One-hot columns of the same categorical feature are shuffled together, by permuting the original column before preprocessing.

# %%
best = table["ap"].idxmax()
print("highest mean AP:", best)
raw_cols = skewed + plain + categorical
best_pipe = make_pipeline(prep, make(best, 0)).fit(train, ytr)
pi = permutation_importance(best_pipe, test[raw_cols], yte, scoring="average_precision", n_repeats=5,
                            random_state=0)
perm = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=raw_cols).sort_values("mean", ascending=False)
print(perm.round(4).to_string())

# %% [markdown]
# A random forest also reports impurity importance, the total decrease in Gini impurity produced by splits on each feature, averaged over trees. It is computed on the training data and is known to favor features with many distinct values. To see this, we add a column of pure noise to the training and test data, train the forest again, and compare both importances for the noise column.

# %%
noise_rng = np.random.default_rng(1)
Xtr_n = np.hstack([Xtr, noise_rng.normal(size=(len(Xtr), 1))])
Xte_n = np.hstack([Xte, noise_rng.normal(size=(len(Xte), 1))])
names_n = feature_names + ["noise"]
rf_noise = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0).fit(Xtr_n, ytr)
imp_impurity = pd.Series(rf_noise.feature_importances_, index=names_n)
pi_n = permutation_importance(rf_noise, Xte_n, yte, scoring="average_precision", n_repeats=5, random_state=0)
imp_perm = pd.Series(pi_n.importances_mean, index=names_n)
compare = pd.DataFrame({"impurity": imp_impurity, "permutation": imp_perm}).sort_values("impurity", ascending=False)
print(compare.head(12).round(4).to_string())
noise_rank = int((imp_impurity > imp_impurity["noise"]).sum()) + 1
print(f"noise column: impurity importance {imp_impurity['noise']:.4f} (rank {noise_rank} of {len(names_n)}), "
      f"permutation importance {imp_perm['noise']:.4f}")
print(f"AP of the forest with the noise column: {average_precision_score(yte, rf_noise.predict_proba(Xte_n)[:, 1]):.3f}")

# %% [markdown]
# The noise column receives a clearly positive impurity importance, because a forest of deep trees finds many splits on a continuous column that reduce impurity in the training data by chance. Its permutation importance on the test data is close to zero. Neither number explains an individual alert; Lesson 3.3 discusses methods that do.
#
# ## 5. Underfitting and overfitting
#
# A decision tree's depth controls its complexity. The next cell trains trees of increasing depth and reports AP on the training days and on the test days.

# %%
depths = list(range(1, 21)) + [None]
depth_train, depth_test = [], []
for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)
    depth_train.append(average_precision_score(ytr, tree.predict_proba(Xtr)[:, 1]))
    depth_test.append(average_precision_score(yte, tree.predict_proba(Xte)[:, 1]))
for d, a, b in zip(depths, depth_train, depth_test):
    print(f"depth {str(d):>4}: train AP {a:.3f}  test AP {b:.3f}")
best_depth = depths[int(np.argmax(depth_test))]

# %% [markdown]
# Training AP rises toward 1 as the tree grows, because a deep enough tree can isolate every training record. Test AP first rises (shallow trees underfit) and then falls (deep trees fit noise in the training days). Choosing the depth by the test curve, as the printout invites, would be data snooping; in practice you would choose it on validation days or by time-ordered cross-validation within the training days (Lesson 2.2).
#
# The same tradeoff appears in logistic regression through the regularization strength. Scikit-learn's parameter `C` is the inverse of the penalty weight, so a small `C` means strong regularization. The next cell fits L2- and L1-penalized models over a range of `C` and records the coefficients of the numeric features. The L2 fits use a tight solver tolerance (`tol=1e-8`) so that the coefficients are close to the exact optimum (with the default tolerance the optimizer stops early and the paths wiggle); the same setting is used for the logistic regression of the comparison above. The L1 fits use the `liblinear` solver, which also penalizes the intercept, so their predicted probabilities are too high at small `C`. The first two features to enter are the same when the intercept is not penalized.

# %%
Cs = np.logspace(-4, 2, 13)
numeric_idx = list(range(len(skewed) + len(plain)))
path = {"l2": [], "l1": []}
path_ap = {"l2": [], "l1": []}
path_ap_train = {"l2": [], "l1": []}
for penalty in ["l2", "l1"]:
    for C in Cs:
        solver = "lbfgs" if penalty == "l2" else "liblinear"
        lr = LogisticRegression(C=C, l1_ratio=0 if penalty == "l2" else 1, solver=solver, max_iter=20000,
                                tol=1e-8 if penalty == "l2" else 1e-4, random_state=0).fit(Xtr, ytr)
        path[penalty].append(lr.coef_[0][numeric_idx].tolist())
        path_ap[penalty].append(average_precision_score(yte, lr.predict_proba(Xte)[:, 1]))
        path_ap_train[penalty].append(average_precision_score(ytr, lr.predict_proba(Xtr)[:, 1]))
    nz = [int(np.sum(np.abs(np.array(c)) > 1e-8)) for c in path[penalty]]
    print(penalty, "test AP:", np.round(path_ap[penalty], 3))
    if penalty == "l1":
        print("l1 nonzero numeric coefficients:", nz)

lr_default = LogisticRegression(max_iter=10000, tol=1e-8).fit(Xtr, ytr)
coef = pd.Series(lr_default.coef_[0], index=feature_names)
print(coef[[feature_names[i] for i in numeric_idx]].sort_values().round(2).to_string())

# %% [markdown]
# With standardized features, a coefficient is the change in the log-odds of an attack for a one-standard-deviation increase in that feature, holding the others fixed. For the six log-transformed columns (`duration`, `src_bytes`, `dst_bytes`, `packets`, `count`, `srv_count`), the feature is \(\log(1 + x)\), where \(x\) is the raw value, so the increase is one standard deviation of \(\log(1 + x)\). Correlated features share their effect, so a single coefficient can be small or even have an unexpected sign while the group matters.
#
# ## 6. Decision boundaries on two features
#
# To see how the models carve up the feature space, we keep two features, \(\log(1 + \text{count})\) and `serror_rate` (the share of connections with SYN errors), and train four models on them. The plot shows the predicted probability of an attack over a grid, with a sample of training records. The support vector machine has no probabilities of its own, so `CalibratedClassifierCV` adds them by Platt scaling (Lesson 2.3).

# %%
two = ["count", "serror_rate"]


def two_features(df):
    return np.column_stack([np.log1p(df["count"].to_numpy()), df["serror_rate"].to_numpy()])


Z_tr = two_features(train)
scaler2 = StandardScaler().fit(Z_tr)
g0 = np.linspace(0, np.log1p(train["count"].max()) * 1.02, 80)
g1 = np.linspace(0, 1, 80)
G0, G1 = np.meshgrid(g0, g1)
grid = scaler2.transform(np.column_stack([G0.ravel(), G1.ravel()]))
boundary_models = {
    "k-nearest neighbors (k=25)": KNeighborsClassifier(n_neighbors=25),
    "SVM (RBF kernel)": CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale"), ensemble=False),
    "Gaussian naive Bayes": GaussianNB(),
    "decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=0),
}
sub = np.random.default_rng(0).choice(len(Z_tr), 6000, replace=False)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
grid_prob = {}
for ax, (name, m) in zip(axes, boundary_models.items()):
    m.fit(scaler2.transform(Z_tr[sub]), ytr[sub])
    P = m.predict_proba(grid)[:, 1].reshape(G0.shape)
    grid_prob[name] = P
    ax.contourf(G0, G1, P, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.7)
    pts = sub[:1500]
    ax.scatter(Z_tr[pts, 0], Z_tr[pts, 1], c=np.where(ytr[pts] == 1, "k", "w"), s=6, edgecolors="k", linewidths=0.2)
    ax.set_title(name)
    ax.set_xlabel("log(1 + count)")
axes[0].set_ylabel("serror_rate")
plt.tight_layout()
plt.show()

# %% [markdown]
# k-nearest neighbors and the tree follow the data locally, the tree with axis-parallel steps. The RBF support vector machine draws a smooth curved boundary. Gaussian naive Bayes models each feature with one normal distribution per class, so its boundary is a smooth quadratic curve that can misplace clusters that are not bell-shaped.
#
# ## Try this
#
# - Change `n_neighbors` to 1 and to 200. Predict which way AP moves in each case before running.
# - Give the logistic regression `class_weight="balanced"`. Does its AP change much? Does its mean predicted probability (Lesson 2.3)?
# - Remove `serror_rate` from the features and retrain the forest. Is the drop in AP close to the permutation importance printed above? Compare means over several seeds, because single forests differ by a few hundredths.
#
# ## Results summary
#
# These are the numbers quoted in the lesson text and the data used for the figures.

# %%
short = {"logistic regression": "lr", "k-nearest neighbors": "knn", "SVM (RBF kernel)": "svm",
         "Gaussian naive Bayes": "gnb", "decision tree": "tree", "random forest": "rf", "gradient boosting": "hgb"}
results = {
    "n_train": int(len(train)), "n_test": int(len(test)),
    "n_train_attacks": int(ytr.sum()), "n_test_attacks": int(yte.sum()),
    "n_test_c2beacon": int((family == "c2beacon").sum()),
    "recall20_ceiling": float(20 * n_days / yte.sum()),
    "best_model": best,
    "best_depth": str(best_depth),
    "noise_impurity": float(imp_impurity["noise"]),
    "noise_impurity_rank": noise_rank,
    "noise_permutation": float(imp_perm["noise"]),
    "n_features_noise": len(names_n),
    "top_perm_feature": perm.index[0],
    "top_perm_value": float(perm["mean"].iloc[0]),
    "second_perm_feature": perm.index[1],
    "second_perm_value": float(perm["mean"].iloc[1]),
    "depth1_test": float(depth_test[0]), "depth1_train": float(depth_train[0]),
    "depth_best_test": float(max(depth_test)),
    "depth_none_test": float(depth_test[-1]), "depth_none_train": float(depth_train[-1]),
    "l1_nonzero_smallest_C": int(np.sum(np.abs(np.array(path["l1"][0])) > 1e-8)),
    "path_C_min": float(Cs[0]), "path_C_max": float(Cs[-1]),
    "path_ap_l2_min_C": float(path_ap["l2"][0]), "path_ap_l2_max_C": float(path_ap["l2"][-1]),
    "path_ap_l2_C1": float(path_ap["l2"][list(Cs).index(1.0)]),
    "path_ap_train_l2_max_C": float(path_ap_train["l2"][-1]),
}
first_nz = next(i for i, c in enumerate(path["l1"]) if np.any(np.abs(np.array(c)) > 1e-8))
results["ap_gap_lo"], results["ap_gap_hi"] = gap_lo, gap_hi
results["l1_first_C"] = float(Cs[first_nz])
results["l1_first_features"] = " and ".join(f"`{feature_names[numeric_idx[j]]}`" for j in np.flatnonzero(np.abs(np.array(path["l1"][first_nz])) > 1e-8))
results["l1_first_count"] = int(np.sum(np.abs(np.array(path["l1"][first_nz])) > 1e-8))
for name, s in short.items():
    results[f"ap_{s}"] = float(table.loc[name, "ap"])
    results[f"ap_{s}_sd"] = float(table.loc[name, "ap_sd"])
    results[f"recall20_{s}"] = float(table.loc[name, "recall20"])
    results[f"recall100_{s}"] = float(table.loc[name, "recall100"])
    results[f"recall100_{s}_sd"] = float(table.loc[name, "recall100_sd"])
    results[f"boot_lo_{s}"] = boot[name][0]
    results[f"boot_hi_{s}"] = boot[name][1]
    results[f"seconds_{s}"] = float(seconds[name])
    for f in fam_table.columns:
        results[f"fam_{f}_{s}"] = float(fam_table.loc[name, f])
for f in [c for c in skewed + plain if c != "hour"]:
    results[f"coef_{f}"] = float(coef[f])
for (name, f), v in unseen.items():
    results[f"unseen_{f}_{short[name]}"] = v
results["missed_rf"], results["missed_rf_c2beacon"] = float(missed.iloc[0]), float(missed.iloc[1])
results["gnb_prob_one"], results["gnb_prob_one_attacks"] = int(nb_one.sum()), int(yte[nb_one].sum())
results["ap_gnb_prob"] = float(nb_prob_ap)
results["l1_srv_count_last_zero_C"] = float(max(C for C, c in zip(Cs, path["l1"]) if abs(c[(skewed + plain).index("srv_count")]) <= 1e-8))
results["corr_count_srv_count"] = float(np.corrcoef(Xtr[:, feature_names.index("count")], Xtr[:, feature_names.index("srv_count")])[0, 1])
for k_, v in results.items():
    print(f"{k_:<26} {v}")

export = {
    "models": [{"name": n, "ap": float(table.loc[n, "ap"]), "ap_sd": float(table.loc[n, "ap_sd"]),
                "recall100": float(table.loc[n, "recall100"]), "recall100_sd": float(table.loc[n, "recall100_sd"]),
                "boot": list(boot[n])} for n in NAMES],
    "family": {n: {f: float(fam_table.loc[n, f]) for f in fam_table.columns} for n in NAMES},
    "perm": {"features": list(perm.index), "mean": [float(v) for v in perm["mean"]], "sd": [float(v) for v in perm["sd"]]},
    "noise_compare": {"features": list(compare.index), "impurity": [float(v) for v in compare["impurity"]],
                      "permutation": [float(v) for v in compare["permutation"]]},
    "depth": {"depths": [str(d) for d in depths], "train": [float(v) for v in depth_train], "test": [float(v) for v in depth_test]},
    "path": {"C": [float(c) for c in Cs], "features": [feature_names[i] for i in numeric_idx],
             "l2": path["l2"], "l1": path["l1"], "ap_l2": [float(v) for v in path_ap["l2"]],
             "ap_l1": [float(v) for v in path_ap["l1"]], "ap_train_l2": [float(v) for v in path_ap_train["l2"]],
             "ap_train_l1": [float(v) for v in path_ap_train["l1"]]},
    "boundary": {"g0": [float(v) for v in g0], "g1": [float(v) for v in g1],
                 "prob": {n: np.round(P, 4).tolist() for n, P in grid_prob.items()},
                 "points": {"x": [float(v) for v in Z_tr[sub[:1500], 0]], "y": [float(v) for v in Z_tr[sub[:1500], 1]],
                            "label": [int(v) for v in ytr[sub[:1500]]]}},
}

# When the course build runs this notebook, it saves the numbers for the lesson pages.
if os.environ.get("COURSE_RESULTS"):
    import json
    with open(os.environ["COURSE_RESULTS"], "w") as f:
        json.dump({"results": results, "data": export}, f)
