# Decision trees, random forests and boosting

Decision trees split the feature space with a sequence of simple questions, such as whether the SYN-error rate exceeds 0.5 or whether more than three logins failed. One tree is easy to read and easy to overfit. Ensembles of trees, built by averaging many randomized trees (random forests) or by adding trees one at a time to reduce a loss (gradient boosting), are among the strongest general-purpose methods for tabular data such as flow records. This lesson builds a split by hand, explains why averaging and boosting work, compares the classifiers of the unit on the course data, and separates global feature importance from the explanation of a single alert.

## Growing a decision tree

A classification tree partitions the feature space into rectangular regions by recursive binary splits of the form \(x_j \le t\). It is grown greedily. At each node, every candidate feature \(j\) and threshold \(t\) is tried, the one that makes the two child nodes purest is kept, and the procedure repeats in each child until a stopping rule applies (a maximum depth, a minimum number of records per leaf, or a pure node). A leaf predicts the share of attacks among the training records that reach it.

Purity is measured by an impurity function of the class shares in a node. For a node in which a share \(p\) of the records are attacks, the Gini impurity, \(1 - p^2 - (1-p)^2\), and the entropy are

\[
\begin{aligned}
G &= 2p(1-p), \\
H &= -p\log_2 p \\
&\quad - (1-p)\log_2(1-p).
\end{aligned} \label{eq:impurity}
\]

Both are zero for a pure node and largest at \(p = 0.5\). A split of a node with \(n\) records into children with \(n_L\) and \(n_R\) records is scored by the decrease in impurity,

\[
\begin{aligned}
\Delta &= I(\text{parent}) \\
&\quad - \frac{n_L}{n}I(\text{left}) - \frac{n_R}{n}I(\text{right}),
\end{aligned} \label{eq:gain}
\]

where \(I\) is \(G\) or \(H\). With entropy, \(\Delta\) is the information gain used by [+@quinlan1986] in the ID3 algorithm.

The features of `flows.csv` follow the KDD Cup 1999 intrusion data, which combines basic features of a connection, traffic features over recent connections to the same host or service (such as `count` and `serror_rate`), and content features such as failed logins [@tavallaee2009]. Consider a node with 100 connections, 20 of them attacks. Two candidate splits are `serror_rate > 0.5`, which sends 25 records (17 attacks) to the right and 75 (3 attacks) to the left, and `count > 40`, which sends 30 records (16 attacks) to the right and 70 (4 attacks) to the left. The table below gives the share of attacks, Gini impurity and entropy of each node.

| Node | Records (attacks) | Attack share | Gini | Entropy (bits) |
|---|---|---|---|---|
| Parent | 100 (20) | 0.200 | 0.320 | 0.722 |
| serror_rate ≤ 0.5 | 75 (3) | 0.040 | 0.077 | 0.242 |
| serror_rate > 0.5 | 25 (17) | 0.680 | 0.435 | 0.904 |
| count ≤ 40 | 70 (4) | 0.057 | 0.108 | 0.316 |
| count > 40 | 30 (16) | 0.533 | 0.498 | 0.997 |

From the table, the split on `serror_rate` leaves a weighted Gini impurity of \(0.75 \times 0.0768\) plus \(0.25 \times 0.4352\), or 0.166, a decrease of 0.154, and a weighted entropy of 0.408, an information gain of 0.314 bits. The split on `count` leaves 0.225 (a decrease of 0.095) and 0.520 bits (a gain of 0.202 bits). Both criteria prefer the split on `serror_rate`. [[fig:u03-tree-split]] draws the chosen split.

::: figure u03-tree-split
The worked split of the text. A node of 100 connections (20 attacks) is split on `serror_rate` at 0.5. Bars inside each node show the share of attacks (red) and normal connections (blue); the numbers give the records, attacks, Gini impurity and entropy of each node. The impurity decreases of equation \eqref{eq:gain} for this split and for the competing split on `count` are printed between the levels. Schematic of a hand computation.
:::

A split depends only on the order of a feature's values, so trees need no scaling or log transforms (Lesson 2.1). Trees handle mixtures of numeric and categorical features and capture interactions, since a split on one feature is followed by different splits in each branch. Scikit-learn's `DecisionTreeClassifier` and `RandomForestClassifier` accept only numbers, so Lab 3a one-hot encodes the categorical columns. They are also unstable, because a small change in the training data can change the top split and with it the entire tree.

## Depth and overfitting

A tree grown until every leaf is pure fits the training data perfectly and generalizes poorly. Lab 3a grows trees of increasing depth on the training days of the course data ([[fig:u03-depth-sweep]]). A tree of depth 1 reaches a test AP of {{res:lab03-models.depth1_test:.3f}}, which is underfitting. Test AP peaks at {{res:lab03-models.depth_best_test:.3f}} at depth {{res:lab03-models.best_depth}}, and a fully grown tree reaches a training AP of {{res:lab03-models.depth_none_train:.2f}} and a test AP of {{res:lab03-models.depth_none_test:.3f}}. Depth, the minimum number of records per leaf, and cost-complexity pruning (`ccp_alpha` in scikit-learn) all limit this growth. They are hyperparameters to be chosen on validation data, never on the test curve shown here (Lesson 2.2).

::: figure u03-depth-sweep
Average precision of a single decision tree on the training days (dashed) and the test days (solid) of Lab 3a, as a function of its maximum depth; "none" is a tree grown until its leaves are pure. Training AP keeps rising with depth, while test AP rises, peaks and declines, the signature of underfitting followed by overfitting. Data from Lab 3a.
:::

## Bagging and random forests

Bagging, introduced by [+@breiman1996], trains each model on a bootstrap sample, \(n\) records drawn with replacement from the \(n\) training records, and aggregates the models. Breiman identified the instability of the base procedure as the vital element; aggregation helps when perturbing the training set changes the predictor a lot. A given record is left out of a bootstrap sample with probability \((1 - 1/n)^n\), which approaches \(e^{-1} \approx 0.368\) as \(n\) grows, so each tree sees about 63% of the distinct records, and the rest serve as out-of-bag test data for that tree.

Averaging helps because it cancels the part of the trees' errors that they do not share. Let the predictions of \(B\) trees at a point be random variables with common variance \(\sigma^2\) and pairwise correlation \(\rho\). The variance of their average is

\[
\begin{aligned}
\mathrm{Var}\Big(\frac{1}{B}\sum_{b=1}^{B}T_b\Big) &= \rho\,\sigma^2 \\
&\quad + \frac{1 - \rho}{B}\,\sigma^2,
\end{aligned} \label{eq:avgvar}
\]

which follows from summing the \(B\) variances and the \(B(B-1)\) covariances \(\rho\sigma^2\) and dividing by \(B^2\). The second term vanishes as \(B\) grows, but the first does not. With \(\rho = 0.3\) and \(B = 300\), the variance falls to \(0.3 + 0.7/300 \approx 0.302\) times that of one tree. Averaging removes neither the shared part of the error nor any bias; if every tree misses the same attacks, so does the forest.

Random forests reduce the first term by decorrelating the trees. [+@breiman2001] grew each tree on a bootstrap sample and, at each node, searched for the best split only among a small random subset of the features. He showed that the generalization error of a forest converges as trees are added, so adding trees does not cause overfitting, and that its accuracy depends on the strength of the individual trees and the correlation between them. In scikit-learn, `max_features` sets the size of the random subset (by default the square root of the number of features for classification), and the forest's probability is the average of the trees' leaf probabilities, a choice that differs from Breiman's majority vote. A forest of fully grown trees fits its training data almost perfectly and still predicts new data well, because the errors of its trees are partly independent and cancel in the average.

::: note Check your understanding
A forest of 500 trees has pairwise correlation \(\rho = 0.5\) between its trees. By how much does adding another 500 trees reduce the variance of its predictions, according to equation \eqref{eq:avgvar}? What would reduce it more?
:::

::: answer
With \(B = 500\) the variance is \(\sigma^2(0.5 + 0.5/500)\), or \(0.501\,\sigma^2\); with \(B = 1{,}000\) it is \(0.5005\,\sigma^2\), a reduction of about 0.1%. Once \(B\) is large, the correlation term dominates. Decorrelating the trees, for example by considering fewer features at each split, reduces \(\rho\) and so the floor of the variance, although each tree becomes somewhat weaker; the best tradeoff is found on validation data.
:::

## Gradient boosting

Boosting builds an additive model in stages. [+@friedman2001] viewed this as gradient descent in the space of functions. Let \(F_{m-1}(\mathbf{x})\) be the ensemble after \(m - 1\) stages, a score whose sigmoid is the predicted probability of attack, and \(L(y, F)\) a differentiable loss. Stage \(m\) computes, for every training record, the negative gradient of the loss with respect to the ensemble's current output,

\[
r_{im} = -\left.\frac{\partial L(y_i, F)}{\partial F}\right|_{F = F_{m-1}(\mathbf{x}_i)}, \label{eq:pseudo}
\]

fits a regression tree \(T_m\) to these pseudo-residuals by least squares, sets the value of each leaf by a line search on the loss, and adds the tree with a learning rate \(\eta\) (Friedman's shrinkage), \(F_m = F_{m-1} + \eta\,T_m\). For the log-loss of Lesson 3.1 with labels \(y \in \{0, 1\}\), the pseudo-residual is \(r_{im} = y_i - p_{i,m-1}\), the gap between the label and the current ensemble's probability, and Friedman approximated the line search in each leaf by a single Newton step, which uses the second derivative of the loss. Each new tree targets the errors of the whole ensemble so far, in proportion to their size. In Friedman's simulations, smaller learning rates gave better performance, with diminishing returns, at the cost of more stages, while large rates overfit as stages were added. The number of stages is therefore chosen by early stopping, which stops adding stages once the loss on validation data no longer improves.

The XGBoost system of [+@chen2016] builds the second derivative into the objective itself. It minimizes a regularized objective with a penalty on the number of leaves and on the leaf values, and a second-order expansion of the loss gives both a score for candidate splits and the optimal value of leaf \(\ell\),

\[
w_\ell^* = -\frac{\sum_{i \in R_\ell} g_i}{\sum_{i \in R_\ell} h_i + \lambda}, \label{eq:leaf}
\]

where \(R_\ell\) is the set of training records in leaf \(\ell\), \(g_i\) and \(h_i\) are the first and second derivatives of the loss for record \(i\) with respect to \(F\), at \(F = F_{m-1}(\mathbf{x}_i)\), and \(\lambda\) is the L2 penalty on leaf values. With \(\lambda = 0\) this is the Newton step of Friedman's algorithm. Scikit-learn's `HistGradientBoostingClassifier` computes leaf values with the same formula.

A worked stage makes this concrete. Take the node of the tree example, 100 records with 20 attacks, as the whole training set. The initial model is the constant log-odds \(F_0 = \log(0.2/0.8) = -1.386\), so every record has \(p = 0.2\). For the log-loss, \(g_i = p_i - y_i\) and \(h_i = p_i(1 - p_i) = 0.16\). Fit a one-split tree on `serror_rate`. The left leaf holds 75 records with 3 attacks, so \(\sum g_i\) is \(72 \times 0.2 - 3 \times 0.8\), or 12, and \(\sum h_i = 75 \times 0.16 = 12\), giving \(w^* = -1.0\) with \(\lambda = 0\). The right leaf holds 25 records with 17 attacks, so \(\sum g_i\) is \(8 \times 0.2 - 17 \times 0.8\), or \(-12\), and \(\sum h_i = 4\), giving \(w^* = 3.0\). With \(\eta = 0.1\), the left records move to \(F_1 = -1.486\) (\(p = 0.184\)) and the right records to \(F_1 = -1.086\) (\(p = 0.252\)).

XGBoost also learns a default direction for missing values at each split and offers an approximate split search based on weighted quantiles. LightGBM [@ke2017] buckets continuous feature values into discrete bins, searches splits over the bins, samples records by gradient size and bundles mutually exclusive features; its authors report training up to over 20 times faster than conventional gradient boosting with almost the same accuracy. Scikit-learn's `HistGradientBoostingClassifier` is a histogram-based implementation inspired by LightGBM. It handles missing values natively and by default stops early on an internal validation split when the training set has more than 10,000 records, as in Lab 3a.

## Why tree ensembles do well on tabular data

[+@grinsztajn2022] benchmarked tree-based models against deep learning architectures on 45 tabular datasets from varied domains. They kept independent and identically distributed data (stream-like datasets and time series were removed), truncated training sets to 10,000 samples, removed missing data, and reduced classification targets to two balanced classes. Tree-based models remained the state of the art on these medium-sized datasets, even without accounting for their speed. The authors attribute the gap to inductive biases. Trees are robust to uninformative features, respect the orientation of the data (each split uses one original feature), and can learn irregular functions. Flow records with a few dozen numeric and categorical features resemble the benchmark datasets, but security data adds heavy class imbalance, drift and adversaries, none of which the benchmark measures.

The comparison dates from 2022, and later work narrows the gap. [+@hollmann2025] report that TabPFN, a transformer trained on millions of synthetic datasets, outperforms all previous methods on datasets with up to 10,000 samples. The TabArena benchmark [@erickson2025] finds that gradient-boosted trees remain strong, that deep learning methods have caught up when they are given larger time budgets and are ensembled, and that foundation models such as TabPFN do especially well on smaller datasets. For security data, test the candidates on your own time-ordered split.

## Comparing the classifiers of the unit

Lab 3a trains seven classifiers on the time-ordered split of the course data, with five seeds for the models that have a random component, and computes a bootstrap interval for AP over test records. [[fig:u03-model-comparison]] and the table below summarize the results.

| Classifier | AP, mean ± sd over seeds | AP, 95% bootstrap interval | Recall at 100 alerts per day |
|---|---|---|---|
| Logistic regression | {{res:lab03-models.ap_lr:.3f}} ± {{res:lab03-models.ap_lr_sd:.3f}} | {{res:lab03-models.boot_lo_lr:.3f}} to {{res:lab03-models.boot_hi_lr:.3f}} | {{res:lab03-models.recall100_lr:.3f}} |
| k-nearest neighbors (k = 25) | {{res:lab03-models.ap_knn:.3f}} ± {{res:lab03-models.ap_knn_sd:.3f}} | {{res:lab03-models.boot_lo_knn:.3f}} to {{res:lab03-models.boot_hi_knn:.3f}} | {{res:lab03-models.recall100_knn:.3f}} |
| SVM, RBF kernel | {{res:lab03-models.ap_svm:.3f}} ± {{res:lab03-models.ap_svm_sd:.3f}} | {{res:lab03-models.boot_lo_svm:.3f}} to {{res:lab03-models.boot_hi_svm:.3f}} | {{res:lab03-models.recall100_svm:.3f}} |
| Gaussian naive Bayes | {{res:lab03-models.ap_gnb:.3f}} ± {{res:lab03-models.ap_gnb_sd:.3f}} | {{res:lab03-models.boot_lo_gnb:.3f}} to {{res:lab03-models.boot_hi_gnb:.3f}} | {{res:lab03-models.recall100_gnb:.3f}} |
| Decision tree (depth 8) | {{res:lab03-models.ap_tree:.3f}} ± {{res:lab03-models.ap_tree_sd:.3f}} | {{res:lab03-models.boot_lo_tree:.3f}} to {{res:lab03-models.boot_hi_tree:.3f}} | {{res:lab03-models.recall100_tree:.3f}} |
| Random forest (300 trees) | {{res:lab03-models.ap_rf:.3f}} ± {{res:lab03-models.ap_rf_sd:.3f}} | {{res:lab03-models.boot_lo_rf:.3f}} to {{res:lab03-models.boot_hi_rf:.3f}} | {{res:lab03-models.recall100_rf:.3f}} |
| Histogram gradient boosting | {{res:lab03-models.ap_hgb:.3f}} ± {{res:lab03-models.ap_hgb_sd:.3f}} | {{res:lab03-models.boot_lo_hgb:.3f}} to {{res:lab03-models.boot_hi_hgb:.3f}} | {{res:lab03-models.recall100_hgb:.3f}} |

The standard deviation over seeds measures only training randomness and is zero for the deterministic models. The bootstrap interval, computed for the model trained with the first seed, resamples test records and reflects the size of the test set; records of one host and day are not independent, so the true uncertainty is larger. The budget covers the four test days together, 400 alerts, so a busy day may take more than 100. Recall within it is the expected value when records tied at the cutoff are alerted in random order. The random forest has the highest AP. Its interval overlaps that of gradient boosting, but overlapping intervals do not show that two models perform alike, because both are scored on the same records. The difference in AP between the two, computed on each resample, has a 95% interval of {{res:lab03-models.ap_gap_lo:.3f}} to {{res:lab03-models.ap_gap_hi:.3f}}, so on these test days the forest's lead is larger than the sampling noise. No model in the table was tuned. The 25 neighbors and the tree depth of 8 are fixed values, and the other models use scikit-learn's defaults apart from the number of trees, so the table compares particular settings, not the best that each method can do. Gaussian naive Bayes is clearly the weakest, and the remaining models lie in between. At 20 alerts per day the budget is too small to separate the models, since recall cannot exceed {{res:lab03-models.recall20_ceiling:.3f}} even when every alert is a real attack, so the table reports a budget of 100 alerts per day instead.

::: figure u03-model-comparison
Average precision on the test days of Lab 3a for the seven classifiers of the unit (bars, mean over five seeds where applicable), with 95% bootstrap intervals over test records for the model trained with the first seed (black lines), and recall within a budget of 100 alerts per day (diamonds, right panel). The dotted line in the left panel is the base rate of the test days. Data from Lab 3a.
:::

The per-family recall at the same budget in the table below, averaged over seeds, shows where the remaining errors are.

| Classifier | scan | brute-force | dos | exfil | c2beacon |
|---|---|---|---|---|---|
| Logistic regression | {{res:lab03-models.fam_scan_lr:.2f}} | {{res:lab03-models.fam_bruteforce_lr:.2f}} | {{res:lab03-models.fam_dos_lr:.2f}} | {{res:lab03-models.fam_exfil_lr:.2f}} | {{res:lab03-models.fam_c2beacon_lr:.2f}} |
| k-nearest neighbors | {{res:lab03-models.fam_scan_knn:.2f}} | {{res:lab03-models.fam_bruteforce_knn:.2f}} | {{res:lab03-models.fam_dos_knn:.2f}} | {{res:lab03-models.fam_exfil_knn:.2f}} | {{res:lab03-models.fam_c2beacon_knn:.2f}} |
| SVM, RBF kernel | {{res:lab03-models.fam_scan_svm:.2f}} | {{res:lab03-models.fam_bruteforce_svm:.2f}} | {{res:lab03-models.fam_dos_svm:.2f}} | {{res:lab03-models.fam_exfil_svm:.2f}} | {{res:lab03-models.fam_c2beacon_svm:.2f}} |
| Gaussian naive Bayes | {{res:lab03-models.fam_scan_gnb:.2f}} | {{res:lab03-models.fam_bruteforce_gnb:.2f}} | {{res:lab03-models.fam_dos_gnb:.2f}} | {{res:lab03-models.fam_exfil_gnb:.2f}} | {{res:lab03-models.fam_c2beacon_gnb:.2f}} |
| Decision tree | {{res:lab03-models.fam_scan_tree:.2f}} | {{res:lab03-models.fam_bruteforce_tree:.2f}} | {{res:lab03-models.fam_dos_tree:.2f}} | {{res:lab03-models.fam_exfil_tree:.2f}} | {{res:lab03-models.fam_c2beacon_tree:.2f}} |
| Random forest | {{res:lab03-models.fam_scan_rf:.2f}} | {{res:lab03-models.fam_bruteforce_rf:.2f}} | {{res:lab03-models.fam_dos_rf:.2f}} | {{res:lab03-models.fam_exfil_rf:.2f}} | {{res:lab03-models.fam_c2beacon_rf:.2f}} |
| Gradient boosting | {{res:lab03-models.fam_scan_hgb:.2f}} | {{res:lab03-models.fam_bruteforce_hgb:.2f}} | {{res:lab03-models.fam_dos_hgb:.2f}} | {{res:lab03-models.fam_exfil_hgb:.2f}} | {{res:lab03-models.fam_c2beacon_hgb:.2f}} |

Every classifier catches most scanning, brute-force and denial-of-service records, and almost none of the {{res:lab03-models.n_test_c2beacon}} command-and-control beacons, which never occur in the training days. Record by record, a beacon looks like ordinary web traffic, and nothing in the training days teaches a classifier to tell the two apart. Detecting beaconing needs different features, such as the regularity of a host's connections over hours, and, for a supervised classifier, labeled examples of the family. Of the {{res:lab03-models.missed_rf:.0f}} test attacks that the random forest misses on average, {{res:lab03-models.missed_rf_c2beacon:.0f}} are beacons, so on this data the largest gain left is in the features and labels for that family, not in another choice of classifier.

A family that is absent from training is not always missed. Lab 3a removes one family at a time from the training days and measures how much of it is still found at the same budget. The random forest finds {{res:lab03-models.unseen_dos_rf:.0%}} of the denial-of-service records without having seen any, because they share high connection counts and SYN-error rates with the scans that remain, but only {{res:lab03-models.unseen_exfil_rf:.0%}} of the exfiltration records. The models also differ. Without scans in the training days, the forest still finds {{res:lab03-models.unseen_scan_rf:.0%}} of the test scans and gradient boosting {{res:lab03-models.unseen_scan_hgb:.0%}}. A supervised classifier finds a new family only as far as its records look more like known attacks than like normal traffic. Holding out a family, as the lab does, shows how far that is.

## What the model learned

Tree ensembles offer two global measures of feature importance. Impurity importance, called Gini importance by [+@strobl2007], adds up, for each feature, the impurity decrease of every split that uses it, weighted by the share of records reaching the split, and averages over trees. It is computed on the training data and is biased. Strobl and colleagues showed in simulations that random forest importance measures are unreliable when the features vary in their scale of measurement or their number of categories, with the Gini importance most strongly biased, because a feature with many possible split points is more likely to produce a good split by chance, as in multiple testing.

Permutation importance, which [+@breiman2001] used to measure variable importance in random forests, permutes the values of one feature in held-out data, breaking its link to the label while keeping its distribution, and measures how much a performance metric drops. The drop says how much this fitted model relies on the column. It does not say how much would be lost by training without it, because a new model can use correlated features instead, which an exercise at the end of Lab 3a lets you check. In the simulations of Strobl and colleagues its average for an uninformative feature was close to zero, but its spread grew with the number of categories, so a single run can still overstate or understate a feature. Lab 3a adds a column of pure noise to the training and test data of a random forest. Its impurity importance is {{res:lab03-models.noise_impurity:.4f}}, ranked {{res:lab03-models.noise_impurity_rank}} of {{res:lab03-models.n_features_noise}} columns and above most of the one-hot indicator columns of the categorical features, while its permutation importance on the test days is {{res:lab03-models.noise_permutation:.4f}}. For the random forest, the model with the highest mean AP, the permutation importances in AP are largest for `{{res:lab03-models.top_perm_feature}}` ({{res:lab03-models.top_perm_value:.3f}}) and `{{res:lab03-models.second_perm_feature}}` ({{res:lab03-models.second_perm_value:.3f}}), as [[fig:u03-importance]] shows. When two features are strongly correlated, permuting one leaves the other to carry the information, so both can look unimportant, and permuting creates combinations of values that never occur in real traffic.

::: figure u03-importance
(a) Permutation importance of each original feature for the random forest of Lab 3a, measured as the drop in test AP when the feature is shuffled (mean over five repetitions, bars; one standard deviation, lines). One-hot columns of a categorical feature are shuffled together. (b) Impurity importance (share of the total impurity decrease on the training data) and permutation importance (drop in test AP) of a forest trained with an added column of random noise, for the fourteen columns with the largest impurity importance. The noise column (highlighted) receives impurity importance comparable to that of several real columns but almost no permutation importance. Data from Lab 3a.
:::

## Explaining one alert

Both importances describe the model as a whole. An analyst triaging an alert needs to know why one particular connection was flagged, and a feature can be globally important and irrelevant for that alert, or globally minor and decisive for it.

Local explanations attribute a single prediction to the features. [+@lundberg2017] consider additive feature attributions, which explain a prediction \(f(\mathbf{x})\) as a base value plus one contribution \(\phi_j\) per feature, and show that, once it is fixed how the model is evaluated when only some features are known, only one such attribution satisfies three properties, namely local accuracy (the contributions sum to the prediction minus the base value), missingness (a feature missing from the input receives no contribution) and consistency (if the model changes so that revealing a feature adds at least as much to the output as before, whatever other features are known, that feature's contribution does not decrease). It is given by the Shapley values of cooperative game theory, which they call SHAP values when the game is defined by conditional expectations of the model's output. For a feature \(j\) in the set \(\mathcal{F}\) of all features,

\[
\begin{aligned}
\phi_j &= \sum_{S \subseteq \mathcal{F} \setminus \{j\}} \frac{|S|!\,(|\mathcal{F}| - |S| - 1)!}{|\mathcal{F}|!} \\
&\quad \times \Big[f_{S \cup \{j\}}(\mathbf{x}) - f_S(\mathbf{x})\Big],
\end{aligned} \label{eq:shapley}
\]

where \(f_S(\mathbf{x})\) is the model's output when only the features in \(S\) are known. Equivalently, \(\phi_j\) is the average, over all orders in which the features could be revealed, of the change in output when feature \(j\) is revealed.

Here is a toy example. A detector's score for a connection is 0 when no features are known (the base value), 0.5 when only its failed-login count is known, 0.3 when only its connection count is known, and 1.0 when both are known; a third feature, the hour, changes nothing. Over the six orders of revealing the three features, failed logins adds 0.5 when revealed before count and 0.7 when revealed after it, so \(\phi_{\text{logins}} = (0.5 + 0.7)/2\), which is 0.6. Count adds 0.3 or 0.5, so \(\phi_{\text{count}} = 0.4\), and \(\phi_{\text{hour}} = 0\). The contributions sum to \(1.0\), the prediction minus the base value. The interaction between the two features, the extra 0.2 that appears only when both are known, is split equally between them.

SHAP values describe the model. They show what it relied on for this alert, which can reveal a shortcut (a template artifact, a leaked column) as well as a genuine indicator. Exact computation over all subsets is exponential in the number of features, so practical tools approximate it or use algorithms specific to a model class, and their results depend on how "unknown" features are filled in. An explanation shown to analysts is also information shown to anyone who can see it, and an attacker who learns which features drive a detector learns what to change.

::: note Check your understanding
In the toy example, the model is changed so that the score with both features known becomes 1.4 instead of 1.0, everything else equal. Recompute \(\phi_{\text{logins}}\) and \(\phi_{\text{count}}\). Which of the three properties does the change illustrate?
:::

::: answer
Failed logins now adds 0.5 when revealed before count and 1.1 when revealed after it, so \(\phi_{\text{logins}} = 0.8\); count adds 0.3 or 0.9, so \(\phi_{\text{count}} = 0.6\). They sum to 1.4, the new prediction minus the base value, which is local accuracy. Both contributions rose because each feature's marginal effect rose or stayed the same in every context, which is the consistency property. A feature whose marginal effect never decreases, in any context, cannot receive a smaller contribution.
:::

## What the lab shows

::: lab lab03-models
:::

Lab 3a runs the comparison of this lesson, the depth sweep and the importance analysis. Try changing `max_features` of the random forest and watch how its AP and the spread over seeds respond.

## Summary

A decision tree chooses each split greedily to maximize the decrease in Gini impurity or entropy, needs no scaling, captures interactions, and overfits as it grows deeper. Bagging averages trees trained on bootstrap samples and helps because trees are unstable; random forests also restrict each split to a random subset of features, which lowers the correlation between trees that averaging cannot remove. Gradient boosting adds trees fitted to the negative gradient of the loss of the whole ensemble, with shrinkage and Newton-step leaf values, and XGBoost adds a regularized second-order objective for choosing splits. Tree ensembles are strong on medium-sized tabular data, but a classifier finds a family that is absent from training only as far as it resembles the attacks it was trained on. Impurity importance favors features with many split points, permutation importance on held-out data is more reliable, and an individual alert needs a local explanation, such as SHAP values or, for a linear model, each coefficient times its feature value.
