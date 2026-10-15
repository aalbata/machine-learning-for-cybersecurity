# Unit 4 exercises

These exercises practice the calculations of Unit 4, connect them to Lab 4, and ask you to design an anomaly detection deployment. Try each one before opening the solution.

## Exercise 1. Lloyd's algorithm by hand

Six records are (0, 0), (1, 0), (0, 1), (5, 5), (6, 5) and (5, 6). Run k-means with \(k = 2\) from the initial centers \(\mu_1 = (0, 0)\) and \(\mu_2 = (1, 0)\). Give the clusters, the centers and the objective \(J\) of equation \eqref{eq:ex-kmeans} after each step, and say when the algorithm stops.

\[
J = \sum_{i} \lVert x_i - \mu_{c(i)} \rVert^2 \label{eq:ex-kmeans}
\]

::: answer
First allocation. The squared distances to \(\mu_1\) and \(\mu_2\) are 0 and 1 for (0, 0), 1 and 0 for (1, 0), 1 and 2 for (0, 1), 50 and 41 for (5, 5), 61 and 50 for (6, 5), and 61 and 52 for (5, 6). Cluster 1 is {(0, 0), (0, 1)} and cluster 2 is {(1, 0), (5, 5), (6, 5), (5, 6)}, with \(J = 0 + 0 + 1 + 41 + 50 + 52 = 144\).

First update. \(\mu_1 = (0, 0.5)\) and \(\mu_2 = (17/4, 16/4) = (4.25, 4)\). The objective falls to \(0.25 + 0.25 + (10.5625 + 16) + (0.5625 + 1) + (3.0625 + 1) + (0.5625 + 4) = 37.25\).

Second allocation. The record (1, 0) is now at squared distance \(1 + 0.25 = 1.25\) from \(\mu_1\) and \(10.5625 + 16 = 26.5625\) from \(\mu_2\), so it moves to cluster 1; the others stay. The three lower records contribute 0.25, 1.25 and 0.25, and the three upper records \(0.5625 + 1 = 1.5625\), \(3.0625 + 1 = 4.0625\) and \(0.5625 + 4 = 4.5625\), for a total of \(J = 11.9375\).

Second update. \(\mu_1 = (1/3, 1/3)\) and \(\mu_2 = (16/3, 16/3)\). Each cluster contributes \(4/3\), so \(J = 8/3 \approx 2.667\).

Third allocation. No record changes cluster, so the algorithm stops. The sequence of objective values, 144, 37.25, 11.9375 and 2.667, never increases, as it must, since each step minimizes \(J\) over either the allocation or the centers with the other held fixed.
:::

## Exercise 2. A silhouette value

For the final clustering of Exercise 1, compute the silhouette \(s(i) = (b(i) - a(i))/\max\{a(i), b(i)\}\) of the record (1, 0), and interpret it.

::: answer
Within its cluster, (1, 0) is at distance 1 from (0, 0) and \(\sqrt{2} \approx 1.414\) from (0, 1), so \(a = (1 + 1.414)/2 \approx 1.207\). To the other cluster, its distances are \(\sqrt{16 + 25} \approx 6.403\) to (5, 5), \(\sqrt{25 + 25} \approx 7.071\) to (6, 5) and \(\sqrt{16 + 36} \approx 7.211\) to (5, 6), so \(b \approx 6.895\). Then \(s = (6.895 - 1.207)/6.895 \approx 0.825\). The record is far closer to its own cluster than to the other one, so it is well placed. On real flow data, where Lab 4's best mean silhouette is {{res:lab04-anomaly.best_silhouette:.2f}}, clusters overlap far more than in this toy example.
:::

## Exercise 3. Principal components and units

Two centered features, measured in the same units, have covariance matrix \(S = \begin{pmatrix} 3 & 1 \\ 1 & 3 \end{pmatrix}\).

1. Find the eigenvalues and eigenvectors, and the share of variance explained by the first component.
2. How many components does a 90% rule keep? A 60% rule?
3. With one component kept, what is the reconstruction error of the centered records (2, 0) and (1, 1)?
4. Now suppose the first feature had been left in units ten times smaller, so that its values are multiplied by 10. Write the new covariance matrix and explain what happens to the first component.

::: answer
1. \((3 - \lambda)^2 - 1 = 0\) gives \(\lambda_1 = 4\) with eigenvector \((1, 1)/\sqrt{2}\) and \(\lambda_2 = 2\) with eigenvector \((1, -1)/\sqrt{2}\). The first component explains \(4/(4 + 2) \approx 66.7\%\).

2. One component explains 66.7%, below 90%, so the 90% rule keeps both components. One component already reaches 60%, so the 60% rule keeps one.

3. The reconstruction error is the squared score on the dropped component, \(((x_1 - x_2)/\sqrt{2})^2\). For (2, 0) it is \((2/\sqrt{2})^2 = 2\). For (1, 1) it is 0, because the record lies on the first axis.

4. Multiplying the first feature by 10 multiplies its variance by 100 and its covariance with the second feature by 10, so \(S = \begin{pmatrix} 300 & 10 \\ 10 & 3 \end{pmatrix}\). Its eigenvalues are about 300.34 and 2.66, and the first component, which now explains about 99.1% of the variance, points almost exactly along the first feature (its loading on the second feature is about 0.034). The analysis is now dominated by a choice of units, which is why features are standardized, after a log transform for heavy-tailed counts, before PCA.
:::

## Exercise 4. Isolation forest scores and the contamination parameter

An isolation forest is built with subsamples of \(n = 64\) records.

1. Compute \(c(64)\) using \(H(i) \approx \ln i + 0.5772\).
2. Compute the scores of records with average path lengths 3 and 9.
3. A colleague fits the same forest (same data, same `random_state`) with `contamination=0.01` and with `contamination=0.05` and reports that the second "detects more attacks". Is that a statement about the detector's quality?

::: answer
1. \(H(63) \approx \ln 63 + 0.5772 = 4.1431 + 0.5772 = 4.7203\), so \(c(64) = 2 \times 4.7203 - 2 \times 63/64 = 9.4406 - 1.9688 \approx 7.472\).

2. \(2^{-3/7.472} \approx 0.757\) and \(2^{-9/7.472} \approx 0.434\). The first record is isolated quickly and scores well above 0.5; the second needs more splits than an average record and looks normal.

3. No. The scores returned by `score_samples` are identical in the two fits; `contamination` only moves the threshold `offset_`, so the second setting flags more records, about 5% instead of 1% of the training data. It catches more attacks and also raises more false alerts, and every ranking metric, such as AP or precision at k, is unchanged. Lab 4 shows the same effect. The scores are identical, and the number of test alerts changes from {{res:lab04-anomaly.if_alerts_auto:,}} to {{res:lab04-anomaly.if_alerts_10:,}}. The comparison that matters is precision and recall at the number of alerts the team can investigate.
:::

## Exercise 5. Precision at k under a budget

A four-day test period contains 12,000 connection records, of which 60 are attacks. The team can investigate 30 alerts a day. A detector's 120 highest-scored records contain 45 attacks.

1. Compute precision at 120 and recall at the budget.
2. What is the highest precision at 120 any detector could reach on this period, and what would a random ranking achieve on average?
3. Is precision at 120 a good way to compare this detector with another one on a period with 300 attacks?

::: answer
1. \(P@120 = 45/120 = 0.375\) and recall \(= 45/60 = 0.75\).

2. There are only 60 attacks, so at most 60 of the 120 alerts can be attacks, and \(P@120 \le 60/120 = 0.5\). A random ranking has expected precision equal to the base rate, \(60/12{,}000 = 0.005\). The detector reaches three quarters of the maximum possible precision and is 75 times better than random.

3. Not directly. With 300 attacks the cap \(\min(1, A/k)\) is 1 instead of 0.5, so the same detector would reach a higher precision at 120 on the second period simply because attacks are more common there. Compare detectors on the same period, or report precision together with the number of attacks (or the maximum achievable precision) and recall at the budget.
:::

## Exercise 6. Reading Lab 4

In Lab 4 the isolation forest's AP is {{res:lab04-anomaly.ap_iforest_novelty:.3f}} when it is trained on normal records and {{res:lab04-anomaly.ap_iforest_contaminated:.3f}} when trained on all records, while LOF's falls from {{res:lab04-anomaly.ap_lof_novelty:.3f}} to {{res:lab04-anomaly.ap_lof_contaminated:.3f}}. Using the per-family recall at the budget printed in section 9 of the lab, explain what happens to denial-of-service records in each case, and propose one change to the LOF setup that might reduce its sensitivity to contamination. Then write the code that tests your proposal.

::: answer
For LOF, the recall of denial of service among the top 100 falls from {{res:lab04-anomaly.recall_dos_lof_novelty:.2f}} with clean training data to {{res:lab04-anomaly.recall_dos_lof_contaminated:.2f}} with contaminated data. The training period contains denial-of-service records from days 2 and 6. When they are part of the training data, a test denial-of-service record finds them among its 20 nearest neighbors, its local density is similar to theirs, and its LOF is close to 1. For the isolation forest the recall of this family is {{res:lab04-anomaly.recall_dos_iforest_novelty:.2f}} in the clean setting and {{res:lab04-anomaly.recall_dos_iforest_contaminated:.2f}} in the contaminated one. Each tree sees only 256 random training records, so a few hundred training attacks are rarely numerous enough in a subsample to shield similar test records. In this data their presence even raised the recall of denial of service.

One proposal is to increase `n_neighbors` well above the size of the attack groups in the training data, so that each neighborhood is dominated by normal records. Another is to fit LOF on a random subsample of the training data, in the spirit of the isolation forest. The test below reuses the lab's variables and takes a minute or two on a laptop CPU.

```python
for k in (20, 100, 300):
    lof = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(Z[settings["contaminated"]])
    s = -lof.score_samples(Z_test)
    print(k, round(average_precision_score(y_test, s), 3))
```

Whatever the printed values, the comparison must be made on the test period only after fixing the candidate values in advance, or on a separate validation period, so that the choice of `n_neighbors` is not tuned on the test data (Lesson 2.2).
:::

## Exercise 7. Designing a deployment

A company wants to add an anomaly detector to its network monitoring. Analysts can investigate 40 alerts a day. Nobody has labeled past traffic, backups run every night, and the IT team runs a vulnerability scanner every second week. Describe, in a few paragraphs, how you would train, threshold and evaluate the detector, and how you would handle the backups and the scanner.

::: answer
A reasonable design has five parts. For the data, use flow features with log transforms and standardization fitted on a training window of a few weeks, and remove exact duplicates first. Since nobody has labeled the traffic, the training data is contaminated; prefer a detector that tolerated contamination in an offline test (in Lab 4, the isolation forest), or invest a few analyst days in reviewing a sample of the training window and removing obvious attacks, which turns outlier detection into approximate novelty detection.

For the threshold, rank each day's records by score and alert on the top 40, or carry over the 40th-highest score of the previous day as the threshold. Do not set `contamination` to a guessed attack rate.

Known benign behavior needs explicit treatment. Backups and the scanner are rare and unusual, so they will fill the top of the list (Lab 4 shows this for backups and for the misconfigured service). Handle them with knowledge, not with a different algorithm. Maintain an allow-list of the backup hosts and time windows and of the scanner's address and schedule, and score those records separately or not at all. Revisit the list when the schedule changes, and alert if the scanner's address appears outside its window, since an attacker may try to hide behind it.

For evaluation, record the analyst verdict for every alert, which gives precision at 40 each day at no extra cost. Estimate recall by reviewing a small random sample of unflagged records periodically, and inject or replay known attack traffic (red-team exercises) to measure per-family detection. Report precision at the budget and per-family recall, not only AP.

For maintenance, retrain on a rolling window that excludes alerts confirmed as attacks and anything not yet reviewed near the threshold, so that undetected attacks are not learned as normal, and monitor the score distribution for drift.
:::
