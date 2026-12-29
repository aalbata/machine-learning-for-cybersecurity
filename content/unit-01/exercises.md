# Unit 1 exercises

These exercises practice the calculations of Lesson 1.2, the combination of detectors from Lesson 1.1, and the workflow and dataset of Lesson 1.3. Work each one before opening its solution. Exercises 4 and 5 use the course dataset and Lab 1.

## Exercise 1. Precision at a realistic base rate

A detector has a true positive rate of 0.95 and a false positive rate of 0.002. It inspects 200,000 connections a day, and one connection in 20,000 is an attack.

(a) How many attacks occur per day, and how many true and false alerts does the detector raise?

(b) What is its precision?

(c) What false positive rate would the detector need for half of its alerts to be real, if its true positive rate stayed at 0.95?

::: answer
(a) The base rate is \(\pi = 1/20{,}000 = 5 \times 10^{-5}\), so \(200{,}000 \times 5 \times 10^{-5} = 10\) attacks occur per day. The detector raises \(10 \times 0.95 = 9.5\) true alerts on average and \(199{,}990 \times 0.002 = 399.98\), or about 400, false alerts.

(b) Precision is \(9.5/(9.5 + 399.98) \approx 0.023\). About one alert in 43 is real.

(c) Precision reaches one half when true and false alerts are equal. By the bound of Lesson 1.2 this requires

\[
\begin{aligned}
\mathrm{FPR} &\le \frac{\mathrm{TPR}\,\pi}{1 - \pi} \\
&= \frac{0.95 \times 5 \times 10^{-5}}{0.99995} \\
&\approx 4.75 \times 10^{-5}.
\end{aligned}
\]

That is about 42 times smaller than the current rate of 0.002, and it allows about 9.5 false alerts a day, matching the 9.5 true ones.
:::

## Exercise 2. Choosing a threshold from an alert budget

A detector scores 500,000 connections a day, of which 50 are attacks. Three thresholds, listed in the table below, are under consideration.

| Threshold | True positive rate | False positive rate |
|---|---|---|
| 0.5 | 0.90 | \(4 \times 10^{-4}\) |
| 0.7 | 0.80 | \(1 \times 10^{-4}\) |
| 0.9 | 0.60 | \(2 \times 10^{-5}\) |

The analysts can investigate at most 60 alerts a day.

(a) For each threshold, compute the expected number of alerts per day and the precision.

(b) Which threshold should be used, and what recall does it give?

(c) Suppose the model could be improved so that at a true positive rate of 0.80 it stays within the budget. What false positive rate would that require?

::: answer
(a) With 499,950 normal connections and 50 attacks, the expected alerts are the false alerts \(499{,}950 \times \mathrm{FPR}\) plus the true alerts \(50 \times \mathrm{TPR}\), as the table below shows.

| Threshold | 0.5 | 0.7 | 0.9 |
|---|---|---|---|
| False alerts | 199.98 | 50.00 | 10.00 |
| True alerts | 45 | 40 | 30 |
| Total | 244.98 | 90.00 | 40.00 |
| Precision | 0.18 | 0.44 | 0.75 |

(b) Only the threshold 0.9 keeps the expected load, about 40 alerts, within the budget of 60. Its recall is 0.60, so 20 of the 50 daily attacks go unnoticed. The thresholds 0.5 and 0.7 would detect more attacks on paper, but the analysts could examine only 60 of the roughly 245 and 90 alerts they raise each day, so about three quarters of the detections at 0.5 and a third of those at 0.7 would never be read. If the analysts read 60 alerts in arbitrary order, they would find about 11 attacks at 0.5 and 27 at 0.7, fewer than the 30 found at 0.9.

Reading the alerts in order of their score does better than any fixed threshold. The 60 highest-scored connections are the 40 above 0.9 and 20 of the 50 between 0.7 and 0.9. Those 50 contain 10 attacks, so the 20 add about 4, and the analysts find about 34 attacks a day, a recall of 0.68. Among the three thresholds 0.9 is the right choice, but a daily list of the 60 highest scores uses the whole budget, as Lesson 2.3 explains.

The table also shows that the alert load changes across thresholds almost entirely through the false alerts, which fall from about 200 to 10 while the true alerts fall only from 45 to 30.

(c) At a true positive rate of 0.80 the detector raises 40 true alerts, which leaves room for \(60 - 40 = 20\) false alerts. The false positive rate must then satisfy \(499{,}950 \times \mathrm{FPR} \le 20\), so \(\mathrm{FPR} \le 4.0 \times 10^{-5}\), two and a half times smaller than the current \(10^{-4}\) at that threshold.
:::

## Exercise 3. How much does a second detector add?

Lesson 1.1 combined a signature system and a learned detector by alerting when either fires, and assumed that the two fire independently given the type of event. Let \(S\) and \(L\) be the events that the signature system and the learned detector fire on a given event, with probabilities \(p_{\mathrm{s}}\) and \(p_{\mathrm{l}}\).

(a) Without assuming independence, derive lower and upper bounds on \(P(S \cup L)\), and say when each bound is reached.

(b) Apply the bounds to the variants in the worked example of Lesson 1.1 (\(p_{\mathrm{s}} = 0.10\), \(p_{\mathrm{l}} = 0.60\)) and to normal events (\(p_{\mathrm{s}} = 2 \times 10^{-6}\), \(p_{\mathrm{l}} = 10^{-4}\)). What does the comparison say about the benefit and the cost of combining the detectors?

::: answer
(a) By inclusion and exclusion, \(P(S \cup L) = p_{\mathrm{s}} + p_{\mathrm{l}} - P(S \cap L)\). The intersection is at least \(\max(0, p_{\mathrm{s}} + p_{\mathrm{l}} - 1)\), because the union cannot exceed 1, and at most \(\min(p_{\mathrm{s}}, p_{\mathrm{l}})\), so

\[
\begin{aligned}
&\max(p_{\mathrm{s}}, p_{\mathrm{l}}) \le P(S \cup L) \\
&\qquad \le \min(1, p_{\mathrm{s}} + p_{\mathrm{l}}).
\end{aligned}
\]

The lower bound is reached when one detector fires on every event on which the other fires (the events caught by the weaker detector are a subset of those caught by the stronger), so the second detector adds nothing. When \(p_{\mathrm{s}} + p_{\mathrm{l}} \le 1\), the upper bound is reached when the two never fire on the same event, so their detections simply add. When the sum exceeds 1, the bound of 1 is reached when every event triggers at least one of the detectors. Independence, \(P(S \cap L) = p_{\mathrm{s}} p_{\mathrm{l}}\), lies in between.

(b) For variants the union lies between 0.60 and 0.70, and independence gives 0.64. For normal events it lies between \(1.00 \times 10^{-4}\) and \(1.02 \times 10^{-4}\). The gain in recall depends strongly on how the two detectors' misses are related, from nothing at all to 0.10, while the cost in false alarms is close to the sum of the two rates whatever their relationship, because the signature system's false positive rate is so small. In practice the attacks that evade one detector often evade the other for the same reason, so the realistic gain is nearer the lower bound than the independence calculation suggests, and it should be measured on data rather than assumed.
:::

## Exercise 4. Exploring the course dataset

Write pandas code that loads `data/flows.csv`, removes exact duplicate records, and reports (a) the number of records and the base rate before and after removing duplicates, (b) the base rate at each site, and (c) the number of records of each attack family at each site. Before running it, predict whether removing duplicates will raise or lower the base rate, and explain your prediction.

::: answer
The following code, run from the folder `labs/unit-01` like the lab, does the three steps.

```python
import pandas as pd

path = "../../data/flows.csv"
flows = pd.read_csv(path)
unique = flows.drop_duplicates()
n_dup = len(flows) - len(unique)
print(len(flows), len(unique), n_dup)
rate_all = flows["label"].mean()
rate_unique = unique["label"].mean()
print("base rate with duplicates:   ",
      f"{rate_all:.4f}")
print("base rate without duplicates:",
      f"{rate_unique:.4f}")
by_site = unique.groupby("site")
stats = ["size", "sum", "mean"]
print(by_site["label"].agg(stats))
family = unique["attack_type"]
site = unique["site"]
print(pd.crosstab(family, site))
```

Removing the {{res:lab01-first-look.n_duplicates:,}} duplicates leaves {{res:lab01-first-look.n_unique_records:,}} records, of which {{res:lab01-first-look.n_attacks_dedup:,}} are attacks. The base rate moves from {{res:lab01-first-look.prevalence:.2%}} to {{res:lab01-first-look.prevalence_dedup:.2%}}. Whether it rises or falls depends on whether duplicates are more or less common among attacks than among normal records. Here {{res:lab01-first-look.n_duplicate_attacks}} of the {{res:lab01-first-look.n_duplicates:,}} duplicates are attacks, a lower share than in the data as a whole, so removing them raises the base rate a little. Because the generator duplicated records at random, without regard to their label, the best prediction was "almost no change". The per-site table shows that site B keeps a base rate more than twice that of site A, and the cross-tabulation shows which families are concentrated at site B. Brute force is the most concentrated, with 161 of its 260 unique records there. Duplicates matter far more for how a split is made than for the base rate, as Lesson 1.3 explains.
:::

## Exercise 5. Lab 1's detector at a realistic base rate

In Lab 1, the logistic regression trained on the first ten days has a recall of {{res:lab01-first-look.recall:.3f}} and a false positive rate of {{res:lab01-first-look.fpr:.6f}} on the test days. Suppose the same detector, with the same rates, is deployed at a site with 100,000 connections a day and a base rate of 0.1%.

(a) How many true and false alerts does it raise per day?

(b) What is its precision, and does it agree with the value printed by Lab 1?

(c) The analysts' alert budget is 150 a day. Would you deploy this detector at its current threshold? Give one reason for and one against.

::: answer
(a) By the expected-alerts formula of Lesson 1.3, the site has 100 attacks and 99,900 normal connections a day. The detector raises \(100 \times\) recall \(=\) {{res:lab01-first-look.true_alerts_100k_0_1pct:.1f}} true alerts and \(99{,}900 \times \mathrm{FPR} =\) {{res:lab01-first-look.false_alerts_100k_0_1pct:.1f}} false alerts, about {{res:lab01-first-look.alerts_100k_0_1pct:.0f}} in total.

(b) Precision is the share of true alerts, {{res:lab01-first-look.precision_at_0_1pct:.3f}}, which is the value Lab 1 prints for a base rate of 0.1%. Most alerts would be false, although on the test days, where the base rate is {{res:lab01-first-look.test_base_rate:.1%}}, the same detector had a precision of {{res:lab01-first-look.precision:.2f}}.

(c) For deployment, the load fits within the budget, and the detector is cheap to run. Against it, it misses more than two attacks in three, including every command-and-control beacon and every exfiltration record, and most of the alerts analysts would read are false. The false positive rate is also favorable, because the authorized vulnerability scanner did not run on the test days. Lowering the threshold until the alert load fills the budget is the method of Lesson 2.3, but it gains little here, since recall rises only from 0.31 to about 0.33. The model itself has to improve. The missed beacons are evidence of drift, which retraining on recent data can address, and the missed exfiltration calls for a model that separates it from backups.
:::

## Exercise 6. Reviewing a detector design

A colleague proposes a detector for the course dataset. It uses every column of `flows.csv` except `label` as a feature, trains a random forest on a random 80% of the records, and reports precision and recall on the other 20% at the default threshold of 0.5.

(a) Identify at least four problems with this design and say how to fix each.

(b) After deployment, the detector raises 80 alerts on an average day. One day it raises 112. Assuming daily counts are roughly Poisson, is this unusual? What would you check first?

::: answer
(a) Five problems stand out.

1. The column `attack_type` is the label in another form, so the model can read the answer directly. It must be removed.
2. The column `ticket_opened` is filled in after an analyst investigates, so it is not available when the detector decides. It is target leakage and must be removed.
3. The columns `src_host`, `timestamp` and `day` let the model learn which hosts and which days were attacked instead of what attacks look like. Hosts at site B appear in attack records more than twice as often, relative to their traffic, as hosts at site A, so host identity correlates with the label without explaining it, a spurious correlation in the sense of [+@arp2022]. Such identifiers should be removed or replaced by behavioral features.
4. A random split puts future records, including some of the c2beacon family, and copies of duplicated records into training. The split should be by time (train on early days, test on later ones), with duplicates removed or kept on one side.
5. The default threshold of 0.5 ignores the costs and the alert budget. The threshold should be chosen on a validation period from the budget or from the costs of errors, and recall, the false positive rate, precision and expected alerts per day should be reported at that operating point.

(b) With mean 80, the standard deviation of a Poisson count is \(\sqrt{80} \approx 8.9\), so \(z = (112 - 80)/8.9 \approx 3.6\). A day that far above the mean is unusual under the Poisson model. Before suspecting an attack campaign, check whether the alerts are concentrated on one host or one service, which would point to a misconfiguration, a new benign application or a broken data feed, and whether the mix of traffic changed that day. Because alerts from one host are not independent, the Poisson model understates normal variation, so the comparison with the same weekday in previous weeks is also worth making.
:::
