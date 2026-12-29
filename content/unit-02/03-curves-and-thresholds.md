# ROC and precision-recall curves, and choosing a threshold

Most classifiers do not output a decision. They output a score, such as a predicted probability of attack or a distance from a decision boundary, and an alert is raised when the score reaches a threshold. Every threshold gives a different confusion matrix, so a single precision or recall describes one operating point of a detector, not the detector. This lesson describes all operating points at once with two curves, the receiver operating characteristic (ROC) curve and the precision-recall curve, explains how each depends on the base rate, and then shows how to choose the operating point at which a security team runs the detector, either from an alert budget or from the costs of errors. Choosing from costs requires calibrated probabilities, so the lesson ends with calibration.

## The ROC curve and its area

Sort the test records by decreasing score and lower the threshold step by step. At each threshold, compute the true positive rate (recall) and the false positive rate of Lesson 1.2. The ROC curve plots the true positive rate against the false positive rate for every threshold, from \((0, 0)\), where nothing is flagged, to \((1, 1)\), where everything is. A detector that ranks records at random follows the diagonal, and a perfect ranking goes straight up to \((0, 1)\) and then across.

The area under the ROC curve (AUC) summarizes the whole curve in one number. It has a direct interpretation. [+@fawcett2006] notes that the AUC equals the probability that the classifier scores a randomly chosen positive record above a randomly chosen negative one. With \(N_+\) attacks with scores \(s^+_i\) and \(N_-\) normal records with scores \(s^-_j\), the empirical AUC is

\[
\begin{aligned}
&\mathrm{AUC} = \frac{1}{N_+ N_-}\sum_{i=1}^{N_+}\sum_{j=1}^{N_-}\Big( \\
&\; \mathbb{1}[s^+_i > s^-_j] + \tfrac{1}{2}\,\mathbb{1}[s^+_i = s^-_j]\Big),
\end{aligned} \label{eq:auc}
\]

where \(\mathbb{1}[\cdot]\) is 1 when the condition holds and 0 otherwise, so ties count one half. An AUC of 0.5 is a random ranking and 1 a perfect one.

## A worked example

Eight test records have the scores and labels in the table below, three attacks (A) and five normal records (N), so the base rate is \(3/8 = 0.375\).

| Rank | Score | Label | Recall | False positive rate | Precision |
|---|---|---|---|---|---|
| 1 | 0.92 | A | 1/3 | 0 | 1 |
| 2 | 0.81 | N | 1/3 | 1/5 | 1/2 |
| 3 | 0.74 | A | 2/3 | 1/5 | 2/3 |
| 4 | 0.60 | N | 2/3 | 2/5 | 2/4 |
| 5 | 0.55 | N | 2/3 | 3/5 | 2/5 |
| 6 | 0.43 | A | 1 | 3/5 | 3/6 |
| 7 | 0.30 | N | 1 | 4/5 | 3/7 |
| 8 | 0.12 | N | 1 | 1 | 3/8 |

Each row of the table is one threshold, set at the score in that row so that it flags the records of that rank and above. The last three columns give the recall, false positive rate and precision at that threshold. The ROC curve passes through \((0, 0)\), \((0, 1/3)\), \((0.2, 1/3)\), \((0.2, 2/3)\), \((0.4, 2/3)\), \((0.6, 2/3)\), \((0.6, 1)\), \((0.8, 1)\) and \((1, 1)\). To compute the AUC from \eqref{eq:auc}, count for each attack the normal records ranked below it. The attack at rank 1 is above all five, the one at rank 3 is above four (ranks 4, 5, 7 and 8), and the one at rank 6 is above two. That gives \(5 + 4 + 2 = 11\) correctly ordered pairs out of \(3 \times 5 = 15\), so \(\mathrm{AUC} = 11/15 \approx 0.733\), which is also the area under the staircase in [[fig:u02-worked-curves]](a).

## The precision-recall curve and average precision

The precision-recall curve plots precision against recall for every threshold. Its natural summary is average precision (AP). Scikit-learn computes it as

\[
\mathrm{AP} = \sum_{n} (R_n - R_{n-1})\,P_n, \label{eq:ap}
\]

where \(P_n\) and \(R_n\) are the precision and recall at the \(n\)-th threshold in decreasing order of score and \(R_0 = 0\). Recall changes only when an attack is passed, by \(1/N_+\) each time, so when all scores are distinct, AP is the mean of the precision values at the ranks of the attacks. In the example these are 1 at rank 1, \(2/3\) at rank 3 and \(3/6\) at rank 6, so

\[
\mathrm{AP} = \tfrac{1}{3}\left(1 + \tfrac{2}{3} + \tfrac{1}{2}\right) \approx 0.722. \label{eq:ap-example}
\]

Equation \eqref{eq:ap} is a step-wise sum, and it differs from the area obtained by joining the points of the precision-recall curve with straight lines, starting from the point \((0, 1)\), and applying the trapezoidal rule, which for the example gives 0.678. The difference is not a matter of numerical accuracy. [+@davis2006] show that linear interpolation between points in precision-recall space is incorrect, because the precision achievable between two operating points does not in general lie on the straight line joining them. This course therefore reports AP as defined in \eqref{eq:ap} and does not call it an area under the precision-recall curve. [[fig:u02-worked-curves]] draws both curves for the example.

::: figure u02-worked-curves
The worked example of eight scored records (three attacks). (a) ROC curve; the shaded area is the AUC of \(11/15 \approx 0.733\) and the dotted diagonal is a random ranking. (b) Precision-recall curve drawn as the step function used by average precision (solid), whose weighted sum gives AP = 0.722, with the points joined by straight lines from \((0, 1)\) for comparison (dashed, trapezoidal area 0.678). The dotted horizontal line is the base rate 0.375, the precision of a random ranking. Computed from the table in the text.
:::

::: note Check your understanding
Swap the scores of the records at ranks 5 and 6 in the example, so that the third attack moves up to rank 5. Compute the new AUC and AP.
:::

::: answer
The third attack now has three normal records below it (the former rank 5 and ranks 7 and 8), so the correctly ordered pairs are \(5 + 4 + 3 = 12\) and \(\mathrm{AUC} = 12/15 = 0.8\). The precision at the third attack's rank is \(3/5\), so \(\mathrm{AP} = (1 + 2/3 + 3/5)/3 \approx 0.756\). Moving one attack up by one rank raised both measures.
:::

## How the curves depend on the base rate

The two curves respond differently to the share of attacks. The true and false positive rates are each computed within one class, so the ROC curve does not change when the class proportions change. [+@fawcett2006] lists this insensitivity to the class distribution as an attractive property of ROC curves. Precision mixes the classes, so the precision-recall curve moves with the base rate, exactly as the Bayes-rule formula for precision in Lesson 1.2 predicts. A detector that ranks at random has a precision equal to the base rate \(\pi\) at every recall, so the baseline of the precision-recall plot is the horizontal line at \(\pi\) and the AP of a random ranking is about \(\pi\) [@saito2015].

Two practical consequences follow. First, AP values computed at different base rates cannot be compared. An AP of 0.3 is no better than a random ranking when 30% of records are attacks and strong when 0.1% are. If two test sets differ only in their attack share, compare the ROC curves or recompute the AP at a common base rate. Two separate datasets also differ in the kinds of attacks and of normal traffic they contain, so neither measure can rank detectors that were tested on different datasets. Test both detectors on the same data. Second, when attacks are rare, the ROC curve compresses the region that matters into its left edge. A false positive rate of 0.01 looks small on a ROC plot but produces a hundred false alerts for every ten thousand normal records. [+@saito2015] show with simulations and real data that the precision-recall plot is more informative than the ROC plot for imbalanced data, and [+@davis2006] note that differences between algorithms can be visible in precision-recall space that are not apparent in ROC space. Both curves are computed from the same confusion matrices, though. Davis and Goadrich prove that one curve dominates another in ROC space if and only if it dominates in precision-recall space, so the two plots never disagree about a detector that is better at every threshold; the precision-recall curve displays the consequence of the base rate more directly. [+@mcdermott2024] show that the area under the precision-recall curve is not in general the better number for comparing models when classes are imbalanced, so choose the measure from the decision it has to support. [+@arp2022] add a caution in the other direction. When the share of attacks in a dataset is inflated, for example by sampling bias, precision and recall measured on it can be misleading too. Recall suffers when the sampling changes which attacks are present and not only how many.

Lab 2 draws both curves for the gradient boosting detector and the logistic regression on the temporal split, where the test base rate is {{res:lab02-leakage.prevalence_test:.1%}} ([[fig:u02-temporal-curves]]). The gradient boosting detector (a single model, trained with seed 0, so its AP differs slightly from the five-seed mean in Lesson 2.2) has an AUC of {{res:lab02-leakage.auc_hgb:.3f}} and an AP of {{res:lab02-leakage.ap_hgb:.3f}}; the logistic regression has {{res:lab02-leakage.auc_lr:.3f}} and {{res:lab02-leakage.ap_lr:.3f}}.

::: figure u02-temporal-curves
ROC curves (a) and precision-recall curves (b) of the gradient boosting detector and the logistic regression of Lab 2, trained on days 0 to 9 and tested on days 10 to 13. The dotted lines are random rankings (the diagonal in (a), the test base rate in (b)). The marker shows the operating point of the gradient boosting detector at an alert budget of 20 alerts per day. In (a) it lies on the vertical axis, because all 80 alerts are attacks and the false positive rate is zero. The precision of the gradient boosting detector falls steeply once its recall passes a little over one half, because the remaining attacks, mostly command-and-control beacons absent from training, score no higher than much of the normal traffic.
:::

To see the base-rate effect on real scores, Lab 2 reweights the normal test records so that attacks make up 1% and 0.1% of the weighted test set. The true and false positive rates, and so the ROC curve, stay exactly the same. The AP of the gradient boosting detector falls from {{res:lab02-leakage.ap_hgb:.3f}} at the actual base rate to {{res:lab02-leakage.ap_hgb_at_1pct:.3f}} at 1% and {{res:lab02-leakage.ap_hgb_at_0_1pct:.3f}} at 0.1%, as [[fig:u02-pr-base-rate]] shows.

::: figure u02-pr-base-rate
The precision-recall curve of the gradient boosting detector of Lab 2 at its actual test base rate and at two lower base rates, obtained by weighting the normal test records so that attacks make up 1% and 0.1% of the weighted total, which is equivalent to applying the Bayes-rule formula for precision of Lesson 1.2 to the same true and false positive rates. Its ROC curve is identical at all three base rates. Each dotted line is the corresponding random baseline. Precision at high recall collapses as attacks become rarer, because the same false positive rate is applied to more normal records per attack.
:::

A base rate of 0.1% stretches this small test set. Each normal test record then weighs as much as 43 attacks, so one more false alert near the top of the list would change the result a great deal. Finding no false alert among about ten thousand normal records also does not show that the false positive rate is zero. By the rule of three it shows, with 95% confidence, a rate below about 3 in 10,000.

## Choosing a threshold from an alert budget

A security operations team can investigate only so many alerts. If the budget is \(q\) alerts per day and the detector scores the traffic of \(D\) days, the threshold that exhausts the budget is the score of the \(k\)-th highest record, \(k = qD\). On the four test days of Lab 2, a budget of {{res:lab02-leakage.budget_per_day}} alerts per day means {{res:lab02-leakage.budget_alerts}} alerts. At that threshold the gradient boosting detector has a precision of {{res:lab02-leakage.precision_budget:.2f}} and a recall of {{res:lab02-leakage.recall_budget:.3f}}. Every alert is a real attack record, yet four in five attack records go unflagged. A record is not an incident. One flood or one scan produces many records, and an analyst who opens one alert can often find the rest, so security teams group related alerts into one case. The course data has no incident labels, so the course counts records. The budget, not the detector, limits the recall here, because the test days contain {{res:lab02-leakage.n_test_attacks_temporal}} attack records and the budget allows {{res:lab02-leakage.budget_alerts}} alerts. Recall varies strongly by family. For example, {{res:lab02-leakage.recall_budget_dos:.0%}} of denial-of-service records are flagged and {{res:lab02-leakage.recall_budget_c2beacon:.0%}} of the beacons.

That threshold was chosen by looking at the test days, which no deployed system can do. Lab 2 therefore also trains on days 0 to 7, sets the threshold so that days 8 and 9 together produce 40 alerts, 20 per day on average, and applies the fixed threshold to days 10 to 13. The detector then produces between {{res:lab02-leakage.alerts_per_day_valid_min}} and {{res:lab02-leakage.alerts_per_day_valid_max}} alerts per test day, over budget on every day, with a recall of {{res:lab02-leakage.recall_valid_threshold:.3f}} and a precision of {{res:lab02-leakage.precision_valid_threshold:.2f}}. Every alert is an attack, so the overrun is caused by attacks above the threshold. The largest count, {{res:lab02-leakage.alerts_per_day_valid_max}}, falls on day 11, the only test day with denial-of-service traffic, and {{res:lab02-leakage.alerts_valid_dos}} of those alerts are denial-of-service records. A threshold fixes a score, not a number of alerts, and the number of records above it changes from day to day with the volume of attacks and of attack-like benign traffic. [+@arp2022] note a related difficulty for intrusion detection, where an operating point chosen from a ROC curve on test data can be hard to reproduce on the diversity of real traffic. The threshold also belongs to one model. If the detector is then retrained on all ten days, the threshold must be chosen again, because the scores of two models are not on the same scale. In practice the alert count is monitored and the threshold revisited, or the detector is run in ranking mode, sending analysts the top \(q\) records each day whatever their scores.

## Choosing a threshold from costs

Lesson 1.2 derived the decision rule of [+@elkan2001]. If a false alert costs \(c_{\mathrm{FP}}\), a missed attack costs \(c_{\mathrm{FN}}\), correct decisions cost nothing, and \(p\) is the probability that a record is an attack, alerting costs no more than staying quiet when \(p \ge c_{\mathrm{FP}}/(c_{\mathrm{FP}} + c_{\mathrm{FN}})\). If a missed attack costs fifty times as much as a false alert, the threshold is \(1/51 \approx 0.020\). The rule needs \(p\) to be a probability in the frequency sense, meaning that among records scored 0.02 about 2% must be attacks. A score that ranks well but is not calibrated gives the wrong operating point however good its AUC.

## Calibration

A classifier is calibrated if, among the records to which it assigns probability \(p\), a share \(p\) are positive. A reliability diagram checks this. [+@niculescu2005] describe the standard construction. Divide the predicted probabilities into ten bins of width 0.1, and for each bin plot the observed share of positives against the mean predicted probability. A calibrated model lies on the diagonal. With rare attacks the diagram has a weakness. Most predictions fall in the lowest bin, and a cost threshold such as the 0.020 above lies inside it. To check calibration near a low threshold, use narrow bins around it or bins with equal numbers of records. The Brier score, the mean squared difference between the predicted probabilities of attack \(p_i\) and the labels \(y_i\) (1 for an attack, 0 for a normal record) over \(m\) records,

\[
\mathrm{Brier} = \frac{1}{m}\sum_{i=1}^{m}(p_i - y_i)^2, \label{eq:brier}
\]

summarizes calibration and ranking together; lower is better.

Different models miscalibrate in characteristic ways. Niculescu-Mizil and Caruana found that maximum-margin methods such as support vector machines and boosted trees push predicted probabilities away from 0 and 1, producing a sigmoid-shaped reliability diagram, while naive Bayes pushes them toward 0 and 1. Two post-processing methods correct this. Platt scaling, introduced for support vector machines, fits a sigmoid \(p = 1/(1 + \exp(A f + B))\) to the model's score \(f\), with the two parameters \(A\) and \(B\) chosen by maximizing the likelihood of the labels. Isotonic regression fits an arbitrary nondecreasing step function from scores to probabilities. Isotonic regression can correct any monotone distortion, but Niculescu-Mizil and Caruana found it more prone to overfitting than Platt scaling when calibration data is scarce. Both must be fitted on data the model was not trained on; in scikit-learn, `CalibratedClassifierCV` does this by cross-validation, or on a held-out set when the trained model is wrapped in `FrozenEstimator`.

A common source of miscalibration in security is class weighting. With `class_weight="balanced"`, scikit-learn weights each class by the inverse of its frequency, so the two classes carry equal total weight in the loss and the model is fitted as if the base rate were 0.5. A logistic regression trained this way estimates probabilities for a world in which half the records are attacks. Its ranking may be nearly unchanged, but its probabilities are far too high for the real base rate. Theorem 2 of [+@elkan2001] gives the correction. If \(p\) is a correct probability for a population with base rate \(b\), the probability for the same record in a population with base rate \(b'\), assuming the class-conditional distributions are unchanged, is

\[
p' = b'\,\frac{p - p\,b}{b - p\,b + b'\,p - b\,b'}. \label{eq:elkan}
\]

For a balanced model, \(b = 0.5\). With a true base rate \(b' = 0.04\), an output of \(p = 0.5\) becomes \(p' = 0.04\), and an output of \(p = 0.9\) becomes

\[
p' = \frac{0.04 \times 0.45}{0.05 + 0.016} \approx 0.273. \label{eq:elkan-example}
\]

A balanced detector that is "90% sure" is right about a quarter of the time.

Lab 2 trains logistic regressions on days 0 to 7, recalibrates on days 8 and 9, and measures calibration on days 10 to 13, where {{res:lab02-leakage.prevalence_test:.1%}} of records are attacks. [[fig:u02-calibration]] shows the reliability diagrams, and the table below gives each model's mean predicted probability, Brier score and AP.

| Model | Mean predicted probability | Brier score | AP |
|---|---|---|---|
| Plain | {{res:lab02-leakage.meanp_plain:.3f}} | {{res:lab02-leakage.brier_plain:.4f}} | {{res:lab02-leakage.calib_ap_plain:.3f}} |
| Balanced class weights | {{res:lab02-leakage.meanp_bal:.3f}} | {{res:lab02-leakage.brier_bal:.4f}} | {{res:lab02-leakage.calib_ap_bal:.3f}} |
| Balanced, then Platt scaling | {{res:lab02-leakage.meanp_platt:.3f}} | {{res:lab02-leakage.brier_platt:.4f}} | {{res:lab02-leakage.calib_ap_platt:.3f}} |
| Balanced, then isotonic regression | {{res:lab02-leakage.meanp_iso:.3f}} | {{res:lab02-leakage.brier_iso:.4f}} | {{res:lab02-leakage.calib_ap_iso:.3f}} |

The table compares the four models on the test days. The balanced model's mean prediction is about twice the actual share of attacks and its Brier score is the worst. Both recalibrations bring the mean prediction down, close to the base rate of the calibration days, which is lower than that of the test days. Platt scaling is a monotone transformation and leaves the ranking, and therefore the AP, unchanged. Isotonic regression maps many different scores to the same value, and the resulting ties cost AP here. No calibration is perfect on the test days. The beacons that appear on day 10, absent from both the training and the calibration days, account for part of this, since almost all of their records fall in the lowest bin and raise the share of attacks there. The higher bins contain almost no beacons and still deviate from the diagonal. The main reason is the IT team's vulnerability scanner. It ran on day 9, one of the two calibration days, its normal records received high scores, and both calibrators learned that a high score is often a false alarm. The scanner did not run on the test days. Lab 2 confirms this. Among the {{res:lab02-leakage.calib_high_n}} test records to which Platt scaling gives a probability of at least 0.1, the mean probability is {{res:lab02-leakage.calib_high_mean:.2f}} while {{res:lab02-leakage.calib_high_share:.0%}} are attacks. Fitted without the scanner's records, Platt scaling gives them a mean of {{res:lab02-leakage.calib_high_mean_quiet:.2f}}.

Two further numbers help to read the table. A model that gives every record probability 0 has a Brier score of {{res:lab02-leakage.brier_zero:.4f}}, so by this measure the balanced model is worse than no model at all. Equation \eqref{eq:elkan} also repairs it. With the base rate of the training days its mean prediction becomes {{res:lab02-leakage.meanp_elkan:.3f}} and its Brier score {{res:lab02-leakage.brier_elkan:.4f}}, better than both recalibrations, and it needs no calibration data. Calibration is a property of a model on a distribution, and it must be rechecked when the distribution drifts.

::: figure u02-calibration
Reliability diagrams on the test days of Lab 2 for four logistic regressions trained on days 0 to 7. Each point is one bin of width 0.1 of predicted probability (bins with no records are omitted); its horizontal position is the mean predicted probability in the bin, its vertical position is the share of attacks among the records in it, and its area grows with the number of records in the bin. The dotted diagonal is perfect calibration. The balanced model lies below the diagonal (it overestimates the probability of attack). Platt scaling and isotonic regression were fitted on days 8 and 9. The IT vulnerability scanner ran on day 9 and not on the test days, so a high score was an attack less often on the calibration days, and the recalibrated models lie mostly above the diagonal (they underestimate the probability). The lower share of attacks on the calibration days explains a smaller part.
:::

::: note Check your understanding
A detector trained with balanced class weights outputs 0.7 for a connection. The base rate in your network is 0.5%. Using equation \eqref{eq:elkan}, what probability should an analyst attach to the alert, and what threshold on the balanced output corresponds to a cost-based threshold of 0.05?
:::

::: answer
With \(b = 0.5\), \(b' = 0.005\) and \(p = 0.7\), the numerator of equation \eqref{eq:elkan}, \(b'(p - p\,b)\), is \(0.005 \times 0.35\), or 0.00175. Its denominator, \(b - p\,b + b'\,p - b\,b'\), is \(0.5 - 0.35\) plus \(0.0035 - 0.0025\), or 0.151. So \(p' = 0.00175/0.151\), which is about 0.0116, or 1.2%. For the threshold, solve \(p' = 0.05\) for \(p\). Since \(p'\) increases with \(p\), you can search numerically or invert the formula. For \(b = 0.5\) it simplifies to

\[
\frac{p'}{1-p'} = \frac{p}{1-p}\cdot\frac{b'}{1-b'}, \label{eq:elkan-odds}
\]

so the balanced odds must be

\[
\begin{aligned}
\frac{p}{1-p} &= \frac{0.05/0.95}{0.005/0.995} \\
&\approx 10.47,
\end{aligned} \label{eq:elkan-odds-answer}
\]

which is \(p \approx 0.913\). Only balanced outputs above about 0.91 justify an alert at that cost ratio.
:::

## What the lab shows

::: lab lab02-leakage
:::

Sections 5 to 7 of Lab 2 produce the curves, the alert-budget thresholds and the reliability diagrams of this lesson. Try a budget of 4 alerts per day and see which families vanish from the alerts.

## Summary

A detector's score defines a family of operating points. The ROC curve and its area describe the ranking independently of the base rate, and the AUC is the probability that a random attack outscores a random normal record. The precision-recall curve and average precision describe what analysts experience at the actual base rate. AP is a step-wise sum, it equals about the base rate for a random ranking, and it cannot be compared across datasets with different attack shares. A threshold can be set from an alert budget, which must be fixed on past data and monitored as traffic drifts, or from the costs of errors, which requires calibrated probabilities. Reliability diagrams and the Brier score check calibration; Platt scaling and isotonic regression repair it on held-out data; and class weighting, convenient for training on rare attacks, inflates the odds of attack by a constant factor, which Elkan's formula undoes.
