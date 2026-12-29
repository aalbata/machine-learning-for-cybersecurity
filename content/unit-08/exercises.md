# Unit 8 exercises

These exercises use the definitions of Lessons 8.1 to 8.3. Work them before opening the solutions; the numerical ones can be checked with a few lines of Python.

## Exercise 1. Two operating points of a membership attack

An attack is evaluated on 1,000 members and 1,000 non-members of a model's training set. At threshold \(\tau_1\) it labels 300 members and 100 non-members as members. At a stricter threshold \(\tau_2\) it labels 20 members and 2 non-members as members. For each threshold, compute the true positive rate, the false positive rate, the membership advantage (Lesson 8.2), the balanced accuracy, and the share of "member" guesses that are correct. Which operating point is the greater privacy violation, and which would an average-case metric favor?

::: answer
At \(\tau_1\), \(\mathrm{TPR} = 300/1{,}000 = 0.30\) and \(\mathrm{FPR} = 100/1{,}000 = 0.10\), so the advantage is 0.20, the balanced accuracy is \((1 + 0.20)/2 = 0.60\), and \(300/400 = 75\%\) of the member guesses are right. At \(\tau_2\), \(\mathrm{TPR} = 0.02\), \(\mathrm{FPR} = 0.002\), the advantage is 0.018, the balanced accuracy is 0.509, and \(20/22 \approx 91\%\) of the member guesses are right.

Advantage and balanced accuracy favor \(\tau_1\). The stricter threshold is the greater violation for the 20 people it identifies, because the attacker is right about them nine times in ten, whereas at \(\tau_1\) one guess in four is wrong and the attacker cannot tell which. (These shares hold when half of the candidates are members, as in this evaluation.) This is why [+@carlini2022] evaluate attacks by the true positive rate at a low false positive rate, here 2% at 0.2%.
:::

## Exercise 2. What a privacy budget guarantees

A model is trained with DP-SGD and reported as \((\epsilon, \delta) = (2, 10^{-6})\)-differentially private.

(a) Using the bound \(\mathrm{TPR} \le e^{\epsilon} \cdot \mathrm{FPR} + \delta\) of Lesson 8.3, give the largest true positive rate any membership attack can reach at false positive rates of 0.1% and 1%.

(b) Using the bound \(\mathrm{Adv} \le (e^{\epsilon} - 1)/(e^{\epsilon} + 1)\) for \(\delta = 0\), give the largest advantage and the largest balanced accuracy. Compare the result with the bound \(e^{\epsilon} - 1\) of [+@yeom2018].

::: answer
(a) \(e^2 = 7.389\). At a false positive rate of 0.001 the ceiling is \(7.389 \times 0.001 + 10^{-6}\), about 0.0074, and at 0.01 it is about 0.0739. An attacker may identify at most about 7.4 times as many members as a random guesser at either operating point.

(b) The advantage bound is \((e^2 - 1)/(e^2 + 1)\), which equals \(6.389/8.389 \approx 0.762\), so the balanced accuracy is at most \((1 + 0.762)/2 \approx 0.881\). The bound of [+@yeom2018] gives \(e^2 - 1 \approx 6.39\), larger than 1 and therefore uninformative. At \(\epsilon = 2\) the guarantee is meaningful at low false positive rates and weak as an average, since the bound still allows an attack whose balanced accuracy is 88%, far from the 50% of guessing. Measured attacks are usually far weaker than these ceilings, but only the ceilings are guaranteed.
:::

## Exercise 3. Per-example gradient norms of a dense layer

A dense layer computes \(h = W^\top a + b\) for input \(a \in \mathbb{R}^m\), weights \(W \in \mathbb{R}^{m \times n}\) and bias \(b \in \mathbb{R}^n\). For one example with loss \(\ell\), let \(u = \partial \ell / \partial h \in \mathbb{R}^n\).

(a) Show that \(\partial \ell / \partial W = a\,u^\top\) and that its Frobenius norm is \(\lVert a \rVert_2 \lVert u \rVert_2\).

(b) Show that the squared norm of the gradient with respect to both \(W\) and \(b\) is \(\lVert u \rVert_2^2 \big(\lVert a \rVert_2^2 + 1\big)\), the expression used for each layer in Lab 8b.

(c) Why does this identity matter for DP-SGD?

::: answer
(a) \(h_j = \sum_i W_{ij} a_i + b_j\), so by the chain rule

\[
\begin{aligned}
\frac{\partial \ell}{\partial W_{ij}}
&= \frac{\partial \ell}{\partial h_j}\,\frac{\partial h_j}{\partial W_{ij}} \\
&= u_j a_i,
\end{aligned}
\]

which is the \((i, j)\) entry of \(a\,u^\top\). Then

\[
\begin{aligned}
\lVert a\,u^\top \rVert_F^2 &= \sum_{i,j} a_i^2 u_j^2 \\
&= \Big(\sum_i a_i^2\Big) \\
&\quad \times \Big(\sum_j u_j^2\Big),
\end{aligned}
\]

whose square root is \(\lVert a \rVert_2 \lVert u \rVert_2\).

(b) \(\partial \ell / \partial b = u\), so the squared norm over \(W\) and \(b\) is \(\lVert a \rVert_2^2 \lVert u \rVert_2^2 + \lVert u \rVert_2^2\), which equals \(\lVert u \rVert_2^2 (\lVert a \rVert_2^2 + 1)\). Summing this over layers gives the squared norm of the full gradient.

(c) DP-SGD must clip each example's full gradient to norm \(C\) before summing, so it needs every per-example norm. Ordinary backpropagation returns only the batch sum. The identity gives all per-example norms from quantities the forward and backward passes already compute, the inputs \(a\) and the output gradients \(u\) of each example, without forming a gradient matrix per example. Write \(a^{(k)}\) and \(u^{(k)}\) for the input and the output gradient of example \(k\) in the batch, \(g_k\) for its full gradient, and \(c_k = \min(1, C/\lVert g_k \rVert_2)\) for its clipping factor, and let \(c\) be the vector of these factors. If the rows of the matrices \(A\) and \(U\) are \(a^{(k)\top}\) and \(u^{(k)\top}\), the clipped sum for the layer equals a single matrix product,

\[
\begin{aligned}
&\sum_k c_k\, a^{(k)} u^{(k)\top} \\
&\qquad = A^\top \operatorname{diag}(c)\, U.
\end{aligned}
\]
:::

## Exercise 4. Calibrating the Gaussian mechanism

An analyst wants to publish how many hosts in a network triggered a particular alert, a count with sensitivity \(\Delta_2 = 1\) (adding or removing one host changes it by at most 1), with \((\epsilon, \delta) = (0.5, 10^{-6})\)-differential privacy using the Gaussian mechanism of Lesson 8.3. What noise standard deviation is required? If the true count is 40, roughly how far from 40 will the published count be in a typical release?

::: answer
In the form of Lesson 8.3, the noise standard deviation is \(\sigma\Delta_2\) with \(\sigma > \sqrt{2 \ln(1.25/\delta)}/\epsilon\). Here \(2 \ln(1.25 \times 10^6)\) equals \(2 \times 14.04 = 28.08\), whose square root is 5.30, so \(\sigma > 5.30/0.5 \approx 10.6\), and with \(\Delta_2 = 1\) the standard deviation must be about 10.6. The published count is 40 plus Gaussian noise with standard deviation about 10.6, so it lies within about \(\pm 10.6\) of 40 two times in three and within about \(\pm 21\) in 95% of releases. For a single small count this is a large error, which is the privacy-utility trade-off in its simplest form; for a model trained on many examples, the noise in DP-SGD is spread over many steps and averaged over large batches.
:::

## Exercise 5. Reading a smoothing certificate

A randomized-smoothing classifier with Gaussian noise of standard deviation \(\sigma_{\mathrm{s}} = 0.5\) (pixel values in \([0, 1]\)) classifies an image with a lower confidence bound \(p_A = 0.75\) for the top class and an upper bound \(p_B = 0.25\) for the runner-up. (a) Compute the certified L2 radius of Lesson 8.3,

\[
\begin{aligned}
R &= \frac{\sigma_{\mathrm{s}}}{2} \Big( \Phi^{-1}(p_A) \\
&\qquad - \Phi^{-1}(p_B) \Big).
\end{aligned}
\]

(b) Is the prediction certified against a perturbation that changes 16 pixel values by 0.1 each? Against one that changes 4 pixel values by 0.15 each? (c) What does the certificate say about an L-infinity perturbation of 0.03 on every one of the image's 3,072 values?

::: answer
(a) \(\Phi^{-1}(0.75) = 0.6745\) and \(\Phi^{-1}(0.25) = -0.6745\), so

\[
\begin{aligned}
R &= \frac{0.5}{2} \big(0.6745 \\
&\qquad + 0.6745\big) \\
&\approx 0.337.
\end{aligned}
\]

(b) The first perturbation has L2 norm \(\sqrt{16 \times 0.1^2} = 0.4 > 0.337\), so it is not covered; the prediction may or may not change. The second has norm \(\sqrt{4 \times 0.15^2} = 0.3 < 0.337\), so the smoothed classifier's prediction provably does not change (with the confidence level of the Monte Carlo bound).

(c) Its L2 norm is \(0.03 \sqrt{3{,}072} \approx 1.66\), far outside the radius, so the certificate says nothing about it. An L2 certificate covers small changes to a few pixel values or very small changes to many, and every other threat model needs its own analysis.
:::

## Exercise 6. Targeted label flipping in Lab 8a

Open Lab 8a and change the targeted-flipping cell so that only half of the brute-force training records, chosen at random with a fixed seed, are relabeled normal. (a) Before running it, predict whether the random forest's recall on test brute-force attacks will fall about halfway between the clean and fully flipped values. (b) Run it and explain the result. (c) Which defense in Lesson 8.1 would be most likely to notice this attack, and why?

::: answer
(a) A reasonable prediction is that recall falls much less than halfway. The forest still sees about half the brute-force records labeled as attacks, and the relabeled records lie among records that keep the attack label, so the trees disagree. Each tree grows until its leaves are pure, and a test brute-force record falls in an attack leaf in some trees and in a normal leaf in others. The forest's score, the average over its trees, drops but stays above most normal traffic.

(b) Replace `y_poison[bf_train] = 0` by these three lines, indented inside the same `if` block,

```python
rng = np.random.default_rng(7)
half = rng.choice(bf_train, len(bf_train) // 2, replace=False)
y_poison[half] = 0
```

Run the cell, then repeat with seeds 8 and 9. The forest's recall on test brute-force attacks stays within a few points of its clean value for all three seeds, far above the fully flipped value. The scores of brute-force traffic drop, but they stay above the alert-budget threshold, because each region of feature space that holds brute-force records still contains many records labeled as attacks. The attacker needed to relabel nearly the whole family, and relabeling half of it achieved little. The logistic regression loses more recall than the forest, but it also keeps far more than in the fully flipped case.

(c) The out-of-fold label check. A brute-force record labeled normal is scored by a model trained on the other folds, which still contain many correctly labeled brute-force records, so its out-of-fold attack score is high and it is flagged. The check works because the attack leaves contradictory labels for similar records; it would work much less well if the attacker relabeled the whole family, as in the lab's original cell, since then no correctly labeled examples remain to contradict the flipped ones.
:::

## Exercise 7. Threat model for a retrained phishing classifier

A mail provider retrains a phishing URL classifier every week on URLs that users report as phishing and on URLs that users mark as "not phishing" after they were blocked. Write a short threat model for poisoning (attacker goals, capabilities and knowledge, in the terms of NIST AI 100-2e2025) and propose three controls, at least one of which does not involve analyzing the data statistically.

::: answer
Goals. An availability attack degrades the classifier so it blocks many legitimate URLs, which users then learn to ignore. A targeted attack makes the attacker's own future phishing domains pass. A backdoor makes any URL with a chosen pattern (for example a path component) pass.

Capabilities. Training data control and label control through user reports, since anyone can create accounts and report or un-report URLs; clean-label poisoning is also possible, because the attacker can host genuinely benign pages on domains it will later use for phishing so that they are labeled benign. The attacker has no model or source code control. As for knowledge, the attacker can probe the deployed classifier by sending test emails, and the feature set of URL classifiers is often public.

Controls. (1) Limit and weight each reporter's influence. Cap the number of labels any account contributes per week, weight new or low-reputation accounts low, and record the provenance of every label so that a source found to be malicious can be removed as a group. (2) Hold labels that move a URL from blocked to allowed for review or require agreement among several independent reporters before they enter training, since "not phishing" labels are the ones a phisher benefits from. (3) Compare each retrained model with the previous one on a trusted, curated evaluation set that does not come from user reports, including recent confirmed phishing campaigns, and refuse to deploy a model that regresses on it. A statistical filter such as the out-of-fold label check can be added as a fourth control, but it cannot be the only one, because clean-label poison carries correct labels.
:::
