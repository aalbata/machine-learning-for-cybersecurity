# Linear and logistic regression

Linear models are the first models to try on a new security problem and often the last ones a team is willing to explain to an auditor. They train in seconds, their parameters can be read, and they set the baseline that any more complex detector must beat. Comparing a new detector only with other complex models, without such a simple baseline, is one of the ten pitfalls identified by [+@arp2022]. This lesson develops linear regression and logistic regression from their loss functions, shows how they are fitted in closed form or by gradient descent, works one gradient step by hand, introduces L2 and L1 regularization and the tradeoff between bias and variance, and explains what the coefficients of a logistic regression do and do not tell you about a detector.

## Linear regression and the normal equation

A linear regression predicts a real number from a feature vector \(\mathbf{x} \in \mathbb{R}^d\) as \(\hat y = \mathbf{w}^\top\mathbf{x} + b\), with a weight vector \(\mathbf{w} \in \mathbb{R}^d\) and an intercept \(b\). Security examples are predicting the duration of a transfer from its size, or the expected number of connections a host makes in the next hour. Given \(n\) training pairs \((\mathbf{x}_i, y_i)\), the parameters are chosen to minimize the mean squared error (MSE),

\[
L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^{n}\big(y_i - \mathbf{w}^\top\mathbf{x}_i - b\big)^2. \label{eq:mse}
\]

Absorb the intercept into the weights by adding a constant feature 1 to every \(\mathbf{x}_i\), and stack the vectors as the rows of an \(n \times (d+1)\) matrix \(X\), with the targets in a vector \(\mathbf{y}\). The loss becomes \(\frac{1}{n}\lVert \mathbf{y} - X\boldsymbol{\theta}\rVert^2\) with \(\boldsymbol{\theta} = (b, \mathbf{w})\). Its gradient is \(-\frac{2}{n}X^\top(\mathbf{y} - X\boldsymbol{\theta})\), and setting it to zero gives the normal equation,

\[
X^\top X\,\boldsymbol{\theta} = X^\top\mathbf{y}, \qquad \hat{\boldsymbol{\theta}} = (X^\top X)^{-1}X^\top\mathbf{y}, \label{eq:normal}
\]

where the inverse exists when the columns of \(X\) are linearly independent. Because the loss is a convex quadratic, this stationary point is the global minimum.

Take four points with \(x = 1, 2, 3, 4\) and \(y = 2, 3, 5, 6\). Then \(X^\top X\) has entries \(n = 4\), \(\sum x_i = 10\) and \(\sum x_i^2 = 30\), and \(X^\top\mathbf{y} = (\sum y_i, \sum x_i y_i) = (16, 47)\). Solving the two equations \(4b + 10w = 16\) and \(10b + 30w = 47\) gives \(w = 1.4\) and \(b = 0.5\). The fitted values are 1.9, 3.3, 4.7 and 6.1, the residuals are 0.1, \(-0.3\), 0.3 and \(-0.1\), and the MSE is \(0.20/4 = 0.05\).

Solving \eqref{eq:normal} costs on the order of \(nd^2 + d^3\) operations. That is cheap for the dozen features of `flows.csv`, but not for millions of sparse text features, and it requires all the data at once.

## Gradient descent

Gradient descent minimizes a differentiable loss by repeatedly stepping against its gradient,

\[
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,\nabla L(\boldsymbol{\theta}), \label{eq:gd}
\]

where the learning rate \(\eta > 0\) sets the step size. For the four points above, starting from \(\boldsymbol{\theta} = (0, 0)\), the gradient is \(-\frac{2}{4}X^\top\mathbf{y} = (-8, -23.5)\), and with \(\eta = 0.05\) the first step moves to \((b, w) = (0.4, 1.175)\). After two more steps the parameters are \((0.477, 1.401)\), already close to the solution \((0.5, 1.4)\) in the slope, while the intercept converges more slowly. [[fig:u03-gradient-descent]] shows the path on the contours of the loss, and what happens when the learning rate is too large.

::: figure u03-gradient-descent
Gradient descent on the mean squared error of the four-point example. The contours are levels of the loss as a function of the intercept \(b\) and the slope \(w\); the cross marks the solution of the normal equation, \((0.5, 1.4)\). Both runs start at \((b, w) = (1.8, 0.4)\), a point chosen to make the geometry visible. With a learning rate of 0.05 (solid), the iterates drop quickly into the narrow valley and then creep along it toward the minimum. With a learning rate of 0.11 (dashed), close to the stability limit of about 0.12 for this loss, each step overshoots across the valley and the iterates zigzag, yet they advance further along it; above the limit they diverge. Neither run reaches the minimum within the 30 iterations shown. Computed from equation \eqref{eq:gd}.
:::

When the loss is an average over \(n\) records, its gradient is an average of per-record gradients. Stochastic gradient descent (SGD) replaces the full average by the gradient on one randomly chosen record, or on a small random minibatch, at each step. Each step is noisy but costs \(n\) times less, and the noise averages out over many steps. [+@bottou2010] argues that for large-scale problems, where computing time rather than the amount of data limits learning, SGD performs well, and shows that its averaged and second-order variants are asymptotically efficient after a single pass over the training set. Convergence results for plain SGD usually require learning rates that decrease over time with \(\sum_t \eta_t = \infty\) and \(\sum_t \eta_t^2 < \infty\).

Gradient descent is one tool among several. Neural networks (Unit 5) are trained by variants of SGD because nothing else scales to their size. Scikit-learn's `SGDClassifier` trains linear models by SGD, which suits data that arrives as a stream. Many other models are fitted differently. `LinearRegression` solves a least-squares problem directly with a matrix decomposition. `LogisticRegression` uses L-BFGS by default, a quasi-Newton method that uses gradients but chooses its steps from an approximation to the curvature. Support vector machines solve a constrained quadratic program with a specialized solver. Decision trees are grown by a greedy search over splits, naive Bayes is fitted by counting, and k-nearest neighbors stores the training data and does no fitting at all. Gradient boosting uses gradients of the loss, but with respect to the model's predictions, and each of its trees is still grown greedily (Lesson 3.3).

## Logistic regression

For a binary label \(y \in \{0, 1\}\), with 1 for attack, logistic regression models the probability of an attack as

\[
p(\mathbf{x}) = \sigma(\mathbf{w}^\top\mathbf{x} + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \label{eq:logistic}
\]

where the sigmoid \(\sigma\) maps any real score \(z\) to \((0, 1)\). Inverting the sigmoid shows that the log-odds are linear in the features, \(\log\frac{p}{1-p} = \mathbf{w}^\top\mathbf{x} + b\). The decision boundary \(p = 0.5\) is the hyperplane \(\mathbf{w}^\top\mathbf{x} + b = 0\).

The parameters maximize the likelihood of the training labels, which is the same as minimizing the log-loss, also called the binary cross-entropy,

\[
L(\mathbf{w}, b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i\log p_i + (1 - y_i)\log(1 - p_i)\Big], \qquad p_i = p(\mathbf{x}_i). \label{eq:logloss}
\]

A confident wrong prediction is expensive. An attack scored \(p = 0.01\) costs \(-\log 0.01 = 4.6\), while one scored 0.5 costs 0.69 ([[fig:u03-sigmoid-logloss]]). Using \(\sigma'(z) = \sigma(z)(1 - \sigma(z))\), the gradient takes a simple form,

\[
\nabla_{\mathbf{w}} L = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)\,\mathbf{x}_i, \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i). \label{eq:loggrad}
\]

Each record pulls the weights in the direction of its features, in proportion to its error \(p_i - y_i\). The log-loss is convex in \((\mathbf{w}, b)\), so any local minimum is global, but unlike the MSE of linear regression it has no closed-form minimizer, and an iterative method is needed. If the training data can be separated perfectly by a hyperplane, the unpenalized log-loss keeps decreasing as \(\lVert\mathbf{w}\rVert\) grows, and the weights diverge; the penalties below prevent this.

::: figure u03-sigmoid-logloss
(a) The sigmoid function \(\sigma(z)\) of equation \eqref{eq:logistic}, mapping a linear score to a probability. (b) The log-loss of a single record as a function of the score \(z\), for an attack (\(y = 1\), red) and for a normal record (\(y = 0\), blue). The loss grows almost linearly for confident mistakes and approaches zero for confident correct predictions. Computed from equations \eqref{eq:logistic} and \eqref{eq:logloss}.
:::

## One gradient step by hand

Three records have one feature each, \(x = -1, 0, 2\), with labels \(y = 0, 0, 1\). Start from \(w = 0\) and \(b = 0\). Every prediction is \(\sigma(0) = 0.5\), and the loss is \(\log 2 \approx 0.693\). The errors \(p_i - y_i\) are 0.5, 0.5 and \(-0.5\). From \eqref{eq:loggrad},

\[
\frac{\partial L}{\partial w} = \tfrac{1}{3}\big(0.5 \cdot (-1) + 0.5 \cdot 0 + (-0.5) \cdot 2\big) = -0.5, \label{eq:step}
\]

and \(\partial L/\partial b = \tfrac{1}{3}(0.5 + 0.5 - 0.5) = 0.1667\). With \(\eta = 1\), the update \eqref{eq:gd} gives \(w = 0.5\) and \(b = -0.1667\). The new scores \(z = wx + b\) are \(-0.667\), \(-0.167\) and \(0.833\), so the predicted probabilities are 0.339, 0.458 and 0.697. The two normal records moved toward 0 and the attack toward 1, and the loss fell to

\[
-\tfrac{1}{3}\big(\log 0.661 + \log 0.542 + \log 0.697\big) \approx 0.463.
\]

::: note Check your understanding
Repeat the first step with \(\eta = 0.1\) instead of 1. What are the new parameters, and why does the step still lower the loss?
:::

::: answer
The gradient is the same, so \(w = 0 - 0.1 \times (-0.5) = 0.05\) and \(b = 0 - 0.1 \times 0.1667 = -0.0167\). A small enough step in the direction of the negative gradient always lowers a differentiable loss that is not already at a stationary point, because the first-order change in the loss is \(-\eta\lVert\nabla L\rVert^2 < 0\). The decrease is smaller than with \(\eta = 1\), so more steps are needed; too large a step can overshoot and raise the loss.
:::

## Regularization and the tradeoff between bias and variance

A model with many features can fit the training data closely by giving weight to accidents of the sample, such as a port that happened to appear in three attacks. Regularization adds a penalty on the size of the weights to the loss,

\[
L_{\lambda}(\mathbf{w}, b) = L(\mathbf{w}, b) + \lambda\,\Omega(\mathbf{w}), \label{eq:penalty}
\]

where \(\Omega(\mathbf{w}) = \lVert\mathbf{w}\rVert_2^2 = \sum_j w_j^2\) for the L2 penalty and \(\Omega(\mathbf{w}) = \lVert\mathbf{w}\rVert_1 = \sum_j |w_j|\) for the L1 penalty, \(\lambda \ge 0\) sets the strength, and the intercept is usually not penalized. The L2 penalty, which gives ridge regression in the linear case, shrinks all weights continuously toward zero. The L1 penalty, the lasso of [+@tibshirani1996], tends to produce coefficients that are exactly zero, so it also selects features. Scikit-learn's `LogisticRegression` is parameterized by \(C\), which acts as an inverse penalty strength (it multiplies the summed data term instead of the penalty), so a small \(C\) means strong regularization. Because the penalty treats all weights alike, the features must be on comparable scales (Lesson 2.1).

The penalty trades two sources of error. For squared error, the expected error of a learned predictor \(\hat f\) at a point \(\mathbf{x}\), averaged over training sets and over the noise in \(y\), decomposes as

\[
\mathbb{E}\big[(y - \hat f(\mathbf{x}))^2\big] = \big(f(\mathbf{x}) - \mathbb{E}[\hat f(\mathbf{x})]\big)^2 + \mathrm{Var}\big[\hat f(\mathbf{x})\big] + \sigma^2, \label{eq:biasvar}
\]

where \(f(\mathbf{x})\) is the true regression function and \(\sigma^2\) the variance of the noise. The first term, the squared bias, measures how far the average learned model is from the truth; the second, the variance, measures how much the learned model changes from one training sample to another. Strong regularization lowers the variance and raises the bias, weak regularization does the opposite, and the best \(\lambda\) balances them. It is chosen on validation data or by cross-validation, never on the test set (Lesson 2.2).

Lab 3a fits L2- and L1-penalized logistic regressions over a range of \(C\) on the time-ordered split of the course data. [[fig:u03-regularization-path]] shows the coefficients of the numeric features and the average precision (AP). With the L1 penalty at \(C = {{res:lab03-models.l1_first_C:g}}\), only {{res:lab03-models.l1_first_count}} coefficients are nonzero, {{res:lab03-models.l1_first_features}}, and the remaining coefficients become nonzero as \(C\) grows. Test AP rises from {{res:lab03-models.path_ap_l2_min_C:.3f}} at the strongest L2 penalty to {{res:lab03-models.path_ap_l2_max_C:.3f}} at the weakest. With {{res:lab03-models.n_train:,}} training records and about two dozen feature columns, the variance of a linear model is small, and on this data a stronger penalty only adds bias. Lesson 3.3 shows the opposite case with decision trees.

::: figure u03-regularization-path
Regularization paths of logistic regression on the training days of Lab 3a. (a) and (b) Coefficients of the twelve standardized numeric features against \(C\) (logarithmic axis; small \(C\) means strong regularization) for the L1 and L2 penalties. The L1 path sets coefficients exactly to zero for small \(C\); the L2 path shrinks them smoothly. (c) Average precision on the training days (dashed) and on the test days (solid) for both penalties. Data from Lab 3a.
:::

::: note Check your understanding
Two features in a logistic regression are almost copies of each other, for example `count` and `srv_count` when most connections go to one service. How would an L1 and an L2 penalty treat them?
:::

::: answer
The data term cannot distinguish weight on one copy from weight on the other, since only the sum matters. The L2 penalty \(w_1^2 + w_2^2\) is smallest for a fixed sum when the weights are equal, so ridge spreads the effect evenly across the two. The L1 penalty \(|w_1| + |w_2|\) is the same for any split of a fixed sum with the same sign, so the lasso is indifferent and in practice tends to keep one and drop the other, with the choice sensitive to small changes in the data. Neither choice says which feature is the "real" cause.
:::

## Reading the coefficients

With standardized features, a coefficient \(w_j\) is the change in the log-odds of an attack for a one-standard-deviation increase in feature \(j\), holding the other features fixed, and \(e^{w_j}\) is the factor by which the odds are multiplied. In the logistic regression of Lab 3a (with the default \(C = 1\)), the coefficient of the log-transformed `count` is {{res:lab03-models.coef_count:.2f}}, that of the log-transformed `srv_count` is {{res:lab03-models.coef_srv_count:.2f}}, and that of `same_srv_rate` is {{res:lab03-models.coef_same_srv_rate:.2f}}. Read one at a time, these say that more connections to a host raise the odds of an attack, while more connections to the same service, and a larger share of them, lower the odds. The three features measure overlapping things (`same_srv_rate` is roughly `srv_count` divided by `count`), so a connection cannot change one of them while the others stay fixed, and the model can trade weight between them. Their individual values, and even their signs, can change when one of the three is dropped or the regularization changes, while the combined effect on the score changes much less. The phrase "holding the other features fixed" describes a change that rarely happens in real traffic. Interpret coefficients as a group, and only after checking how correlated the features are.

Three further cautions apply in security. A coefficient describes association in the training data, not a causal mechanism. Coefficients change when the class balance or the regularization changes. And a linear detector whose weights are known tells an attacker which features to change. An attacker who can lower the features with positive weights, for example by spreading a scan over more time, lowers the score in a predictable way. Unit 7 studies such evasion attacks.

Probabilities from a logistic regression are calibrated on the training distribution only if the model is well specified and trained without reweighting. With `class_weight="balanced"` they describe a world in which half of all records are attacks, and they must be corrected or recalibrated before being read as probabilities (Lesson 2.3).

::: note Check your understanding
A standardized feature has coefficient 0.69 in a logistic regression. A connection has a predicted probability of attack of 0.2. What does the model predict if that feature increases by one standard deviation and nothing else changes?
:::

::: answer
The odds are \(0.2/0.8 = 0.25\). The coefficient multiplies them by \(e^{0.69} \approx 1.99\), giving odds of about 0.50 and a probability of \(0.50/1.50 \approx 0.33\). A coefficient acts on odds, so the change in probability depends on where you start; the same increase from \(p = 0.9\) would only reach about 0.95.
:::

## What the lab shows

::: lab lab03-models
:::

Lab 3a trains a logistic regression next to six other classifiers on the time-ordered split, draws the regularization paths of [[fig:u03-regularization-path]] and prints the coefficients discussed above. Logistic regression is not the strongest model in that comparison, but it is fast, reproducible and easy to inspect, which is what a baseline should be.

## Summary

Linear regression minimizes the mean squared error and has a closed-form solution, the normal equation, which is practical when the number of features is moderate. Logistic regression models the log-odds of an attack as a linear function of the features and minimizes the log-loss, whose gradient is the feature vector weighted by the prediction error; it has no closed form and is fitted iteratively. Gradient descent and its stochastic variants are the standard tools for large and streaming problems and for neural networks, while many other models are fitted by closed-form solutions, quasi-Newton methods, quadratic programming, greedy search or counting. L2 and L1 penalties trade variance for bias, with L1 also selecting features, and the penalty strength is a hyperparameter chosen on validation data. Coefficients on standardized features are changes in log-odds, but correlated features share their effect, and class weighting distorts the probabilities.
