# Sequence models for logs

System logs are a sequence. Each line records an event, and the order of events carries meaning. A privileged action that follows a granted privilege request is ordinary; the same privileged action with no preceding authorization is not. A detector that treats log lines as an unordered bag of features throws away that order. This lesson builds models that read a log as a sequence of event templates and predict what should come next, flagging anything surprising. It develops the n-gram baseline, recurrent networks and the vanishing-gradient problem that limits them, the long short-term memory (LSTM) cell that mitigates it, and the DeepLog approach to anomaly detection. It also states carefully what a sequence model adds over an ordinary classifier, because ordinary classifiers can use order too.

## Logs as sequences of event templates

Raw log lines contain variable parts such as timestamps, identifiers and addresses. Log parsing replaces each line with a *template*, the constant part of the message, and treats the variable parts as parameters. For example the lines "Received block blk_3587 of size 67108864" and "Received block blk_9921 of size 33554432" share the template "Received block * of size *". A parser such as Drain [@he2017drain] assigns each distinct template an integer key, so a log file becomes a sequence of keys drawn from a finite vocabulary. The models in this lesson operate on that sequence of keys.

A next-event model estimates the probability of the next key given a short history of recent keys. Writing \(k_t\) for the key at position \(t\) and a window of the \(w\) most recent keys as the history, the model estimates, for each key \(v\) in the vocabulary,

\[
\Pr(k_t = v \mid k_{t-w}, \ldots, k_{t-1}). \label{eq:nextevent}
\]

To detect anomalies, the keys are sorted by their predicted probability and the actual next key is treated as normal if it falls among the \(g\) most probable, called the top-g candidates, and flagged otherwise. A whole sequence is flagged if any of its events is flagged. [+@du2017] introduced this rule in DeepLog. [[fig:u06-log-window]] illustrates the window and the top-g decision.

::: figure u06-log-window
A sliding window of the last w = 3 events (blue) feeds a next-event model, which outputs a probability for each possible next event. The events are ranked; the top g = 2 (green) count as normal and the rest (red) would flag the sequence. The probabilities shown are those of the Lab 6b workflow after WRITE_FILE, so the actual next event, LOGOUT, ranks first and this position is normal. An event outside the top g at any position flags the whole sequence. Drawn as a schematic, following the DeepLog decision rule.
:::

The parameter \(g\) sets the tradeoff. A small \(g\) is strict and flags more sequences, raising recall and lowering precision; a large \(g\) is permissive. The threshold plays the same role as the alert threshold of Unit 2, and it is chosen against an alert budget. The rule judges one event at a time. A run of twenty file reads is very unlikely as a whole, but each read is a likely next event, so nothing is flagged. Mass file access and repeated login attempts can leave this kind of trace. Count the events of each sequence as well, and flag a sequence in which any event occurs more often than in the normal training data.

## The n-gram baseline

The simplest next-event model counts. An n-gram model estimates \eqref{eq:nextevent} by the empirical frequency of each continuation of the history in the training data,

\[
\begin{aligned}
&\Pr(k_t = v \mid k_{t-w}, \ldots, k_{t-1}) \\
&\quad = \frac{\mathrm{count}(k_{t-w}, \ldots, k_{t-1}, v)}{\mathrm{count}(k_{t-w}, \ldots, k_{t-1})}.
\end{aligned} \label{eq:ngram}
\]

Here the history length \(w\) is the order of the model. This baseline is fast and can be strong. On their benchmark, [+@du2017] report that an n-gram model performs well with a history of one event but that its performance drops sharply as the history grows. Its weakness is that it has no estimate for a history it never saw during training, since the denominator of \eqref{eq:ngram} is zero, and the continuation is treated as unseen. A common remedy is to back off to a shorter history when the longer one was never seen. For a vocabulary of any size the number of possible histories grows as the vocabulary raised to the power \(w\), so long histories are rarely all observed, and the model becomes brittle exactly when more context would help.

## Recurrent networks and the vanishing-gradient problem

A recurrent neural network (RNN) reads a sequence one element at a time and maintains a hidden state that summarizes what it has seen. At step \(t\) it updates the state from the previous state and the current input, \(h_t = \phi(W h_{t-1} + U x_t + b)\), and predicts the next event from \(h_t\). Here \(x_t\) is the input vector at step \(t\) (for a log, a vector representing the key \(k_t\)), \(W\) and \(U\) are learned weight matrices, \(b\) is a learned bias vector and \(\phi\) is an elementwise activation such as \(\tanh\). In principle the state can carry information from arbitrarily far back, so an RNN is not limited to a fixed window like the n-gram model.

In practice training an RNN to use distant context is hard. The gradient of a loss at step \(t\) with respect to a state many steps earlier is a product of many factors, one per step, and such a product tends either to zero or to infinity as the number of steps grows. [+@bengio1994] showed why gradient descent struggles to learn long-term dependencies. In their analysis a recurrent system that stores information reliably for a long time has gradients that vanish over that time, a tradeoff between latching information for long periods and learning efficiently by gradient descent. A simple numeric view makes the effect concrete. If each step multiplies the backpropagated gradient by a factor of about 0.7, then after 20 steps the gradient is scaled by \(0.7^{20} \approx 0.000798\), which vanishes; if the factor is 1.3, the scale is \(1.3^{20} \approx 190\), which explodes. A vanished gradient carries almost no signal from distant steps. An exploded one is large enough to throw the weights far off in a single update, and in practice it is rescaled to a maximum norm first, which is called *gradient clipping*.

::: note Check your understanding
A recurrent network is trained on sequences where the event that determines whether a sequence is malicious occurs about 30 steps before the end. If each backpropagation step scales the gradient by roughly 0.8, how large is the scale after 30 steps, and what does that imply?
:::

::: answer
The scale is \(0.8^{30} \approx 0.00124\). The gradient reaching the decisive early event is about one thousandth of its original size, so the network receives almost no training signal for that long-range dependency. This is the vanishing-gradient problem that motivates gated architectures.
:::

## LSTM gates

The long short-term memory cell of [+@hochreiter1997] addresses vanishing gradients by adding a *cell state* that is updated mostly by addition rather than repeated multiplication, together with multiplicative gates that control what enters the cell state and what is read from it. The original design had an input gate and an output gate; the *forget gate*, which lets the cell discard stored information, was added by [+@gers2000]. Writing \([h_{t-1}, x_t]\) for the concatenation of the previous output and the current input, the cell computes

\[
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f), \\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i), \\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o),
\end{aligned} \label{eq:lstm-gates}
\]

where \(\sigma\) is the logistic sigmoid, \(W_f\), \(W_i\), \(W_o\) and \(b_f\), \(b_i\), \(b_o\) are the learned weight matrices and bias vectors of the gates, and \(f_t\), \(i_t\), \(o_t\) are the forget, input and output gates, each with entries in \((0, 1)\). A candidate update and the new cell and output states are

\[
\begin{aligned}
\tilde{c}_t &= \tanh(W_c [h_{t-1}, x_t] + b_c), \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \\
h_t &= o_t \odot \tanh(c_t),
\end{aligned} \label{eq:lstm-state}
\]

where \(W_c\) and \(b_c\) are the weight matrix and bias vector of the candidate and \(\odot\) is elementwise multiplication. These equations are the form implemented in current deep-learning libraries, including the PyTorch LSTM used in Lab 6b. The original papers squash the cell input and output with scaled logistic functions in place of the two \(\tanh\) functions, and they let several cells in a memory block share one set of gates, which does not change the mechanism. The forget gate scales the old cell state, the input gate scales the candidate, and the output gate scales what is read out. When the forget gate is near one and the input gate near zero, the cell state passes through almost unchanged, which lets information and gradients flow across many steps. [[fig:u06-lstm-cell]] shows the arrangement.

::: figure u06-lstm-cell
An LSTM cell. The cell state c runs along the top with mostly additive updates, the path that preserves information across many steps. The forget gate f, input gate i and output gate o, computed from the current input and previous output by equation \eqref{eq:lstm-gates}, control what the cell discards, stores and reads out. Drawn as a schematic.
:::

A single scalar cell makes the arithmetic checkable. Take an input \(x_t = 1\), previous output \(h_{t-1} = 0\) and previous cell state \(c_{t-1} = 0.5\), with weights chosen so that the gate pre-activations are \(1.4\) for the forget gate, \(0.4\) for the input gate, \(0.9\) for the output gate and \(1.0\) for the candidate. Then \(f_t = \sigma(1.4) = 0.8022\), \(i_t = \sigma(0.4) = 0.5987\), \(o_t = \sigma(0.9) = 0.7109\) and \(\tilde{c}_t = \tanh(1.0) = 0.7616\). By equation \eqref{eq:lstm-state}, the new cell state and output are

\[
\begin{aligned}
c_t &= 0.8022 \times 0.5 \\
&\quad + 0.5987 \times 0.7616 = 0.857, \\
h_t &= 0.7109 \times \tanh(0.857) \\
&= 0.7109 \times 0.6947 = 0.494.
\end{aligned}
\]

The high forget gate keeps most of the old cell state while the input gate admits part of the new candidate.

::: note Check your understanding
In the scalar example above, change only the forget-gate pre-activation from \(1.4\) to \(-2\). What are the new \(c_t\) and \(h_t\), and what has the cell done with its old state?
:::

::: answer
The forget gate becomes \(f_t = \sigma(-2) = 0.1192\), so

\[
\begin{aligned}
c_t &= 0.1192 \times 0.5 \\
&\quad + 0.5987 \times 0.7616 \\
&= 0.0596 + 0.4560 = 0.5156, \\
h_t &= 0.7109 \times \tanh(0.5156) \\
&= 0.7109 \times 0.4743 = 0.337.
\end{aligned}
\]

The cell has discarded almost all of its old state, which now contributes 0.0596 instead of 0.4011, and the new cell state consists mostly of the admitted candidate. This is the reset behavior that the forget gate of [+@gers2000] was introduced to provide.
:::

The gated recurrent unit (GRU) of [+@cho2014] is a simpler variant with two gates, an update gate that interpolates between the old state and a candidate and a reset gate that controls how much past state enters the candidate, with no separate cell state. With three sets of weights instead of the LSTM's four, it has fewer parameters than an LSTM of the same width.

## DeepLog and what sequence models add

DeepLog [@du2017] trains an LSTM next-event model on normal log sequences only and applies the top-g rule to its estimate of \eqref{eq:nextevent}. It reads a fixed window of recent keys, 10 by default, whereas the LSTM of Lab 6b reads the whole prefix of a sequence. Because it learns from normal behavior alone, it needs no labeled attacks, which suits a setting where normal operation is abundant and attacks are rare and varied. Unlike the n-gram model, the LSTM shares information across histories through its hidden state, so a history it never saw exactly can still receive a sensible prediction.

It is tempting to say that only a sequence model can use order, but that is not accurate. An ordinary classifier can be given order through features, for example the identity of the previous one or two events (lag features) or n-gram indicators. Counts of events within a sliding window say which events were recent but not in which order they came, so two events swapped inside the window leave them unchanged. What a recurrent model adds is the ability to summarize a variable-length history in a learned state and to generalize across histories, rather than relying on a fixed set of hand-chosen window or lag features. The useful comparison is therefore between a model that learns its own summary of the past and one given a fixed, human-designed summary.

Transformers, which Unit 10 covers, are the main alternative to recurrent models for sequences. They replace recurrence with an attention mechanism that lets each position attend directly to any other, or in a next-event model to any earlier one, which shortens the path between distant positions and allows training in parallel [@vaswani2017]. A note of caution applies to all of these models. [+@le2022] re-evaluated several deep log-anomaly detectors and found that the results depend strongly on how the training data are selected, how log events are grouped into sequences, the class balance and the noise in the data, and they conclude that log-based anomaly detection has not been solved. A high score on one benchmark does not transfer automatically to a new system's logs.

## What the lab shows

::: lab lab06-log-lstm
:::

In Lab 6b you generate synthetic log sequences from a stochastic workflow, inject three kinds of anomalies, and compare an n-gram model with a history of {{res:lab06-log-lstm.history}} events against an LSTM next-event model that reads the whole prefix of each sequence. The sequences are synthetic because labeled security-log datasets are scarce and system specific, and a generator lets you control exactly which anomalies are present. The lab keeps an out-of-order swap only when the swapped sequence contains a transition that the workflow cannot produce, so every sequence labeled anomalous really is one and precision and recall are meaningful. [[fig:u06-log-pr]] shows how recall and precision change as the top-g threshold grows. At \(g = 2\) the LSTM flags anomalies with recall {{res:lab06-log-lstm.lstm_r_g2:.2f}}, but it also flags most normal sequences, because many normal transitions have a low probability, most often 0.2, and fall outside the top two, so its precision is only {{res:lab06-log-lstm.lstm_p_g2:.2f}}, not far above the 0.23 that flagging every sequence would give (the n-gram model reaches recall {{res:lab06-log-lstm.ngram_r_g2:.2f}} at precision {{res:lab06-log-lstm.ngram_p_g2:.2f}}). At \(g = 4\), the largest number of successors any event has in the workflow, neither model flags a normal sequence, so both reach precision {{res:lab06-log-lstm.lstm_p_g4:.2f}}. The n-gram model keeps recall {{res:lab06-log-lstm.ngram_r_g4:.2f}} there, while the LSTM's recall falls to {{res:lab06-log-lstm.lstm_r_g4:.2f}}.

::: figure u06-log-pr
Recall (a) and precision (b) of the n-gram and LSTM next-event detectors as the top-g threshold varies from 1 to 4, on a test set of {{res:lab06-log-lstm.n_test_normal:,}} held-out normal sequences and {{res:lab06-log-lstm.n_test_anom:,}} injected anomalies. A larger g is more permissive, so recall can only stay level or fall; on this test set precision rises. Produced by Lab 6b.
:::

The table below gives recall per anomaly kind at \(g = 4\), the operating point at which neither model flags a normal sequence. Both models catch every rare-transition and privileged-without-authorization anomaly. They differ on the out-of-order anomalies. The LSTM's top g always contains g events, so after an event with fewer than g possible successors (LOGIN has one, AUTH_OK three) it also accepts events that the workflow never produces at that point, and some swaps pass unflagged. The n-gram model ranks only continuations it has observed after the current history, so it rejects every continuation it never saw after that history in training. The gap comes from the decision rule more than from the model. Rejecting whatever was never counted acts as a floor on the probability, and the plain top-g rule gives the LSTM no such floor. Flagging in addition every event whose predicted probability is below {{res:lab06-log-lstm.floor:.2f}} closes the gap. That value can be set without test data, since no event of a normal training sequence gets a probability below {{res:lab06-log-lstm.min_train_prob:.2f}}. With it the LSTM reaches recall {{res:lab06-log-lstm.lstm_r_g4_floor:.2f}} at \(g = 4\) at precision {{res:lab06-log-lstm.lstm_p_g4_floor:.2f}}.

| Anomaly kind | n-gram recall | LSTM recall |
|---|---|---|
| out-of-order step | {{res:lab06-log-lstm.ngram_recall_ooo_g4:.2f}} | {{res:lab06-log-lstm.lstm_recall_ooo_g4:.2f}} |
| rare transition | {{res:lab06-log-lstm.ngram_recall_rare_g4:.2f}} | {{res:lab06-log-lstm.lstm_recall_rare_g4:.2f}} |
| privileged step without authorization | {{res:lab06-log-lstm.ngram_recall_priv_g4:.2f}} | {{res:lab06-log-lstm.lstm_recall_priv_g4:.2f}} |

In this workflow the next event depends only on the current one, so a short n-gram history is the correct model. The counting baseline has recall at least as high as the LSTM at every g, and at \(g = 4\), where neither model flags a normal sequence, it matches the LSTM on two anomaly kinds and beats it on the third under the plain top-g rule. At \(g = 2\) and \(g = 3\) both models catch every anomaly but flag many normal sequences. The LSTM has the slightly higher precision in this run, but the difference is within the variation between training runs. This agrees with the strength of the short-history n-gram baseline that [+@du2017] report. The ability of the LSTM to generalize across histories would matter for dependencies that reach further back than any history the n-gram model can afford to count.

## Summary

A log becomes a sequence of event-template keys, and a next-event model estimates the distribution of the next key from a recent history, flagging any event outside the top g. An n-gram model estimates this by counting and can be strong at short histories, but it has nothing to say about histories it never saw. Recurrent networks can in principle carry distant context, but the vanishing-gradient problem makes long-range learning hard, which the LSTM mitigates with an additive cell state and multiplicative gates defined in equations \eqref{eq:lstm-gates} and \eqref{eq:lstm-state}. DeepLog applies an LSTM next-event model trained on normal logs with the top-g rule. Plain classifiers can use order through lag or n-gram features, and what a sequence model adds is a learned summary of a variable-length history. On the lab's first-order workflow the counting baseline has recall at least as high as the LSTM at every g and outperforms it at \(g = 4\) under the plain top-g rule, where neither model flags a normal sequence. A floor on the probability closes that gap. Transformers are the main alternative to recurrent models, and careful evaluation remains necessary because benchmark accuracy does not transfer automatically to a new system.
