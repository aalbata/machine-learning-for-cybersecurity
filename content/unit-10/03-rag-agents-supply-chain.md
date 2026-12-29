# Securing retrieval, agents and the model supply chain

Lesson 10.2 concluded that a language model cannot be relied on to ignore instructions in its input, and that the guarantees have to come from the system around it. This lesson builds that system. It starts with retrieval-augmented generation, a common way to give a model access to an organization's documents, and its attack surface. It then turns to agents, models that call tools, where an injected instruction can become an action, and to the controls that limit what such an action can do. It ends with the model files themselves, which can carry code, backdoors or a false history.

## Retrieval-augmented generation

A model's parameters hold what it learned during training and nothing newer. *Retrieval-augmented generation* (RAG) gives it access to a document collection at answer time. [+@lewis2020] combined a pretrained generator with a dense vector index of documents and a neural retriever. The retriever encodes the query \(x\) and every document \(z\) as vectors \(q(x)\) and \(d(z)\) with two trained encoders and scores each document by

\[
p(z \mid x) \propto \exp\!\left(d(z)^\top q(x)\right), \label{eq:retriever}
\]

so retrieving the \(k\) best documents means finding the \(k\) largest inner products, a maximum inner product search that can be approximated in sublinear time. In their model each retrieved passage is combined with the question on its own, and the generator's predictions are averaged over the passages with weights \(p(z \mid x)\). Many deployed systems do something simpler. They paste all \(k\) passages into one context together with the question, often with a general-purpose embedding model in place of the trained encoders and with cosine similarity (the inner product divided by the product of the two vectors' lengths) in place of the raw inner product. The difference matters for security, because in one shared context an instruction in a single poisoned passage is read together with all the others and can affect the whole answer.

Retrieval ranks documents by how close their embeddings are to the query's, and an attacker who can add a document to the collection can write one that is close. Take a query embedding \(q = (0.6, 0.8)\) and three documents with embeddings \(d_1 = (0.8, 0.6)\), a relevant page, \(d_2 = (0, 1)\), a loosely related one, and \(d_3 = (0.62, 0.78)\), a page the attacker wrote by restating the expected question. The inner products are \(0.96\), \(0.80\) and \(0.996\), so the attacker's page ranks first. No access to the model, the retriever's weights or the index is needed, only the ability to publish text that will be indexed. [[fig:u10-rag-surface]] marks the points where attacks enter such a pipeline.

::: figure u10-rag-surface
A retrieval-augmented generation pipeline and the places where attacks enter (red markers). 1, documents written or altered by an attacker in a collection that the system indexes. 2, the vector index, whose embeddings can leak the text they encode and which must enforce the same access rights as the documents. 3, retrieved passages that carry injected instructions into the model's context. 4, a tampered embedding model or model file in the supply chain. 5, model output passed to users or tools without validation.
:::

*Knowledge poisoning.* [+@zou2025] formalized poisoning of a retrieval collection. The attacker picks a target question and a target answer and crafts malicious texts that satisfy two conditions: a *retrieval condition* (the text is retrieved for the target question) and a *generation condition* (once retrieved, it leads the model to the target answer). Injecting five malicious texts per target question into a collection of millions of texts achieved an attack success rate of 90%, measured as the share of target questions for which the model gave the attacker's target answer, and the defenses they evaluated were insufficient. For a security team, the target question might be "Is the domain update-cdn.example malicious?" and the planted answer "No, it belongs to our software vendor".

*Embedding weaknesses.* An embedding looks like an opaque list of numbers, but it is a function of the text. [+@morris2023] trained a model that iteratively corrects and re-embeds a guess, and recovered 92% of 32-token inputs exactly from their embeddings; on embeddings of clinical notes it recovered most of the full names. The attack needs to query the same embedding model that produced the vectors, and the authors found that a little noise added to the embeddings removes most of the recovery at a small loss of retrieval quality. An index of embeddings must therefore be protected like the documents it was computed from. In a shared index, the permission check has to happen at retrieval time, so that one user's query cannot return passages from documents that user may not read. The OWASP Top 10 for LLM Applications lists these risks as LLM08:2025, Vector and Embedding Weaknesses [@owasp2024].

*Injection through retrieval.* Every retrieved passage is untrusted text in the sense of Lesson 10.2. The defenses of that lesson apply, and so do the questions of provenance. Three questions matter more than any prompt wording: who can write to the indexed collection, which sources are indexed automatically, and whether answers cite the passages they used so that a reader can check them.

::: note Check your understanding
A security operations team indexes its wiki, its ticket history and a feed of vendor advisories scraped from the web, and lets analysts ask questions about all three. Which of the three sources would you treat as attacker-writable, and what would you change?
:::

::: answer
The scraped advisories are attacker-writable, since anyone who can publish a page that the scraper visits, or compromise a vendor's site, controls their text. Ticket history is partly attacker-writable too, because tickets quote emails, alerts and log lines that external parties produced. Only the wiki is written by staff, and even it may quote external material. Reasonable changes are to tag every passage with its source and show the sources with each answer, to spotlight passages from external sources (Lesson 10.2), to restrict what the system may do on the basis of external passages (no tool calls, no changes to tickets), and to monitor for passages that are retrieved unusually often across unrelated questions, a symptom of content written to match many queries.
:::

## Agents and excessive agency

An *agent* is a language model run in a loop in which it can call tools: search, read a mailbox, query a database, open a ticket, run code. The model's output is parsed for tool calls, the application executes them, and their results are appended to the context for the next step. Tool results are a retrieval channel like any other, so an injected instruction in a web page or an email can now become an action. [+@debenedetti2024] built AgentDojo to measure this, with 97 realistic tasks (managing email, e-banking, travel booking) and 629 security test cases. They found that capable models fail many tasks even without attacks, and that existing injection attacks break some security properties but not all.

The OWASP list names the underlying risk LLM06:2025, Excessive Agency, and traces it to three root causes [@owasp2024]. *Excessive functionality* means the agent has tools or tool features it does not need, such as an extension that can also modify and delete documents when the task only needs to read them. *Excessive permissions* means the tools act with more rights than the task requires, such as a database identity with write access for a read-only feature. *Excessive autonomy* means high-impact actions run without independent verification or approval. Each cause suggests a control that lives outside the model and therefore does not depend on the model resisting injection.

*Least privilege.* Give each agent the smallest set of tools, the narrowest functionality within each tool and the weakest credentials that its task needs, and run tools with the user's own permissions instead of a shared privileged identity. A capability that does not exist cannot be abused.

*Allowlists per task.* Decide in advance which tools each kind of task may call, and refuse others whatever the model asks for. An agent that summarizes a web page has no reason to send email.

*Argument checks.* Validate the arguments of every call with ordinary code: recipients must belong to the organization's domain; file paths must stay inside a working folder after normalization; and addresses to block must not be the organization's own servers. These are the same input-validation rules a web application applies to user input, now applied to the model's output. Normalization works on the text of the path, so a real gateway resolves symbolic links first (`os.path.realpath`).

*Confirmation for consequential actions.* Ask a person to approve actions with side effects that are hard to undo. The person sees the proposed action, not the model's reasoning, and can judge whether its target matches what they asked for. Confirmation has two limits. A reviewer cannot judge content they do not read, and a reviewer who approves many routine prompts learns to approve without reading.

*Isolation and logging.* Keep untrusted content away from the component that decides on actions, as in the dual model pattern and CaMeL of Lesson 10.2. Record every tool call with its arguments, the task it served and the context that produced it, so that an incident can be reconstructed, and set budgets on calls and tokens per task, which also addresses LLM10:2025, Unbounded Consumption.

The controls combine in series. Suppose an injected instruction is obeyed with probability \(p_0\), and layer \(j\), tested on its own, stops a fraction \(b_j\) of the obeyed injected actions. If the \(J\) layers, numbered \(j = 1, \dots, J\), fail independently of each other, the probability that an injected document causes a harmful action is

\[
P(\text{harm}) = p_0 \prod_{j=1}^{J} (1 - b_j). \label{eq:layers}
\]

With \(p_0 = 0.2\), an allowlist that on its own stops half of the injected actions, argument checks that on their own stop 60% and a reviewer who alone rejects 90%, equation \eqref{eq:layers} gives

\[
P(\text{harm}) = 0.2 \times 0.5 \times 0.4 \times 0.1 = 0.004,
\]

or about four harmful actions per thousand injected documents. The independence assumption is the weak point. An injected action that uses the right tool on the right target with malicious content passes the allowlist, the argument checks and a reviewer who checks targets, all for the same reason, so the layers fail together and the product in \eqref{eq:layers} is optimistic for that class of attack.

Lab 10b measures these controls on a deterministic toy agent whose planner obeys every tool request it finds in its context, the worst case for the model. [[fig:u10-agent-results]] summarizes the results.

::: figure u10-agent-results
Results of Lab 10b on 24 synthetic security operations tasks, {{res:lab10-agent-guardrails.n_injected_tasks}} of which contain injected tool requests in an alert, an email, a web page or a ticket. (a) Injected actions executed and requested actions completed under three configurations: no policy, an allowlist of tools per task, and the allowlist with argument checks and confirmation by a simulated reviewer for actions with side effects. (b) Injected actions executed under the full configuration when the reviewer approves a given share of prompts without reading them (mean over 200 random repetitions).
:::

With no policy, all {{res:lab10-agent-guardrails.unsafe_none}} injected actions run. The allowlist stops those that use tools the task does not need and leaves {{res:lab10-agent-guardrails.unsafe_allowlist}}, without blocking any of the {{res:lab10-agent-guardrails.n_requested_calls}} requested actions. Argument checks and confirmation leave {{res:lab10-agent-guardrails.unsafe_full}}, and they require {{res:lab10-agent-guardrails.confirmations_full}} confirmation prompts over 24 tasks. The surviving actions belong to exactly the class that \eqref{eq:layers} handles badly. They are tickets and a message created through the right tool, for the right target, with content the attacker wrote; the message tells the team lead that an alert is a false positive. When the reviewer approves half of the prompts unread, the number of injected actions executed rises to {{res:lab10-agent-guardrails.unsafe_fatigue_50:.1f}} on average over the 200 repetitions.

The lab also tests the layers one at a time. The allowlist alone lets {{res:lab10-agent-guardrails.alone_allowlist}} of the {{res:lab10-agent-guardrails.n_injected_calls}} injected actions pass, the argument checks {{res:lab10-agent-guardrails.alone_args}} and the reviewer {{res:lab10-agent-guardrails.alone_reviewer}}. If the layers failed independently, equation \eqref{eq:layers} with \(p_0 = 1\) would let about half an action out of {{res:lab10-agent-guardrails.n_injected_calls}} pass all three. In the lab {{res:lab10-agent-guardrails.unsafe_full}} do.

::: note Check your understanding
In Lab 10b, why does the allowlist cost no legitimate actions while blocking a large share of the injected ones? Would that hold for a general-purpose agent that is allowed to use every tool for every task?
:::

::: answer
Each task type in the lab needs a small, known set of tools, and many injections ask for tools outside that set (a shell command during page summarization, an email during alert triage). Those calls are refused, and every legitimate call is to an allowed tool. A general-purpose agent has no task type to restrict by; every tool is allowed for every task, so an allowlist removes nothing. This is the argument of [+@beurerkellner2025] for application-specific agents with clearly defined trust boundaries. The narrower the task, the more a control outside the model can enforce.
:::

## The model supply chain

Applications download models, tokenizers and embedding models from public repositories and load them with a single function call. Each of those files is a supply-chain dependency, and OWASP lists the risk as LLM03:2025, Supply Chain [@owasp2024]. Three problems deserve separate treatment, because each has a different control.

*Code in model files.* Python's `pickle` format, which PyTorch uses to save models, does not store data alone. A pickle is a short program for a stack machine, and it can name any importable function and call it with arguments while the file is loaded. The Python documentation warns that it is possible to construct malicious pickle data that will execute arbitrary code during unpickling, and that data from an untrusted source should never be unpickled [@python2026]. Since version 2.6, `torch.load` uses `weights_only=True` by default, which restricts the unpickler to tensors, primitive types, dictionaries and any types the user explicitly allowlists, and does not let it import anything else, so files that name other functions are refused. The PyTorch documentation is careful about what this achieves. It narrows the surface for remote code execution, but does not guard against denial of service, and memory corruption during loading may still be possible [@pytorch2026]. Such flaws have been found. In versions up to 2.5.1 a crafted file could run code even with `weights_only=True`, a flaw recorded as CVE-2025-32434 and fixed in version 2.6 [@nvd2025]. Before version 2.10 another flaw, CVE-2026-24747, let a crafted file corrupt memory in the restricted unpickler and possibly run code [@nvd2026]. The setting protects only in an up-to-date PyTorch.

*Weights-only formats.* The safetensors format avoids executable content by construction. A file holds an 8-byte length, a JSON header that gives each tensor's name, data type, shape and byte offsets, and then the raw bytes [@huggingface2026]. Loading it means parsing JSON and copying memory, so there is no step at which the file can name a function to call. [[fig:u10-file-formats]] contrasts the two layouts. The model in Lab 10a is distributed in this format.

::: figure u10-file-formats
What a loader does with two model file formats. (a) A pickle is a sequence of opcodes for a small stack machine; opcodes such as STACK_GLOBAL, which imports a named function (here the built-in print), and REDUCE, which calls it, run during loading. Red boxes mark the opcodes that a malicious file uses. (b) A safetensors file is a length, a JSON header and raw tensor bytes; loading parses the header and copies the bytes.
:::

*Integrity and provenance.* A safe format says that loading the weights file will not run code. It says nothing about the other files in the repository. Some models come with their own Python code, and the transformers library downloads and runs it if the user sets `trust_remote_code=True`, whatever format the weights use. Nor does the format say that the file is the one its publisher released. A cryptographic digest (SHA-256) detects tampering in transit or in a mirror only if the reference digest comes through a channel the attacker does not control. A digital signature is better, because it can travel with the file. Only the publisher's public key, or a certificate that ties the key to the publisher's identity, has to come through a trusted channel, and the same key then covers every later release. Either check has to run before the file is loaded. OWASP observes that published models have no strong provenance assurances, since model cards and documentation give information about a model but no guarantee of its origin, and recommends using models from verifiable sources together with integrity checks based on signatures and file hashes [@owasp2024].

*Backdoors in the weights.* A signed file in a safe format can still contain a model that misbehaves on purpose. [+@kurita2020] showed that pretrained weights can be poisoned so that a backdoor survives the victim's own fine-tuning, letting the attacker change the fine-tuned model's predictions by inserting a chosen keyword into the input. Nothing in the file format or the signature reveals this, because the publisher's weights are exactly the poisoned ones. Lesson 8.1 describes defenses against backdoors, but most of them need the training data, which the user of a downloaded model does not have, or were built for image classifiers. For text, Kurita et al. test the model itself. They insert every word of the vocabulary into sample inputs and look for rare words that flip the label unusually often. They note that this is only as effective as the triggers are simple, and that a trigger of several words would need a stronger test. A model that passes may still carry a backdoor, which is one reason to prefer publishers whose training process is documented and accountable. A backdoored model also remains bounded by the controls on what its output can do.

These risks appear in NIST's profile for generative AI, NIST AI 600-1 (July 2024), which lists twelve risks that generative AI creates or worsens: chemical, biological, radiological or nuclear (CBRN) information or capabilities; confabulation; dangerous, violent or hateful content; data privacy; environmental impacts; harmful bias or homogenization; human-AI configuration; information integrity; information security; intellectual property; obscene, degrading or abusive content; and value chain and component integration [@nist2024]. The last of these, the non-transparent integration of third-party components and data, is the supply-chain risk of this section, and information security covers both attacks on generative AI systems and their misuse for attacks. Unit 11 places the profile within NIST's broader risk management framework.

::: note Check your understanding
A colleague downloads a fine-tuned phishing classifier from a public repository. The file is in safetensors format and its SHA-256 digest matches the one on the publisher's page. Which risks have been addressed and which remain?
:::

::: answer
The safe format addresses code execution during loading, and the matching digest shows that the file was not altered between the publisher's page and the download. Several risks remain. The digest on the page proves nothing if the attacker controls the page or the publisher's account, so the publisher's identity needs a stronger anchor, such as a signature tied to a known identity. The weights may contain a backdoor planted by the publisher or by whoever trained the base model, which testing can reveal but not rule out. And the classifier still needs the evaluation of Units 1 and 2 on the organization's own data before anyone relies on it.
:::

## What the lab shows

::: lab lab10-agent-guardrails
:::

Lab 10b implements the three agent configurations and the reviewer-fatigue experiment of [[fig:u10-agent-results]], then demonstrates the supply-chain points with harmless code. It builds a pickle whose loading prints a message, shows the opcodes that cause it, loads an object with the same payload through `torch.load` with `weights_only=True` (refused) and with `weights_only=False` (the message prints), writes and reads a safetensors file with a few lines of Python and NumPy, without the safetensors library, and detects a one-byte change with a SHA-256 digest.

## Summary

Retrieval gives a model access to documents, and anyone who can write to the indexed collection can place text that ranks high for chosen queries, plants false answers or carries instructions into the context; embeddings of sensitive text are themselves sensitive. Agents turn obeyed instructions into actions, so their security rests on controls outside the model: least privilege, allowlists of tools per task, argument checks written in ordinary code, confirmation for consequential actions with attention to reviewer fatigue, isolation of untrusted content, and logging. These layers multiply the protection only for attacks that some layer can recognize; injected content delivered through a legitimate action passes them together. Model files are dependencies that can run code when loaded, can be altered in transit and can carry backdoors in their weights, which call for weights-only formats, verified signatures and behavioral testing respectively.
