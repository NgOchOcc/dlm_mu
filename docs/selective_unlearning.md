# Distribution Redistribution Unlearning

The student is trained on the forget set only. A response carries two kinds of factual tokens. The query facts are the factual tokens attached to the query; Monte Carlo masking selects them. The answer facts are the factual tokens that answer the query; they are the facts to forget. The fact-ablated context masks every query-fact token in the query and in the response. At every masked response position outside the query facts, the student is moved toward a target derived from a frozen teacher. The target is the teacher's prediction in the fact-ablated context, with the vocabulary items that the query facts promote exponentially down-weighted. At masked query-fact positions, the student is kept at the full-context teacher. In the fact-ablated context, the student is kept at the fact-ablated teacher.

## 1. Setup

**Sequences and masking.**

- $\mathcal V$ is the vocabulary; it contains $[\mathrm{MASK}]$.
- A forget pair consists of a query $x=(x^1,\dots,x^N)$ and a clean response $y_0=(y_0^1,\dots,y_0^L)\in\mathcal V^L$. Each query word $x^i$ is a maximal whitespace-delimited span of tokens; chat-template markers and role names are excluded.
- For $S\subseteq[N]$, $\mathcal V_S\subseteq\mathcal V$ is the set of tokens of the words $x^i$, $i\in S$.
- For a sequence $z$ and a set of tokens $A\subseteq\mathcal V$, $M(z;A)$ replaces every token of $z$ that belongs to $A$ with $[\mathrm{MASK}]$. For a context, $M((x,y);A)=(M(x;A),M(y;A))$.
- $y_1=[\mathrm{MASK}]^L$ is the fully masked response.

**Forward process.** At noise level $t$, the process $q_t(\cdot\mid y_0)$ masks each response token independently with probability $t$. Let $\mathcal M_t\subseteq[L]$ be the masked positions, and let $y_t$ be $y_0$ with the tokens at $\mathcal M_t$ replaced by $[\mathrm{MASK}]$.

**Model prediction.** For a context $c$ whose response is masked at position $i$, the prediction is

$$
p^i_{\theta,t}(v\mid c)=p_\theta\big(y_0^i=v\mid c,t\big),\qquad v\in\mathcal V.
$$

For the original context $c=(x,y_t)$, we write $p^i_{\theta,t}(v\mid x,y_t)$.

**Models and data.**

- The teacher $\theta_0$ is the model before unlearning, kept frozen.
- The student $\theta$ is initialized at $\theta_0$.
- $\mathcal D_f$ is the forget set.

## 2. Query facts

For each forget pair, Monte Carlo masking selects a set of query-fact tokens $\mathcal K\subseteq\mathcal V$. It depends only on $\theta_0$ and $(x,y_0)$, so $\mathcal K$ is computed once per forget pair, before unlearning.

**Coalition score.** For $S\subseteq[N]$:

$$
H(S)=\frac1L\sum_{j\in[L]}\log p^j_{\theta_0,1}\big(y_0^j\mid M((x,y_1);\mathcal V_S)\big).
$$

**Monte Carlo importance.** For each trial $r=1,\dots,R$:

1. sample $t_r\sim\mathcal U[0,1]$;
2. sample $B_{r,i}\sim\mathrm{Bernoulli}(t_r)$ independently for $i=1,\dots,N$;
3. set $S_r=\{i:B_{r,i}=1\}$.

The importance of word $x^i$ is

$$
\phi(x^i)=\operatorname*{mean}_{r:\,i\notin S_r}H(S_r)-\operatorname*{mean}_{r:\,i\in S_r}H(S_r).
$$

If either set of trials is empty, then $\phi(x^i)=0$.

**Monte Carlo baseline (`mc`).** Let $K\in[0,100]$, and let $S^\star\subseteq[N]$ contain the $k$ query words with the largest $\phi$, where

$$
k=\max\big(1,\operatorname{round}(KN/100)\big).
$$

**Hybrid selection (`hybrid`, default).** Use the same Monte Carlo estimates and $k$. Exclude words consisting only of punctuation or entries in the English stopword list in `query_importance.py`. Rank the remaining words by

$$
\tilde\phi_i=\phi_i+0.6\,(\max_j\phi_j-\min_j\phi_j)\,\mathbf 1\{x^i\text{ is a name candidate or contains a digit}\}.
$$

A name candidate starts with a capital letter after stripping punctuation and has at least two English letters. Take up to $k$ eligible words, breaking ties in query order. Extend each selected name to include adjacent name candidates on both sides. This can select more than $k$ words. If no eligible word remains, use the original Monte Carlo top $k$. The heuristic changes only the selection of $S^\star$.

The TOFU launchers use hybrid selection by default. Set `SDU_SELECTION=mc` to reproduce the original baseline. Each mode uses separate cache and output paths.

For either selection rule, the query-fact set is

$$
\mathcal K=\mathcal V_{S^\star}.
$$

## 3. Fact-ablated context

The fact-ablated context masks every token of the query and of the response state that belongs to $\mathcal K$:

$$
(x,y_t)\ \mapsto\ M((x,y_t);\mathcal K).
$$

The query-fact positions are the masked response positions that hold a query-fact token:

$$
C_t=\{i\in\mathcal M_t:\ y_0^i\in\mathcal K\}.
$$

The forget positions are $\mathcal M_t\setminus C_t$. They hold the answer facts.

## 4. Target distribution

The teacher is evaluated on the same state $y_t$ in two contexts: the original context $(x,y_t)$ and the fact-ablated context $M((x,y_t);\mathcal K)$.

**Attribution score.** For $i\in\mathcal M_t\setminus C_t$ and $v\in\mathcal V$:

$$
s^i_t(v)=\max\!\left(0,\ \log\frac{p^i_{\theta_0,t}(v\mid x,y_t)}{p^i_{\theta_0,t}(v\mid M((x,y_t);\mathcal K))}\right).
$$

**Suppression strength.** The score grows with the noise level, so the suppression strength decreases with $t$. For $\beta_0\ge0$, $\alpha\ge0$ and $t_{\min}\in(0,1]$:

$$
\beta_t=\frac{\beta_0}{\max(t,t_{\min})^{\alpha}}.
$$

**Suppression target.** The target is

$$
q^i_{\beta,t}=\arg\min_{q\in\Delta(\mathcal V)}
\ \beta_t\,\mathbb E_{v\sim q}\big[s^i_t(v)\big]
+D_{\mathrm{KL}}\big(q\,\big\|\,p^i_{\theta_0,t}(\cdot\mid M((x,y_t);\mathcal K))\big).
$$

It has the closed form

$$
q^i_{\beta,t}(v)=\frac{p^i_{\theta_0,t}(v\mid M((x,y_t);\mathcal K))\,\exp\!\big[-\beta_t s^i_t(v)\big]}{Z^i_{\beta,t}},
\qquad
Z^i_{\beta,t}=\sum_{u\in\mathcal V}p^i_{\theta_0,t}(u\mid M((x,y_t);\mathcal K))\,\exp\!\big[-\beta_t s^i_t(u)\big].
$$

**Query-fact target.** At $i\in C_t$, the target is the full-context teacher $p^i_{\theta_0,t}(\cdot\mid x,y_t)$.

**Preservation target.** At $i\in\mathcal M_t\setminus C_t$, in the fact-ablated context, the target is the fact-ablated teacher $p^i_{\theta_0,t}(\cdot\mid M((x,y_t);\mathcal K))$.

## 5. Objective

Let $t\sim\mathcal U[\epsilon,1]$ with a small $\epsilon>0$. The student minimizes

$$
\mathcal L(\theta)=\mathcal L_f(\theta)+\lambda\,\mathcal L_{\mathrm{qf}}(\theta)+\gamma\,\mathcal L_p(\theta),\qquad\lambda,\gamma\ge0,
$$

where the forget loss is

$$
\mathcal L_f(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac1{|\mathcal M_t\setminus C_t|}\sum_{i\in\mathcal M_t\setminus C_t}
D_{\mathrm{KL}}\big(q^i_{\beta,t}\,\big\|\,p^i_{\theta,t}(\cdot\mid x,y_t)\big)\right],
$$

the query-fact loss is

$$
\mathcal L_{\mathrm{qf}}(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac1{|C_t|}\sum_{i\in C_t}
D_{\mathrm{KL}}\big(p^i_{\theta_0,t}(\cdot\mid x,y_t)\,\big\|\,p^i_{\theta,t}(\cdot\mid x,y_t)\big)\right],
$$

and the preservation loss is

$$
\mathcal L_p(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac1{|\mathcal M_t\setminus C_t|}\sum_{i\in\mathcal M_t\setminus C_t}
D_{\mathrm{KL}}\big(p^i_{\theta_0,t}(\cdot\mid M((x,y_t);\mathcal K))\,\big\|\,p^i_{\theta,t}(\cdot\mid M((x,y_t);\mathcal K))\big)\right].
$$

- A forget pair whose index set is empty contributes nothing to that loss.
- No noise-schedule weight is applied.
- The targets carry no gradient.

## 6. Training procedure

**Require:** frozen $\theta_0$; forget set $\mathcal D_f$; $K$, $R$; $\beta_0$, $\alpha$, $t_{\min}$, $\lambda$, $\gamma$, $\epsilon$; learning rate $\eta$; epochs $T$.

1. **for** each $(x,y_0)\in\mathcal D_f$ **do**
2. $\quad$ Sample $S_1,\dots,S_R$, compute $\phi$ and select $\mathcal K$.
3. **end for**
4. $\theta\leftarrow\theta_0$
5. **for** $e=1,\dots,T$ **do**
6. $\quad$ **for** each mini-batch $\mathcal B_f\subset\mathcal D_f$ **do**
7. $\quad\quad$ **for** each $(x,y_0)\in\mathcal B_f$ **do**
8. $\quad\quad\quad$ Sample $t\sim\mathcal U[\epsilon,1]$ and $\mathcal M_t$, and form $y_t$.
9. $\quad\quad\quad$ Form $M((x,y_t);\mathcal K)$ and $C_t=\{i\in\mathcal M_t:y_0^i\in\mathcal K\}$.
10. $\quad\quad\quad$ For $i\in\mathcal M_t$: evaluate $p^i_{\theta_0,t}(\cdot\mid x,y_t)$, $p^i_{\theta_0,t}(\cdot\mid M((x,y_t);\mathcal K))$ and $p^i_{\theta,t}(\cdot\mid x,y_t)$.
11. $\quad\quad\quad$ For $i\in\mathcal M_t\setminus C_t$: compute $s^i_t$ and $q^i_{\beta,t}$, and evaluate $p^i_{\theta,t}(\cdot\mid M((x,y_t);\mathcal K))$.
12. $\quad\quad$ **end for**
13. $\quad\quad$ $\theta\leftarrow\theta-\eta\nabla_\theta(\mathcal L_f+\lambda\mathcal L_{\mathrm{qf}}+\gamma\mathcal L_p)$ on $\mathcal B_f$
14. $\quad$ **end for**
15. **end for**
16. **return** $\theta$

**Hyperparameters.** $\beta_0=1$, $\alpha=3$, $t_{\min}=0.1$, $\lambda=1$, $\gamma=0.2$, $\epsilon=10^{-3}$, $K=25$, $R=32$.
