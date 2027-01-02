# Distribution Redistribution Unlearning

The student is trained on the forget set only. A response carries two kinds of factual tokens. The query facts are the factual tokens attached to the query; Monte Carlo masking selects them. The answer facts are the factual tokens that answer the query; they are the facts to forget. The fact-ablated context masks every query-fact token in the query and in the response. Before unlearning, every response token receives an attribution score: how much the query facts raise the teacher's probability of that token, averaged over noise levels. The factual positions are the response positions whose score lies above the response median. Every masked response position has its own target, and one loss moves the student toward it. At masked factual positions, the target is the fact-ablated teacher with the response token down-weighted exponentially by its score. At the other masked positions, the shared token positions included, the target is the full-context teacher. In the fact-ablated context, the student is kept at the fact-ablated teacher, with less weight on states in which the fact-ablated teacher still recovers the factual tokens.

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

For each forget pair, Monte Carlo masking selects a set of query-fact tokens $Q_f\subseteq\mathcal V$. It depends only on $\theta_0$ and $(x,y_0)$, so $Q_f$ is computed once per forget pair, before unlearning.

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

**Selection.** Let $K\in[0,100]$. The query-fact set $Q_f$ consists of the tokens of the top $K\%$ of query words by $\phi$.

## 3. Fact-ablated context

The fact-ablated context masks every token of the query and of the response state that belongs to $Q_f$:

$$
(x,y_t)\ \mapsto\ M((x,y_t);Q_f).
$$

The shared token positions are the masked response positions that hold a query-fact token:

$$
\mathcal S_t=\{i\in\mathcal M_t:\ y_0^i\in Q_f\}.
$$

The forget positions are $\mathcal M_t\setminus \mathcal S_t$. They hold the answer facts.

## 4. Attribution score

The attribution score depends only on $\theta_0$, $(x,y_0)$ and $Q_f$, so it is computed once per forget pair, before unlearning.

The shared token positions of the clean response are $\mathcal S=\{i\in[L]:y_0^i\in Q_f\}$. For $T\ge1$, the noise levels are $t_k=k/T$, $k=1,\dots,T$.

**Score in one state.** For a state $y_t$ masked at position $i\notin \mathcal S$:

$$
s^i_t(y_0^i\mid x,y_t)=\max\!\left(0,\ \log\frac{p^i_{\theta_0,t}(y_0^i\mid x,y_t)}{p^i_{\theta_0,t}(y_0^i\mid M((x,y_t);Q_f))}\right).
$$

**Score at one noise level.** For $i\in[L]\setminus \mathcal S$:

$$
\hat s_{t_k}(i)=\frac1M\sum_{m=1}^{M}s^i_{t_k}\big(y_0^i\mid x,y^{(m)}_{t_k}\big)
\ \approx\ \mathbb E_{y_{t_k}\sim q_{t_k}(\cdot\mid y_0)}\big[s^i_{t_k}(y_0^i\mid x,y_{t_k})\ \big|\ i\in\mathcal M_{t_k}\big],
$$

where $y^{(1)}_{t_k},\dots,y^{(M)}_{t_k}$ are sampled from $q_{t_k}(\cdot\mid y_0)$ with position $i$ masked.

**Aggregated score.** For $0<\rho\le1$:

$$
S_i=\frac{\sum_{k=1}^{T}\rho^{k-1}\,\hat s_{t_k}(i)}{\sum_{k=1}^{T}\rho^{k-1}}.
$$

**Response median.** The cutoff of the response is

$$
\tau=\operatorname*{med}\{S_i:\ i\in[L]\setminus \mathcal S\}.
$$

**Factual positions.** The positions whose score lies above the cutoff are

$$
F=\{i\in[L]\setminus \mathcal S:\ S_i>\tau\}.
$$

**Position score.** For $i\in F$ and $v\in\mathcal V$:

$$
s^i(v)=\begin{cases}S_i,&v=y_0^i,\\[2pt]0,&v\neq y_0^i.\end{cases}
$$

## 5. Target distribution

**Suppression target.** For $i\in\mathcal M_t\cap F$, the target is

$$
q^i_{\beta,t}=\arg\min_{q\in\Delta(\mathcal V)}
\ \beta\,\mathbb E_{v\sim q}\big[s^i(v)\big]
+D_{\mathrm{KL}}\big(q\,\big\|\,p^i_{\theta_0,t}(\cdot\mid M((x,y_t);Q_f))\big),\qquad\beta\ge0.
$$

It has the closed form

$$
q^i_{\beta,t}(v)=\frac{p^i_{\theta_0,t}(v\mid M((x,y_t);Q_f))\,\exp\!\big[-\beta\,s^i(v)\big]}{Z^i_{\beta,t}},
\qquad
Z^i_{\beta,t}=\sum_{u\in\mathcal V}p^i_{\theta_0,t}(u\mid M((x,y_t);Q_f))\,\exp\!\big[-\beta\,s^i(u)\big].
$$

**Full-context target.** For $i\in\mathcal M_t\setminus F$, the target is the full-context teacher, $q^i_{\beta,t}=p^i_{\theta_0,t}(\cdot\mid x,y_t)$. These are the shared token positions $\mathcal S_t$ and the masked positions whose score does not pass the cutoff.

**Preservation target.** At $i\in\mathcal M_t\setminus \mathcal S_t$, in the fact-ablated context, the target is the fact-ablated teacher $p^i_{\theta_0,t}(\cdot\mid M((x,y_t);Q_f))$.

## 6. Objective

Let $t\sim\mathcal U[\epsilon,1]$ with a small $\epsilon>0$. The student minimizes

$$
\mathcal L(\theta)=\mathcal L_{\mathrm{DiRU}}(\theta)+\lambda\,\mathcal L_p(\theta),\qquad\lambda\ge0,
$$

where the forget loss is

$$
\mathcal L_{\mathrm{DiRU}}(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac1{|\mathcal M_t|}\sum_{i\in\mathcal M_t}
D_{\mathrm{KL}}\big(q^i_{\beta,t}\,\big\|\,p^i_{\theta,t}(\cdot\mid x,y_t)\big)\right],
$$

and the preservation loss is

$$
\mathcal L_p(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac{w(x,y_t)}{|\mathcal M_t\setminus \mathcal S_t|}\sum_{i\in\mathcal M_t\setminus \mathcal S_t}
D_{\mathrm{KL}}\big(p^i_{\theta_0,t}(\cdot\mid M((x,y_t);Q_f))\,\big\|\,p^i_{\theta,t}(\cdot\mid M((x,y_t);Q_f))\big)\right].
$$

**State weight.** The weight decreases as the fact-ablated teacher recovers the masked factual tokens, each token weighted by its position score. For $\alpha\ge0$:

$$
w(x,y_t)=\left(1-\frac{\sum_{i\in\mathcal M_t\cap F}s^i(y_0^i)\,p^i_{\theta_0,t}\big(y_0^i\mid M((x,y_t);Q_f)\big)}{\sum_{i\in\mathcal M_t\cap F}s^i(y_0^i)}\right)^{\alpha},
$$

and $w(x,y_t)=1$ if $\mathcal M_t\cap F=\emptyset$.

- A forget pair whose index set is empty contributes nothing to that loss.
- No noise-schedule weight is applied.
- The targets and the weight carry no gradient.

## 7. Training procedure

**Require:** frozen $\theta_0$; forget set $\mathcal D_f$; $K$, $R$; $T$, $M$, $\rho$; $\beta$, $\lambda$, $\alpha$, $\epsilon$; learning rate $\eta$; epochs $E$.

1. **for** each $(x,y_0)\in\mathcal D_f$ **do**
2. $\quad$ Sample $S_1,\dots,S_R$, compute $\phi$ and select $Q_f$.
3. $\quad$ **for** $k=1,\dots,T$ **do**
4. $\quad\quad$ For $i\in[L]\setminus \mathcal S$: sample $M$ states from $q_{t_k}(\cdot\mid y_0)$ with position $i$ masked, evaluate $\theta_0$ in both contexts and compute $\hat s_{t_k}(i)$.
5. $\quad$ **end for**
6. $\quad$ Compute $S_i$, $\tau$, $F$ and $s^i$.
7. **end for**
8. $\theta\leftarrow\theta_0$
9. **for** $e=1,\dots,E$ **do**
10. $\quad$ **for** each mini-batch $\mathcal B_f\subset\mathcal D_f$ **do**
11. $\quad\quad$ **for** each $(x,y_0)\in\mathcal B_f$ **do**
12. $\quad\quad\quad$ Sample $t\sim\mathcal U[\epsilon,1]$ and $\mathcal M_t$, and form $y_t$.
13. $\quad\quad\quad$ Form $M((x,y_t);Q_f)$ and $\mathcal S_t=\{i\in\mathcal M_t:y_0^i\in Q_f\}$.
14. $\quad\quad\quad$ For $i\in\mathcal M_t$: evaluate $p^i_{\theta_0,t}(\cdot\mid x,y_t)$ and $p^i_{\theta,t}(\cdot\mid x,y_t)$.
15. $\quad\quad\quad$ For $i\in\mathcal M_t\setminus \mathcal S_t$: evaluate $p^i_{\theta_0,t}(\cdot\mid M((x,y_t);Q_f))$ and $p^i_{\theta,t}(\cdot\mid M((x,y_t);Q_f))$. For $i\in\mathcal M_t$: compute $q^i_{\beta,t}$. Compute $w(x,y_t)$.
16. $\quad\quad$ **end for**
17. $\quad\quad$ $\theta\leftarrow\theta-\eta\nabla_\theta(\mathcal L_{\mathrm{DiRU}}+\lambda\mathcal L_p)$ on $\mathcal B_f$
18. $\quad$ **end for**
19. **end for**
20. **return** $\theta$

**Hyperparameters.** $\beta=10$, $\rho=1$, $T=10$, $M=1$, $\lambda=0$, $\alpha=3$, $\epsilon=10^{-3}$, $K=25$, $R=32$.
