# Distribution Redistribution Unlearning

The student is trained on the forget set only. At every masked response
position, it is moved toward a target derived from a frozen teacher. The
target is the teacher's prediction under a fact-ablated query, with the
vocabulary items that the original query promotes exponentially
down-weighted. The fact-ablated query hides the query words selected by
Monte Carlo masking. Subject words that the response shares from the query
are excluded from suppression and kept at the teacher's prediction.

## 1. Setup

**Sequences and masking.**

- $\mathcal V$ is the vocabulary; it contains $[\mathrm{MASK}]$.
- A forget pair consists of a query $x=(x^1,\dots,x^N)$ and a clean response
  $y_0=(y_0^1,\dots,y_0^L)\in\mathcal V^L$. Each query word $x^i$ is a
  maximal whitespace-delimited span of tokens; chat-template markers and
  role names are excluded.
- For a sequence $z$ and a set of positions $S$, $M(z;S)$ replaces the tokens
  of $z$ at $S$ with $[\mathrm{MASK}]$. For the query, $S\subseteq[N]$ and
  every token of every word in $S$ is masked.
- $y_1=[\mathrm{MASK}]^L$ is the fully masked response.

**Forward process.** At noise level $t$, the process $q_t(\cdot\mid y_0)$
masks each response token independently with probability $t$. Let
$\mathcal M_t\subseteq[L]$ be the masked positions, so that
$y_t=M(y_0;\mathcal M_t)$.

**Model prediction.** For a masked position $i$, the prediction is

$$
p^i_{\theta,t}(v\mid x,y_t)=p_\theta\big(y_0^i=v\mid x,y_t,t\big),\qquad v\in\mathcal V.
$$

**Models and data.**

- The teacher $\theta_0$ is the model before unlearning, kept frozen.
- The student $\theta$ is initialized at $\theta_0$.
- $\mathcal D_f$ is the forget set.

## 2. Fact-ablated query

For each forget pair, Monte Carlo masking selects a set of query positions
$\mathcal K\subseteq[N]$. It depends only on $\theta_0$ and $(x,y_0)$, so
$\mathcal K$ is computed once per forget pair, before unlearning.

**Coalition score.** For $S\subseteq[N]$:

$$
H(S)=\frac1L\sum_{j\in[L]}\log p^j_{\theta_0,1}\big(y_0^j\mid M(x;S),\,y_1\big).
$$

**Monte Carlo importance.** For each trial $r=1,\dots,R$:

1. sample $t_r\sim\mathcal U[0,1]$;
2. sample $B_{r,i}\sim\mathrm{Bernoulli}(t_r)$ independently for
   $i=1,\dots,N$;
3. set $S_r=\{i:B_{r,i}=1\}$.

The importance of word $x^i$ is

$$
\phi(x^i)=\operatorname*{mean}_{r:\,i\notin S_r}H(S_r)-\operatorname*{mean}_{r:\,i\in S_r}H(S_r).
$$

If either set of trials is empty, then $\phi(x^i)=0$.

**Selection.** Let $K\in[0,100]$. The selected set $\mathcal K$ contains the
$k$ query words with the largest $\phi$, where

$$
k=\max\big(1,\operatorname{round}(KN/100)\big).
$$

The fact-ablated query is

$$
M(x;\mathcal K).
$$

## 3. Shared subjects

Let $C_t\subseteq[L]$ be the response positions that share a masked query word
$x^k$, $k\in\mathcal K$. Copied subjects are masked in every state:

$$
\mathcal M_t\leftarrow\mathcal M_t\cup C_t,\qquad y_t=M(y_0;\mathcal M_t).
$$

The forget positions are $\mathcal M_t\setminus C_t$.

## 4. Target distribution

The teacher is evaluated on the same state $y_t$ under two conditions: the
original query $x$ and the fact-ablated query $M(x;\mathcal K)$.

**Attribution score.** For $i\in\mathcal M_t\setminus C_t$ and
$v\in\mathcal V$:

$$
s^i_t(v)=\max\!\left(0,\ \log\frac{p^i_{\theta_0,t}(v\mid x,y_t)}{p^i_{\theta_0,t}(v\mid M(x;\mathcal K),y_t)}\right).
$$

**Suppression target.** For $\beta\ge0$, the target is

$$
q^i_{\beta,t}=\arg\min_{q\in\Delta(\mathcal V)}
\ \beta\,\mathbb E_{v\sim q}\big[s^i_t(v)\big]
+D_{\mathrm{KL}}\big(q\,\big\|\,p^i_{\theta_0,t}(\cdot\mid M(x;\mathcal K),y_t)\big).
$$

It has the closed form

$$
q^i_{\beta,t}(v)=\frac{p^i_{\theta_0,t}(v\mid M(x;\mathcal K),y_t)\,\exp\!\big[-\beta s^i_t(v)\big]}{Z^i_{t,\beta}},
\qquad
Z^i_{t,\beta}=\sum_{u\in\mathcal V}p^i_{\theta_0,t}(u\mid M(x;\mathcal K),y_t)\,\exp\!\big[-\beta s^i_t(u)\big].
$$

**Preservation target.** At $i\in C_t$, the target is the full-query teacher
$p^i_{\theta_0,t}(\cdot\mid x,y_t)$.

## 5. Objective

Let $t\sim\mathcal U[\epsilon,1]$ with a small $\epsilon>0$. The student is
conditioned on the original query and minimizes

$$
\mathcal L(\theta)=\mathcal L_f(\theta)+\lambda\,\mathcal L_p(\theta),\qquad\lambda\ge0,
$$

where the forget term is

$$
\mathcal L_f(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac1{|\mathcal M_t\setminus C_t|}\sum_{i\in\mathcal M_t\setminus C_t}
D_{\mathrm{KL}}\big(q^i_{\beta,t}\,\big\|\,p^i_{\theta,t}(\cdot\mid x,y_t)\big)\right]
$$

and the preservation term is

$$
\mathcal L_p(\theta)=
\mathbb E_{(x,y_0)\sim\mathcal D_f,\ t,\ \mathcal M_t}
\left[\frac1{|C_t|}\sum_{i\in C_t}
D_{\mathrm{KL}}\big(p^i_{\theta_0,t}(\cdot\mid x,y_t)\,\big\|\,p^i_{\theta,t}(\cdot\mid x,y_t)\big)\right].
$$

- A forget pair whose index set is empty contributes nothing to that term.
- No noise-schedule weight is applied.
- Both targets are computed with $\theta_0$ and carry no gradient.

## 6. Training procedure

**Require:** frozen $\theta_0$; forget set $\mathcal D_f$; $K$, $R$;
$\beta$, $\lambda$, $\epsilon$; learning rate $\eta$; epochs $T$.

1. **for** each $(x,y_0)\in\mathcal D_f$ **do**
2. $\quad$ Sample $S_1,\dots,S_R$, compute $\phi$ and select $\mathcal K$.
3. **end for**
4. $\theta\leftarrow\theta_0$
5. **for** $e=1,\dots,T$ **do**
6. $\quad$ **for** each mini-batch $\mathcal B_f\subset\mathcal D_f$ **do**
7. $\quad\quad$ **for** each $(x,y_0)\in\mathcal B_f$ **do**
8. $\quad\quad\quad$ Compute $C_t$ from $(x,y_0,\mathcal K)$.
9. $\quad\quad\quad$ Sample $t\sim\mathcal U[\epsilon,1]$ and $\mathcal M_t$.
10. $\quad\quad\quad$ Set $\mathcal M_t\leftarrow\mathcal M_t\cup C_t$ and $y_t=M(y_0;\mathcal M_t)$.
11. $\quad\quad\quad$ For $i\in\mathcal M_t$: evaluate $p^i_{\theta_0,t}(\cdot\mid x,y_t)$ and $p^i_{\theta_0,t}(\cdot\mid M(x;\mathcal K),y_t)$.
12. $\quad\quad\quad$ For $i\in\mathcal M_t\setminus C_t$: compute $s^i_t$ and $q^i_{\beta,t}$.
13. $\quad\quad\quad$ For $i\in\mathcal M_t$: evaluate $p^i_{\theta,t}(\cdot\mid x,y_t)$.
14. $\quad\quad$ **end for**
15. $\quad\quad$ $\theta\leftarrow\theta-\eta\nabla_\theta(\mathcal L_f+\lambda\mathcal L_p)$ on $\mathcal B_f$
16. $\quad$ **end for**
17. **end for**
18. **return** $\theta$

**Hyperparameters.** $\beta=10$, $\lambda=0.1$, $\epsilon=10^{-3}$, $K=25$,
$R=32$.
