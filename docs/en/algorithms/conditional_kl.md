# Conditional KL reward regularization

`actor.ckl_ctl` regularizes the distribution of **positive responses within each
prompt**, where positive means raw reward > 0. It activates only when the prompt has
at least two valid positive responses. Nonpositive responses receive zero CKL reward.
Its default is `0.0` (disabled). It is independent of
`actor.kl_ctl`: set ordinary KL to zero when the objective is conditional-only
regularization.

## Derivation

Fix a prompt $x$. Let $p(y)=\pi_\theta(y\mid x)$, $q(y)=\pi_{\rm ref}(y\mid x)$,
and let $r=\mathbf{1}\{R_{\rm raw}(x,y)>0\}$ be the deterministic outcome class.
Raw rewards need not be binary. Write
$P_r=p(r)$, $Q_r=q(r)$, $p_r(y)=p(y\mid r)$, and
$q_r(y)=q(y\mid r)$. Assume the relevant probabilities are nonzero.

For binary reward-only optimization, the ideal exponential tilt
$p_\eta(y)\propto q(y)\exp(\eta R(x,y))$ changes the class masses while leaving
$p_\eta(y\mid R=r)=q_r(y)$. This describes the desired invariance in distribution
space; it is not a guarantee about arbitrary neural-network optimization.

By the [chain rule for relative entropy (Lemma 6)](https://www.cs.princeton.edu/courses/archive/fall11/cos597D/L03.pdf),

$$
\mathrm{KL}(p\Vert q)
=\mathrm{KL}(P\Vert Q)+\sum_r P_r\mathrm{KL}(p_r\Vert q_r).
$$

Ordinary KL therefore penalizes changes to success probability even when both
conditional response distributions are unchanged. Merely removing the first term
is insufficient to remove all mass pressure: differentiating the remaining sum
also produces $\sum_r \mathrm{KL}(p_r\Vert q_r)\nabla P_r$.

Instead, regularize only the positive conditional distribution and freeze its
probability weight at the beginning of an update. The local target is

$$
J_{\rm CKL}(\theta;\theta_0)
=P_{\theta_0,1}\mathrm{KL}(p_{\theta,1}\Vert q_1).
$$

The following derivation is for its gradient at $\theta=\theta_0$. Define

$$
D(y)=\log\frac{p(y)}{q(y)},\qquad
\mu_1=\mathbb E_{p_1}[D(y)],\qquad C(y)=\mathbf{1}_{r=1}(D(y)-\mu_1).
$$

Since

$$
D(y)=\log\frac{P_r}{Q_r}+\log\frac{p_r(y)}{q_r(y)},
$$

centering removes the class-mass term exactly:

$$
C(y)=\mathbf{1}_{r=1}\left[\log\frac{p_1(y)}{q_1(y)}-\mathrm{KL}(p_1\Vert q_1)\right].
$$

Let $s(y)=\nabla\log p(y)$ and $s_r(y)=\nabla\log p_r(y)$.
Then $s=s_r+\nabla\log P_r$, $\mathbb E_{p_r}[C]=0$, and
$\mathbb E_{p_r}[s_r]=0$, giving

$$
\mathbb E_p[s(y)C(y)]
=P_1\mathbb E_{p_1}\left[s_1(y)\log\frac{p_1(y)}{q_1(y)}\right]
=P_1\nabla\mathrm{KL}(p_1\Vert q_1).
$$

Thus the detached reward $-\beta C(y)$, where $\beta$ is `actor.ckl_ctl`, supplies the desired negative
positive-conditional-KL gradient without differentiating the class weight. Neither
$P_1$ nor $Q_1$ needs to be estimated explicitly. The centered signal is **not** a
nonnegative estimator of a KL value; its conditional mean is zero.

## Implementation

For response $i$, compute the **sum**, not the length average, of k1 log-ratios:

$$
D_i=\sum_{t\in\text{generated tokens}}
\left(\log\pi_{\rm old}(y_{it}\mid h_{it})-
\log\pi_{\rm ref}(y_{it}\mid h_{it})\right).
$$

Within each prompt $x$, let $I_x^+$ contain responses with raw reward > 0 and at
least one valid generated token, and let $n_x^+=|I_x^+|$. If $n_x^+>1$, form
$\widehat C_i=D_i-\frac{1}{n_x^+}\sum_{j\in I_x^+}D_j$ for $i\in I_x^+$.
All other responses receive $\widehat C_i=0$. Positive rewards of different
magnitudes share the same mean and are not weighted by reward magnitude.
The penalty $-\beta\widehat C_i$ is added only to the final valid
response-token reward, after task-reward transformations and before GAE.
With `discount=gae_lambda=1`, its contribution reaches every response decision
unchanged. A critic may still supply a state-dependent baseline.

Do not center token log-ratios independently and then use ordinary reward-to-go:
the centering class depends on the final outcome, so the omitted prefix terms are
not ordinary history-dependent baselines. Discounting or GAE with lambda below one
would also change the derived sequence signal; the current implementation rejects
these settings when CKL is enabled.

Other details:

- Group boundaries come from rollout trajectory metadata, including irregular
  group sizes. Each group must contain complete responses to the same prompt;
  individual turns from a multi-turn episode are not independent complete responses.
- Positive membership uses raw rewards before scaling, bias, normalization, or
  length penalties. Finite fractional and negative rewards are supported;
  nonfinite rewards on valid responses raise an error.
- Sequence means count each response once. Padding, prompt tokens, and entirely
  masked responses do not contribute.
- A prompt with zero or one valid positive response has zero CKL signal throughout.
  An all-positive group with at least two responses can have a signal if their
  log-ratios differ. An all-nonpositive group always has zero CKL signal.
- The mean includes the sample itself. Conditional on class size $n$, the expected
  class-gradient estimate is shrunk by $(n-1)/n$ relative to the population version.
  No leave-one-out correction is applied. Here $n$ counts valid positive responses.
- CKL uses **unclamped k1**. Clipping before centering would break invariance to
  class-constant log-ratio shifts. Ordinary KL retains its existing estimator and
  clamp behavior.
- `ckl_rewards` records the terminal CKL contribution; `kl_rewards` continues to
  record ordinary KL, and `tot_rewards` includes both. A zero mean CKL reward is
  expected and does not imply zero regularization gradient.
- Zero CKL on nonpositive responses refers to the direct reward contribution.
  Subsequent batch/group advantage normalization can indirectly change their
  advantages, and shared parameters can affect their probabilities. Ordinary
  `kl_ctl`, when nonzero, still regularizes all responses.

## Configuration

For example, add the following to an existing GRPO recipe that already configures
`ref` (the GSM8K GRPO recipe does):

```yaml
actor:
  kl_ctl: 0.0
  ckl_ctl: 0.1
  kl_estimator: k1
  discount: 1.0
  gae_lambda: 1.0
```

Or use an override:

```bash
python3 examples/math/gsm8k_rl.py \
  --config examples/math/gsm8k_grpo.yaml \
  actor.kl_ctl=0.0 +actor.ckl_ctl=0.1
```

`ckl_ctl` must be finite and nonnegative. A reference model is required and is
created even when `kl_ctl=0`. To retain the derivation's reward-to-gradient mapping,
the initial implementation supports token-level PPO/GRPO (`importance_sampling_level='token'`) and ordinary batch/group
normalization. Custom loss functions and MaxRL advantage transformations
are rejected when CKL is enabled. Existing configurations are unchanged when CKL is
disabled.

The exact gradient identity assumes on-policy complete responses, population class
means, and an unclipped first-order update. Finite groups, random normalization,
truncated outputs, stale rollouts, importance weighting, and PPO clipping introduce
approximations. In decoupled PPO, the CKL statistics follow the behavior log-probability
path used by ordinary KL; a recomputed proximal policy does not replace that path.
Shared neural parameters can couple conditional distributions to success probability.
Consequently CKL removes a **direct** penalty on class masses; it does not guarantee
that measured success probability never decreases.
