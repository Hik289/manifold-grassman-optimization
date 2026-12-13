<div align="center">

<h1>GrassRoute: Memory-Efficient Adaptive Optimization<br>via Online Subspace Tracking</h1>

**Official PyTorch implementation**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

[Abstract](#abstract) &nbsp;·&nbsp; [Method](#method) &nbsp;·&nbsp; [Theory](#theory) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Getting started](#getting-started) &nbsp;·&nbsp; [Reproducing the paper](#reproducing-the-paper) &nbsp;·&nbsp; [Citation](#citation)

</div>

<br>

<p align="center">
  <a href="assets/grassroute_intuition.svg"><img src="assets/grassroute_intuition.png" width="100%" alt="One GrassRoute iteration: the basis splits the gradient, Adam runs on the routed coordinates, the residual takes a norm-matched step, the basis is tracked with momentum and a QR retraction, and the Adam moments are rotated into the new basis."></a>
</p>
<p align="center"><sub><b>One GrassRoute iteration for an <i>m</i> × <i>d</i> weight matrix.</b> Top: routing, Adam on the routed coordinates, and the norm-matched residual step. Bottom: momentum tracking of the basis with a QR retraction, and the Procrustes rotation of the Adam moments. Only the moments <i>M</i> and <i>V</i>, the basis <i>U</i> and the tracker momentum <i>H</i> persist from one iteration to the next.</sub></p>

> **TL;DR.** GrassRoute keeps Adam's moments in a small gradient subspace, tracks that subspace online on the Grassmann manifold instead of recomputing it with an SVD, carries the moments across basis changes, and gives the rest of the gradient a stateless step. Every weight is updated in all directions, while a routed $m\times d$ matrix keeps $2r(m+d)$ optimizer entries instead of AdamW's $2md$.

## Abstract

Adaptive optimizers such as Adam keep two statistics for every parameter, so their state can take more memory than the model itself. Low-rank methods shrink this state by running Adam in a gradient subspace, but they recompute the subspace from SVDs of single mini-batches, discard or rescale the gradient outside it, and keep the moments in an outdated basis. We introduce GrassRoute, which follows the subspace online on the Grassmann manifold. A Riemannian step with momentum and a QR retraction tracks the leading eigenspace of the normalized gradient covariance, a Procrustes rotation carries Adam's moments across basis changes, and the residual gradient takes a stateless step. Every weight is thus updated in all directions, and no SVD is computed. We prove a dimension-free Polyak–Łojasiewicz inequality for tracking, a tracking bound that separates noise, drift and momentum lag, an $O(T^{-1/2})$ stationarity rate for the implemented Adam recursion, and generalization bounds that include the exact cost of the learned subspace. In experiments, we find that GrassRoute tracks drifting gradient subspaces several times more accurately than periodic SVD and outperforms AdamW and SubTrack++ on citation graphs while storing less than a tenth of AdamW's optimizer state.

## Method

Gradient projection keeps Adam's statistics only for the projection of the gradient onto a subspace of dimension $r\ll d$, which lowers the moment storage of an $m\times d$ matrix from $2md$ to $2mr$. It raises three questions that existing methods answer separately, and GrassRoute answers all three.

- **How should the subspace move?** GaLore recomputes it every $K$ steps from an SVD of the current gradient, which keeps the noise of that batch and goes stale between refreshes. GrassRoute tracks the leading eigenspace of the normalized gradient covariance online on $\mathrm{Gr}(r,d)$, with a stochastic Riemannian step, heavy-ball momentum and a QR retraction.
- **What happens to the gradient outside the subspace?** GaLore discards it, Fira and SubTrack++ add it back with a norm-based scale, and LDAdam reuses it through error feedback. GrassRoute applies it in the same step, with the norm of the full gradient and no stored statistics.
- **Do the moments stay meaningful?** Adam's moments live in the coordinates of the current basis, and diagonal preconditioning is not invariant under a change of basis. GrassRoute carries both moments into every new basis with an orthogonal Procrustes rotation and never resets them.

| Method | Riemannian tracking | No refresh SVD | Residual branch | Norm-matched residual | Moments aligned |
| :-- | :-: | :-: | :-: | :-: | :-: |
| [GaLore](https://arxiv.org/abs/2403.03507) | ✗ | ✗ | ✗ | ✗ | ✗ |
| [Fira](https://arxiv.org/abs/2410.01623) | ✗ | ✗ | ✓ | ✗ | ✗ |
| [APOLLO](https://arxiv.org/abs/2412.05270) | ✗ | ✓ | ✗ | ✗ | ✗ |
| [LDAdam](https://arxiv.org/abs/2410.16103) | ✗ | ✓ | ✗ | ✗ | ✓ |
| [SubTrack++](https://arxiv.org/abs/2502.01586) | ✓ | ✓ | ✓ | ✗ | ✓ |
| **GrassRoute** | ✓ | ✓ | ✓ | ✓ | ✓ |

<sub><b>Riemannian tracking</b>: the subspace moves on Gr(r, d) at every step. <b>No refresh SVD</b>: no SVD of the full gradient is computed after initialization (for APOLLO, in its random-projection form). <b>Residual branch</b>: the gradient outside the subspace enters the same step; error feedback, as in LDAdam, reuses it in later steps instead. <b>Norm-matched residual</b>: that step has the norm of the full gradient rather than the gain of the low-rank update. <b>Moments aligned</b>: the stored moments are carried into the new basis.</sub>

### Algorithm

For every routed weight matrix $W\in\mathbb{R}^{m\times d}$, GrassRoute keeps a basis $U_t\in\mathbb{R}^{d\times r}$ with orthonormal columns, Adam moments $M_t,V_t\in\mathbb{R}^{m\times r}$ of the routed coordinates, and a tangent momentum $H_t\in\mathbb{R}^{d\times r}$. Biases and matrices too small to route use plain AdamW. One iteration (Algorithm 1 in the paper) has four parts.

**1. Route the gradient.** The basis splits the stochastic gradient $G_t$ into two orthogonal parts.

```math
Z_t = G_tU_t,\qquad G_t^{\perp} = G_t - Z_tU_t^{\top},\qquad \lVert G_t\rVert^2 = \lVert Z_t\rVert^2 + \lVert G_t^{\perp}\rVert^2 .
```

**2. Adam in the subspace, residual outside it.** Adam runs on the $m\times r$ coordinates $Z_t$, with bias-corrected moments $\widehat M_t$ and $\widehat V_t$. The gain $s_t$ gives the residual step the norm of the full gradient whenever it is not clipped, so the update is full-dimensional although no statistic is stored for the $d-r$ residual directions.

```math
\begin{aligned}
D_t^{\parallel} &= \widehat M_t \oslash \big((\widehat V_t)^{\odot 1/2} + \varepsilon_a\big),\\
s_t &= \mathrm{clip}\Big(\frac{\lVert G_t\rVert}{\lVert G_t^{\perp}\rVert + \varepsilon_r};\ s_{\min},\ s_{\max}\Big),\\
W_{t+1} &= (1-\eta_t\lambda)\,W_t - \eta_t\,D_t^{\parallel}U_t^{\top} - \eta_{\perp,t}\,s_t\,G_t^{\perp}.
\end{aligned}
```

**3. Track the subspace without an SVD.** The target is the leading $r$-dimensional eigenspace of the normalized gradient covariance $C_t=\mathbb{E}\big[G_t^\top G_t/(\lVert G_t\rVert^2+\varepsilon_c)\big]$, which minimizes $\Phi_t(U)=-\tfrac12\mathrm{tr}(U^\top C_tU)$ on $\mathrm{Gr}(r,d)$. The direction $Q_t$ is an unbiased estimate of $`-\mathrm{grad}\,\Phi_t(U_t)`$; it costs two $m\times d\times r$ products and forms no $d\times d$ matrix. Heavy-ball momentum and a QR retraction then move the basis.

```math
\begin{aligned}
Q_t &= \frac{G_t^{\top}Z_t - U_t\,(Z_t^{\top}Z_t)}{\lVert G_t\rVert^2 + \varepsilon_c},\\
H_t &= \mu_H\,(I - U_tU_t^{\top})\,H_{t-1} + (1-\mu_H)\,Q_t,\\
U_{t+1} &= \mathrm{qf}(U_t + \rho_t H_t).
\end{aligned}
```

**4. Carry the moments into the new basis.** The orthogonal Procrustes rotation between consecutive bases rotates both moments. Within a fixed subspace, the first moment keeps its update direction and the second rotates exactly like a diagonal covariance model (Lemma 3.1 in the paper), so GrassRoute never resets them.

```math
R_t = \mathrm{Polar}(U_{t+1}^{\top}U_t),\qquad M_t \leftarrow M_tR_t^{\top},\qquad V_t \leftarrow V_t\,(R_t^{\top})^{\odot 2}.
```

**Memory and cost.** Per routed matrix, GrassRoute stores $2mr$ moment entries and $2dr$ entries for $U_t$ and $H_t$, a fraction $r(m+d)/(md)$ of AdamW's state, or 6.25% for a $4096\times4096$ matrix with $r=128$. Apart from the projection $G_tU_t$, which all routed methods compute, a step costs two $m\times d\times r$ products, one $d\times r$ QR factorization and one $r\times r$ polar decomposition, whereas a periodic SVD costs $O(md\cdot\min(m,d))$ every $K$ steps.

## Theory

The analysis covers the algorithm as implemented and gives every constant explicitly. For a covariance $C$ with eigengap $\Delta$, $\Phi_C(U)=-\tfrac12\mathrm{tr}(U^\top CU)$ is the routing objective, $h_C$ its excess over the minimum, and $\Theta$ the principal angles to its leading $r$-dimensional eigenspace.

| Result | Guarantee | Paper |
| :-- | :-- | :-- |
| **Routing landscape** | No spurious local minima. Within a principal angle $R_0<\pi/2$ of the target, the Polyak–Łojasiewicz inequality $\lVert\mathrm{grad}\,\Phi_C(U)\rVert^2\ge2\Delta\cos^2R_0\,h_C(U)$ holds. | Thm.&nbsp;4.1 |
| **QR retraction** | $\Phi_C$ is smooth under the QR retraction with the constant $\lambda_1-\lambda_d\le1$, which is free of $d$ and $r$ and cannot be improved. | Prop.&nbsp;4.2 |
| **Online tracking** | The tracking error splits into noise, lag and drift terms (below), and the best step gives a floor of order $\sigma^{4/3}v^{2/3}$. | Thm.&nbsp;4.7<br>Cor.&nbsp;4.8 |
| **Spectral-gap collapse** | Under spherically symmetric noise, $\Delta_t\le2\lVert\nabla f(W_t)\rVert^2/\varepsilon_c$, so no eigengap can be assumed near convergence. | Thm.&nbsp;4.9 |
| **Convergence** | The implemented recursion satisfies $T^{-1}\sum_{t=1}^{T}\mathbb{E}\lVert\nabla f(W_t)\rVert^2=O(T^{-1/2}+\varepsilon_r^2)$, the rate of nonconvex SGD, without an eigengap, and its residual branch removes the rank-tail floor of projection-only updates. | Thm.&nbsp;4.14<br>Prop.&nbsp;4.16 |
| **Generalization** | The stability of the whole optimizer state bounds the generalization gap. In a PAC-Bayes bound, the learned subspace costs exactly $m(\kappa-1)^2/(2\kappa)\cdot\lVert\sin\Theta(P_T,P_0)\rVert_F^2$, a multiple of its squared chordal distance to the prior subspace. | Thm.&nbsp;4.17<br>Thm.&nbsp;4.18 |

With a small step $\rho$, sampling noise $\sigma$, momentum lag $B$ and covariance drift $v$ per step, the tracker satisfies

```math
\limsup_{t\to\infty}\ \mathbb{E}\,h_t \;\le\; \underbrace{\frac{4\Lambda\rho\sigma^2}{\mu}}_{\text{noise}} \;+\; \underbrace{\frac{4B^2}{\mu}}_{\text{lag}} \;+\; \underbrace{\frac{v^2}{\rho^2\mu^2\Delta_0}}_{\text{drift}},
```

where $\mu=\Delta_0\cos^2R_0$ for an eigengap of at least $\Delta_0$, and $\Lambda\le1$. The noise term shrinks with a smaller step, the drift term with a larger one, and the lag term vanishes without momentum. An SVD of one mini-batch, by contrast, keeps the full noise of a single sample at every refresh.

<p align="center">
  <img src="assets/geometry_checks.png" width="60%" alt="Left: projector distance between the QR retraction and the exponential map against the tangent norm, below the cubic bound. Right: squared Riemannian gradient, PL bound and Hessian against the principal angle.">
</p>
<p align="center"><sub><b>Numerical checks of the geometry.</b> (a) Projector distance between the QR retraction and the exponential map against the tangent norm, with the cubic bound. (b) Squared Riemannian gradient, PL bound and Hessian along a rank-one sweep of the principal angle at eigengap Δ = 1. The Hessian is negative in the shaded region, where the PL inequality still holds.</sub></p>

## Results

| Benchmark | GrassRoute |
| :-- | :-- |
| Subspace tracking | **2.4–4.7×** lower tracking error than the best periodic-SVD schedule, with no SVD |
| Node classification | **+1.0 to +1.8** accuracy points over AdamW with **7–9%** of its optimizer state |
| Burgers PINN | **4.6×** lower final training loss than AdamW with **84%** less optimizer state |

### Subspace tracking

<p align="center">
  <img src="assets/tracking_drift.png" width="49%" alt="Tracking error against subspace drift for GrassRoute, GrassRoute without momentum, periodic SVD with three periods and a fixed basis, with 16 and 128 gradient rows per step.">
  <img src="assets/tracking_step.png" width="49%" alt="Tracking error of online QR against the step size at three eigengaps and three drift rates, with stars at the best step and dashed lines for an SVD every 25 steps.">
</p>
<p align="center"><sub><b>Left: tracking a drifting gradient subspace.</b> Mean tracking error to the known rank-4 target in ℝ<sup>64</sup> over the last 500 of 2000 steps, against the drift rate, with (a) 16 and (b) 128 gradient rows per step. <b>Right: choosing the tracking step.</b> Mean squared sine error of online QR tracking with the raw covariance and without momentum, against the step ρ, at eigengap (a) 0.05, (b) 0.2 and (c) 0.5. Stars mark the best step for each drift; dashed lines give an SVD every 25 steps.</sub></p>

All methods track the same stream of Gaussian gradient matrices, whose covariance has a rank-4 signal subspace in $\mathbb{R}^{64}$ that rotates at a fixed rate. They start from the same random frame and are scored against the known target before each update, so a fresh SVD is never scored on the batch it was computed from. With the same step $\rho=3$ everywhere, GrassRoute has the lowest error in all ten conditions, 2.4–4.7 times lower than the best periodic-SVD schedule, and its error stays nearly flat as the drift grows. No refresh period closes this gap: a short period still keeps the noise of one batch, and a long one loses the target between refreshes. Eight times as many gradient rows per step divide the error of GrassRoute by about eight at small drift, as the noise term of the bound predicts.

The best step follows the bound as well: a static target favors a small step and a fast drift a large one. Once the step matches the drift, online tracking beats a periodic SVD at every drift and eigengap, most clearly at a small eigengap, where one batch cannot resolve the subspace and the SVD stays near 50% error while the tracker reaches 0.5–17%. The step needs little tuning. Within a factor of two of the best step, the sum of the noise and drift terms grows by at most two thirds, and validation selects $\rho=3$ on all three citation graphs.

### Node classification

We train two-layer GraphSAGE networks on Cora, CiteSeer and PubMed (public Planetoid splits, full-graph updates) and a two-layer GCN on Cora. Each optimizer gets nine 100-epoch validation candidates; the selected one is retrained for 1000 epochs and tested once. Memory is the persistent optimizer state relative to AdamW and counts every stored entry.

| Optimizer | Cora | CiteSeer | PubMed | Cora (GCN) | Memory |
| :-- | :-: | :-: | :-: | :-: | :-: |
| AdamW | 77.5 | 67.4 | 74.8 | 78.5 | 100% |
| SubTrack++ (official) | 77.3 | 64.9 | 76.2 | 78.6 | 8–21% |
| **GrassRoute** | **78.6** | **68.4** | **76.6** | **80.3** | **7–9%** |
| *Gain over AdamW* | *+1.1* | *+1.0* | *+1.8* | *+1.8* | |

<p align="center">
  <img src="assets/planetoid_memory.png" width="60%" alt="Paired bar charts: test-accuracy change relative to AdamW and optimizer state as a share of AdamW, for SubTrack++ and GrassRoute on Cora, CiteSeer and PubMed.">
</p>
<p align="center"><sub><b>Accuracy and memory on Planetoid</b> (GraphSAGE). (a) Test-accuracy change and (b) persistent optimizer state of SubTrack++ and GrassRoute, both relative to AdamW.</sub></p>

GrassRoute is the most accurate of the three adaptive optimizers in all four settings and stores the least optimizer state, under a tenth of AdamW's. SubTrack++, which also tracks a subspace on the Grassmann manifold, falls below AdamW on Cora and CiteSeer and stores up to 21% of AdamW's state. The saving is large because the first layer, which maps between 500 and 3703 input features to 128 hidden units, holds almost all of AdamW's state, and GrassRoute keeps statistics for only $r=8$ of its input directions. Accuracy does not suffer, because the residual branch still applies the full gradient to every weight.

### Ablations

| Variant | SVD-free | Tracking error (relative to GrassRoute) | Mean accuracy (%) |
| :-- | :-: | :-: | :-: |
| Fixed random basis | ✓ | 29–246× | 37.8 |
| Periodic SVD | ✗ | 2.4–4.7× | 76.0 |
| **GrassRoute** | ✓ | 1× | 76.0 |

<sub>Tracking error is the ratio to GrassRoute over the conditions of the tracking figure; mean accuracy is taken over the four settings of the node-classification table.</sub>

Each variant changes one component. Without tracking, a fixed basis loses between 23 and 59 points on every graph and stays at the error of a random subspace. It stores exactly as much state as GrassRoute, so the loss comes entirely from where its statistics are kept. Periodic SVD reaches the same mean accuracy, but it needs an SVD at every refresh and tracks the subspace several times less accurately, which matters as soon as the subspace drifts. Removing the tracker's momentum raises the tracking error by a quarter to a third. In short, tracking provides the accuracy, momentum improves the subspace estimate, and QR replaces the SVD without any loss of accuracy.

<details>
<summary><b>Burgers physics-informed network</b></summary>

<br>

<p align="center">
  <img src="assets/burgers_pinn.png" width="60%" alt="Training objective of a Burgers PINN over 2000 epochs for AdamW, periodic SVD and GrassRoute on a log scale.">
</p>
<p align="center"><sub><b>Burgers PINN training.</b> Training objective (PDE residual plus initial condition) over 2000 epochs; faint lines are per-epoch values and solid lines 25-epoch trailing means.</sub></p>

Physics-informed networks fit PDE residuals whose gradients change direction as the solution forms, and their noise comes from collocation points that are resampled at every step. The smoothed loss of GrassRoute is below that of AdamW for 88% of the run and at every epoch after the 805th, and below that of periodic SVD over the last quarter of training. GrassRoute ends with the lowest training loss, 4.6 times below AdamW and 1.5 times below periodic SVD, while storing 84% less optimizer state than AdamW. These runs come from an earlier implementation with a different second-moment transport ([details](#burgers-pinn)).

</details>

## Getting started

### Installation

```bash
git clone https://github.com/Hik289/manifold-grassman-optimization.git
cd manifold-grassman-optimization
python -m pip install -r requirements.txt   # PyTorch and NumPy
```

Two quick checks run on a CPU in a few seconds and need no data:

```bash
python examples/optimizer_step.py    # one GrassRoute step on a linear layer
python experiments/test_numerics.py  # eight numerical checks of routing and tracking
```

### Using GrassRoute in your model

The optimizer is a single file, [`experiments/grassroute.py`](experiments/grassroute.py), that depends only on PyTorch and can be copied into any project. Route the weight matrices and let the other parameters use AdamW:

```python
import torch
from experiments.grassroute import GrassRoute  # run from the repository root

model = torch.nn.Sequential(
    torch.nn.Linear(784, 512), torch.nn.ReLU(),
    torch.nn.Linear(512, 512), torch.nn.ReLU(),
    torch.nn.Linear(512, 10),
)
matrices = [p for p in model.parameters() if p.ndim >= 2]
others = [p for p in model.parameters() if p.ndim < 2]

optimizer = GrassRoute(
    [{"params": matrices, "routed": True, "rank": 8},
     {"params": others, "routed": False}],  # biases use AdamW
    lr=3e-3,                # Adam step on the routed coordinates
    grassmann_lr=3.0,       # tracking step rho
    reset_mode="diagonal",  # moment transport of the paper
)

for inputs, targets in loader:
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(model(inputs), targets).backward()
    optimizer.step()

print(optimizer.state_memory_bytes(), "bytes of optimizer state")
```

In the paper's experiments, a weight matrix is routed when it has at least 4 rows and between 8 and 6000 input entries per row, with rank $\min(8,\lfloor m/2\rfloor)$; all other tensors use AdamW (`groups` in [`revision/suite.py`](revision/suite.py)). Learning-rate schedulers in `torch.optim.lr_scheduler` change only `lr`, so scale `lr_perp` together with it, as the experiment scripts do.

| Argument | Meaning | Default | Paper |
| :-- | :-- | :-: | :-: |
| `rank` | dimension $r$ of the routed subspace | 16 | 8 |
| `lr` | Adam step $\eta$ on the routed coordinates | 1e-3 | {0.001, 0.003, 0.01} |
| `lr_perp` | residual step $\eta_\perp$ | `lr` | `lr` |
| `grassmann_lr` | tracking step $\rho$ | 1e-3 | {0.3, 1, 3} |
| `mu` | tracker momentum $\mu_H$ | 0.9 | 0.9 |
| `beta1`, `beta2` | Adam decay rates $\beta_1$, $\beta_2$ | 0.9, 0.999 | same |
| `eps_adam` | Adam offset $\varepsilon_a$ | 1e-8 | same |
| `eps_res` | offsets $\varepsilon_r$ and $\varepsilon_c$ | 1e-12 | same |
| `s_min`, `s_max` | clipping range of the residual gain $s_t$ | 0, 10 | same |
| `reset_mode` | second-moment transport | `"procrustes"` | `"diagonal"` |
| `fallback` | optimizer for `routed=False` groups | `"adamw"` | `"adamw"` |

<sub><b>Paper</b>: the setting of the experiments in the paper. The sets are validation grids, and validation selects a tracking step of 3 on all three citation graphs.</sub>

With `reset_mode="diagonal"`, the second moment is carried as $V\leftarrow V(R^\top)^{\odot2}$, as in the paper. The default `"procrustes"` is the earlier amplitude rotation, kept so that stored runs remain reproducible.

## Reproducing the paper

Install the experiment dependencies and run every command from the repository root:

```bash
python -m pip install -r requirements-experiments.txt
```

All experiments use fixed seeds and need no GPU. The tracking and node-classification scripts record their protocol before training and skip runs whose results already exist, so an interrupted experiment resumes with the same command.

| Paper result | Command |
| :-- | :-- |
| Geometry checks (Fig. 2; Tables 9–11) | `python revision/mechanism.py` |
| Tracking-step sweep (Fig. 4; Table 13) | `python revision/mechanism.py` |
| Drifting subspace (Fig. 3; Table 12) | `python revision/strength_study.py --mode tracking` |
| Fastest drift, 0.1 rad per step (Fig. 3; Table 12) | `python revision/strength_tracking_ema.py` |
| GraphSAGE on Planetoid (Tables 3, 8, 14; Fig. 5) | `python revision/start_strength_graph.py` |
| GCN on Cora (Tables 3, 14) | `python revision/focused_cora_gcn.py` |
| Burgers PINN (Fig. 6; Table 15) | [stored runs and retraining](#burgers-pinn) |

<sub>Figure and table numbers refer to the current version of the paper, and each command produces the numbers behind them. One run of <code>mechanism.py</code> gives both of its rows, and the ablations of Table 4 combine the tracking and node-classification results.</sub>

The results are written to `revision/mechanism_results.json`, `revision/strength_results/` and `revision/focused_results/cora_gcn/`.

### Tracking and geometry

The three tracking and geometry scripts take between a few seconds and about half a minute each on a laptop CPU and reproduce the errors reported in the paper up to the rounding of the reported values. `strength_tracking_ema.py` also runs full-covariance EMA-SVD controls that are not reported in the paper.

### Node classification

These runs also need the official SubTrack++, which the first command clones at a pinned commit into `revision/third_party/`:

```bash
bash scripts/install_subtrack.sh
python revision/start_strength_graph.py   # one background CPU worker per graph
python revision/focused_cora_gcn.py
```

PyTorch Geometric downloads the Planetoid graphs into `data/` (set `GR_DATA_ROOT` to use another directory). For every graph, the search trains six optimizers (SGD, AdamW, SubTrack++, a fixed basis, periodic SVD and GrassRoute), each with nine 100-epoch validation candidates and a 1000-epoch retraining of the selected one. A numerically invalid candidate counts as a failure. If a search stops on one, `python revision/strength_graph_rescue.py --tasks graph_pubmed` resumes it with the next candidate in validation order.

### Burgers PINN

The Burgers figure is drawn from three stored runs in `hpc_archive/experiments/runs/` (`B2` AdamW, `B4` periodic SVD, `B5` GrassRoute). They come from an earlier implementation whose second-moment transport rotates amplitudes, $V\leftarrow(V^{\odot1/2}R^\top)^{\odot2}$, and the optimizer keeps this transport as `reset_mode="procrustes"`. The same three optimizers can be trained again with the current code and the stored settings, in one to two minutes each on a laptop CPU:

```bash
for b in B2 B4 B5; do  # AdamW, periodic SVD, GrassRoute
  python experiments/train.py --family sciml --baseline $b --epochs 2000 --rank 8 \
      --lr 0.01 --grassmann_lr 0.3 --out_dir experiments/runs
done
```

The new curves do not retrace the stored ones step by step, because the earlier implementation differs in details and the loss spikes amplify small numerical differences, so the final ordering of the three methods can also differ from the stored runs.

<details>
<summary><b>Other experiments in this repository</b></summary>

<br>

The repository also keeps experiments that are not part of the paper. On these tasks GrassRoute did not consistently outperform full-state optimizers.

- **Six-task CPU suite** (`revision/new_tasks_suite.py`): image denoising and inpainting on the UCI handwritten digits, Spambase, Adult, SMS Spam and 20 Newsgroups, comparing SGD, AdamW, a fixed basis, periodic SVD, SubTrack++ and GrassRoute under the same nine-candidate selection. The stored summaries are in `revision/newtask_results/`, and `python revision/new_tasks_report.py` redraws their figures and tables into `revision/figures/`. To train the suite again, move the stored results aside first:

  ```bash
  mv revision/newtask_results revision/newtask_results_bundled
  python revision/prepare_new_tasks.py --family all
  python revision/new_tasks_suite.py --register
  python revision/new_tasks_suite.py
  ```

- **Earlier task families** (`experiments/train.py`): matrix regression, MLP, CNN, ViT, graph, PINN, recommendation and continual-learning tasks with the baselines `B1` SGD with momentum, `B2` AdamW, `B3` fixed basis, `B4` periodic SVD, `B5` GrassRoute and `B6`, a local approximation of SubTrack++. A two-step check on generated data: `python revision/suite.py --smoke --tasks matreg_128 --methods GrassRoute`.
- **Exploratory analyses** of gradient spectra and drift in `eda/`, and earlier code versions in `archive/`.

</details>

## Repository structure

```text
experiments/grassroute.py   GrassRoute optimizer: one file that depends only on PyTorch
experiments/baselines.py    fixed-basis, periodic-SVD and other baseline routers
experiments/                earlier training script, task families and numerical tests
revision/                   paper experiments, the six-task suite and stored results
hpc_archive/                stored Burgers PINN runs shown in the paper
examples/                   one-step usage example
scripts/                    installer that pins the official SubTrack++
assets/                     README figures and the drawing code of the method diagram
eda/, archive/              exploratory analyses and earlier code versions
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{grassroute2027,
  title        = {{GrassRoute}: Memory-Efficient Adaptive Optimization
                  via Online Subspace Tracking},
  author       = {Xinyuan Song},
  year         = {2027},
  howpublished = {\url{https://github.com/Hik289/manifold-grassman-optimization}}
}
```

## Acknowledgements

The node-classification baselines use the [official SubTrack++ implementation](https://github.com/criticalml-uw/SubTrack), pinned by `scripts/install_subtrack.sh`, and the graphs are loaded with [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric). We thank their authors for releasing their code.

## License

The code is released under the [MIT License](LICENSE). Files from other projects keep their original license notices.
