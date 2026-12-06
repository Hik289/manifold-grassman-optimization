<div align="center">

# GrassRoute

### Memory-Efficient Adaptive Optimization via Online Subspace Tracking

[![PyTorch 2](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-8A63D2)](#citation)

<p align="center">
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-theory"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-paper"><b>Reproducing the paper</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <a href="assets/grassroute_intuition.svg"><img src="assets/grassroute_intuition.png" width="100%" alt="One GrassRoute iteration: the basis splits the gradient, Adam runs on the routed coordinates, the residual takes a norm-matched step, the basis is tracked with momentum and a QR retraction, and the Adam moments are rotated into the new basis."></a>
</p>
<p align="center"><sub><b>One GrassRoute iteration for an m × d weight matrix.</b> Top: routing, Adam on the routed coordinates, and the norm-matched residual step. Bottom: momentum tracking of the basis with a QR retraction, and the Procrustes rotation of the Adam moments. Only the moments M and V, the basis U and the tracker momentum H persist from one iteration to the next.</sub></p>

> **TL;DR.** GrassRoute keeps Adam's moments in a small gradient subspace, follows that subspace online on the Grassmann manifold instead of recomputing it by SVD, rotates the moments together with the basis, and still updates every weight in all directions. A routed $m\times d$ matrix stores $2r(m+d)$ optimizer entries instead of AdamW's $2md$.

## 📖 Overview

Adaptive optimizers such as Adam keep a first and a second moment for every trainable entry, so a weight matrix $W\in\mathbb{R}^{m\times d}$ needs $2md$ entries of optimizer state in addition to its weights and gradients. Stochastic gradients, however, concentrate in a low-dimensional subspace that changes slowly during training. Gradient-projection methods such as GaLore therefore keep Adam's statistics only for the projection of the gradient onto a subspace of dimension $r\ll d$, which lowers the moment storage from $2md$ to $2mr$. This raises three questions that existing methods answer separately.

- **How should the subspace move?** An SVD of one mini-batch carries the noise of that sample, and the basis is stale between refreshes.
- **What happens to the gradient outside the subspace?** Discarding it loses, at every step, the gradient energy outside the top $r$ directions.
- **Do the moments stay meaningful?** Adam's moments are stored in the coordinates of the current basis, and diagonal preconditioning is not invariant under a change of basis, so statistics accumulated before a subspace update are misaligned after it.

GrassRoute addresses all three questions. It treats the routing subspace as a point on the Grassmann manifold $\mathrm{Gr}(r,d)$ and tracks the leading eigenspace of the normalized gradient covariance online, with a stochastic Riemannian step, heavy-ball momentum and a QR retraction. An orthogonal Procrustes rotation carries Adam's moments across basis changes, and the residual gradient receives a stateless step with the norm of the full gradient. Every weight is therefore updated in all directions, and no SVD is computed.

| Method | Riemannian tracking | No refresh SVD | Residual branch | Norm-matched residual | Moments aligned |
| :-- | :-: | :-: | :-: | :-: | :-: |
| [GaLore](https://arxiv.org/abs/2403.03507) | ✗ | ✗ | ✗ | ✗ | ✗ |
| [Fira](https://arxiv.org/abs/2410.01623) | ✗ | ✗ | ✓ | ✗ | ✗ |
| [APOLLO](https://arxiv.org/abs/2412.05270) | ✗ | ✓ | ✗ | ✗ | ✗ |
| [LDAdam](https://arxiv.org/abs/2410.16103) | ✗ | ✓ | ✗ | ✗ | ✓ |
| [SubTrack++](https://arxiv.org/abs/2502.01586) | ✓ | ✓ | ✓ | ✗ | ✓ |
| **GrassRoute** | ✓ | ✓ | ✓ | ✓ | ✓ |

<sub>Riemannian tracking: the subspace moves on Gr(r, d) at every step. No refresh SVD: no SVD of the full gradient is computed after initialization. Residual branch: the gradient outside the subspace enters the same step. Norm-matched residual: that step has the norm of the full gradient. Moments aligned: the stored moments are carried into the new basis.</sub>

## 🧩 Method

For every routed weight matrix, GrassRoute keeps a basis $U_t\in\mathbb{R}^{d\times r}$ with orthonormal columns, Adam moments $M_t,V_t\in\mathbb{R}^{m\times r}$ of the routed coordinates, and a tangent momentum $H_t\in\mathbb{R}^{d\times r}$. Biases and matrices too small to route use AdamW. One iteration has four parts.

**1. Route the gradient.** The basis splits the stochastic gradient $G_t$ into two orthogonal parts.

```math
Z_t = G_tU_t,\qquad G_t^{\perp} = G_t - Z_tU_t^{\top},\qquad \lVert G_t\rVert^2 = \lVert Z_t\rVert^2 + \lVert G_t^{\perp}\rVert^2 .
```

**2. Adam in the subspace, a stateless step outside it.** Adam runs on the $m\times r$ coordinates $Z_t$, with bias-corrected moments $\widehat M_t$ and $\widehat V_t$. The residual takes a normalized step whose gain $s_t$ gives it the norm of the full gradient, so the update is full-dimensional although no statistic is stored for the $d-r$ residual directions.

```math
\begin{aligned}
D_t^{\parallel} &= \widehat M_t \oslash \big((\widehat V_t)^{\odot 1/2} + \varepsilon_a\big),\\
s_t &= \mathrm{clip}\Big(\frac{\lVert G_t\rVert}{\lVert G_t^{\perp}\rVert + \varepsilon_r};\ s_{\min},\ s_{\max}\Big),\\
W_{t+1} &= (1-\eta_t\lambda)\,W_t - \eta_t\,D_t^{\parallel}U_t^{\top} - \eta_{\perp,t}\,s_t\,G_t^{\perp}.
\end{aligned}
```

**3. Track the subspace on the Grassmann manifold.** The target is the leading $r$-dimensional eigenspace of the normalized gradient covariance $C_t=\mathbb{E}\big[G_t^\top G_t/(\lVert G_t\rVert^2+\varepsilon_c)\big]$, the minimizer of $\Phi_t(U)=-\tfrac12\mathrm{tr}(U^\top C_tU)$. The direction $Q_t$ is an unbiased estimate of $`-\mathrm{grad}\,\Phi_t(U_t)`$ that costs two $m\times d\times r$ products and forms no $d\times d$ matrix. Heavy-ball momentum and a QR retraction move the basis.

```math
\begin{aligned}
Q_t &= \frac{G_t^{\top}Z_t - U_t\,(Z_t^{\top}Z_t)}{\lVert G_t\rVert^2 + \varepsilon_c},\\
H_t &= \mu_H\,(I - U_tU_t^{\top})\,H_{t-1} + (1-\mu_H)\,Q_t,\\
U_{t+1} &= \mathrm{qf}(U_t + \rho_t H_t).
\end{aligned}
```

**4. Carry the moments into the new basis.** The orthogonal Procrustes rotation between consecutive bases rotates both moments, so GrassRoute never resets them.

```math
R_t = \mathrm{Polar}(U_{t+1}^{\top}U_t),\qquad M_t \leftarrow M_tR_t^{\top},\qquad V_t \leftarrow V_t\,(R_t^{\top})^{\odot 2}.
```

**Memory and cost.** Per routed matrix, GrassRoute stores $2mr$ moment entries and $2dr$ entries for $U_t$ and $H_t$, a fraction $r(m+d)/(md)$ of AdamW's state. For a $4096\times4096$ matrix with $r=128$, this is 6.25%. Besides the projection $G_tU_t$, a step costs two $m\times d\times r$ products, one $d\times r$ QR factorization and one $r\times r$ polar decomposition, whereas a periodic SVD costs $O(md\cdot\min(m,d))$ every $K$ steps.

## 📐 Theory

The analysis covers the algorithm as implemented and gives every constant explicitly.

| | What we prove |
| :-- | :-- |
| **Geometry** | The routing objective $\Phi_C(U)=-\tfrac12\mathrm{tr}(U^\top CU)$ has no spurious minima, and every critical point other than the leading eigenspace is a strict saddle. It satisfies a Polyak–Łojasiewicz inequality with constant $2\Delta\cos^2R_0$, where $\Delta$ is the eigengap and $R_0$ bounds the largest principal angle to the target, and it is smooth under the QR retraction with the dimension-free constant $\lambda_1-\lambda_d\le1$. |
| **Tracking** | Let the eigengap stay above $\Delta_0$, the spread be $\Lambda\le1$, the covariance drift by at most $v$ per step, the sampling noise be $\sigma$ and the momentum lag $B$. For a small enough step $\rho$, the excess $h_t=\Phi_t(U_t)-\min\Phi_t$ satisfies $\limsup_{t}\mathbb{E}h_t\le\frac{4\Lambda\rho\sigma^2}{\mu}+\frac{4B^2}{\mu}+\frac{v^2}{\rho^2\mu^2\Delta_0}$ with $\mu=\Delta_0\cos^2R_0$. The bound has one term per error source, and the best step gives a floor of order $\sigma^{4/3}v^{2/3}$. |
| **Convergence** | The implemented recursion, with moment transport, bias correction and the norm-matched residual, satisfies $\frac1T\sum_{t}\mathbb{E}\lVert\nabla f(W_t)\rVert^2=O(T^{-1/2})+O(T^{-1}\log T)+O(\varepsilon_r^2)$, the rate of SGD, without an eigengap or an accurate subspace. A projection-only update loses the tail of the gradient covariance beyond its top $r$ eigenvalues at every step, and the residual branch removes this floor. |
| **Generalization** | The stability of the whole optimizer state $(W_t,U_t,M_t,V_t^{\odot1/2},H_t)$ bounds the generalization gap. In a PAC-Bayes bound with anisotropic Gaussian posteriors, the cost of the learned subspace is exactly $\frac m2\frac{(\kappa-1)^2}{\kappa}\lVert\sin\Theta(P_T,P_0)\rVert_F^2$, a multiple of its squared chordal distance to the prior subspace. |

<p align="center">
  <img src="assets/geometry_checks.png" width="62%" alt="Left: projector distance between the QR retraction and the exponential map against the tangent norm, below the cubic bound. Right: squared Riemannian gradient, PL bound and Hessian against the principal angle.">
</p>
<p align="center"><sub><b>Numerical checks of the geometry.</b> (a) Projector distance between the QR retraction and the exponential map against the tangent norm, with the cubic bound. (b) Squared Riemannian gradient, PL bound and Hessian along a rank-one sweep of the principal angle at eigengap Δ = 1. The Hessian is negative in the shaded region, where the PL inequality still holds.</sub></p>

## 📊 Results

| Benchmark | GrassRoute |
| :-- | :-- |
| Tracking a drifting gradient subspace | **2.4–4.7×** lower tracking error than the best periodic-SVD schedule, without any SVD |
| Node classification on Planetoid | **+1.0 to +1.8** accuracy points over AdamW with **7–9%** of its optimizer state |
| Burgers physics-informed network | **4.6×** lower final training loss than AdamW with **84%** less optimizer state |

### Tracking a drifting gradient subspace

Each optimizer runs its own tracking rule on Gaussian gradient matrices whose population covariance has a rank-4 signal subspace in $\mathbb{R}^{64}$ that rotates at a fixed rate. All methods start from the same random frame, observe the same stream, and are scored against the known target before each update, so a fresh SVD is never scored on the batch it was computed from.

<p align="center">
  <img src="assets/tracking_drift.png" width="100%" alt="Tracking error against subspace drift for GrassRoute, GrassRoute without momentum, periodic SVD with three periods and a fixed basis, with 16 and 128 gradient rows per step.">
</p>
<p align="center"><sub><b>Tracking a drifting gradient subspace.</b> Mean tracking error to the known rank-4 target over the last 500 of 2000 steps, against the drift rate, with (a) 16 and (b) 128 gradient rows per step.</sub></p>

With the same step $\rho=3$ in every setting, GrassRoute is the most accurate tracker, 2.4–4.7 times more accurate than the best periodic-SVD schedule, and its error stays nearly flat as the drift grows. No refresh period can avoid the trade-off behind this gap. A short period pays for an SVD every few steps and still keeps the noise of one batch, and a long period loses the target between refreshes, whereas the tracker averages the noise along its trajectory and follows the drift continuously. Even at the fastest drift, 0.1 radians per step, GrassRoute is 2.4–3.1 times more accurate than an SVD every 5 steps, while an SVD every 25 steps loses the target. Eight times as many gradient rows per step divide the error of GrassRoute by about eight at small drift, as the noise term of the tracking bound predicts. This accuracy matters for the optimizer, because in these streams the target also maximizes the gradient energy captured by the routed coordinates $Z_t=G_tU_t$. A more accurate tracker thus leaves more of the gradient to Adam and less to the residual branch.

### Choosing the tracking step

<p align="center">
  <img src="assets/tracking_step.png" width="58%" alt="Tracking error of online QR against the step size at three eigengaps and three drift rates, with stars at the best step and dashed lines for an SVD every 25 steps.">
</p>
<p align="center"><sub><b>Choosing the tracking step.</b> Mean squared sine error of online QR tracking with the raw covariance and without momentum, against the step ρ, at eigengap (a) 0.05, (b) 0.2 and (c) 0.5. Stars mark the best step for each drift; dashed lines give an SVD every 25 steps.</sub></p>

The tracking bound predicts the trade-off. A static target favors a small step, because the noise term grows with $\rho$, and a fast drift favors a large step, because the drift term decays as $\rho^{-2}$. Once the step matches the drift, online tracking beats a periodic SVD at every drift and eigengap. The gap is widest when the eigengap is small. One batch then cannot resolve the subspace, and the SVD stays near 50% error at every drift, whereas the tracker reaches between 0.5% and 17%. The step needs little tuning. Within a factor of two of the best step, the sum of the noise and drift terms of the bound grows by at most two thirds. GrassRoute uses $\rho=3$ in every tracking condition above, and validation selects the same value on all three citation graphs.

### Node classification

We train two-layer GraphSAGE networks on Cora, CiteSeer and PubMed with the public Planetoid splits and full-graph updates, and a two-layer GCN on Cora. For every optimizer, the best of nine 100-epoch validation candidates is retrained for 1000 epochs and tested once. Optimizer state counts every stored entry.

| Optimizer | Cora | CiteSeer | PubMed | Cora (GCN) | Optimizer state |
| :-- | :-: | :-: | :-: | :-: | :-: |
| AdamW | 77.5 | 67.4 | 74.8 | 78.5 | 100% |
| SubTrack++ | 77.3 | 64.9 | 76.2 | 78.6 | 8–21% |
| **GrassRoute** | **78.6** | **68.4** | **76.6** | **80.3** | **7–9%** |
| *Gain over AdamW* | *+1.1* | *+1.0* | *+1.8* | *+1.8* | |

<p align="center">
  <img src="assets/planetoid_memory.png" width="64%" alt="Paired bar charts: test-accuracy change relative to AdamW and optimizer state as a share of AdamW, for SubTrack++ and GrassRoute on Cora, CiteSeer and PubMed.">
</p>
<p align="center"><sub><b>Accuracy and memory on Planetoid</b> (GraphSAGE). (a) Test-accuracy change and (b) persistent optimizer state of SubTrack++ and GrassRoute, both relative to AdamW.</sub></p>

GrassRoute is the most accurate of the three adaptive optimizers in all four settings, 1.0 to 1.8 points above AdamW, and it stores less optimizer state than both, under a tenth of AdamW's. SubTrack++, which also tracks a subspace on the Grassmann manifold, is 0.2 and 2.5 points below AdamW on Cora and CiteSeer and stores up to 21% of AdamW's state, whereas GrassRoute improves on AdamW on every graph. The saving is large because the first layer, which maps between 500 and 3703 input features to 128 hidden units, holds almost all of AdamW's state, and GrassRoute keeps statistics for only $r=8$ of its input directions. Accuracy does not suffer, because the residual branch still applies the full gradient to every weight, and adaptive statistics are kept only in the subspace where the gradient energy concentrates.

### Physics-informed network

<p align="center">
  <img src="assets/burgers_pinn.png" width="58%" alt="Training objective of a Burgers PINN over 2000 epochs for AdamW, periodic SVD and GrassRoute on a log scale.">
</p>
<p align="center"><sub><b>Burgers PINN training.</b> Training objective (PDE residual plus initial condition) over 2000 epochs; faint lines are per-epoch values and solid lines 25-epoch trailing means.</sub></p>

Physics-informed networks fit PDE residuals whose gradient structure changes as the solution forms, so they are a natural test for online tracking. On the Burgers PINN, the smoothed loss of GrassRoute is below that of AdamW for 88% of the run and at every epoch after the 805th, and below that of periodic SVD over the last quarter of training. GrassRoute ends with the lowest loss of the three methods, 4.6 times below AdamW and 1.5 times below periodic SVD, while storing 84% less optimizer state than AdamW. The PINN gradient concentrates in a few directions that rotate as the solution sharpens, and its noise comes from the collocation points, which are resampled at every step. A subspace that follows these directions and averages the noise over many steps helps Adam more than one recomputed from the points of a single step. These runs use an earlier implementation of GrassRoute with a different second-moment transport ([details](#burgers-pinn)).

### Ablations

| Variant | SVD-free | Tracking error relative to GrassRoute | Mean graph accuracy (%) |
| :-- | :-: | :-: | :-: |
| Fixed random basis | ✓ | 29–246× | 37.8 |
| Periodic SVD | ✗ | 2.4–4.7× | 76.0 |
| **GrassRoute** | ✓ | **1×** | **76.0** |

<sub>Tracking error is the ratio to GrassRoute over the conditions of the tracking figure; graph accuracy is the mean over the four settings of the node-classification table.</sub>

Each variant changes one component of GrassRoute. Without tracking, a fixed basis loses between 23 and 59 accuracy points on every graph and stays at the error of a random subspace. It stores exactly as much state as GrassRoute, so the loss comes entirely from where its statistics are kept. Periodic SVD refreshes reach the same mean accuracy, but they need an SVD at every refresh and track the subspace several times less accurately. Removing the tracker momentum raises the tracking error by a quarter to a third. The ablations thus show that tracking provides the accuracy, momentum improves the subspace estimate, and QR replaces the SVD without any loss of accuracy.

## 🚀 Quick start

```bash
git clone https://github.com/Hik289/manifold-grassman-optimization.git
cd manifold-grassman-optimization
python -m pip install -r requirements.txt   # PyTorch and NumPy
python examples/optimizer_step.py            # one GrassRoute step on a linear layer
python experiments/test_numerics.py          # eight numerical checks of routing and tracking
```

Both scripts run on a CPU in a few seconds and need no data.

### Use GrassRoute in your model

The optimizer is a single file, [`experiments/grassroute.py`](experiments/grassroute.py), that depends only on PyTorch. Route the weight matrices and let the other parameters use AdamW:

```python
import torch
from experiments.grassroute import GrassRoute  # run from the repository root, or copy the file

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

In the paper's experiments, a weight matrix is routed when it has at least 4 rows and between 8 and 6000 input entries per row, with rank $\min(8,\lfloor m/2\rfloor)$. All other tensors use AdamW (`groups` in [`revision/suite.py`](revision/suite.py)). Learning-rate schedulers in `torch.optim.lr_scheduler` change only `lr`, so scale `lr_perp` together with it, as the experiment scripts do.

| Argument | Meaning | Default | Paper |
| :-- | :-- | :-: | :-: |
| `rank` | dimension $r$ of the routed subspace | 16 | 8 |
| `lr` | Adam step $\eta$ on the routed coordinates | 1e-3 | validated |
| `lr_perp` | residual step $\eta_\perp$ | `lr` | `lr` |
| `grassmann_lr` | tracking step $\rho$ | 1e-3 | 3 |
| `mu` | tracker momentum $\mu_H$ | 0.9 | 0.9 |
| `beta1`, `beta2` | Adam decay rates $\beta_1$, $\beta_2$ | 0.9, 0.999 | same |
| `eps_adam` | Adam offset $\varepsilon_a$ | 1e-8 | same |
| `eps_res` | offsets $\varepsilon_r$ and $\varepsilon_c$ | 1e-12 | same |
| `s_min`, `s_max` | clipping range of the residual gain $s_t$ | 0, 10 | same |
| `reset_mode` | second-moment transport | `"procrustes"` | `"diagonal"` |
| `fallback` | optimizer of the groups with `routed=False` | `"adamw"` | `"adamw"` |

The validation search picks `lr` from 0.001, 0.003 and 0.01. With `reset_mode="diagonal"` the second moment is carried as $V\leftarrow V(R^\top)^{\odot2}$, as in the paper. The default `"procrustes"` is the earlier amplitude rotation, kept so that stored runs remain reproducible.

## 🧪 Reproducing the paper

Install the experiment dependencies and run every command from the repository root:

```bash
python -m pip install -r requirements-experiments.txt
```

All experiments use fixed seeds and need no GPU. The tracking and node-classification scripts record their protocol before training and skip runs whose results already exist, so an interrupted experiment resumes with the same command.

| Result | Command |
| :-- | :-- |
| Geometry checks and step-size sweep | `python revision/mechanism.py` |
| Tracking a drifting subspace | `python revision/strength_study.py --mode tracking` |
| Fastest drift and EMA-SVD controls | `python revision/strength_tracking_ema.py` |
| Node classification, GraphSAGE | `python revision/strength_graph.py` |
| Node classification, GCN on Cora | `python revision/focused_cora_gcn.py` |
| Burgers PINN | [stored runs and retraining](#burgers-pinn) |

The results are written to `revision/mechanism_results.json`, `revision/strength_results/` and `revision/focused_results/cora_gcn/`.

### Tracking and geometry

The first three commands finish in under 30 seconds each on a laptop CPU and reproduce the errors reported in the paper up to the rounding of the reported values.

### Node classification

These runs also need the official SubTrack++, which the first command clones at a pinned commit into `revision/third_party/`:

```bash
bash scripts/install_subtrack.sh
python revision/start_strength_graph.py   # one background CPU worker per graph
python revision/focused_cora_gcn.py
```

PyTorch Geometric downloads the Planetoid graphs into `data/` (set `GR_DATA_ROOT` to use another directory). For every graph, the search trains six optimizers (SGD, AdamW, SubTrack++, a fixed basis, periodic SVD and GrassRoute), each with nine 100-epoch validation candidates and a 1000-epoch retraining of the selected one. A numerically invalid candidate counts as a failure. If a search stops on one, `python revision/strength_graph_rescue.py --tasks graph_pubmed` resumes it with the next candidate in validation order.

### Burgers PINN

The Burgers figure is drawn from three stored runs in `hpc_archive/experiments/runs/` (`B2` AdamW, `B4` periodic SVD, `B5` GrassRoute). They come from an earlier implementation whose second-moment transport rotates amplitudes, $V\leftarrow(V^{\odot1/2}R^\top)^{\odot2}$, and the optimizer keeps this transport as `reset_mode="procrustes"`. The same three optimizers can be trained again with the current code and the stored settings, in about a minute each:

```bash
for b in B2 B4 B5; do  # AdamW, periodic SVD, GrassRoute
  python experiments/train.py --family sciml --baseline $b --epochs 2000 --rank 8 \
      --lr 0.01 --grassmann_lr 0.3 --out_dir experiments/runs
done
```

The new curves do not retrace the stored ones step by step, because the earlier implementation differs in details and the loss spikes amplify small numerical differences. In our CPU rerun, GrassRoute again ends with the lowest training loss of the three.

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

## 📁 Repository structure

```text
experiments/grassroute.py   GrassRoute optimizer: one file that depends only on PyTorch
experiments/baselines.py    fixed-basis, periodic-SVD and other baseline routers
experiments/                earlier training script, task families and numerical tests
revision/                   experiments of the paper, the six-task suite and stored results
hpc_archive/                stored Burgers PINN runs shown in the paper
examples/                   one-step usage example
assets/                     README figures and the drawing code of the method diagram
scripts/                    installer that pins the official SubTrack++
eda/, archive/              exploratory analyses and earlier code versions
```

<a name="citation"></a>

## 📝 Citation

```bibtex
@misc{grassroute2027,
  title        = {GrassRoute: Memory-Efficient Adaptive Optimization via Online Subspace Tracking},
  author       = {Xinyuan Song},
  year         = {2027},
  howpublished = {\url{https://github.com/Hik289/manifold-grassman-optimization}}
}
```

## 📜 License

The code is released under the [MIT License](LICENSE). Files from other projects keep their original license notices.
