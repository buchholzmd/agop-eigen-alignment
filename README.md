# Eigenspace Alignment of AGOP for Learning Multi-Index Models

This repository serves as a template for experiments.

__Contents__:
- [Introduction](#introduction)
- [Dependencies](#dependencies)
- [Running on Fir](#running-on-fir)
- [Specifying the target](#specifying-the-target)
- [W&B metrics](#wb-metrics)
- [Dashboard](#dashboard)
- [Repository structure](#repository-structure)
- [Running experiments](#running-experiments)
- [Contact & attribution](#contact--attribution)


## Introduction

<!-- placeholder for an optional banner image -->
<!-- <div align="center">
  <img width="600" src="banner.png">
</div> -->

One paragraph motivating the project. This can be, for example, the paper abstract.

**Notation.** $f$ is the network and $f^{\ast}(x)=g(Ux)$ the target, with $u_X$ the X-th row of $U\in\mathbb{R}^{r\times d}$ (see [Specifying the target](#specifying-the-target)). $G_n=\frac1n\sum_i\nabla f(x_i)\nabla f(x_i)^\top$ is the network's AGOP on the $n$ training inputs and $G=\mathbb E_{x\sim\mathcal{N}(0,I_d)}[\nabla f(x)\nabla f(x)^\top]$ its population EGOP. $G_n^{\ast}$ and $G^{\ast}$ are the same two matrices for the target $f^{\ast}$, so the subscript $n$ always marks an average over the training inputs (see [Target EGOP](#target-egop)). All four are $d\times d$; the metrics use $G_n$, $G_n^{\ast}$ and $G^{\ast}$, but not $G$. $M=W^\top W$ is the NFM of the first-layer weights $W\in\mathbb{R}^{m\times d}$. $v_{n,X}$, $v_{n,X}^{\ast}$, $v_X^{\ast}$, $m_X$ are the eigenvectors of $G_n$, $G_n^{\ast}$, $G^{\ast}$, $M$ with the X-th largest eigenvalue ($\lambda_{n,X}$, $\lambda_{n,X}^{\ast}$, $\lambda_X^{\ast}$), and $Q_{G_n},Q_M\in\mathbb{R}^{d\times r}$ hold the top $r$ eigenvectors of $G_n$ and $M$ as columns. $H$ is the training-loss Hessian, and $\eta$ is the absolute learning rate (`lr_absolute` in the run config).

**Sweep targets.** `target_sweep.yaml` crosses information exponent $p$ against additive versus interacting, with $c_k\propto k^{-\alpha^{\ast}}$, $\Vert c\Vert_2=1$, and direction indices mod $r$:

| | $g(z)$ | $p$ | |
|---|---|---|---|
| **T1** | $\sum_k \frac{c_k}{\sqrt2}\left[h_1(z_k)+h_2(z_k)\right]$ | 1 | additive |
| **T2** | $\sum_k \frac{c_k}{\sqrt2}\left[h_1(z_k)+h_1(z_k)h_1(z_{k+1})\right]$ | 1 | interacting |
| **T3** | $\sum_k c_k h_4(z_k)$ | 4 | additive |
| **T4** | $\sum_k \frac{c_k}{\sqrt2}\left[h_4(z_k)+h_2(z_k)h_2(z_{k+1})\right]$ | 4 | interacting |

T1 is also the fixed target of the width, parameterization and dataset sweeps. See [Specifying the target](#specifying-the-target) for the `terms:` each one is written as.

The loss responds to the square. This is my own derivation, not from the literature. Suppose the network has the right linear link $g(z)=a^\top z$ but the wrong subspace. Then the excess loss is $\mathbb{E}[(a^\top U(I-P_Q)x)^2]=\Vert(I-P_Q)U^\top a\Vert^2$, which is quadratic in the subspace error, and the same holds to leading order for smooth links. So if loss $\propto$ dist², fitting the unsquared distance gives half the loss exponent. aggregate.py fits both loss_min and final_nfm_subspace_dist against width, so that's where the choice shows up.

### Target EGOP

For a Hermite multi-index target the population EGOP has a closed form. `gaussian_egop` ([src/multi_index.py](src/multi_index.py)) computes it from $U$ and the multi-indices that `multi_index_set` builds from `target.terms` and `target.alpha`, with `gradient_gram` ([src/poly.py](src/poly.py)) evaluating the core $\Gamma$ below exactly. Write the link in the orthonormal Hermite basis,

$$g(z)=\sum_{\beta\in\mathbb N_0^r}c_\beta h_\beta(z),\qquad h_\beta(z)=\prod_{j=1}^r h_{\beta_j}(z_j),\qquad h_k=He_k/\sqrt{k!},$$

so that $\mathbb E_{z\sim\mathcal{N}(0,I_r)}[h_\beta(z)h_{\beta'}(z)]=\delta_{\beta\beta'}$, and let $e_i$ be the $i$-th standard basis vector of $\mathbb{R}^r$.

**Reduce to $r$ dimensions.** By the chain rule $\nabla f^{\ast}(x)=U^\top\nabla g(Ux)$, and $z=Ux\sim\mathcal{N}(0,UU^\top)=\mathcal{N}(0,I_r)$ because $U$ has orthonormal rows. Hence

$$G^{\ast}=U^\top\Gamma U,\qquad\Gamma=\mathbb E_{z\sim\mathcal{N}(0,I_r)}[\nabla g(z)\nabla g(z)^\top]\in\mathbb{R}^{r\times r}.$$

**Differentiate the basis.** $He_k'=kHe_{k-1}$ gives $h_k'=\sqrt{k}h_{k-1}$, so $\partial_i h_\beta=\sqrt{\beta_i}h_{\beta-e_i}$, which is zero when $\beta_i=0$. Renaming $\beta-e_i$ to $\beta$,

$$\partial_i g(z)=\sum_{\beta\in\mathbb N_0^r}c_{\beta+e_i}\sqrt{\beta_i+1}h_\beta(z).$$

**Use orthonormality.** Taking expectations of products of these expansions,

$$\Gamma_{ik}=\mathbb{E}[\partial_i g(z)\partial_k g(z)]=\sum_{\beta\in\mathbb N_0^r}c_{\beta+e_i}c_{\beta+e_k}\sqrt{(\beta_i+1)(\beta_k+1)}.$$

On the diagonal $\Gamma_{ii}=\sum_\beta c_\beta^2\beta_i$, so $\mathrm{tr}(G^{\ast})=\mathbb{E}\Vert\nabla f^{\ast}(x)\Vert^2=\sum_\beta c_\beta^2|\beta|$ with $|\beta|=\sum_j\beta_j$. Off the diagonal, $\Gamma_{ik}\neq0$ needs two terms of $g$ whose multi-indices differ by exactly $e_i-e_k$. When every term of $g$ involves a single direction, only pairs of degree-1 terms qualify, so $\Gamma=D+aa^\top$, with $a_k=c_{e_k}$ the linear part of $g$ and $D$ diagonal, $D_{kk}=\sum_{p\ge2}pc_{pe_k}^2$. The rows $u_X$ of $U$ are then eigenvectors of $G^{\ast}$ only if the linear part is zero or lies along one direction.

**Example: T1.** The dataset, width, parameterization and target sweeps use `target.terms: [{0: 1}, {0: 2}]`, so direction $k$ contributes $\frac{c_k}{\sqrt2}\big(h_1(z_k)+h_2(z_k)\big)$, with $c_k\propto k^{-\alpha^{\ast}}$ for $k=1,\dots,r$ and $\Vert c\Vert_2=1$. Then $a_k=c_k/\sqrt2$ and $D_{kk}=2(c_k/\sqrt2)^2=c_k^2$, so

$$\Gamma=\mathrm{diag}(c_1^2,\dots,c_r^2)+\tfrac12cc^\top,\qquad\mathrm{tr}(\Gamma)=\tfrac32.$$

With $\alpha^{\ast}=0$, $c_k=1/\sqrt r$ and $\Gamma=\frac1{2r}(2I+\mathbf{1}\mathbf{1}^\top)$. Its top eigenvector is $\frac1{\sqrt r}\sum_X u_X$, with eigenvalue $\frac{r+2}{2r}$, and the other $r-1$ eigenvalues are tied at $\frac1r$. So no single $u_X$ is an eigenvector, and the eigenvectors below the top are determined only up to a rotation within their tied eigenspace.

With $\alpha^{\ast}=1$, $c_k=k^{-1}/\sqrt{H_r}$ with $H_r=\sum_{j=1}^r j^{-2}$. The $c_k^2$ are distinct and none is zero, so the rank-one term moves every eigenvalue without creating ties. The eigenvalues interlace as $\lambda_1^{\ast}\gt c_1^2\gt\lambda_2^{\ast}\gt c_2^2\gt\dots\gt\lambda_r^{\ast}\gt c_r^2$ and are the roots of the secular equation

$$\frac12\sum_{k=1}^r\frac{c_k^2}{\lambda-c_k^2}=1,$$

and the eigenvector for $\lambda$ has components proportional to $c_k/(\lambda-c_k^2)$ along $u_k$. At $r=4$, $c=(12,6,4,3)/\sqrt{205}$ and

```math
\Gamma=\frac1{410}\begin{pmatrix}432&72&48&36\\72&108&24&18\\48&24&48&12\\36&18&12&27\end{pmatrix}
```

with eigenvalues $\approx(1.116,0.238,0.095,0.050)$. Each eigenvector $v_X^{\ast}$ of $G^{\ast}$ stays close to its own direction, $\langle v_X^{\ast},u_X\rangle^2\approx(0.93,0.86,0.85,0.91)$ for $X=1,\dots,4$ (W&B keys 0 to 3). Still, $\Gamma_{XX}/\lambda_X^{\ast}\approx(0.94,1.11,1.23,1.32)$ rather than 1, so any metric dividing by $\lambda_X^{\ast}$ is off by that much even for a network whose AGOP equals the target's. `strength_ratioX` avoids it by dividing by $\Gamma_{XX}/\mathrm{Tr}\Gamma$, which is defined whether or not $u_X$ is an eigenvector.

**Sample against population.** The target's AGOP on the training inputs is $G_n^{\ast}=U^\top\Gamma_n U$ with $\Gamma_n=\frac1n\sum_i\nabla g(Ux_i)\nabla g(Ux_i)^\top$, and $\Gamma_n\to\Gamma$ as $n\to\infty$. The two matrices share the subspace span($U$) and differ only in this $r\times r$ core. So the sample shows up in eigenvalues, and in eigenvectors within span($U$), but never in the subspace itself, as long as $\Gamma_n$ has full rank.

**Other bases and scaling.** `target.normalize: false` uses $He_k=\sqrt{k!}h_k$, and `target.basis: monomial` uses $z^k=\sum_{p\le k/2}\frac{k!}{2^pp!(k-2p)!}He_{k-2p}(z)$, so both reduce to the orthonormal case. `data.normalize: rms` divides $f^{\ast}$ by a constant $s$, which divides $G^{\ast}$ by $s^2$.

## Dependencies

### Python
All experiments were performed using Python 3.11. We use `micromamba` to install and manage dependencies:


```bash
micromamba create -f jax_env.yml -y
```

To remove the current environment and restart fresh use:

```bash
micromamba env list
micromamba env remove -n agop-eigen-alignment -y
micromamba clean --all -y
```

If you need to reset the environment for any reason use:
```bash
micromamba env update -n agop-eigen-alignment -f jax_env.yml --prune
```

*Note: The current `jax_env.yml` contains all used packages. Remember to run `micromamba env export > jax_env.yml` when making changes.*

### Fir (Alliance cluster)

On Fir, use a virtual environment built from the Alliance wheelhouse instead of micromamba. Create it once, on a login node:

```bash
module load python/3.12.4
python -m venv ~/jax_env
source ~/jax_env/bin/activate
python -m pip install --upgrade --no-index pip
python -m pip install --no-index jax flax pillow matplotlib
python -m pip install --no-index "jax[cuda]"        # installs jax-cuda12-pjrt, jax-cuda12-plugin
python -m pip install --no-index optax pyyaml tqdm wandb ipython ipywidgets
# python -m pip install --no-index pandas           # only needed for scripts/aggregate.py
# avail_wheels --name "*pytorch*" --all_versions    # check out the available packages
# python -m pip install --no-index gpytorch==1.13   # if needed, install a specific version
wandb login                                         # once: saves your W&B API key to ~/.netrc
deactivate
```

The SLURM scripts activate the environment at `~/jax_env`, so keep that path. Jobs log to W&B online, which works because Fir compute nodes have internet access.

## Running on Fir

Run everything from the repository root. `<SWEEP-NAME>.yaml` is a file in `configs/` (for example `configs/full_sweep.yaml`), and every sweep config extends `configs/base.yaml`, the baseline where the NFM and AGOP recover span($U$), and overrides only what it varies.

Every sweep runs as a [W&B Sweep](https://docs.coreweave.com/models/sweeps/sweep-config-keys) through one script, `scripts/run_sweep.py`. A *cell* is every sweep axis except the learning rate, and a *point* is one (cell, lr) pair; each point becomes one W&B run. W&B "creates a parallel coordinates plot, a parameter importance plot, and a scatter plot when you start a sweep job" ([Visualize sweep results](https://docs.coreweave.com/models/sweeps/visualize-sweep-results)), and they rank runs by `wandb.sweep_metric`, which defaults to minimizing `val_loss`.

```bash
python scripts/run_sweep.py --config <SWEEP-NAME>.yaml --dry-run       # show the W&B sweep config and its size
python scripts/run_sweep.py --config <SWEEP-NAME>.yaml --create        # create the sweep; prints its ID last
python scripts/run_sweep.py --config <SWEEP-NAME>.yaml --sweep-id ID   # run points until the grid is done
```

With `--sweep-id`, `--count N` stops after `N` points. The sweep has one parameter per `sweep:` axis plus `optim.lr` from `lr_scan`, and W&B's grid serves every point:

- **No early exit over learning rates.** Every lr of every cell runs, including those past divergence, so `full_sweep.yaml` is 39,780 points.
- **Infeasible cells still get points.** A point that fails the `limits:` checks closes at once without training, tagged `infeasible`, with the reason in its `infeasible` summary field. That is 17,442 of `full_sweep.yaml`'s points; filter them out by the tag.
- **List-valued axes are swept by index.** `target.terms` appears in the sweep as `target.terms_index`, and the run config still holds the real value under `target.terms`.
- **Order and retries.** W&B's [open-source grid code](https://github.com/wandb/sweeps/blob/master/src/sweeps/grid_search.py) takes the product over parameter names in sorted order, with the last varying fastest. It counts every run it is given as done, whatever its state, so expect a point killed by the time limit not to be served again.
- **`job_type` is `sweep`.** A point's run is created before W&B hands over the point, and `job_type` cannot change afterwards, so it is the config's `wandb.job_type` rather than the parameterization. The parameterization is in the run's tags and config.

> **Note:** Setting `WANDB_MODE=offline` has no effect in this repo. The W&B mode comes from `wandb.mode` in the config, which is passed directly to `wandb.init` and takes precedence over the environment variable. To log offline, set `wandb.mode: offline` in the config and upload the runs later with `wandb sync --sync-all` from the repository root. The sweep itself still needs W&B's server to hand out points.

### From the command line

For a quick test, run one point on a login node. Login nodes have no GPUs, so force JAX onto the CPU:

```bash
source ~/jax_env/bin/activate
python scripts/run_sweep.py --config dataset_sweep.yaml --create      # note the ID it prints
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python scripts/run_sweep.py --config dataset_sweep.yaml --sweep-id <ID> --count 1
```

The test run joins the config's W&B group like any other, so delete the test sweep and its runs afterwards.

### Sweeps with SLURM

```bash
./scripts/submit.sh <SWEEP-NAME>.yaml              # create a sweep and start SLURM tasks on it
./scripts/submit.sh <SWEEP-NAME>.yaml <SWEEP-ID>   # more tasks on an existing sweep
```

`scripts/submit.sh` runs `run_sweep.py --create` unless it is given a sweep ID, then submits `scripts/sweep.sbatch` with the config's `slurm:` settings. The defaults (account, GPU type, CPUs, memory, time limit, array) live in `configs/base.yaml`, and a sweep config can override any of them. Each array task gets its own GPU (an H100 MIG slice by default) and runs `run_sweep.py --sweep-id <SWEEP-ID>`, taking points until the grid is exhausted or the time limit ends the task. `slurm.array` is `"0-<N-1>%<K>"`: `N` tasks in total, at most `K` at once.

> **Don't export the CPU flags before submitting.** `submit.sh` calls `sbatch --export=ALL`, so any variable exported in your shell (for example `export JAX_PLATFORMS=cpu`) is copied into every job and silently runs it on the CPU. The inline `VAR=value command` form used above is not exported, so it is safe.

Monitor and manage the jobs:

```bash
squeue -u $USER                                                  # TRES_PER_N shows the GPU type; N/A means no GPU
grep -E '^jax|Traceback' output/slurm/agop-sweep-<jobid>_0.out   # should show CudaDevice and no Traceback
sacct -j <jobid> -X --format=JobID,State,Elapsed                 # find tasks that hit TIMEOUT
scancel <jobid>                                                  # cancel the whole array
```

Each task logs to `output/slurm/agop-sweep-<jobid>_<task>.out`. To keep going after tasks hit the time limit, pass the sweep ID that `submit.sh` printed: `./scripts/submit.sh <SWEEP-NAME>.yaml <SWEEP-ID>`.

## Specifying the target

The target is a multi-index model $f^{\ast}(x) = g(Ux)$ with $U \in \mathbb{R}^{r \times d}$ orthonormal
rows, and $g$ a general multivariate polynomial in the orthonormal Hermite basis
$h_k = He_k/\sqrt{k!}$:

$$g(z) = \sum_{m} c_m \prod_{j=1}^{r} h_{\beta^{(m)}_j}(z_j), \qquad \beta^{(m)} \in \mathbb N_0^{r}$$

`src/poly.py` evaluates this for any multi-index set $\Lambda = \lbrace\beta^{(m)}\rbrace$. Because `data.r` is a sweep axis and the matrix form of $\Lambda$ would therefore change. `target.terms` gives a **rule** that regenerates $\Lambda$ for whatever `r` is. The rule is applied in `build_data` of [src/experiment.py](src/experiment.py).

### Configuring degree by term and coordinate 

A **term** maps a *relative* direction offset to a Hermite degree. Three constructs:

| construct | meaning |
|---|---|
| `{0: 3, 1: 2}` | one term, a **product**: $h_3(z_k)h_2(z_{k+1})$ |
| `{0: 3}, {0: 2}` as siblings | two terms, a **sum**: $h_3(z_k) + h_2(z_k)$ |
| flat list `[A, B]` | **broadcast**: every direction gets $A + B$ |
| nested list `[[A], [B]]` | **cycle**: direction $k$ gets group $k \bmod n_{\text{groups}}$ |

Offsets wrap, so a term with a nonzero offset couples direction $r-1$ back to $0$.
Coefficients follow the power law $c_k \propto k^{-\alpha^{\ast}}$, with $\alpha^{\ast}$ set by `target.alpha`, normalized to $\Vert c\Vert_2 = 1$, with each
group additionally divided by $\sqrt{|\text{group}|}$, so $\mathbb{E}[f^{\ast 2}] = 1$ exactly at every
`r`. $\alpha^{\ast} = 0$ gives constant coefficients.

### Examples (shown at $r = 4$)

**`terms: [{0: 2}]`** — one quadratic link per direction i.e.  $\sigma = He_2$:

$$g(z) = c_0 h_2(z_0) + c_1 h_2(z_1) + c_2 h_2(z_2) + c_3 h_2(z_3)$$

**`terms: [[{0: 4}], [{0: 3}], [{0: 2}]]`** — degrees **differ by direction**, cycling
with period 3:

```math
g(z) = c_0 h_4(z_0) + c_1 h_3(z_1) + c_2 h_2(z_2) + c_3 h_4(z_3)
\qquad \Lambda = \begin{pmatrix}4&0&0&0\\0&3&0&0\\0&0&2&0\\0&0&0&4\end{pmatrix}
```

**`terms: [[{0: 4}], [{0: 3}, {0: 2}]]`** — odd directions get a *sum* of two degrees on the same coordinate:

$$g(z) = c_0 h_4(z_0) + \tfrac{c_1}{\sqrt2}\big[h_3(z_1) + h_2(z_1)\big]
       + c_2 h_4(z_2) + \tfrac{c_3}{\sqrt2}\big[h_3(z_3) + h_2(z_3)\big]$$

**`terms: [[{0: 4}], [{0: 3, 1: 2}]]`** — group 1 is a **single term with two offsets**, a
*product* across two directions with a wraparound in the last row:

```math
g(z) = c_0 h_4(z_0) + c_1 h_3(z_1)h_2(z_2) + c_2 h_4(z_2) + c_3 h_3(z_3)h_2(z_0)
\qquad \Lambda = \begin{pmatrix}4&0&0&0\\0&3&2&0\\0&0&4&0\\2&0&0&3\end{pmatrix}
```

### Choosing a target

Subspace recovery is governed by the information exponent $p=\min\lbrace|\beta|:c_\beta\neq0\rbrace$ --
the *lowest* degree present, not the highest. **T1**-**T4** are the sweep targets of the [Introduction](#introduction). At $d=128$, $r=4$, $\alpha^{\ast}=1$:

| | terms | $p$ | $\max\lvert\beta\rvert$ | $n \gtrsim d^{p/2}/c_{\min}^2$ |
|---|---|---|---|---|
| **T1** | `[{0: 1}, {0: 2}]` | 1 | 2 | 258 |
| **T2** | `[{0: 1}, {0: 1, 1: 1}]` | 1 | 2 | 258 |
| | `[{0: 2}]` | 2 | 2 | 2,916 |
| | `[{0: 2}, {0: 4}]` | 2 | 4 | 2,916 |
| **T3** | `[{0: 4}]` | 4 | 4 | 373,191 |
| **T4** | `[{0: 4}, {0: 2, 1: 2}]` | 4 | 4 | 373,191 |

A low-degree term masks a high-degree one: `[{0:2},{0:4}]` costs the same as `[{0:2}]`.

> **Rough guide only.** $d^{p/2}$ is a CSQ lower bound (Damian et al.), not a guarantee for GD on a ReLU net — SGD's upper bound is $d^{p-1}$ (Ben Arous et al.) and reuse can reach $d\cdot\mathrm{polylog}(d)$ (Lee et al.). Sweep `data.n` instead.

## W&B metrics

W&B organizes panels into sections based on the first prefix of the metric name and metrics below follow the order that `log_run_to_wandb` of [src/experiment.py](src/experiment.py) logs them in. Sections are split by what is compared, and none logs a function of another section's metrics: `nfa/` compares the NFM $M$ with the AGOPs ($G_n$, $G_n^{\ast}$ and $G^{\ast}$) in any respect, `agop/` holds the learned AGOP $G_n$ alone and against the target's AGOP $G_n^{\ast}$ and EGOP $G^{\ast}$, and `subspace/` compares the top-$r$ eigenspaces of $M$ and $G_n$ with span($U$).

**Definitions.** For $d\times d$ PSD matrices $A,B$ with eigenvalues $\lambda_1(A)\ge\lambda_2(A)\ge\dots$:

- **Cosine**: $\cos(A,B)=\langle A,B\rangle_F/(\Vert A\Vert_F\Vert B\Vert_F)$, which is 1 iff $A\propto B$ and weights directions by their eigenvalues.
- **Effective ranks**: the stable rank $\mathrm{srank}(A)=\sum_i\lambda_i^2/\lambda_1^2$, intrinsic dimension $\mathrm{idim}(A)=\sum_i\lambda_i/\lambda_1$ and participation ratio $\mathrm{PR}(A)=(\sum_i\lambda_i)^2/\sum_i\lambda_i^2$. Always $\mathrm{srank}\le\mathrm{idim}\le\mathrm{PR}$, with all three equal to $k$ on a flat rank-$k$ spectrum: srank is dominated by the top eigenvalue, idim gives the tail more weight, and PR counts the directions with comparable eigenvalues.
- **Wasserstein-1**: $W_1(A,B)=\sum_X\big|\sum_{X'\le X}(p_{X'}-q_{X'})\big|$, where $p_X=\lambda_X(A)/\sum_{X'}\lambda_{X'}(A)$ normalizes the top-$r$ spectrum of $A$ and $q$ does the same for $B$. It ignores overall scale and is 0 iff the spectral shapes match.
- **Matching**: for an orthonormal $r$-frame $(b_X)$ and all the eigenvectors $(a_i)$ of a learned matrix, $\sigma_{a,b}$ is the one-to-one assignment maximizing $\sum_X\langle a_{\sigma(X)},b_X\rangle^2$ (Hungarian algorithm), pairing each $b_X$ with its own $a_{\sigma(X)}$. The match is not limited to the top $r$ eigenvectors, so $\sigma(X)$ can exceed $r$. Runs from before 2026-11-16 matched among the top $r$ only.
- **Depth**: the smallest $K$ for which the top-$K$ eigenspace of a matrix has mean alignment at least $0.9$ with an $r$-dimensional subspace. It is about $r$ when the subspace is the top-$r$ eigenspace, and each eigenvector outside the subspace with a larger eigenvalue adds one. The principal angles read such an eigenvector as a missing direction.
- **Principal angles**: $\theta_1\le\dots\le\theta_r$ between two $r$-dimensional subspaces with orthonormal bases $P,Q\in\mathbb{R}^{d\times r}$, with $\cos\theta_X$ the singular values of $P^\top Q$; $\Vert\sin\Theta\Vert_F^2=\sum_X\sin^2\theta_X$ is the squared chordal distance, from 0 (equal) to $r$ (orthogonal). In `subspace/`, $P=U^\top$ and the prefix `nfm_` or `agop_` says whether $Q$ is $Q_M$ or $Q_{G_n}$. In `nfa/`, $P=Q_M$ and $Q=Q_{G_n}$, with the prefix `nfm_agop_`.
- **`_ratio` suffix**: the learned statistic divided by the same statistic of the target AGOP $G_n^{\ast}$, or of the target EGOP $G^{\ast}$ with the prefix `egop_`.

Metrics without a prefix:

- **`loss`**: the training MSE $\frac1n\sum_i(f(x_i)-y_i)^2$, evaluated at the same parameters as every other metric at that step.
- **`val_loss`**: the same MSE on `data.val_n` held-out inputs with noiseless labels $f^{\ast}(x)$, so it reaches 0 only if $f$ recovers $f^{\ast}$.

### `geometry/`

The sharpness is the one gradient descent sees. `gd_update` scales each layer's step by a fixed factor, so it is preconditioned GD with a diagonal $P$ (`opt.lr_multipliers`), stable iff $\eta\lambda_{\max}(P^{1/2}HP^{1/2})<2$. For standard parameterization $P=I$. Runs from before 2026-11-17 logged $P=I$ for every parameterization.

- **`hessian_max_eigval`**: $\lambda_{\max}(P^{1/2}HP^{1/2})$, the sharpness, from `metrics.num_power_iters` steps of power iteration.
- **`ntk_max_eigval_x2`**: $2\lambda_{\max}(K)$, where $K=\frac1n JPJ^\top$ is the empirical NTK. The loss is MSE, so this is exactly the top eigenvalue of the Gauss–Newton Hessian $\frac2n P^{1/2}J^\top JP^{1/2}$. Its gap to `hessian_max_eigval` is the part of the sharpness that the Gauss–Newton term does not explain.
- **`layerX_hessian_max_eigval`**: $\lambda_{\max}(P_\ell^{1/2}H_{\ell\ell}P_\ell^{1/2})$, layer X's diagonal block of $P^{1/2}HP^{1/2}$ (X = 0 is $W_1,b_1$ and X = 1 is $W_2,b_2$), computed with $P$ zeroed outside the layer. It is at most `hessian_max_eigval` (Cauchy interlacing), and the layer whose block is closest to it drives the edge of stability. Logged only with `metrics.per_layer: true`, which about doubles the cost of the sharpness metrics.
- **`layerX_ntk_max_eigval_x2`**: $2\lambda_{\max}(\frac1n J_\ell P_\ell J_\ell^\top)$, layer X's part of the NTK; the layers' parts sum to $K$, so their top eigenvalues are at most `ntk_max_eigval_x2` and at least half of it between them. Logged only with `metrics.per_layer: true`.
- **`sharpness_ratio`**: $\eta\lambda_{\max}(P^{1/2}HP^{1/2})/2$, which crosses 1 exactly at the edge of stability (EOS), the sharpness is $2/\eta$; above 1, GD has passed the classical stability limit. Unlike `eos_gap`, it has no units, so runs with different learning rates share one scale.
- **`eos_threshold`**: $2/\eta$, constant within a run: the EOS line that `hessian_max_eigval` crosses.
- **`eos_gap`**: `hessian_max_eigval` $-\,2/\eta$, positive above EOS. It marks the same crossing as `sharpness_ratio`, but in eigenvalue units.

### `neuron/`

All six use the activations $A\in\mathbb{R}^{n\times m}$, $A_{ik}=a_k(x_i)$, of the first hidden layer (the only one logged). The ranks are those of the (uncentered) activation covariance $C=\frac1n A^\top A$, exact when $\min(n,m)\le2048$ and Hutchinson-estimated otherwise.

- **`cov_max_eigval`**: $\lambda_{\max}(C)$.
- **`intrinsic_dim`**: $\mathrm{idim}(C)$.
- **`stable_rank`**: $\mathrm{srank}(C)$.
- **`participation_ratio`**: $\mathrm{PR}(C)$.
- **`sparsity_layer1`**: $\frac{1}{mn}\sum_{k,i}\mathbf{1}[a_k(x_i)\le10^{-8}]$, the fraction of (neuron, input) pairs that are off. Unlike `frac_dead`, it also counts neurons that are off on only some inputs, so `frac_dead` ≤ `sparsity_layer1`.
- **`frac_dead`**: $\frac1m\sum_k\mathbf{1}[a_k(x_i)\le10^{-8}\ \forall i]$, the fraction of neurons off on every training input (dead ReLUs).

### `nfa/`

The NFM $M$ against the AGOPs: the learned $G_n$, which is the Neural Feature Ansatz, and the target's $G_n^{\ast}$ and $G^{\ast}$. The `nfm_agop_` metrics are the principal-angle suite of `subspace/` with the NFM's top-$r$ eigenspace $Q_M$ in place of span($U$) and the AGOP's $Q_{G_n}$ as the subspace compared with it.

- **`nfa_cosine`**: $\cos(M,G_n)$, the Neural Feature Ansatz $M\propto G_n$. Unlike `mean_matched_alignment` and the `nfm_agop_` metrics, it weights directions by their eigenvalues.
- **`nfm_cosine`**: $\cos(M,G_n^{\ast})$, comparing the NFM directly to the target AGOP. Unlike `nfa_cosine`, it compares $M$ with the target's AGOP rather than the network's; when $M\propto G_n$ it equals `agop/agop_cosine`.
- **`nfm_egop_cosine`**: $\cos(M,G^{\ast})$. Unlike `nfm_cosine`, it compares $M$ with the target's population EGOP rather than its AGOP on the training inputs.
- **`mean_matched_alignment`**: all $d$ eigenvectors of $M$ matched to all $d$ of $G_n$, the mean $\langle m_{\sigma(X)},v_{n,X}\rangle^2$ over the $r$ best aligned pairs, the Neural Feature Ansatz at the level of eigenvectors. Runs from before 2026-11-17 matched $G_n$'s top $r$ only. Unlike `nfa_cosine`, it ignores eigenvalues, and unlike `subspace/nfm_mean_alignment`, it compares $M$ to $G_n$ rather than to $U$. When eigenvalues of $G_n$ are nearly tied, which eigenvector pairs with which is noise, and so is this metric.
- **`nfm_agop_mean_alignment`**: $\frac1r\sum_X\cos^2\theta_X$ between $Q_M$ and $Q_{G_n}$, the mean of `nfm_agop_align_dirX`, which is 1 iff the top-$r$ eigenspaces of $M$ and $G_n$ coincide. Unlike `mean_matched_alignment`, it does not require the eigenvectors to pair up one to one, so tied eigenvalues do not affect it, but it reads only the top $r$ eigenvectors of $M$.
- **`nfm_agop_cos_max`**: $\cos\theta_1$, the overlap of the best-aligned pair of directions in the two eigenspaces.
- **`nfm_agop_sin_max`**: $\sin\theta_r$, the misalignment of the worst-aligned pair, which is 0 iff the two eigenspaces coincide.
- **`nfm_agop_subspace_dist_sq`**: $\Vert\sin\Theta\Vert_F^2=r(1-a)$ between $Q_M$ and $Q_{G_n}$, with $a$ = `nfm_agop_mean_alignment`, from 0 (the eigenspaces coincide) to $r$ (orthogonal). It is the NFA counterpart of `subspace/nfm_subspace_dist_sq`.
- **`nfm_agop_depth`**: the depth of the AGOP's top-$r$ eigenspace in the spectrum of $M$. Unlike `nfm_agop_subspace_dist_sq`, it reads every eigenvector of $M$, so it tells an eigenspace that $M$ ranks just below its top $r$ from one that $M$ does not hold.
- **`wasserstein1_nfm_agop`**: $W_1(M,G_n)$, a spectral NFA test that needs no target. Unlike `agop/wasserstein1_agop_target`, it compares $M$ with $G_n$ rather than $G_n$ with $G_n^{\ast}$.
- **`matched_nfm_rankX`, `matched_agop_rankX`**: the ranks in $M$ and in $G_n$ of the X-th best aligned pair of `mean_matched_alignment` (0 = top eigenvector). Ranks above $r-1$ mean the best aligned pairs are not the strongest directions.
- **`nfm_agop_align_dirX`**: $\Vert Q_M^\top v_{n,X}\Vert^2\in[0,1]$, the fraction of AGOP eigenvector X inside the NFM's top-$r$ eigenspace; X indexes the eigenvectors $v_{n,X}$ of $G_n$. Unlike `subspace/align_dirX`, its directions are the AGOP's eigenvectors rather than the rows of $U$, so, like `mean_matched_alignment`, it is noise when eigenvalues of $G_n$ are tied.

### `agop/`

The learned AGOP $G_n$ alone and against the target: its AGOP $G_n^{\ast}$ on the training inputs and its population EGOP $G^{\ast}$ (see [Target EGOP](#target-egop)). Alignment of whole eigenspaces with $G^{\ast}$ is in `subspace/`, because the top-$r$ eigenspace of $G^{\ast}=U^\top\Gamma U$ is span($U$). The ranks of $G_n$ use all $d$ of its eigenvalues ($G_n^{\ast}$ has rank at most $r$).

- **`agop_nuclear`**: $\Vert G_n\Vert_{\ast}=\mathrm{tr}(G_n)=\frac1n\sum_i\Vert\nabla f(x_i)\Vert^2$, the network's mean squared input-gradient norm.
- **`nuclear_ratio`**: $\mathrm{tr}(G_n)/\mathrm{tr}(G_n^{\ast})$, which is 1 when the network's gradient energy matches the target's.
- **`egop_nuclear_ratio`**: $\mathrm{tr}(G_n)/\mathrm{tr}(G^{\ast})$. Unlike `nuclear_ratio`, it compares with the population value $\mathbb{E}\Vert\nabla f^{\ast}(x)\Vert^2$, which does not depend on the training sample.
- **`agop_stable_rank`**: $\mathrm{srank}(G_n)$.
- **`agop_intrinsic_dim`**: $\mathrm{idim}(G_n)$.
- **`agop_participation_ratio`**: $\mathrm{PR}(G_n)$, the effective number of directions $G_n$ uses. Unlike `participation_ratio_ratio`, it is an absolute count.
- **`stable_rank_ratio`**: $\mathrm{srank}(G_n)/\mathrm{srank}(G_n^{\ast})$.
- **`intrinsic_dim_ratio`**: $\mathrm{idim}(G_n)/\mathrm{idim}(G_n^{\ast})$.
- **`participation_ratio_ratio`**: $\mathrm{PR}(G_n)/\mathrm{PR}(G_n^{\ast})$, which is 1 when $G_n$ has the target's effective rank and above 1 when $G_n$ spreads over more directions.
- **`wasserstein1_agop_target`**: $W_1(G_n,G_n^{\ast})$. Unlike `nfa/wasserstein1_nfm_agop`, it measures progress toward the target.
- **`agop_cosine`**: $\cos(G_n,G_n^{\ast})$, which is 1 iff the learned AGOP is proportional to the target's. Unlike `subspace/agop_subspace_dist_sq`, it weights directions by their eigenvalues, so it also needs the target's spectrum, not only its subspace.
- **`agop_egop_cosine`**: $\cos(G_n,G^{\ast})$. Unlike `agop_cosine`, it compares with the target's population EGOP rather than its AGOP on the same training inputs that $G_n$ is computed on.
- **`agop_egop_frobenius_dist`**: $\Vert G_n-G^{\ast}\Vert_F/\Vert G^{\ast}\Vert_F$, which is 0 iff $G_n=G^{\ast}$. Unlike `agop_egop_cosine`, it also counts a mismatch in scale. For $d\le2048$ the numerator is exact, $\Vert\lambda(C)\Vert_2$ with $C=G_n-G^{\ast}$, from the same eigendecomposition as `agop_egop_spectral_dist`. Above that it is $\sqrt{\mathrm{Tr}(C^\top C)}$, a Hutchinson estimate from $N$ = 50 × `metrics.num_power_iters` Rademacher probes drawn afresh each step, so it jitters by up to about $1/\sqrt{2N}$ relative (2% at $N=1500$).
- **`agop_egop_spectral_dist`**: $\Vert G_n-G^{\ast}\Vert_2/\Vert G^{\ast}\Vert_2$, the largest $|\lambda(G_n-G^{\ast})|$ relative to $\lambda_{\max}(G^{\ast})$. Unlike `agop_egop_frobenius_dist`, it measures the worst single direction rather than the mismatch summed over all of them. For $d\le2048$ the numerator is exact, $\max|\lambda(C)|$ from one dense eigendecomposition of $C$. Above that it is $\sqrt{\lambda_{\max}(C^\top C)}$ from 50 × `metrics.num_power_iters` steps of power iteration.
- **`mean_align_true`**: the mean of `align_trueX`. When target eigenvalues are tied (e.g. `target.alpha: 0` with the same degree in every direction), sampling noise picks $v_{n,X}^{\ast}$ within span($U$), so this is noise; use the principal-angle metrics in `subspace/` for those targets instead.
- **`mean_align_egop`**: the mean of `align_egopX`. Unlike `mean_align_true`, its reference is $G^{\ast}$, so the training sample does not move it. It is still noise where eigenvalues of $G^{\ast}$ are tied, as for the sweep target with $\alpha^{\ast}=0$ (see [Target EGOP](#target-egop)).
- **`align_trueX`**: $\langle v_{n,\sigma(X)},v_{n,X}^{\ast}\rangle^2$ with $\sigma=\sigma_{v_n,v_n^{\ast}}$; X indexes the target-AGOP eigenvectors $v_{n,X}^{\ast}$ ("true" means an eigenvector of $G_n^{\ast}$, not a row of $U$). Unlike `rank_trueX`, it says how well $v_{n,X}^{\ast}$ is matched, not by which learned eigenvector.
- **`rank_trueX`**: $\sigma(X)$, the index of the learned-AGOP eigenvector matched to $v_{n,X}^{\ast}$; X indexes $v_{n,X}^{\ast}$. It reads X when $G_n$ orders the directions as $G_n^{\ast}$ does, and is $r$ or more when the match lies below the top $r$. Runs logged under the old key `nfa/rank_trueX` hold the inverse permutation instead.
- **`align_egopX`**: $\langle v_{n,\sigma(X)},v_X^{\ast}\rangle^2$ with $\sigma=\sigma_{v_n,v^{\ast}}$; X indexes the eigenvectors $v_X^{\ast}$ of $G^{\ast}$. Unlike `align_trueX`, the reference is the population EGOP rather than the target's AGOP on the training inputs.
- **`rank_egopX`**: $\sigma(X)$, the index of the learned-AGOP eigenvector matched to $v_X^{\ast}$; X indexes $v_X^{\ast}$. It reads X when $G_n$ orders the directions as $G^{\ast}$ does.

### `subspace/`

The learned $M$ and $G_n$ against the target subspace span($U$), by eigenvectors (`alignment`, which ignores eigenvalues) and by energy (`strength`, which is eigenvalue-weighted).

- **`nfm_mean_alignment`**: $\frac1r\sum_X\cos^2\theta_X$, the mean of `align_dirX`, which is 1 iff the subspace is recovered.
- **`nfm_cos_max`**: $\cos\theta_1$, i.e. how well the best-captured direction is recovered. It has no AGOP counterpart only because `log_run_to_wandb` doesn't log one: `subspace_recovery` ([src/metrics.py](src/metrics.py)) computes `agop_cos_max` and per-direction AGOP alignments as well.
- **`nfm_sin_max`**: $\sin\theta_r$, i.e. how badly the worst-captured direction is missed, which is 0 iff the subspace is fully recovered.
- **`nfm_subspace_dist_sq`**: the squared chordal distance $\Vert\sin\Theta\Vert_F^2=r(1-a)$, with $a$ = `nfm_mean_alignment`, from 0 (recovered) to $r$ (orthogonal). It is squared so that its power-law exponent compares directly with the loss's. Compared with `agop_subspace_dist_sq`, it shows whether the weights or the AGOP find the subspace first.
- **`nfm_depth`**: the depth of span($U$) in the spectrum of $M$, the smallest $K$ whose top-$K$ eigenspace $V_K$ holds span($U$) to within $\Vert\sin\Theta(U,V_K)\Vert_F^2\le0.1r$, from about $0.9d$ at initialization to $r$. $\Vert\sin\Theta(U,V_K)\Vert_F^2=\sum_{i>K}\Vert Uv_i\Vert^2$ is the mass of span($U$) on the eigenvectors below $K$, so the depth counts eigenvectors down the spectrum until that tail is small; exact containment needs every eigenvector with any component in span($U$), $K=d$ in general. A small `nfm_depth` above $r$ with a large `nfm_subspace_dist_sq` is span($U$) recovered but outranked by that many other eigenvectors.
- **`nfm_recovery_depth`**: `nfm_depth` to within `metrics.recovery_eps` (0.04) in place of $0.1r$. It is $r$ iff `nfm_subspace_dist_sq` $\le$ `recovery_eps`, so `nfm_recovery_depth` $-\,r$ is how many more eigenvectors of $M$ it takes to hold span($U$) as well as a recovered run does.
- **`agop_mean_alignment`**: `nfm_mean_alignment` for $Q_{G_n}$.
- **`agop_sin_max`**: `nfm_sin_max` for $Q_{G_n}$.
- **`agop_subspace_dist_sq`**: `nfm_subspace_dist_sq` for $Q_{G_n}$. Compared with `nfm_subspace_dist_sq`, it shows whether the AGOP or the weights find the subspace first.
- **`agop_depth`**: `nfm_depth` for $G_n$.
- **`agop_recovery_depth`**: `nfm_recovery_depth` for $G_n$.
- **`align_dirX`**: $\Vert Q_M^\top u_X\Vert^2\in[0,1]$, the fraction of target direction X inside the NFM's top-$r$ eigenspace; X indexes the rows $u_X$ of $U$. It is logged for the NFM only.
- **`nfm_strength_ratioX`**: $\dfrac{u_X^\top Mu_X/\mathrm{Tr}M}{u_X^\top G_n^{\ast}u_X/\mathrm{Tr}G_n^{\ast}}$, the NFM's share of energy along target direction X over the target AGOP's share of the same direction, so 1 means matched; X indexes the rows $u_X$ of $U$. Unlike `align_dirX` it is eigenvalue-weighted and reads the whole spectrum rather than the top-$r$ eigenspace. The denominator needs no eigenvector correspondence, unlike $\lambda_{n,X}^{\ast}$, and is logged once per run as `target_strengthX`. $\mathrm{Tr}$ is the only scale-free denominator whose baseline does not move with width: at an isotropic initialization $u_X^\top Mu_X/\mathrm{Tr}M=1/d$ at every $m$, where $\lambda_{\max}(M)$ and $\Vert M\Vert_F$ give $0.024\to0.730$ and $0.015\to0.087$ over $m=4\dots4096$ at $d=128$.
- **`agop_strength_ratioX`**: `nfm_strength_ratioX` for $G_n$.
- **`nfm_total_strength`**: $\mathrm{Tr}(UMU^\top)/\mathrm{Tr}M$, the fraction of the NFM inside span($U$), from $r/d$ at initialization to 1. Unlike the mean of `nfm_strength_ratioX` it sums the unnormalized shares, so it does not depend on the target's spectrum. Rising `nfm_mean_alignment` with flat `nfm_total_strength` is the top eigenvectors turning toward span($U$) without span($U$) gaining any of the mass.
- **`agop_total_strength`**: `nfm_total_strength` for $G_n$. It is 1 for the target AGOP, which has no energy outside span($U$).

### `slices/`

- **`directional`**: an image logged once after training, with one panel per target direction $u_X$ showing $f^{\ast}(tu_X)$ and $f(tu_X)$ for $t\in[-3,3]$.

### Run config

Besides the config file's own settings, flattened (e.g. `model.width`), each run's config holds these values, fixed before training:

- **`hess_lambda0`**: `geometry/hessian_max_eigval` at initialization, $\lambda_0=\lambda_{\max}(P^{1/2}H_0P^{1/2})$.
- **`eta_crit`**: $2/$`hess_lambda0`, the edge-of-stability learning rate at initialization.
- **`ntk_lambda0`**: $\lambda_{\max}(\frac1n JPJ^\top)$ at initialization.
- **`lr_absolute`**: the learning rate $\eta$ the run uses: `optim.lr` itself, or `optim.lr` times `eta_crit` when `optim.lr_mode` is `relative`.
- **`lr_relative`**: $\eta/$`eta_crit`.
- **`phi`**: $m/r$, the width per target direction.
- **`capacity`**: $n/d$, the samples per input dimension.
- **`n_over_r2`**: $n/r^2$.
- **`n_params`**: $dm+2m+1$, the parameter count of the network.
- **`target_agop_egop_cosine`**: $\cos(G_n^{\ast},G^{\ast})$, how closely the target's AGOP on the $n$ training inputs matches its population EGOP.
- **`target_agop_egop_nuclear_ratio`**: $\mathrm{tr}(G_n^{\ast})/\mathrm{tr}(G^{\ast})$, the training sample's share of the target's population gradient energy.

### Run summary

These are single numbers per run, set in `wandb.summary` by `run_summary` ([src/metrics.py](src/metrics.py)) rather than logged at every step.

- **`regime`**: the first that applies of `diverged` (the loss is non-finite, or its final value exceeds 100× its minimum); `monotonic` (the sharpness $\eta\lambda_{\max}(P^{1/2}H_tP^{1/2})$ never moves more than 5% from its start); `edge of stability` (its median over the last fifth of training is at least 1.9, reached by rising more than 5% above its start or back from its minimum); `catapult` (the loss rises, then ends below its value before the rise, and the sharpness falls more than 5% below its start); `progressive sharpening` (it ends at 1.25× its start or more); `monotonic`. Runs from before 2026-11-17 used only the loss: `catapult` for any rise and recovery.
- **`loss_final`**: `loss` at the last step.
- **`loss_min`**: the minimum of `loss` over training.
- **`loss_exponent`**: $\beta$ in $\text{loss}\approx Ct^\beta$, fit over the longest log-log window of at least 5 steps with $R^2\ge0.98$; NaN if no window qualifies.
- **`loss_exponent_r2`**: the $R^2$ of that fit.
- **`loss_fit_lo`**: the first step of the fit window, counting from 1 (W&B step + 1).
- **`loss_fit_hi`**: the last step of the fit window, counting from 1.
- **`sharpness_ratio_max`**: the maximum of `geometry/sharpness_ratio` over training.
- **`eos_first_step`**: the first step with `sharpness_ratio` ≥ 1, or −1 if the run never reaches EOS.
- **`eos_fraction`**: the fraction of steps with `sharpness_ratio` ≥ 1.
- **`infeasible`**: on sweep runs tagged `infeasible` only, the `limits:` check the cell failed. These runs have no other metrics.
- **`target_strengthX`**: $u_X^\top G_n^{\ast}u_X/\mathrm{Tr}G_n^{\ast}$, the denominator of `subspace/{nfm,agop}_strength_ratioX`. Constant over a run, and sums to 1 over X.
- **`final_<metric>`**: the last-step value of `subspace/{nfm,agop}_{mean_alignment,subspace_dist_sq}` and `agop/{agop_cosine,mean_align_true,nuclear_ratio,intrinsic_dim_ratio,stable_rank_ratio}`.

### Aggregate run

`scripts/aggregate.py` logs a separate run, `<sweep name>_scaling` with job type `aggregate`, that fits $y\approx C\cdot\texttt{width}^\beta$ per parameterization. Each $y$ is first reduced over the learning-rate grid (min, or max for `final_nuclear_ratio`), with diverged runs dropped.

- **`scaling/exponents`**: a table of every fit: $\beta$, $R^2$ and the width range it covers.
- **`scaling/<y>_vs_model.width`**: the log-log plot of each fit, where $y$ is `loss_min`, `final_nfm_subspace_dist_sq` or `final_nuclear_ratio`.
- **`beta__<y>__<parameterization>`**: each fitted $\beta$ as a summary scalar.

## Dashboard

`scripts/dashboard.py` turns finished W&B sweeps into interactive pages and videos, as `configs/dashboard.yaml` specifies. It runs locally and only reads runs: it never starts a sweep, an agent or any training. The one thing it can write to W&B is `--upload`.

```bash
python scripts/dashboard.py                      # pull the runs (cached), build the pages and videos
python scripts/dashboard.py --no-videos          # pages only
python scripts/dashboard.py --spec sample_complexity_dashboard.yaml   # the (d, n) dashboard
python scripts/dashboard.py --spec stability_dashboard.yaml           # the regime dashboard
python scripts/dashboard.py --list [TEXT]        # the project's sweeps and groups, filtered by TEXT
python scripts/dashboard.py --project ENT/PROJ   # read another project
python scripts/dashboard.py --refresh            # re-download every run
python scripts/dashboard.py --upload             # also log the pages and videos to one W&B run, sweep-dashboard
open output/dashboard/dashboard.html             # view (macOS)
```

- **Project.** `--project`, else the spec's `wandb:` block, else `wandb.entity` and `wandb.project` in `configs/base.yaml`.
- **Runs.** Each section and video names a `sweep` (by name or id), a `group`, or both. A `group` reads every sweep with runs in that W&B group and skips the group's runs that belong to no sweep, such as runs from before the sweeps. When several sweeps match, the one with the newest run is used and the others are printed; `sweeps: all` combines them, keeping the newest run of each point. `--list` shows what there is to choose from.
- **Sections.** A section's control bar is the run set for all of its panels: one axis colors the curves, and each other axis is filtered to one value or to all of them. Panels plot one metric per run against the step, under a Markdown description that can contain LaTeX. Metrics are named as in [W&B metrics](#wb-metrics), and `aliases` maps a name, or the stem of an indexed family, to the one older runs logged. A panel group with `preamble: true` opens with a list of its panels, each with its title, metric and that metric's description copied word for word from [W&B metrics](#wb-metrics) at build time; a metric that section doesn't describe is left out, with a warning.
- **Videos** are grids with one row per metric and one column per value of a sweep axis, with one frame per value of another axis (ascending when numeric). `fixed` must pin every remaining axis. A video's `section` says where it is shown: `<section id>/<group id>` (e.g. `width-sweep/generalization`) puts it under that panel group, and `<section id>` at the end of the section. A video with only `section` reads that section's runs; without `section`, a video goes at the end of the section that reads the same runs. A panel group's `id` identifies it, and its `title` is only the label. Each frame shows the current curve, colored by its `regime`, over faint curves for the earlier frames.
- **Best runs.** A spec with `best_runs:` ends the page with a table of each section's best run for one `metric`, among the runs that pass `filters` and did not diverge, and how many of them reach `threshold`; `better` says whether below or above the threshold is good. The metric, threshold, side and filters can be changed in the page. `columns` defaults to $n$, $m$, parameterization, $\alpha^{\ast}$, target, $\eta\lambda_0$, $\eta$, $\lambda_0$, regime, the NFM and AGOP distances, and the train and validation losses.
- **Learning rate.** Shown as $\eta\lambda_0$ with $\lambda_0=\lambda_{\max}(P^{1/2}H_0P^{1/2})$: an axis's `scale` multiplies what is shown (with `lr_mode: relative`, `optim.lr` is $\eta\lambda_0/2$, so `scale: 2`), while filters and `fixed` keep the sweep's values. Each section opens with $\eta_{\max}$, the smallest learning rate of an lr scan (the runs that differ only in lr) whose run diverged, and with `regime_map: true` the `regime` of every run, one row per lr scan and one column per learning rate. The dashboard computes `regime` itself, from `loss` and `geometry/hessian_max_eigval`; hovers and video cells show each run's $\eta$. The panels `geometry/lr_times_hessian_max_eigval` ($\eta\lambda_{\max}(P^{1/2}H_tP^{1/2})$) and `geometry/lr_times_ntk_max_eigval_x2` ($\eta\lambda_{\max}(\frac2nJPJ^\top)$) are computed by the dashboard from the logged eigenvalues, and a panel's `hline` draws a dashed line: at 2, the edge of stability and the catapult threshold. In runs from before 2026-11-17 the sharpness of the NTK, $\mu$P and spectral parameterizations is $H$'s, not $P^{1/2}HP^{1/2}$'s, so neither holds for them.
- **Sample complexity.** `best_runs.sample_complexity` lists metrics, and for each adds the grid of the best run's last value at every $(d, n)$, the estimate $n^{\ast}(d)$ (the smallest $n$ that reaches the threshold, interpolated in $\log n$ around the crossing) and the least-squares fit $n^{\ast}\approx C d^{\beta}$. `configs/sample_complexity_dashboard.yaml` does this for `sample_complexity_sweep.yaml`.
- **Comments.** Every panel, panel group, video and section has a "+ comment" box that takes Markdown with `$...$` LaTeX. Comments are kept in the browser (localStorage), shared by the combined and section pages. **Export comments** turns them into one Markdown file, to download or copy. It covers only what you commented on: each section's current run set, and each commented panel's title, description and a PNG of the plot as shown, followed by your comment; a commented video adds its current frame. The images are inlined as `data:` URIs, which VS Code, Obsidian and Typora render; GitHub does not.
- **Checks.** The build stops before rendering anything if the spec does not fit its sweeps: an axis, filter value or `fixed` value that is not on the sweep, an unpinned video axis, or a repeated section id or video name. The message lists the valid values.
- **Output** goes to `output/<spec name>/`, so `output/dashboard/` for `dashboard.yaml`: `dashboard.html` (every section), `dashboard_<section>.html` (one section each) and `videos/*.mp4`. Every page is self-contained, with its data, libraries and videos inlined, so each opens directly in a browser and can be copied on its own. `--upload` logs each section page as a `wandb.Html` and each video as a `wandb.Video`.
- **Resolution.** A page keeps, for each curve, its first and last steps, the minimum and maximum of each of 64 step ranges, and the edges of any stretch where it is not finite, each at its own step. So the extremes, such as catapult peaks, are exact and in the right place, and a diverged run's line stops where its values do. The videos use every step.
- **Cache.** Runs are cached in `output/dashboard/cache/`, shared by every spec. A run is fetched again when its state has changed or is not final, or when an edited alias makes a metric resolve to a different W&B key.

## Repository structure

```
├── configs/
│   └── experiment.json
├── data/
│   ├── original/
│   └── processed/
├── figures/
├── notebooks/
├── output/
├── scripts/
│   ├── run.sh
│   └── submit_slurm.sh
└── src/
    ├── executor.py
    ├── experiment.py
    ├── experiment.jl
    └── utils.py
```

- `configs/` — JSON files specifying experiment parameters
- `data/` — Raw data (`original/`) and their polished/organized versions (`processed/`)
- `figures/` — Generated figures
- `notebooks/` — Jupyter notebooks for analysis and visualization
- `output/` — Experiment results (JSON files)
- `scripts/` — Shell scripts for running experiments locally or on SLURM
- `src/` — Source code:
  - `executor.py` — Reads config, selects parameters, and runs the experiment script
  - `experiment.py` / `experiment.jl` — Main experiment logic (Python/Julia)
  - `utils.py` — Plotting utilities for LaTeX-compatible figures

## Running experiments

### Configuration

Experiments are configured via JSON files in `configs/`. Each config file has three sections:
- **Experiment parameters** (top-level): Fixed values (e.g., `"iterations": 10`) or arrays for variables (e.g., `"N": [10, 20]`) that are the main parameters passed to the Python/Julia script
- **Executor settings** (`executor`): Values that specify the name of the Python/Julia script to run, the output directory, and the logging directory
- **SLURM settings**: Resource requirements for execution on compute clusters (see `_comments` in the `slurm` section for parameter descriptions) --- these are simply ignored if the experiment is executed locally.

### How it works

The executor creates a grid of all parameter combinations. Array values in the config
(e.g., `"N": [10, 20]`, `"prob": [0.1, 0.5]`) are combined into 4 experiments (2×2).
Each combination runs as a separate experiment, either sequentially (local) or in
parallel (SLURM array job).

### Local execution

To run all parameter combinations locally:

```bash
./scripts/run.sh -n experiment
```

By default, this runs `configs/experiment.json` using Python.

**Options:**
- `-n, --name NAME` — Experiment name (required). It tells the executor to look for the config `configs/NAME.json` and the python/julia script uses that name as a prefix for output files.
- `-l, --lang LANG` — Language: `python` or `julia` (default: `python`)
- `-h, --help` — Show help message

**Examples:**
```bash
# Use Julia instead of Python
./scripts/run.sh -n experiment -l julia

# Use a different experiment
./scripts/run.sh -n my_other_experiment

# Combine options
./scripts/run.sh -n my_other_experiment -l julia
```

### SLURM execution

To submit experiments as a SLURM array job:

1. Configure SLURM settings in your config file (e.g., `configs/experiment.json`)
2. Submit the job:

```bash
./scripts/submit_slurm.sh
```

**Options** are the same as `run.sh`, plus:
- `-d, --dry-run` — Preview the sbatch command without executing

**Examples:**
```bash
# Preview what would be submitted
./scripts/submit_slurm.sh -n experiment --dry-run
# 💡 This is particularly useful if you do not have permission to execute bash scripts on the login node of your SLURM cluster. Simply run this command locally and copy-paste the resulting sbatch command.

# Submit Julia experiment
./scripts/submit_slurm.sh -n experiment -l julia

# Submit a different experiment
./scripts/submit_slurm.sh -n my_other_experiment
```

Monitor jobs with `squeue -u $USER` and check logs in the `slurm.log_dir` specified in your config (default: `output/slurm_logs`).

### Output

Results are saved to the `output_dir` specified in the config (default: `output/`). Executor logs are saved to `log_dir` (default: `output/logs`). Output filenames are auto-generated from variable parameters:

```
{exp_name}__{param1}={value1}__{param2}={value2}.json
```

For example: `test__N=10__prob=0.5.json`

## Contact & attribution

If you use this code in your research, please cite:

```bibtex
<!-- Insert your paper's BibTeX here -->
```
---