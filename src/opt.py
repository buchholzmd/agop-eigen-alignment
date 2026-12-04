import sys
import jax
import time

import jax.numpy as jnp
import jax.random as jr

from flax import struct

from functools import partial
from typing import Any, Callable

import ipywidgets as widgets

from tqdm import tqdm
from IPython.display import display, clear_output, HTML

class TrainState(struct.PyTreeNode):
  """Simple train state for custom optimizers.

  Args:
    step: Counter starts at 0 and is incremented by every call to
      ``.apply_gradients()``.
    apply_fn: Usually set to ``model.apply()``. Kept in this dataclass for
      convenience to have a shorter params list for the ``train_step()`` function
      in your training loop.
    params: The parameters to be updated and used by ``apply_fn``.
    opt_step: Optimizer step.
    parameterization: The parameterization scheme to use for gradient updates. 
      Can be one of "standard", "ntk", "mup", or "spectral".
  """
  step: int
  apply_fn: Callable = struct.field(pytree_node=False)
  params: Any
  update_fn: Callable = struct.field(pytree_node=False)
  parameterization: str = struct.field(pytree_node=False, default="standard")


  def apply_gradients(self, *, grads, **kwargs):
      """
      Applies externally-computed gradients using user-provided update_fn.

      update_fn must have signature:
      new_params = update_fn(params, grads, **kwargs)
      """
      new_params = self.update_fn(
          self.params, 
          grads,
          parameterization=self.parameterization,
          **kwargs
    )

      return self.replace(
          step=self.step + 1,
          params=new_params,
      )
  
  @classmethod
  def create(cls, *, apply_fn, params, update_fn, parameterization="standard"):
      return cls(
          step=0,
          apply_fn=apply_fn,
          params=params,
          update_fn=update_fn,
          parameterization=parameterization
      )

def train(state, loss_fn, X, y, lr, steps, metrics_config, keep_traj=True):
    """keep_traj=False keeps no parameters per step: a full copy each step is 2 GB per
    1000 steps at d=128, m=4096, and run_one never reads it."""
    metrics = {}
    traj = []

    pbar = TrainingBar(steps)

    for t in pbar:
        if keep_traj:
            traj.append(state.params)
        prev_state = state # save state for computing metrics before update

        t0 = time.perf_counter()
        state, metric_dict = train_step(state, loss_fn, (X, y), lr)
        loss_val = metric_dict['loss']
        metrics.setdefault('loss', []).append(loss_val)
        t_update = time.perf_counter() - t0

        step_metrics = compute_metrics(
            state=prev_state, 
            metrics_config=metrics_config,
            activations=metric_dict['activations']
        )

        for name, result in step_metrics.items():
            for k, v in result.items():
                metrics.setdefault(name, {}).setdefault(k, []).append(v)

        pbar.update(
            tqdm_info={"loss": float(loss_val), "update": f"{t_update:.3f}s"},
            aux_metrics={k: f"{v['time']:.3f}s" for k, v in step_metrics.items()}
        )
        if not jnp.isfinite(loss_val):      # diverged: every later step is NaN too
            break

    if keep_traj:
        traj.append(state.params)

    # trailing evaluation at theta_steps
    loss, acts = jax.jit(batch_loss(state.apply_fn, loss_fn, (X, y)))(state.params)
    metrics.setdefault('loss', []).append(loss)

    final_metrics = compute_metrics(state=state, metrics_config=metrics_config,
                                    activations=acts)
    for name, result in final_metrics.items():
        for k, v in result.items():
            metrics.setdefault(name, {}).setdefault(k, []).append(v)

    return state, traj, metrics

def lr_multipliers(params, parameterization="standard"):
    """The diagonal of P in gd_update's step theta <- theta - lr * P grad L, as a pytree
    like params: each block's learning-rate factor. Read off one gd_update from zero
    with unit gradients, so it cannot drift from gd_update. P = 1 for standard.

    GD with P is plain GD on phi = P^-1/2 theta, so its stability limit is
    lr < 2 / lambda_max(P^1/2 H P^1/2), not 2 / lambda_max(H).
    """
    zeros = jax.tree.map(jnp.zeros_like, params)
    ones = jax.tree.map(jnp.ones_like, params)
    return jax.tree.map(jnp.negative, gd_update(zeros, ones, 1.0, parameterization))

def gd_update(params, grads, lr, parameterization="standard"):
    new_params = []
    L = len(params)

    for layer_idx, (p, g) in enumerate(zip(params, grads)):
        W, gW = p["weights"], g["weights"]

        fan_out, fan_in = W.shape

        if parameterization == "standard":
            lr_w, lr_b = 1.0, 1.0

        elif parameterization == "ntk":
            lr_w, lr_b = 1.0 / fan_in, 1.0

        elif parameterization == "mup":
            if layer_idx == 0:
                # input layer: d -> m
                lr_w = float(fan_out)
            elif layer_idx == L - 1:
                # output layer: m -> 1
                lr_w = 1.0 / fan_in
            else:
                # hidden layer: m -> m
                lr_w = 1.0
            lr_b = float(fan_out)

        elif parameterization == "spectral":
            lr_w = fan_out / fan_in
            lr_b = 1.0

        else:
            raise ValueError(
                f"Unknown parameterization: {parameterization}"
            )
        
        new_layer = {"weights": W - lr * lr_w * gW}
        if "bias" in p:
            new_layer["bias"] = p["bias"] - lr * lr_b * g["bias"]
        new_params.append(new_layer)

    return new_params

def batch_loss(apply_fn, loss_fn, batch):
    inputs, targets = batch

    def compute_loss(params):
        outputs, acts = jax.vmap(
            lambda x: apply_fn(params, x, return_activations=True)
        )(inputs)
        loss = loss_fn(outputs, targets).mean()
        return loss, acts  # acts as aux
    return compute_loss

@partial(jax.jit, static_argnums=(1,))
def train_step(state, loss_fn, batch, lr):
    (loss, acts), grads = jax.value_and_grad(
        batch_loss(state.apply_fn, loss_fn, batch),
        has_aux=True
    )(state.params)

    state = state.apply_gradients(grads=grads, lr=lr)
    return state, {'loss': loss, 'activations': acts}

class TrainingBar:
    def __init__(self, steps):
        self.tqdm_bar = tqdm(range(steps))
        display(HTML("""<style>
            .dark-output { background: #1e1e1e !important; }
            .dark-output .widget-box { background: #1e1e1e !important; }
            .dark-output .jp-OutputArea-output { background: #1e1e1e !important; }
        </style>"""))
        self.html_widget = widgets.HTML(value=self._render({}))
        box = widgets.Box([self.html_widget], layout=widgets.Layout(
            background='#1e1e1e',
            padding='8px',
            width='100%',
        ))
        box.add_class('dark-output')
        display(box)

    def __iter__(self):
        return iter(self.tqdm_bar)

    def _render(self, info: dict):
        rows = "".join(f"<tr><td style='color:#d4d4d4; font-family:monospace; padding:2px 12px 2px 4px'>{k}</td><td style='color:#d4d4d4; font-family:monospace; padding:2px 4px'>{v}</td></tr>" for k, v in info.items())
        return f"<table style='background:#1e1e1e; width:100%; border-collapse:collapse'>{rows}</table>"

    def update(self, tqdm_info: dict, aux_metrics: dict):
        self.tqdm_bar.set_postfix(tqdm_info)
        self.html_widget.value = self._render(aux_metrics)

def compute_metrics(*, state, metrics_config, **kwargs):
    metrics = {}
    results = {}

    for name, cfg in metrics_config.items():
        fn = cfg["fn"]
        args = cfg.get("args", ())

        t0 = time.perf_counter()
        out = fn(state, *args, **results, **kwargs)
        dt = time.perf_counter() - t0

        # capture output to be used by other metrics
        results[name] = out

        if isinstance(out, dict):
            metrics[name] = {**out, "time": dt}
        else:
            metrics[name] = {"value": out, "time": dt}

    return metrics
