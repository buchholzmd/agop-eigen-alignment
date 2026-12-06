import jax.nn as nnx
import jax.numpy as jnp
import jax.random as jr

from jax import vmap
from utils import RNGKey

# def relu(x):
#     return jnp.maximum(0, x)

class MLP:
    def __init__(self, sizes, params=None, activation=nnx.relu, parameterization='standard', bias=True, rng=RNGKey(33)):
        self.rng = rng
        self.bias = bias
        self.parameterization = parameterization
        self.activation = activation

        if params is None:
            self._init_params(sizes)
        else:
            self.params = params

    def _init_params(self, sizes):
        self.params = []
        keys = jr.split(self.rng.next(), len(sizes)-1)

        L = len(sizes) - 1

        for layer_idx, (k, (fan_in, fan_out)) in enumerate(
            zip(keys, zip(sizes[:-1], sizes[1:]))
        ):

            w_key, b_key = jr.split(k)

            if self.parameterization == "standard":
                sigma_w = 1.0 / jnp.sqrt(fan_in)

            elif self.parameterization == "ntk":
                sigma_w = 1.0 / jnp.sqrt(fan_in)

            elif self.parameterization == "mup":
                if layer_idx == 0:
                    # input layer: d -> m
                    sigma_w = 1.0 / jnp.sqrt(fan_in)
                elif layer_idx == L - 1:
                    # output layer: m -> 1
                    sigma_w = 1.0 / fan_in
                else:
                    # hidden layer: m -> m
                    sigma_w = 1.0 / jnp.sqrt(fan_in)

            elif self.parameterization == "spectral":
                sigma_w = (
                    1.0 / jnp.sqrt(fan_in)
                    * jnp.minimum(
                        1.0,
                        jnp.sqrt(fan_out / fan_in),
                    )
                )

            else:
                raise ValueError(
                    f"Unknown parameterization: {self.parameterization}"
                )

            W = jr.normal(w_key, (fan_out, fan_in)) * sigma_w
            # Without biases a layer has no "bias" entry at all, so neither training nor the
            # Hessian and NTK metrics see one.
            layer = {"weights": W}
            if self.bias:
                layer["bias"] = jnp.zeros((fan_out,))
            self.params.append(layer)

        return self.params

    def _set_params(self, params):
        self.params = params

    def apply_fn(self, params, x, init_layer=0, return_activations=False):
        activations = [x]
        
        for i, layer in enumerate(params[init_layer:-1], init_layer):
            w, b = layer["weights"], layer.get("bias", 0.0)
            x = self.activation(x @ w.T + b)
            
            if return_activations:
                activations.append(x)
 
        w, b = params[-1]["weights"], params[-1].get("bias", 0.0)
        
        if return_activations:
            return (x @ w.T + b).squeeze(-1), tuple(activations)
        return (x @ w.T + b).squeeze(-1)

    def predict(self, X):
        return vmap(self.apply_fn, in_axes=(None, 0))(self.params, X)