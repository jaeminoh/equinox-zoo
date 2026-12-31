"""
Helpers shared by the tests: comparing arrays, and carrying the weights of a
PyTorch reference over to its Equinox port. Importing them does not need PyTorch.
"""

import re

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def t2j(x):
    return jnp.asarray(x.detach().numpy(), dtype=jnp.float64)


def assert_close(got, expected, tol=1e-10):
    """`expected` is a torch tensor or an array."""
    got = np.asarray(got)
    if hasattr(expected, "detach"):
        expected = expected.detach().numpy()
    assert got.shape == expected.shape
    scale = max(1.0, np.abs(expected).max())
    assert np.abs(got - expected).max() <= tol * scale


def linears(model):
    def is_linear(x):
        return isinstance(x, eqx.nn.Linear)

    return [x for x in jax.tree.leaves(model, is_leaf=is_linear) if is_linear(x)]


def torch_name(path, renames):
    """The torch name of the JAX parameter at `path`: `.blocks[0].attn.weight`
    is `blocks.0.attn.weight`, but for the `(pattern, replacement)` pairs of
    `renames`, which are substituted in turn."""
    name = ".".join(
        k.name if isinstance(k, jax.tree_util.GetAttrKey) else str(k.idx) for k in path
    )
    for pattern, replacement in renames:
        name = re.sub(pattern, replacement, name)
    return name


def param_names(jax_model, renames):
    params = eqx.filter(jax_model, eqx.is_inexact_array)
    paths = jax.tree_util.tree_flatten_with_path(params)[0]
    return [torch_name(path, renames) for path, _ in paths]


def from_torch(jax_model, torch_module, renames, *, grad=False):
    """`jax_model` with every parameter (or, with `grad`, its gradient) taken
    from the torch parameter of the same name."""
    params, static = eqx.partition(jax_model, eqx.is_inexact_array)
    torch_params = dict(torch_module.named_parameters())

    def take(path, leaf):
        p = torch_params[torch_name(path, renames)]
        assert tuple(p.shape) == leaf.shape
        return t2j(p.grad if grad else p)

    return eqx.combine(jax.tree_util.tree_map_with_path(take, params), static)


def perturb_(torch_module):
    """Move every parameter off its structured init (zero biases, unit norms,
    equal temperatures), so that a mis-copied one cannot go unnoticed."""
    import torch

    with torch.no_grad():
        for name, p in torch_module.named_parameters():
            noise = 0.1 * torch.randn_like(p)
            p.add_(noise.abs() if "temp" in name else noise)
