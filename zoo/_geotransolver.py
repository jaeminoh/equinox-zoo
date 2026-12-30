"""
JAX/Equinox port of GeoTransolver, the geometry-aware physics-attention
transformer of NVIDIA PhysicsNeMo.

GeoTransolver is the model of "GeoTransolver: Learning Physics on Irregular
Domains Using Multi-scale Geometry Aware Physics Attention Transformer"
(https://arxiv.org/abs/2512.20399); the reference is
`physicsnemo.models.geotransolver` with the GALE layers of
`physicsnemo.nn.module.gale`, https://github.com/NVIDIA/physicsnemo at commit
867625f. It is a Transolver whose slice attention is GALE (Geometry-Aware Latent
Embeddings): in every block, the slice tokens attend among themselves and, in
parallel, cross-attend to a context that is computed once per forward pass, and
the two results are blended. The context is itself a set of slice tokens,
concatenated along the feature axis, from

- the geometry point cloud (`geometry_dim`),
- a global embedding such as the inflow conditions (`global_dim`), and
- with `include_local_features`, ball queries between the geometry and the
  input points at several radii, which also give every input point a local
  feature vector that is appended to its hidden state.

Ported is the model the reference trains by default: the irregular-mesh `GALE`
attention with either `state_mixing_mode`, single or multiple input streams, and
the ball-query local features. Not ported are the alternative backends and
training aids: `use_te` (Transformer Engine), `plus` (the Transolver++ Gumbel
slicing), `structured_shape` (Conv2d/Conv3d slicing on grids), `attention_type`
`"GALE_FA"` / `"GALE_FPP"` (FLARE), `concrete_dropout`, activation checkpointing,
the domain-parallel `ShardTensor` paths, `time_input` (not implemented by the
reference either), the `return_embedding_states` / `return_point_features`
flags and `forward_with_geometry_features` (call `model.context_builder` for the
context), and the activations other than GELU, ReLU and SiLU.

The ball query is the one difference in the forward pass. It follows the
reference's torch backend: a brute-force search for the `max_points` nearest
points within the radius, nearest first and zero-padded. The reference itself
runs its Warp backend on 3D points (Warp is one of its requirements), which
keeps the first `max_points` points of the ball that its hash grid yields,
whichever they are. So with `include_local_features`, this model agrees with
the reference only under the torch backend, and the same weights give other
outputs under the other selection. Mind also that a ball holding
`max_points` points or more gives its nearest `max_points` here, whatever the
radius. The search runs once per direction for all radii, in batches of
queries, and works in any coordinate dimension (the reference's `BQWarp`
insists on 3); it is quadratic in the number of points. For point clouds that
do not change from one call to the next, `GeoTransolver.search_neighbors` runs
it once, and the model takes its result as `neighbors` instead of searching.

The slicing temperature of every layer is clamped to [0.5, 5] and starts at 0.5,
on the lower bound. Whether it then trains depends on the gradient that the
clamp passes on its bounds: 1 in PyTorch up to 2.13, 0 since 2.14, where the
reference's temperatures therefore get no gradient and stay at 0.5. This port
passes 1, so a temperature can train upwards from its start; one that a step
takes below 0.5 gets no gradient from then on, as in the reference on PyTorch
up to 2.13.

Arrays carry an explicit leading batch axis `(B, N, C)`, as in the other models
of the zoo and the PyTorch reference in `test/_geotransolver_test.py`.
"""

import functools
from collections.abc import Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, Int, Key

from ._transolver_3 import _ACTIVATION

# The clamp of the slicing temperature.
_TEMPERATURE_RANGE = (0.5, 5.0)
# Added to the slice mass before normalizing the tokens, as in the reference.
_SLICE_EPS = 1e-2
# Queries searched at once by the ball query; bounds its memory at
# O(batch * num_points) per point cloud.
_QUERY_BATCH_SIZE = 256

_gelu = functools.partial(jax.nn.gelu, approximate=False)


def _apply(layer, x):
    """Apply a per-vector layer (`Linear`, `LayerNorm`, ...) over every leading axis."""
    for _ in range(x.ndim - 1):
        layer = jax.vmap(layer)
    return layer(x)


def _clamp(x, lo, hi):
    """Clamp with gradient 1 on the closed interval `[lo, hi]` and 0 outside:
    `torch.clamp` up to PyTorch 2.13. On the two bounds themselves, `jnp.clip`
    passes half the gradient and PyTorch >= 2.14 none."""
    inside = (x >= lo) & (x <= hi)
    return jnp.where(inside, x, jax.lax.stop_gradient(jnp.clip(x, lo, hi)))


def _attend(q, k, v):
    """Scaled dot-product attention over the second-to-last axis."""
    logits = jnp.einsum("...qd,...kd->...qk", q, k) / q.shape[-1] ** 0.5
    return jax.nn.softmax(logits, axis=-1) @ v


def _as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


class Mlp(eqx.Module):
    """Linear layers with an activation between them."""

    layers: list
    act: str = eqx.field(static=True)

    def __init__(self, dims: Sequence[int], act: str = "gelu", *, key: Key):
        """
        **Args:**
        - `dims`: The widths, input and output included.
        - `act`: Activation between the layers: `"gelu"`, `"relu"` or `"silu"`.
        """
        if act not in _ACTIVATION:
            raise NotImplementedError(f"Activation {act} not implemented")
        self.act = act
        keys = jr.split(key, len(dims) - 1)
        self.layers = [
            eqx.nn.Linear(d_in, d_out, key=k)
            for d_in, d_out, k in zip(dims[:-1], dims[1:], keys)
        ]

    def __call__(self, x: Float[Array, "... d_in"]) -> Float[Array, "... d_out"]:
        act = _ACTIVATION[self.act]
        for layer in self.layers[:-1]:
            x = act(_apply(layer, x))
        return _apply(self.layers[-1], x)


# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------
class ContextProjector(eqx.Module):
    """
    Pool a set of points into slice tokens: half of a physics-attention layer,
    which slices but never deslices. Its tokens are the context that every
    `GALE` layer cross-attends to.
    """

    in_project_x: eqx.nn.Linear
    in_project_fx: eqx.nn.Linear
    in_project_slice: eqx.nn.Linear
    temperature: Array

    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    num_slices: int = eqx.field(static=True)

    def __init__(
        self,
        d_in: int,
        num_heads: int = 8,
        head_dim: int = 64,
        num_slices: int = 64,
        *,
        key: Key,
    ):
        """
        **Args:**
        - `d_in`: Feature dimension of the points.
        - `num_heads`: Number of heads.
        - `head_dim`: Per-head width of the slice tokens.
        - `num_slices`: Number of slices `S` per head.
        """
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_slices = num_slices

        keys = jr.split(key, 3)
        inner_dim = num_heads * head_dim
        self.in_project_x = eqx.nn.Linear(d_in, inner_dim, key=keys[0])
        self.in_project_fx = eqx.nn.Linear(d_in, inner_dim, key=keys[1])
        self.in_project_slice = eqx.nn.Linear(head_dim, num_slices, key=keys[2])
        self.temperature = jnp.ones((1, 1, num_heads, 1)) * 0.5

    def _heads(self, linear, x):
        """Project `(B, N, C)` points to per-head features `(B, N, H, D)`."""
        return _apply(linear, x).reshape(*x.shape[:2], self.num_heads, self.head_dim)

    def slice(
        self, x: Float[Array, "B N C"]
    ) -> tuple[
        Float[Array, "B N {self.num_heads} {self.num_slices}"],
        Float[Array, "B {self.num_heads} {self.num_slices} {self.head_dim}"],
    ]:
        """
        **Returns:**
        The soft assignment of every point to the slices of each head, and the
        per-head point features pooled into one token per slice. The
        temperature of the assignment is clamped to [0.5, 5].
        """
        logits = _apply(self.in_project_slice, self._heads(self.in_project_x, x))
        temperature = _clamp(self.temperature, *_TEMPERATURE_RANGE)
        weights = jax.nn.softmax(logits / temperature.astype(logits.dtype), axis=-1)
        # Normalize before pooling, as the reference does: the pooled sum can
        # overflow in reduced precision.
        normed = weights / (weights.sum(axis=1) + _SLICE_EPS)[:, None]
        fx_mid = self._heads(self.in_project_fx, x)
        return weights, jnp.einsum("bnhs,bnhd->bhsd", normed, fx_mid)

    def __call__(
        self, x: Float[Array, "B N C"]
    ) -> Float[Array, "B {self.num_heads} {self.num_slices} {self.head_dim}"]:
        return self.slice(x)[1]


class GALE(ContextProjector):
    """
    Geometry-Aware Latent Embeddings attention: slice the points into tokens,
    attend among the tokens and, given a context, from the tokens to the
    context, blend the two, and deslice back to the points.
    """

    qkv_project: eqx.nn.Linear
    out_linear: eqx.nn.Linear
    cross_q: eqx.nn.Linear | None
    cross_k: eqx.nn.Linear | None
    cross_v: eqx.nn.Linear | None
    state_mixing: Array | None
    concat_project: eqx.nn.Linear | None
    out_dropout: eqx.nn.Dropout

    def __init__(
        self,
        d_in: int,
        num_heads: int = 8,
        head_dim: int = 64,
        num_slices: int = 64,
        context_dim: int = 0,
        dropout: float = 0.0,
        state_mixing_mode: str = "weighted",
        *,
        key: Key,
    ):
        """
        **Args:**
        - `d_in`: Input (and output) feature dimension.
        - `num_heads`: Number of heads.
        - `head_dim`: Per-head width of the slice tokens.
        - `num_slices`: Number of slices `S` per head.
        - `context_dim`: Feature dimension of the context; 0 for a layer that
          only self-attends (the reference then still carries unused
          cross-attention parameters, which are left out here).
        - `dropout`: Dropout probability, on the output.
        - `state_mixing_mode`: How the self- and cross-attention results are
          blended: `"weighted"`, a convex combination with one learnable
          sigmoid-gated weight, or `"concat_project"`, a `Linear` + GELU of
          their concatenation.
        """
        if state_mixing_mode not in ("weighted", "concat_project"):
            raise ValueError(
                f"Invalid state_mixing_mode: {state_mixing_mode!r}. "
                "Expected 'weighted' or 'concat_project'."
            )
        keys = jr.split(key, 8)
        super().__init__(d_in, num_heads, head_dim, num_slices, key=keys[0])
        # The slice projection starts orthogonal, for diverse slices.
        self.in_project_slice = eqx.tree_at(
            lambda lin: lin.weight,
            self.in_project_slice,
            jax.nn.initializers.orthogonal()(
                keys[1], (num_slices, head_dim), self.in_project_slice.weight.dtype
            ),
        )
        self.qkv_project = eqx.nn.Linear(
            head_dim, 3 * head_dim, use_bias=False, key=keys[2]
        )
        self.out_linear = eqx.nn.Linear(num_heads * head_dim, d_in, key=keys[3])
        self.out_dropout = eqx.nn.Dropout(p=dropout)

        self.cross_q = self.cross_k = self.cross_v = None
        self.state_mixing = self.concat_project = None
        if context_dim > 0:
            self.cross_q = eqx.nn.Linear(head_dim, head_dim, key=keys[4])
            self.cross_k = eqx.nn.Linear(context_dim, head_dim, key=keys[5])
            self.cross_v = eqx.nn.Linear(context_dim, head_dim, key=keys[6])
            if state_mixing_mode == "weighted":
                # sigmoid(0) = 0.5: the two attentions start balanced.
                self.state_mixing = jnp.zeros(())
            else:
                self.concat_project = eqx.nn.Linear(2 * head_dim, head_dim, key=keys[7])

    def self_attend(self, tokens: Float[Array, "B H S D"]) -> Float[Array, "B H S D"]:
        """Dot-product attention among the slice tokens of each head."""
        q, k, v = jnp.split(_apply(self.qkv_project, tokens), 3, axis=-1)
        return _attend(q, k, v)

    def cross_attend(
        self,
        tokens: Float[Array, "B H S D"],
        context: Float[Array, "B H S_c context_dim"],
    ) -> Float[Array, "B H S D"]:
        """Dot-product attention from the slice tokens to the context."""
        if self.cross_q is None:
            raise ValueError("Received a context, but the layer has context_dim=0")
        return _attend(
            _apply(self.cross_q, tokens),
            _apply(self.cross_k, context),
            _apply(self.cross_v, context),
        )

    def mix(
        self,
        self_tokens: Float[Array, "B H S D"],
        cross_tokens: Float[Array, "B H S D"],
    ) -> Float[Array, "B H S D"]:
        """Blend the self- and cross-attention results."""
        if self.concat_project is not None:
            both = jnp.concatenate((self_tokens, cross_tokens), axis=-1)
            return _gelu(_apply(self.concat_project, both))
        w = jax.nn.sigmoid(self.state_mixing)
        return w * self_tokens + (1 - w) * cross_tokens

    def deslice(
        self,
        tokens: Float[Array, "B H S D"],
        weights: Float[Array, "B N H S"],
        *,
        key: Key,
        inference: bool = False,
    ) -> Float[Array, "B N C"]:
        """Broadcast the tokens back to the points and project out."""
        out = jnp.einsum("bnhs,bhsd->bnhd", weights, tokens)
        out = _apply(self.out_linear, out.reshape(*out.shape[:2], -1))
        return self.out_dropout(out, key=key, inference=inference)

    def __call__(
        self,
        x: Float[Array, "B N C"],
        context: Float[Array, "B H S_c context_dim"] | None = None,
        *,
        key: Key,
        inference: bool = False,
    ) -> Float[Array, "B N C"]:
        """
        **Args:**
        - `x`: Point features.
        - `context`: Context tokens per head, or `None` to only self-attend.
        - `key`: Random key for dropout.
        - `inference`: Whether to disable dropout.
        """
        weights, tokens = self.slice(x)
        out = self.self_attend(tokens)
        if context is not None:
            # The queries are the slice tokens themselves, not the self-attended ones.
            out = self.mix(out, self.cross_attend(tokens, context))
        return self.deslice(out, weights, key=key, inference=inference)


class GALEBlock(eqx.Module):
    """Pre-norm encoder block: a GALE attention residual, then a pointwise MLP
    residual."""

    ln_1: eqx.nn.LayerNorm
    attn: GALE
    ln_2: eqx.nn.LayerNorm
    mlp: Mlp

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_slices: int = 32,
        context_dim: int = 0,
        dropout: float = 0.0,
        mlp_ratio: int = 4,
        act: str = "gelu",
        state_mixing_mode: str = "weighted",
        *,
        key: Key,
    ):
        keys = jr.split(key, 2)
        self.ln_1 = eqx.nn.LayerNorm(hidden_dim)
        self.attn = GALE(
            hidden_dim,
            num_heads=num_heads,
            head_dim=hidden_dim // num_heads,
            num_slices=num_slices,
            context_dim=context_dim,
            dropout=dropout,
            state_mixing_mode=state_mixing_mode,
            key=keys[0],
        )
        self.ln_2 = eqx.nn.LayerNorm(hidden_dim)
        self.mlp = Mlp(
            (hidden_dim, hidden_dim * mlp_ratio, hidden_dim), act, key=keys[1]
        )

    def __call__(
        self,
        fx: Float[Array, "B N C"],
        context: Float[Array, "B H S_c context_dim"] | None = None,
        *,
        key: Key,
        inference: bool = False,
    ) -> Float[Array, "B N C"]:
        attn = self.attn(_apply(self.ln_1, fx), context, key=key, inference=inference)
        fx = attn + fx
        return self.mlp(_apply(self.ln_2, fx)) + fx


# ---------------------------------------------------------------------------
# Ball query
# ---------------------------------------------------------------------------
def nearest_neighbors(
    points: Float[Array, "B P d"],
    queries: Float[Array, "B Q d"],
    k: int,
    *,
    batch_size: int = _QUERY_BATCH_SIZE,
) -> Int[Array, "B Q {k}"]:
    """
    The `k` points nearest to every query, nearest first, by brute force.

    **Args:**
    - `points`: The point cloud to search in.
    - `queries`: The points to search around.
    - `k`: Number of neighbors, at most `P`.
    - `batch_size`: Number of queries searched at once, per cloud.

    **Returns:**
    The indices into `points`.
    """

    def one_query(cloud, query):
        return jax.lax.top_k(-jnp.sum((cloud - query) ** 2, axis=-1), k)[1]

    def one_cloud(cloud, cloud_queries):
        return jax.lax.map(
            functools.partial(one_query, cloud), cloud_queries, batch_size=batch_size
        )

    return jax.vmap(one_cloud)(points, queries)


def ball_query(
    points: Float[Array, "B P d"],
    queries: Float[Array, "B Q d"],
    radius: float,
    max_points: int,
    *,
    nearest: Int[Array, "B Q k"] | None = None,
    batch_size: int = _QUERY_BATCH_SIZE,
) -> tuple[Int[Array, "B Q {max_points}"], Float[Array, "B Q {max_points} d"]]:
    """
    For every query, the up to `max_points` nearest points within `radius`
    (boundary included), nearest first; the reference's torch-backend
    `radius_search(points, queries, radius, max_points, return_points=True)`.

    **Args:**
    - `points`: The point cloud to search in.
    - `queries`: The points to search around.
    - `radius`: Search radius.
    - `max_points`: Number of neighbor slots per query.
    - `nearest`: The result of `nearest_neighbors(points, queries, k)` for some
      `k >= min(max_points, P)`, to share one search among several radii or
      calls. Its shape is checked against `queries`, but nothing can tell
      whether its indices are those of `points`: out of another cloud they
      gather other points, without an error.
    - `batch_size`: Number of queries searched at once, per cloud.

    **Returns:**
    The indices of the neighbors and the neighbors themselves, both zero in the
    unused slots. The neighbors are differentiable with respect to `points`;
    which points are neighbors is not differentiated.
    """
    k = min(max_points, points.shape[1])
    if nearest is None:
        nearest = nearest_neighbors(points, queries, k, batch_size=batch_size)
    elif nearest.shape[:2] != queries.shape[:2]:
        raise ValueError(
            f"The neighbors were searched around {nearest.shape[:2]} (batch, "
            f"queries), but there are {queries.shape[:2]}: they belong to other "
            "point clouds"
        )
    elif nearest.shape[-1] < k:
        raise ValueError(
            f"The neighbors hold {nearest.shape[-1]} points per query, but the "
            f"ball query needs {k}"
        )
    index = nearest[..., :k]
    neighbors = jax.vmap(lambda cloud, i: cloud[i])(points, index)
    # The distances are measured here and not kept from the search, so that
    # they are the same with and without a search of one's own.
    offset = jax.lax.stop_gradient(neighbors - queries[:, :, None])
    inside = jnp.sqrt(jnp.sum(offset**2, axis=-1)) <= radius
    index = jnp.where(inside, index, 0)
    neighbors = jnp.where(inside[..., None], neighbors, 0)
    pad = max_points - k
    if pad:
        index = jnp.pad(index, ((0, 0), (0, 0), (0, pad)))
        neighbors = jnp.pad(neighbors, ((0, 0), (0, 0), (0, pad), (0, 0)))
    return index, neighbors


class Neighbors(NamedTuple):
    """The neighbor searches between the points of one input stream and the
    geometry, as indices, nearest first: for every position its nearest
    geometry points, and for every geometry point its nearest positions."""

    around_positions: Int[Array, "B N k"]
    around_geometry: Int[Array, "B N_geo k"]


class GeometricFeatureProcessor(eqx.Module):
    """Encode the neighborhood of every query at one radius: a ball query, an
    MLP on the flattened neighbors, and a tanh."""

    mlp: Mlp
    radius: float = eqx.field(static=True)
    neighbors_in_radius: int = eqx.field(static=True)

    def __init__(
        self,
        radius: float,
        neighbors_in_radius: int,
        feature_dim: int,
        hidden_dim: int,
        *,
        key: Key,
    ):
        """
        **Args:**
        - `radius`: Radius of the ball query.
        - `neighbors_in_radius`: Number of neighbor slots per query.
        - `feature_dim`: Coordinate dimension of the points.
        - `hidden_dim`: Output dimension.
        """
        self.radius = radius
        self.neighbors_in_radius = neighbors_in_radius
        self.mlp = Mlp(
            (
                feature_dim * neighbors_in_radius,
                hidden_dim,
                hidden_dim // 2,
                hidden_dim,
            ),
            "gelu",
            key=key,
        )

    def __call__(
        self,
        points: Float[Array, "B P d"],
        queries: Float[Array, "B Q d"],
        *,
        nearest: Int[Array, "B Q k"] | None = None,
        batch_size: int = _QUERY_BATCH_SIZE,
    ) -> Float[Array, "B Q hidden_dim"]:
        """
        **Args:**
        - `points`: The point cloud whose points are gathered.
        - `queries`: The points whose neighborhoods are encoded.
        - `nearest`, `batch_size`: As in `ball_query`.

        Note the order: the reference's `forward(query_points, key_features)`
        searches *in* its first argument *around* its second, like this.
        """
        _, neighbors = ball_query(
            points,
            queries,
            self.radius,
            self.neighbors_in_radius,
            nearest=nearest,
            batch_size=batch_size,
        )
        return jnp.tanh(self.mlp(neighbors.reshape(*neighbors.shape[:2], -1)))


class MultiScaleFeatureExtractor(eqx.Module):
    """Neighborhood features at several radii, between the points of one input
    stream and the geometry, in both directions."""

    processors: list
    tokenizers: list
    batch_size: int = eqx.field(static=True)

    def __init__(
        self,
        geometry_dim: int,
        radii: Sequence[float],
        neighbors_in_radius: Sequence[int],
        hidden_dim: int,
        num_heads: int,
        head_dim: int,
        num_slices: int = 64,
        batch_size: int = _QUERY_BATCH_SIZE,
        *,
        key: Key,
    ):
        """
        **Args:**
        - `geometry_dim`: Coordinate dimension of the geometry and the positions.
        - `radii`: The radii of the ball queries, one per scale.
        - `neighbors_in_radius`: The neighbor slots per query, one per scale.
        - `hidden_dim`: Feature dimension per scale.
        - `num_heads`, `head_dim`, `num_slices`: Of the context tokens.
        - `batch_size`: Number of queries searched at once, per cloud.
        """
        self.batch_size = batch_size
        keys = jr.split(key, (len(radii), 2))
        self.processors = [
            GeometricFeatureProcessor(r, n, geometry_dim, hidden_dim, key=k)
            for r, n, k in zip(radii, neighbors_in_radius, keys[:, 0])
        ]
        self.tokenizers = [
            ContextProjector(hidden_dim, num_heads, head_dim, num_slices, key=k)
            for k in keys[:, 1]
        ]

    def _nearest(self, points, queries):
        """One search for all scales: the neighbors of a smaller ball query are
        a masked prefix of the `k` nearest."""
        k = min(max(p.neighbors_in_radius for p in self.processors), points.shape[1])
        return nearest_neighbors(points, queries, k, batch_size=self.batch_size)

    def _features(self, points, queries, nearest):
        if nearest is None:
            nearest = self._nearest(points, queries)
        return [p(points, queries, nearest=nearest) for p in self.processors]

    def search(
        self,
        positions: Float[Array, "B N d"],
        geometry: Float[Array, "B N_geo d"],
    ) -> Neighbors:
        """The two neighbor searches of this stream: the geometry points
        nearest to every position, for `extract_local_features`, and the
        positions nearest to every geometry point, for
        `extract_context_features`."""
        return Neighbors(
            around_positions=self._nearest(geometry, positions),
            around_geometry=self._nearest(positions, geometry),
        )

    def extract_context_features(
        self,
        positions: Float[Array, "B N d"],
        geometry: Float[Array, "B N_geo d"],
        *,
        nearest: Int[Array, "B N_geo k"] | None = None,
    ) -> list[Float[Array, "B H S D"]]:
        """Per scale, the positions around every geometry point, pooled over
        the geometry into context tokens. `nearest` is the `around_geometry`
        of `search`, to skip the search."""
        features = self._features(positions, geometry, nearest)
        return [tokenize(f) for tokenize, f in zip(self.tokenizers, features)]

    def extract_local_features(
        self,
        positions: Float[Array, "B N d"],
        geometry: Float[Array, "B N_geo d"],
        *,
        nearest: Int[Array, "B N k"] | None = None,
    ) -> Float[Array, "B N hidden_dim*scales"]:
        """The geometry around every position, at all scales. `nearest` is the
        `around_positions` of `search`, to skip the search."""
        return jnp.concatenate(self._features(geometry, positions, nearest), axis=-1)


# ---------------------------------------------------------------------------
# GeoTransolver
# ---------------------------------------------------------------------------
class GlobalContextBuilder(eqx.Module):
    """Builds the context of the GALE layers and the local point features."""

    local_extractors: list | None
    geometry_tokenizer: ContextProjector | None
    global_tokenizer: ContextProjector | None
    context_dim: int = eqx.field(static=True)

    def __init__(
        self,
        num_streams: int = 1,
        geometry_dim: int | None = None,
        global_dim: int | None = None,
        radii: Sequence[float] = (0.05, 0.25),
        neighbors_in_radius: Sequence[int] = (8, 32),
        local_hidden_dim: int = 32,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_slices: int = 32,
        include_local_features: bool = False,
        query_batch_size: int = _QUERY_BATCH_SIZE,
        *,
        key: Key,
    ):
        """See `GeoTransolver`; `num_streams` is its number of input streams."""
        head_dim = hidden_dim // num_heads
        keys = jr.split(key, num_streams + 2)
        context_dim = 0

        self.local_extractors = None
        if include_local_features and geometry_dim is not None:
            self.local_extractors = [
                MultiScaleFeatureExtractor(
                    geometry_dim,
                    radii,
                    neighbors_in_radius,
                    local_hidden_dim,
                    num_heads,
                    head_dim,
                    num_slices,
                    query_batch_size,
                    key=k,
                )
                for k in keys[:num_streams]
            ]
            context_dim += head_dim * len(radii) * num_streams

        self.geometry_tokenizer = None
        if geometry_dim is not None:
            self.geometry_tokenizer = ContextProjector(
                geometry_dim, num_heads, head_dim, num_slices, key=keys[-2]
            )
            context_dim += head_dim

        self.global_tokenizer = None
        if global_dim is not None:
            self.global_tokenizer = ContextProjector(
                global_dim, num_heads, head_dim, num_slices, key=keys[-1]
            )
            context_dim += head_dim

        self.context_dim = context_dim

    def _check_streams(self, what, values):
        if len(values) != len(self.local_extractors):
            raise ValueError(
                f"Expected the {what} of {len(self.local_extractors)} stream(s), "
                f"got {len(values)}"
            )

    def search(
        self,
        local_positions: Sequence[Float[Array, "B N d"]],
        geometry: Float[Array, "B N_geo geometry_dim"],
    ) -> tuple[Neighbors, ...] | None:
        """The neighbor searches of the local features, one `Neighbors` per
        stream, or `None` without local features; see
        `GeoTransolver.search_neighbors`."""
        if self.local_extractors is None:
            return None
        self._check_streams("positions", local_positions)
        return tuple(
            extract.search(positions, geometry)
            for extract, positions in zip(self.local_extractors, local_positions)
        )

    def __call__(
        self,
        local_positions: Sequence[Float[Array, "B N d"]] | None = None,
        *,
        geometry: Float[Array, "B N_geo geometry_dim"] | None = None,
        global_embedding: Float[Array, "B N_g global_dim"] | None = None,
        neighbors: Neighbors | Sequence[Neighbors] | None = None,
    ) -> tuple[
        Float[Array, "B H S context_dim"] | None,
        list[Float[Array, "B N local_dim"]] | None,
    ]:
        """
        **Args:**
        - `local_positions`: The coordinates of the points of every input stream.
        - `geometry`: The geometry point cloud.
        - `global_embedding`: The global tokens.
        - `neighbors`: The result of `search` for these positions and this
          geometry, to skip the search; a single `Neighbors` for one stream.

        **Returns:**
        The context of the GALE layers, the available parts concatenated along
        the last axis in the order (local features per stream and scale,
        geometry, global), or `None` without any; and the local features of the
        points of every stream, or `None` without local features.
        """
        parts = []
        local_features = None
        if self.local_extractors is not None:
            if local_positions is None:
                raise ValueError(
                    "Local positions are required if local features are enabled."
                )
            self._check_streams("positions", local_positions)
            if neighbors is None:
                neighbors = [(None, None)] * len(self.local_extractors)
            elif isinstance(neighbors, Neighbors):
                neighbors = (neighbors,)
            self._check_streams("neighbors", neighbors)
            if geometry is not None:
                local_features = []
                for extract, positions, (around_positions, around_geometry) in zip(
                    self.local_extractors, local_positions, neighbors
                ):
                    parts += extract.extract_context_features(
                        positions, geometry, nearest=around_geometry
                    )
                    local_features.append(
                        extract.extract_local_features(
                            positions, geometry, nearest=around_positions
                        )
                    )
        elif neighbors is not None:
            raise ValueError("Only a model with local features takes neighbors.")
        if self.geometry_tokenizer is not None and geometry is not None:
            parts.append(self.geometry_tokenizer(geometry))
        if self.global_tokenizer is not None and global_embedding is not None:
            parts.append(self.global_tokenizer(global_embedding))
        context = jnp.concatenate(parts, axis=-1) if parts else None
        return context, local_features


class _OutputHead(eqx.Module):
    norm: eqx.nn.LayerNorm
    linear: eqx.nn.Linear

    def __init__(self, d_in: int, d_out: int, *, key: Key):
        self.norm = eqx.nn.LayerNorm(d_in)
        self.linear = eqx.nn.Linear(d_in, d_out, key=key)

    def __call__(self, x):
        return _apply(self.linear, _apply(self.norm, x))


class GeoTransolver(eqx.Module):
    """
    GeoTransolver on unstructured point clouds.

    The reference's external-aerodynamics configuration for a car surface, with
    the backbone defaults:

    ```python
    model = GeoTransolver(
        functional_dim=6,  # coordinates and normals
        out_dim=4,  # pressure and wall shear stress
        geometry_dim=3,
        global_dim=3,  # inflow velocity
        num_layers=12,
        mlp_ratio=4,
        num_slices=256,
        include_local_features=True,
        radii=(0.01, 0.05, 0.25, 1.0, 2.5, 5.0),
        neighbors_in_radius=(8, 16, 32, 32, 64, 128),
        key=key,
    )
    y = model(fx, x, u_inf, geometry, key=key)  # (B, N, 4)
    ```

    with `fx` of shape `(B, N, 6)`, the coordinates `x` of its points `(B, N, 3)`,
    the inflow `u_inf` `(B, 1, 3)` and the geometry point cloud `(B, N_geo, 3)`.

    The ball queries search the neighbors of every point by brute force, in
    every call. Where the points and the geometry stay the same from call to
    call, as for one sample over many training steps, search once instead:

    ```python
    neighbors = eqx.filter_jit(model.search_neighbors)(x, geometry)
    y = model(fx, x, u_inf, geometry, neighbors=neighbors, key=key)
    ```

    With tuples for `functional_dim` and `out_dim`, the model takes one input
    stream per entry (say, surface and volume points) and returns one output
    per stream. The streams share the blocks and the context, and do not
    otherwise interact.
    """

    context_builder: GlobalContextBuilder
    preprocess: list
    blocks: list
    ln_mlp_out: list

    def __init__(
        self,
        functional_dim: int | Sequence[int],
        out_dim: int | Sequence[int],
        geometry_dim: int | None = None,
        global_dim: int | None = None,
        num_layers: int = 4,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_slices: int = 32,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        act: str = "gelu",
        include_local_features: bool = False,
        radii: Sequence[float] = (0.05, 0.25),
        neighbors_in_radius: Sequence[int] = (8, 32),
        local_hidden_dim: int = 32,
        state_mixing_mode: str = "weighted",
        query_batch_size: int = _QUERY_BATCH_SIZE,
        *,
        key: Key,
    ):
        """
        **Args:**
        - `functional_dim`: Feature dimension of the input points; a sequence
          for several input streams.
        - `out_dim`: Number of predicted channels per point; a sequence of the
          same length as `functional_dim` for several streams.
        - `geometry_dim`: Feature dimension of the geometry point cloud, or
          `None` for no geometry context.
        - `global_dim`: Feature dimension of the global embedding, or `None`
          for no global context.
        - `num_layers`, `hidden_dim`, `num_heads`, `num_slices`, `mlp_ratio`,
          `dropout`, `act`: The backbone hyperparameters; `num_slices` is per
          head, `dropout` acts on the output of every attention.
        - `include_local_features`: Add the ball-query features between the
          input points and the geometry to the context and to the hidden state
          of every point. Needs `geometry_dim`, which is then the coordinate
          dimension of both the geometry and the `local_positions`.
        - `radii`: The radii of the ball queries, one per scale.
        - `neighbors_in_radius`: The neighbor slots per query, one per scale.
        - `local_hidden_dim`: Width of the local features per scale; the blocks
          are `hidden_dim + local_hidden_dim * len(radii)` wide.
        - `state_mixing_mode`: `"weighted"` or `"concat_project"`; see `GALE`.
        - `query_batch_size`: Number of queries the ball query searches at once
          per point cloud; trades memory for speed.
        """
        functional_dims = _as_tuple(functional_dim)
        out_dims = _as_tuple(out_dim)
        if num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError(
                "GeoTransolver requires hidden_dim % num_heads == 0, "
                f"got hidden_dim={hidden_dim}, num_heads={num_heads}"
            )
        if len(functional_dims) != len(out_dims):
            raise ValueError(
                "functional_dim and out_dim must be the same length, but instead "
                f"got {len(functional_dims)} and {len(out_dims)}"
            )
        if include_local_features:
            if geometry_dim is None:
                raise ValueError("include_local_features=True requires geometry_dim")
            if len(radii) != len(neighbors_in_radius):
                raise ValueError(
                    "radii and neighbors_in_radius must be the same length, but "
                    f"instead got {len(radii)} and {len(neighbors_in_radius)}"
                )

        num_streams = len(functional_dims)
        keys = jr.split(key, 1 + 2 * num_streams + num_layers)
        self.context_builder = GlobalContextBuilder(
            num_streams,
            geometry_dim=geometry_dim,
            global_dim=global_dim,
            radii=radii,
            neighbors_in_radius=neighbors_in_radius,
            local_hidden_dim=local_hidden_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_slices=num_slices,
            include_local_features=include_local_features,
            query_batch_size=query_batch_size,
            key=keys[0],
        )
        self.preprocess = [
            Mlp((d, hidden_dim * 2, hidden_dim), act, key=k)
            for d, k in zip(functional_dims, keys[1 : 1 + num_streams])
        ]
        block_dim = hidden_dim
        if include_local_features:
            block_dim += local_hidden_dim * len(radii)
        self.ln_mlp_out = [
            _OutputHead(block_dim, d, key=k)
            for d, k in zip(out_dims, keys[1 + num_streams : 1 + 2 * num_streams])
        ]
        self.blocks = [
            GALEBlock(
                block_dim,
                num_heads,
                num_slices=num_slices,
                context_dim=self.context_builder.context_dim,
                dropout=dropout,
                mlp_ratio=mlp_ratio,
                act=act,
                state_mixing_mode=state_mixing_mode,
                key=k,
            )
            for k in keys[1 + 2 * num_streams :]
        ]

    def search_neighbors(
        self,
        local_positions: Float[Array, "B N d"] | Sequence[Float[Array, "B N d"]],
        geometry: Float[Array, "B N_geo geometry_dim"],
    ) -> Neighbors | tuple[Neighbors, ...] | None:
        """
        The neighbor searches of the ball queries, to run them once for point
        clouds that are used again: pass the result to the model as `neighbors`.

        **Args:**
        - `local_positions`, `geometry`: As in `__call__`.

        **Returns:**
        `None` for a model without local features, which searches nothing.
        Otherwise the `Neighbors` of the stream, or a tuple of them, one per
        stream, if `local_positions` is a sequence: for every position the
        indices of its nearest geometry points, `(B, N, k)`, and for every
        geometry point those of its nearest positions, `(B, N_geo, k)`, nearest
        first. `k` is the largest of `neighbors_in_radius`, or the number of
        points to choose from if that is smaller.

        The batch axis comes first, so the neighbors of a batch are those of
        its samples, concatenated. They hold for these point clouds, and for
        both of them moved together in a way that keeps the order of the
        distances, such as a rotation, a translation or a uniform scaling.
        They serve any model whose largest `neighbors_in_radius` is no larger,
        whatever its radii.
        """
        neighbors = self.context_builder.search(_as_tuple(local_positions), geometry)
        if neighbors is None or isinstance(local_positions, (tuple, list)):
            return neighbors
        return neighbors[0]

    def __call__(
        self,
        local_embedding: Float[Array, "B N functional_dim"]
        | Sequence[Float[Array, "B N functional_dim"]],
        local_positions: Float[Array, "B N d"]
        | Sequence[Float[Array, "B N d"]]
        | None = None,
        global_embedding: Float[Array, "B N_g global_dim"] | None = None,
        geometry: Float[Array, "B N_geo geometry_dim"] | None = None,
        *,
        neighbors: Neighbors | Sequence[Neighbors] | None = None,
        key: Key,
        inference: bool = False,
    ) -> Float[Array, "B N out_dim"] | tuple[Float[Array, "B N out_dim"], ...]:
        """
        **Args:**
        - `local_embedding`: The features of the input points; a sequence with
          one array per stream for a multi-stream model.
        - `local_positions`: The coordinates of the input points, one array per
          stream; only used, and then required, with `include_local_features`.
        - `global_embedding`: The global tokens, e.g. `(B, 1, global_dim)`.
        - `geometry`: The geometry point cloud; it need not have as many points
          as the input. Required with `include_local_features`.
        - `neighbors`: The result of `search_neighbors` for these
          `local_positions` and this `geometry`, to skip the search. The model
          cannot tell neighbors of other point clouds of the same sizes apart.
        - `key`: Random key for dropout.
        - `inference`: Whether to disable dropout.

        As in the reference, a model built with `geometry_dim` or `global_dim`
        but without local features may also be called without any context, and
        then only self-attends; no model can be called with only a part of its
        context.

        **Returns:**
        The prediction at the input points; a tuple of them, one per stream,
        if `local_embedding` is a sequence.
        """
        single = not isinstance(local_embedding, (tuple, list))
        embeddings = _as_tuple(local_embedding)
        positions = None if local_positions is None else _as_tuple(local_positions)
        if len(embeddings) != len(self.preprocess):
            raise ValueError(
                f"Expected {len(self.preprocess)} local_embedding stream(s) to match "
                f"the model's functional_dim/out_dim, got {len(embeddings)}"
            )
        if positions is not None and len(positions) != len(embeddings):
            raise ValueError(
                "Expected local_positions to provide the same number of streams as "
                f"local_embedding ({len(embeddings)}), got {len(positions)}"
            )

        builder = self.context_builder
        context, local_features = builder(
            positions,
            geometry=geometry,
            global_embedding=global_embedding,
            neighbors=neighbors,
        )
        if builder.local_extractors is not None and local_features is None:
            raise ValueError("geometry is required if local features are enabled.")
        if context is not None and context.shape[-1] != builder.context_dim:
            raise ValueError(
                "The model must be called with all of the context it was built "
                "for (geometry_dim, global_dim), or with none of it"
            )

        hidden = [pre(e) for pre, e in zip(self.preprocess, embeddings)]
        if local_features is not None:
            hidden = [
                jnp.concatenate((h, f), axis=-1) for h, f in zip(hidden, local_features)
            ]
        for block, block_keys in zip(
            self.blocks, jr.split(key, (len(self.blocks), len(hidden)))
        ):
            hidden = [
                block(h, context, key=k, inference=inference)
                for h, k in zip(hidden, block_keys)
            ]
        outputs = [head(h) for head, h in zip(self.ln_mlp_out, hidden)]
        return outputs[0] if single else tuple(outputs)
