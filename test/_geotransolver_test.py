"""
GeoTransolver JAX test.

The reference of the parity tests is the GeoTransolver of the installed NVIDIA
PhysicsNeMo (https://github.com/NVIDIA/physicsnemo). The `test` extra pins the
release that they were checked against (`pip install -e ".[test]"`); it needs
Python 3.11 or newer. Without PhysicsNeMo these tests are skipped and the others,
which need neither it nor PyTorch, still run.

PhysicsNeMo searches the neighbors of 3D points with its Warp backend by default,
which selects other neighbors than its torch backend, the one that
`zoo/_geotransolver.py` ports. The tests force the torch backend.
"""

import functools
import importlib.util
import re

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from zoo import _geotransolver as eqx_geo

# The parity tests compare against float64 PyTorch, so roundoff cannot hide a
# structural mismatch. Must be set before any array is created.
jax.config.update("jax_enable_x64", True)

# Only a missing PhysicsNeMo skips the parity tests; a broken one, or one that
# has moved what they use, is an error.
HAS_PHYSICSNEMO = importlib.util.find_spec("physicsnemo") is not None
if HAS_PHYSICSNEMO:
    import torch
    import torch.nn as nn
    from physicsnemo.models.geotransolver import GeoTransolver
    from physicsnemo.nn.functional import radius_search
    from physicsnemo.nn.module import ball_query as reference_ball_query
    from physicsnemo.nn.module.gale import _mix_self_and_cross

    torch_radius_search = functools.partial(radius_search, implementation="torch")

needs_physicsnemo = pytest.mark.skipif(
    not HAS_PHYSICSNEMO, reason="the reference, PhysicsNeMo, is not installed"
)


@pytest.fixture(scope="module", autouse=True)
def torch_backend_of_the_ball_query():
    """Make the reference models search with the torch backend."""
    with pytest.MonkeyPatch.context() as patch:
        if HAS_PHYSICSNEMO:
            patch.setattr(reference_ball_query, "radius_search", torch_radius_search)
        yield


# The reference builds its unused cross-attention layers with zero input
# features when it has no context.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Initializing zero-element tensors is a no-op:UserWarning"
)

BATCH = 2
NUM_POINTS = (23, 17)  # per input stream
NUM_GEOMETRY, NUM_GLOBAL = 19, 2
GLOBAL_DIM = 3
BOX = 1.5  # the points live in [0, BOX]^3

TOL = 1e-10

BASE = dict(
    functional_dim=5,
    out_dim=4,
    n_layers=2,
    n_hidden=32,
    n_head=4,
    mlp_ratio=3,
    slice_num=6,
)
CONTEXT = dict(geometry_dim=3, global_dim=GLOBAL_DIM)
# The balls of the first radius hold more than 4 points for some queries and
# fewer, or none, for others; the second asks for more neighbors than either
# cloud has points.
LOCAL = dict(
    include_local_features=True,
    radii=[0.6, 1.2],
    neighbors_in_radius=[4, 25],
    n_hidden_local=6,
)
# In the reference's argument names.
CONFIGS = {
    "plain": BASE,
    "context": BASE | dict(geometry_dim=7, global_dim=GLOBAL_DIM, act="silu"),
    "concat_project": BASE
    | CONTEXT
    | dict(state_mixing_mode="concat_project", act="relu"),
    "local": BASE | CONTEXT | LOCAL,
    "multi_stream": BASE
    | CONTEXT
    | LOCAL
    | dict(functional_dim=(5, 3), out_dim=(4, 2)),
}
JAX_ARGUMENT_NAMES = {
    "n_layers": "num_layers",
    "n_hidden": "hidden_dim",
    "n_head": "num_heads",
    "slice_num": "num_slices",
    "n_hidden_local": "local_hidden_dim",
}


def make_jax_model(config, key, **kwargs):
    config = {JAX_ARGUMENT_NAMES.get(k, k): v for k, v in config.items()}
    return eqx_geo.GeoTransolver(**config, key=key, **kwargs)


def as_tuple(x):
    return x if isinstance(x, tuple) else (x,)


def make_inputs(config, seed=1, batch=BATCH):
    """The forward arguments of `config`'s model, as float64 NumPy arrays."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.standard_normal((batch, *shape))

    def cloud(n):
        return BOX * rng.random((batch, n, 3))

    single = isinstance(config["functional_dim"], int)
    dims = as_tuple(config["functional_dim"])
    embeddings = tuple(normal(n, d) for n, d in zip(NUM_POINTS, dims))
    inputs = {"local_embedding": embeddings[0] if single else embeddings}
    if config.get("include_local_features"):
        positions = tuple(cloud(n) for n, _ in zip(NUM_POINTS, dims))
        inputs["local_positions"] = positions[0] if single else positions
    if config.get("global_dim"):
        inputs["global_embedding"] = normal(NUM_GLOBAL, config["global_dim"])
    if config.get("geometry_dim") == 3:
        inputs["geometry"] = cloud(NUM_GEOMETRY)
    elif config.get("geometry_dim"):
        inputs["geometry"] = normal(NUM_GEOMETRY, config["geometry_dim"])
    return inputs


def to_jax(tree):
    return jax.tree.map(jnp.asarray, tree)


def to_torch(tree):
    return jax.tree.map(torch.from_numpy, tree)


def t2n(x):
    return x.detach().numpy()


def assert_close(got, expected, tol=TOL):
    got = np.asarray(got)
    expected = t2n(expected) if hasattr(expected, "detach") else np.asarray(expected)
    assert got.shape == expected.shape
    scale = max(1.0, np.abs(expected).max())
    assert np.abs(got - expected).max() <= tol * scale


def call(model, inputs, key=jr.key(0), inference=True, **kwargs):
    return model(**inputs, key=key, inference=inference, **kwargs)


def output_shapes(config, batch=BATCH):
    out_dims = as_tuple(config["out_dim"])
    shapes = tuple((batch, n, d) for n, d in zip(NUM_POINTS, out_dims))
    return shapes[0] if isinstance(config["out_dim"], int) else shapes


# ---------------------------------------------------------------------------
# Ball query
# ---------------------------------------------------------------------------
def make_clouds(num_points=31, num_queries=11, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((BATCH, num_points, 3)), rng.random((BATCH, num_queries, 3))


def reference_radius_search(points, queries, radius, max_points):
    return torch_radius_search(
        torch.from_numpy(points),
        torch.from_numpy(queries),
        radius,
        max_points,
        return_points=True,
    )


@needs_physicsnemo
@pytest.mark.parametrize(
    "radius, max_points",
    [(0.3, 5), (0.3, 40), (0.05, 5), (10.0, 5), (10.0, 31), (10.0, 40)],
)
def test_parity_ball_query(radius, max_points):
    """Truncated, partly filled, empty and full neighborhoods; more slots than
    points."""
    points, queries = make_clouds()

    index_t, neighbors_t = reference_radius_search(points, queries, radius, max_points)
    index, neighbors = eqx_geo.ball_query(
        jnp.asarray(points), jnp.asarray(queries), radius, max_points
    )

    assert index.shape == (BATCH, queries.shape[1], max_points)
    assert np.array_equal(np.asarray(index), index_t.numpy())
    assert_close(neighbors, neighbors_t)


@needs_physicsnemo
def test_parity_ball_query_includes_the_boundary():
    """A point at exactly the radius is a neighbor."""
    queries = np.zeros((1, 1, 3))
    points = np.zeros((1, 4, 3))
    points[0, :, 0] = [0.75, 0.5, 1.0, 0.25]

    index_t, neighbors_t = reference_radius_search(points, queries, 0.5, 3)
    index, neighbors = eqx_geo.ball_query(
        jnp.asarray(points), jnp.asarray(queries), 0.5, 3
    )

    assert index_t.tolist() == [[[3, 1, 0]]]
    assert np.array_equal(np.asarray(index), index_t.numpy())
    assert_close(neighbors, neighbors_t)


def test_ball_query_keeps_the_nearest_points_in_the_radius():
    points, queries = to_jax(make_clouds())
    radius, max_points = 0.3, 5

    index, neighbors = eqx_geo.ball_query(points, queries, radius, max_points)

    dist = np.linalg.norm(
        np.asarray(points)[:, None] - np.asarray(queries)[:, :, None], axis=-1
    )
    order = np.argsort(dist, axis=-1)[..., :max_points]
    inside = np.take_along_axis(dist, order, axis=-1) <= radius
    assert inside.any() and not inside.all()
    assert np.array_equal(np.asarray(index), np.where(inside, order, 0))
    expected = np.take_along_axis(np.asarray(points)[:, None], order[..., None], axis=2)
    assert_close(neighbors, np.where(inside[..., None], expected, 0.0))


def test_ball_query_is_independent_of_the_batching():
    points, queries = to_jax(make_clouds())
    query = functools.partial(eqx_geo.ball_query, points, queries, 0.3, 5)

    index, neighbors = query()
    # 11 queries in batches of 4: two full batches and a remainder.
    index_batched, neighbors_batched = query(batch_size=4)
    # One search shared with a larger ball query.
    nearest = eqx_geo.nearest_neighbors(points, queries, 20)
    index_shared, neighbors_shared = query(nearest=nearest)

    for i, n in ((index_batched, neighbors_batched), (index_shared, neighbors_shared)):
        assert np.array_equal(np.asarray(i), np.asarray(index))
        assert np.array_equal(np.asarray(n), np.asarray(neighbors))
    with pytest.raises(ValueError, match="needs 5"):
        query(nearest=eqx_geo.nearest_neighbors(points, queries, 3))


def test_ball_query_gradient_reaches_only_the_gathered_points():
    points, queries = to_jax(make_clouds())

    def total(points, queries):
        return jnp.sum(eqx_geo.ball_query(points, queries, 0.3, 5)[1])

    index, _ = eqx_geo.ball_query(points, queries, 0.3, 5)
    grad_points, grad_queries = jax.grad(total, argnums=(0, 1))(points, queries)

    # Each point gets one unit of gradient per coordinate and time it is gathered.
    dist = np.linalg.norm(
        np.asarray(points)[:, None] - np.asarray(queries)[:, :, None], axis=-1
    )
    order = np.argsort(dist, axis=-1)[..., :5]
    inside = np.take_along_axis(dist, order, axis=-1) <= 0.3
    counts = np.zeros(points.shape[:2])
    for b in range(BATCH):
        np.add.at(counts[b], order[b][inside[b]], 1)
    assert_close(grad_points, np.repeat(counts[..., None], 3, axis=-1))
    assert not jnp.any(grad_queries)

    # Nor does a distance of zero, of a query on a point, spoil the gradient.
    grad_points, grad_queries = jax.grad(total, argnums=(0, 1))(points, points)
    assert np.all(np.asarray(grad_points) >= 1)
    assert np.all(np.isfinite(np.asarray(grad_points)))
    assert not jnp.any(grad_queries)


# ---------------------------------------------------------------------------
# Standalone JAX behaviour
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", CONFIGS)
def test_output_shape(name):
    config = CONFIGS[name]
    key = jr.key(0)
    model = make_jax_model(config, key, dropout=0.1)

    out = call(
        model, to_jax(make_inputs(config)), key=jr.fold_in(key, 1), inference=False
    )

    assert jax.tree.map(jnp.shape, out) == output_shapes(config)
    assert all(jnp.isfinite(o).all() for o in jax.tree.leaves(out))


def test_dropout_is_only_active_in_training():
    config = CONFIGS["context"]
    model = make_jax_model(config, jr.key(0), dropout=0.5)
    inputs = to_jax(make_inputs(config))

    def run(seed, inference):
        return np.asarray(call(model, inputs, key=jr.key(seed), inference=inference))

    assert np.array_equal(run(1, True), run(2, True))
    assert not np.allclose(run(1, False), run(2, False))
    assert not np.allclose(run(1, False), run(1, True))


def test_dropout_acts_on_the_output_of_the_attention_only():
    key = jr.key(0)
    block = eqx_geo.GALEBlock(32, 4, num_slices=6, dropout=0.5, key=key)
    x = jr.normal(jr.fold_in(key, 1), (BATCH, NUM_POINTS[0], 32))
    k = jr.fold_in(key, 2)
    dropout = eqx.nn.Dropout(0.5)

    kept = block.attn(x, key=k, inference=True)
    dropped = block.attn(x, key=k, inference=False)
    assert_close(dropped, np.asarray(dropout(kept, key=k)))

    normed = eqx_geo._apply(block.ln_1, x)
    h = dropout(block.attn(normed, key=k, inference=True), key=k) + x
    expected = block.mlp(eqx_geo._apply(block.ln_2, h)) + h
    assert_close(block(x, key=k, inference=False), np.asarray(expected))


def test_every_block_and_stream_gets_its_own_dropout_key():
    config = CONFIGS["multi_stream"]
    model = make_jax_model(config, jr.key(0), dropout=0.1)
    seen = []

    def record(h, context=None, *, key, inference=False):
        seen.append(tuple(np.asarray(jr.key_data(key)).tolist()))
        return h

    recorder = eqx.tree_at(lambda m: m.blocks, model, [record] * len(model.blocks))
    call(recorder, to_jax(make_inputs(config)), inference=False)

    assert len(seen) == len(set(seen)) == config["n_layers"] * 2


@pytest.mark.parametrize("name", ["local", "multi_stream"])
def test_precomputed_neighbors_replace_the_search(name, monkeypatch):
    config = CONFIGS[name]
    model = make_jax_model(config, jr.key(0))
    inputs = to_jax(make_inputs(config))
    positions, geometry = inputs["local_positions"], inputs["geometry"]

    def loss(model, inputs, neighbors=None):
        return sum(
            jnp.sum(out**2)
            for out in jax.tree.leaves(call(model, inputs, neighbors=neighbors))
        )

    expected = call(model, inputs)
    expected_grads = eqx.filter_grad(loss)(model, inputs)
    expected_input_grads = jax.grad(loss, argnums=1)(model, inputs)

    neighbors = eqx.filter_jit(model.search_neighbors)(positions, geometry)
    if isinstance(config["functional_dim"], int):
        assert isinstance(neighbors, eqx_geo.Neighbors)
        per_stream = (neighbors,)
    else:
        assert isinstance(neighbors, tuple) and len(neighbors) == 2
        per_stream = neighbors
    for n, stream_neighbors in zip(NUM_POINTS, per_stream):
        assert isinstance(stream_neighbors, eqx_geo.Neighbors)
        # The clouds are smaller than the largest neighborhood, of 25.
        assert stream_neighbors.around_positions.shape == (BATCH, n, NUM_GEOMETRY)
        assert stream_neighbors.around_geometry.shape == (BATCH, NUM_GEOMETRY, n)
        assert jnp.issubdtype(stream_neighbors.around_positions.dtype, jnp.integer)

    # With them, the model does not search.
    def no_search(*args, **kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr(eqx_geo, "nearest_neighbors", no_search)
    with pytest.raises(AssertionError, match="searched"):
        call(model, inputs)
    got = call(model, inputs, neighbors=neighbors)
    jitted = jax.jit(lambda m, i, n: call(m, i, neighbors=n))(model, inputs, neighbors)
    grads = eqx.filter_grad(loss)(model, inputs, neighbors)
    input_grads = jax.grad(loss, argnums=1)(model, inputs, neighbors)

    for a, b in (
        (got, expected),
        (jitted, expected),
        (grads, expected_grads),
        (input_grads, expected_input_grads),
    ):
        leaves_a = jax.tree.leaves(eqx.filter(a, eqx.is_array))
        leaves_b = jax.tree.leaves(eqx.filter(b, eqx.is_array))
        assert len(leaves_a) == len(leaves_b) > 0
        for x, y in zip(leaves_a, leaves_b):
            assert_close(x, np.asarray(y), tol=1e-12)

    # A model without local features has nothing to search.
    monkeypatch.undo()
    context_model = make_jax_model(CONFIGS["context"], jr.key(0))
    context_inputs = to_jax(make_inputs(CONFIGS["context"]))
    assert context_model.search_neighbors(positions, geometry) is None
    assert_close(
        call(context_model, context_inputs, neighbors=None),
        np.asarray(call(context_model, context_inputs)),
    )


# Neighborhoods smaller than the clouds, unlike those of `LOCAL`, so that the
# search has to choose.
SMALL_LOCAL = CONFIGS["multi_stream"] | dict(neighbors_in_radius=[4, 9])


def test_precomputed_neighbors_in_a_jitted_training_step(monkeypatch):
    model = make_jax_model(SMALL_LOCAL, jr.key(0), dropout=0.1)
    inputs = to_jax(make_inputs(SMALL_LOCAL))
    neighbors = model.search_neighbors(inputs["local_positions"], inputs["geometry"])
    for n, stream_neighbors in zip(NUM_POINTS, neighbors):
        assert stream_neighbors.around_positions.shape == (BATCH, n, 9)
        assert stream_neighbors.around_geometry.shape == (BATCH, NUM_GEOMETRY, 9)

    @eqx.filter_jit
    @eqx.filter_value_and_grad
    def step(model, inputs, neighbors, key):
        outs = call(model, inputs, key=key, inference=False, neighbors=neighbors)
        return sum(jnp.sum(out**2) for out in outs)

    key = jr.key(3)
    expected_value, expected_grads = step(model, inputs, None, key)

    # In training too, the model does not search when it has the neighbors.
    def no_search(*args, **kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr(eqx_geo, "nearest_neighbors", no_search)
    value, grads = step(model, inputs, neighbors, key)
    assert_close(value, np.asarray(expected_value), tol=1e-12)
    leaves = jax.tree.leaves(grads)
    assert len(leaves) == len(jax.tree.leaves(expected_grads)) > 0
    for g, e in zip(leaves, jax.tree.leaves(expected_grads)):
        assert_close(g, np.asarray(e), tol=1e-12)
    # Dropout was on.
    assert not np.allclose(value, step(model, inputs, neighbors, jr.key(4))[0])


def test_neighbors_serve_a_model_with_smaller_neighborhoods():
    model = make_jax_model(SMALL_LOCAL, jr.key(0))
    inputs = to_jax(make_inputs(SMALL_LOCAL))
    clouds = inputs["local_positions"], inputs["geometry"]
    # Other radii, and more neighbors than `model` needs at either scale.
    other = make_jax_model(
        SMALL_LOCAL | dict(radii=[0.1, 3.0], neighbors_in_radius=[12, 6]), jr.key(1)
    )
    longer = other.search_neighbors(*clouds)
    assert longer[0].around_positions.shape == (BATCH, NUM_POINTS[0], 12)

    for a, b in zip(longer, model.search_neighbors(*clouds)):
        assert np.array_equal(a.around_positions[..., :9], b.around_positions)
        assert np.array_equal(a.around_geometry[..., :9], b.around_geometry)
    for got, expected in zip(
        call(model, inputs, neighbors=longer), call(model, inputs)
    ):
        assert_close(got, np.asarray(expected), tol=1e-12)


@pytest.mark.parametrize("jit", [False, True])
def test_neighbors_of_a_batch_are_those_of_its_samples(jit):
    model = make_jax_model(SMALL_LOCAL, jr.key(0))
    inputs = to_jax(make_inputs(SMALL_LOCAL))
    positions, geometry = inputs["local_positions"], inputs["geometry"]
    search = eqx.filter_jit(model.search_neighbors) if jit else model.search_neighbors

    # Searched sample by sample, as a dataset would store them, then collated.
    samples = [
        search(tuple(p[b : b + 1] for p in positions), geometry[b : b + 1])
        for b in range(BATCH)
    ]
    collated = jax.tree.map(lambda *xs: jnp.concatenate(xs), *samples)
    batch = model.search_neighbors(positions, geometry)
    for a, b in zip(jax.tree.leaves(collated), jax.tree.leaves(batch), strict=True):
        assert np.array_equal(a, b)
    for got, expected in zip(
        call(model, inputs, neighbors=collated), call(model, inputs)
    ):
        assert np.array_equal(got, expected)

    # And the other way: a sample of the batch, with its part of the neighbors.
    first = jax.tree.map(lambda x: x[:1], (inputs, batch))
    for got, expected in zip(
        call(model, first[0], neighbors=first[1]), call(model, inputs)
    ):
        assert_close(got, np.asarray(expected[:1]))


def test_neighbors_hold_for_rotated_and_scaled_clouds():
    model = make_jax_model(SMALL_LOCAL, jr.key(0))
    inputs = to_jax(make_inputs(SMALL_LOCAL))
    neighbors = model.search_neighbors(inputs["local_positions"], inputs["geometry"])

    rotation = jnp.linalg.qr(jr.normal(jr.key(5), (3, 3)))[0]

    def move(x):
        return 0.6 * x @ rotation + jnp.array([0.3, -1.0, 2.0])

    moved = inputs | dict(
        local_positions=tuple(move(p) for p in inputs["local_positions"]),
        geometry=move(inputs["geometry"]),
    )
    fresh = model.search_neighbors(moved["local_positions"], moved["geometry"])
    for a, b in zip(jax.tree.leaves(neighbors), jax.tree.leaves(fresh), strict=True):
        assert np.array_equal(a, b)
    # The balls hold other points than before, which the old neighbors serve.
    for got, expected, before in zip(
        call(model, moved, neighbors=neighbors), call(model, moved), call(model, inputs)
    ):
        assert_close(got, np.asarray(expected), tol=1e-12)
        assert not np.allclose(got, before)


@pytest.mark.parametrize("name", ["local", "multi_stream"])
def test_jit_training_step_with_dropout(name):
    config = CONFIGS[name]
    key = jr.key(0)
    model = make_jax_model(config, key, dropout=0.1, query_batch_size=8)
    inputs = to_jax(make_inputs(config))
    targets = jax.tree.map(
        lambda shape: jr.normal(jr.fold_in(key, 1), shape),
        output_shapes(config),
        is_leaf=lambda s: isinstance(s[0], int),
    )

    @eqx.filter_jit
    def step(m, k):
        def loss(m):
            out = call(m, inputs, key=k, inference=False)
            errors = jax.tree.map(lambda o, t: jnp.mean((o - t) ** 2), out, targets)
            return sum(jax.tree.leaves(errors))

        value, grads = eqx.filter_value_and_grad(loss)(m)
        finite = jnp.array([jnp.isfinite(g).all() for g in jax.tree.leaves(grads)])
        updates = jax.tree.map(lambda g: -1e-2 * g, grads)
        return eqx.apply_updates(m, updates), value, finite.all()

    for i in range(3):
        model, value, finite = step(model, jr.fold_in(key, 10 + i))
        assert np.isfinite(value) and finite


def test_model_is_permutation_equivariant():
    """Equivariant to a reordering of the input points, invariant to one of the
    geometry and of the global tokens."""
    config = CONFIGS["local"]
    key = jr.key(0)
    model = make_jax_model(config, key)
    inputs = to_jax(make_inputs(config))
    perm, perm_geo, perm_global = (
        jr.permutation(jr.fold_in(key, i), n)
        for i, n in enumerate((NUM_POINTS[0], NUM_GEOMETRY, NUM_GLOBAL))
    )
    permuted = dict(
        local_embedding=inputs["local_embedding"][:, perm],
        local_positions=inputs["local_positions"][:, perm],
        global_embedding=inputs["global_embedding"][:, perm_global],
        geometry=inputs["geometry"][:, perm_geo],
    )

    out = call(model, inputs)

    assert_close(call(model, permuted), np.asarray(out[:, perm]))


def test_geometry_may_have_any_number_of_points_and_any_coordinate_dimension():
    """The ball query is not tied to 3D, unlike the reference's `BQWarp`."""
    key = jr.key(0)
    config = BASE | LOCAL | dict(geometry_dim=2)
    model = make_jax_model(config, key)
    embedding, positions, geometry = (
        jr.uniform(jr.fold_in(key, i), (BATCH, n, d), maxval=BOX)
        for i, (n, d) in enumerate(((NUM_POINTS[0], 5), (NUM_POINTS[0], 2), (40, 2)))
    )

    out = model(embedding, positions, geometry=geometry, key=key, inference=True)

    assert out.shape == (BATCH, NUM_POINTS[0], 4)
    assert jnp.isfinite(out).all()


def test_slicing_temperature_is_clamped():
    key = jr.key(0)
    attn = eqx_geo.GALE(32, num_heads=4, head_dim=8, num_slices=6, key=key)
    x = jr.normal(jr.fold_in(key, 1), (BATCH, NUM_POINTS[0], 32))

    def run(tau):
        a = eqx.tree_at(lambda m: m.temperature, attn, jnp.full((1, 1, 4, 1), tau))
        return np.asarray(a(x, key=key, inference=True))

    assert_close(run(10.0), run(5.0))
    assert_close(run(0.01), run(0.5))
    assert not np.allclose(run(1.0), run(2.0))


def test_clamp_passes_the_gradient_on_its_bounds():
    """Gradient 1 on the closed interval, as `torch.clamp` up to PyTorch 2.13;
    since 2.14 it is 0 on the two bounds."""
    values = jnp.array([0.2, 0.5, 1.0, 5.0, 7.0])

    clamped = eqx_geo._clamp(values, 0.5, 5.0)
    grad = jax.grad(lambda v: eqx_geo._clamp(v, 0.5, 5.0).sum())(values)

    assert np.array_equal(np.asarray(clamped), [0.5, 0.5, 1.0, 5.0, 5.0])
    assert np.array_equal(np.asarray(grad), [0.0, 1.0, 1.0, 1.0, 0.0])


def test_slices_pool_a_weighted_mean():
    key = jr.key(0)
    projector = eqx_geo.ContextProjector(
        7, num_heads=4, head_dim=8, num_slices=6, key=key
    )
    x = jr.normal(jr.fold_in(key, 1), (BATCH, NUM_GEOMETRY, 7))

    weights, tokens = projector.slice(x)

    assert weights.shape == (BATCH, NUM_GEOMETRY, 4, 6)
    assert tokens.shape == (BATCH, 4, 6, 8)
    assert (weights >= 0).all()
    assert_close(weights.sum(axis=-1), np.ones((BATCH, NUM_GEOMETRY, 4)))
    # Constant per-head features come back from every slice, shrunk by the
    # 1e-2 added to its mass.
    constant = eqx.tree_at(
        lambda p: (p.in_project_fx.weight, p.in_project_fx.bias),
        projector,
        (jnp.zeros((32, 7)), jnp.ones(32)),
    )
    mass = np.asarray(weights.sum(axis=1))
    expected = np.broadcast_to((mass / (mass + 1e-2))[..., None], tokens.shape)
    assert_close(constant(x), expected)
    assert_close(projector(x), np.asarray(tokens))


def _is_linear(x):
    return isinstance(x, eqx.nn.Linear)


def _linears(model):
    return [x for x in jax.tree.leaves(model, is_leaf=_is_linear) if _is_linear(x)]


def is_orthogonal(w):
    gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    return np.allclose(gram, np.eye(len(gram)), atol=1e-6)


def assert_torch_default_init(layers):
    """Weights and biases, given as `(weight, bias)`, are uniform within
    1 / sqrt(fan_in)."""

    def check(values, tol):
        assert np.abs(values).max() <= 1 + 1e-6
        assert abs(values.std() - 1 / np.sqrt(3)) < tol

    # In units of the bound of their layer.
    weights = [np.ravel(w) * np.sqrt(w.shape[1]) for w, _ in layers]
    biases = [b * np.sqrt(w.shape[1]) for w, b in layers if b is not None]
    check(np.concatenate(weights), 0.02)
    check(np.concatenate(biases), 0.02)
    for w in weights:
        check(w, 0.15)


def test_init():
    """Torch's default init, which is also Equinox's, but for the orthogonal
    slice projections of the GALE layers."""
    model = make_jax_model(CONFIGS["local"], jr.key(0))

    orthogonal = [b.attn.in_project_slice for b in model.blocks]
    for lin in orthogonal:
        assert is_orthogonal(np.asarray(lin.weight))
    tokenizer = model.context_builder.geometry_tokenizer
    assert not is_orthogonal(np.asarray(tokenizer.in_project_slice.weight))
    assert_torch_default_init(
        [
            (np.asarray(lin.weight), None if lin.bias is None else np.asarray(lin.bias))
            for lin in _linears(model)
            if not any(lin is o for o in orthogonal)
        ]
    )
    # No two layers share their draw, nor do those of two streams.
    for m in (model, make_jax_model(CONFIGS["multi_stream"], jr.key(0))):
        weights = [np.asarray(lin.weight) for lin in _linears(m)]
        assert len(weights) > 20
        for i, w in enumerate(weights):
            assert not any(
                v.shape == w.shape and np.allclose(v, w) for v in weights[:i]
            )

    params = eqx.filter(model, eqx.is_inexact_array)
    temperatures = [
        leaf
        for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]
        if torch_name(path).endswith("temperature")
    ]
    assert len(temperatures) == 6
    for temperature in temperatures:
        assert_close(temperature, np.full((1, 1, 4, 1), 0.5))
    for block in model.blocks:
        assert block.attn.state_mixing == 0.0


def test_constructor_validation():
    key = jr.key(0)
    with pytest.raises(ValueError, match="hidden_dim % num_heads"):
        eqx_geo.GeoTransolver(5, 4, hidden_dim=30, num_heads=4, key=key)
    with pytest.raises(ValueError, match="same length"):
        eqx_geo.GeoTransolver((5, 3), 4, hidden_dim=32, num_heads=4, key=key)
    with pytest.raises(ValueError, match="requires geometry_dim"):
        eqx_geo.GeoTransolver(5, 4, include_local_features=True, key=key)
    with pytest.raises(ValueError, match="radii and neighbors_in_radius"):
        eqx_geo.GeoTransolver(
            5, 4, geometry_dim=3, include_local_features=True, radii=(0.1,), key=key
        )
    with pytest.raises(ValueError, match="state_mixing_mode"):
        eqx_geo.GeoTransolver(5, 4, state_mixing_mode="sum", key=key)
    with pytest.raises(NotImplementedError):
        eqx_geo.GeoTransolver(5, 4, act="tanh", key=key)


def test_call_validation():
    key = jr.key(0)

    config = CONFIGS["context"]
    model = make_jax_model(config, key)
    inputs = to_jax(make_inputs(config))
    with pytest.raises(ValueError, match="all of the context"):
        call(model, inputs | dict(global_embedding=None))
    with pytest.raises(ValueError, match="local_embedding stream"):
        call(model, inputs | dict(local_embedding=(inputs["local_embedding"],) * 2))

    config = CONFIGS["local"]
    model = make_jax_model(config, key)
    inputs = to_jax(make_inputs(config))
    with pytest.raises(ValueError, match="Local positions are required"):
        call(model, inputs | dict(local_positions=None))
    with pytest.raises(ValueError, match="geometry is required"):
        call(model, inputs | dict(geometry=None))
    with pytest.raises(ValueError, match="same number of streams"):
        call(model, inputs | dict(local_positions=(inputs["local_positions"],) * 2))

    positions, geometry = inputs["local_positions"], inputs["geometry"]
    neighbors = model.search_neighbors(positions, geometry)
    with pytest.raises(ValueError, match=r"neighbors of 1 stream\(s\), got 2"):
        call(model, inputs, neighbors=(neighbors, neighbors))
    with pytest.raises(ValueError, match=r"positions of 1 stream\(s\), got 2"):
        model.search_neighbors((positions, positions), geometry)
    with pytest.raises(ValueError, match=r"positions of 1 stream\(s\), got 2"):
        model.context_builder((positions, positions), geometry=geometry)
    # A plain pair of arrays in place of the `Neighbors` works, in a sequence.
    assert_close(
        call(model, inputs, neighbors=[tuple(neighbors)]),
        np.asarray(call(model, inputs)),
    )
    # Of other point clouds: one position fewer leaves too few to choose from
    # here, one geometry point fewer the wrong number of queries.
    fewer = model.search_neighbors(positions[:, :-1], geometry)
    with pytest.raises(ValueError, match="hold 22 points per query"):
        call(model, inputs, neighbors=fewer)
    fewer = model.search_neighbors(positions, geometry[:, :-1])
    with pytest.raises(ValueError, match="other point clouds"):
        call(model, inputs, neighbors=fewer)
    with pytest.raises(ValueError, match="other point clouds"):
        call(model, inputs, neighbors=jax.tree.map(lambda x: x[:1], neighbors))
    with pytest.raises(ValueError, match="other point clouds"):
        jax.jit(lambda i, n: call(model, i, neighbors=n))(inputs, fewer)
    # Of a model with smaller neighborhoods: too few neighbors.
    small = make_jax_model(config | dict(neighbors_in_radius=[4, 8]), key)
    with pytest.raises(ValueError, match="hold 8 points per query.*needs 23"):
        call(model, inputs, neighbors=small.search_neighbors(positions, geometry))

    context_model = make_jax_model(CONFIGS["context"], key)
    context_inputs = to_jax(make_inputs(CONFIGS["context"]))
    with pytest.raises(ValueError, match="Only a model with local features takes"):
        call(context_model, context_inputs, neighbors=neighbors)

    plain = make_jax_model(CONFIGS["plain"], key)
    with pytest.raises(ValueError, match="context_dim=0"):
        plain.blocks[0].attn(
            jnp.zeros((1, 3, 32)), jnp.zeros((1, 4, 6, 8)), key=key, inference=True
        )


# ---------------------------------------------------------------------------
# Copying PyTorch weights into the Equinox model
# ---------------------------------------------------------------------------
# JAX parameter path -> torch parameter name, where they differ: torch's `Mlp`
# and `concat_project` are Sequentials that also hold the activations, and it
# wraps the norm and the layer after it in Sequentials (`ln_mlp1`, `ln_mlp_out`).
RENAMES = [
    (r"\blayers\.(\d+)\b", lambda m: f"layers.{2 * int(m[1])}"),
    (r"^(blocks\.\d+)\.attn\b", r"\1.Attn"),
    (r"^(blocks\.\d+)\.ln_2\b", r"\1.ln_mlp1.0"),
    (r"^(blocks\.\d+)\.mlp\b", r"\1.ln_mlp1.1"),
    (r"^(ln_mlp_out\.\d+)\.norm\b", r"\1.0"),
    (r"^(ln_mlp_out\.\d+)\.linear\b", r"\1.1"),
    (r"\bconcat_project\b", "concat_project.0"),
]


def torch_name(path):
    """`.blocks[0].mlp.layers[1].weight` -> `blocks.0.ln_mlp1.1.layers.2.weight`."""
    name = ".".join(
        k.name if isinstance(k, jax.tree_util.GetAttrKey) else str(k.idx) for k in path
    )
    for pattern, replacement in RENAMES:
        name = re.sub(pattern, replacement, name)
    return name


def param_names(jax_model):
    params = eqx.filter(jax_model, eqx.is_inexact_array)
    paths = jax.tree_util.tree_flatten_with_path(params)[0]
    return [torch_name(path) for path, _ in paths]


def from_torch(jax_model, torch_module, *, grad=False):
    """`jax_model` with every parameter (or, with `grad`, its gradient) taken
    from the torch parameter of the same name."""
    params, static = eqx.partition(jax_model, eqx.is_inexact_array)
    torch_params = dict(torch_module.named_parameters())

    def take(path, leaf):
        p = torch_params[torch_name(path)]
        assert tuple(p.shape) == leaf.shape
        return jnp.asarray(t2n(p.grad if grad else p))

    return eqx.combine(jax.tree_util.tree_map_with_path(take, params), static)


def perturb_(torch_module):
    """Move every parameter off its structured init (unit norms, zero norm
    biases and mixing weights, equal temperatures), so that a mis-copied one
    cannot go unnoticed."""
    with torch.no_grad():
        for name, p in torch_module.named_parameters():
            noise = 0.1 * torch.randn_like(p)
            p.add_(noise.abs() if "temperature" in name else noise)


def make_torch_model(config, perturb=True):
    model = GeoTransolver(**config, use_te=False).double().eval()
    if perturb:
        perturb_(model)
        with torch.no_grad():
            # Push one head's temperature past each end of the clamp.
            model.blocks[0].Attn.temperature[0, 0, 0] = 0.2
            model.blocks[0].Attn.temperature[0, 0, 1] = 7.0
    return model


@pytest.fixture(scope="module", params=list(CONFIGS))
def model_pair(request):
    """A reference model, an Equinox model carrying its weights, and inputs."""
    config = CONFIGS[request.param]
    torch.manual_seed(0)
    torch_model = make_torch_model(config)
    jax_model = from_torch(make_jax_model(config, jr.key(0)), torch_model)
    return torch_model, jax_model, make_inputs(config)


# ---------------------------------------------------------------------------
# Parity with PhysicsNeMo
# ---------------------------------------------------------------------------
@needs_physicsnemo
def test_reference_has_the_init_of_the_port():
    """The reference passes the checks of `test_init`."""
    torch.manual_seed(0)
    torch_model = make_torch_model(CONFIGS["local"], perturb=False)
    linears = {
        name: (t2n(m.weight), None if m.bias is None else t2n(m.bias))
        for name, m in torch_model.named_modules()
        if isinstance(m, nn.Linear)
    }
    orthogonal = [n for n in linears if n.endswith("Attn.in_project_slice")]

    assert len(orthogonal) == len(torch_model.blocks)
    for name in orthogonal:
        assert is_orthogonal(linears.pop(name)[0])
    assert_torch_default_init(list(linears.values()))
    for name, p in torch_model.named_parameters():
        if name.endswith("temperature"):
            assert (p == 0.5).all()
        elif name.endswith("state_mixing"):
            assert p == 0


@needs_physicsnemo
def test_param_map_covers_every_torch_parameter(model_pair):
    torch_model, jax_model, _ = model_pair
    names = param_names(jax_model)
    torch_names = {n for n, _ in torch_model.named_parameters()}
    if jax_model.context_builder.context_dim == 0:
        # Without a context, the reference still carries the cross-attention
        # parameters, the keys and values with zero input features.
        unused = {n for n in torch_names if re.search(r"Attn\.(cross_|state_mix)", n)}
        assert len(unused) == 7 * len(jax_model.blocks)
        torch_names -= unused

    assert len(names) == len(set(names))
    assert set(names) == torch_names


@needs_physicsnemo
def test_parity_forward_and_gradients(model_pair):
    """Outputs, and the gradients with respect to every parameter and input."""
    torch_model, jax_model, inputs = model_pair
    inputs_t = jax.tree.map(lambda t: t.requires_grad_(), to_torch(inputs))

    torch_model.zero_grad()
    expected = torch_model(**inputs_t)
    rng = np.random.default_rng(2)
    weights = jax.tree.map(lambda o: rng.standard_normal(o.shape), expected)
    sum(
        (o * w).sum() for o, w in zip(as_tuple(expected), as_tuple(to_torch(weights)))
    ).backward()

    def loss(model_and_inputs):
        model, inputs = model_and_inputs
        out = call(model, inputs)
        terms = jax.tree.map(lambda o, w: jnp.sum(o * w), out, to_jax(weights))
        return sum(jax.tree.leaves(terms)), out

    (grads, input_grads), got = eqx.filter_grad(loss, has_aux=True)(
        (jax_model, to_jax(inputs))
    )
    assert jax.tree.structure(got) == jax.tree.structure(expected)
    for g, e in zip(jax.tree.leaves(got), jax.tree.leaves(expected)):
        assert_close(g, e)

    expected_grads = from_torch(jax_model, torch_model, grad=True)
    got_leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array))
    expected_leaves = jax.tree.leaves(eqx.filter(expected_grads, eqx.is_inexact_array))
    assert len(got_leaves) == len(expected_leaves)
    for g, e in zip(got_leaves, expected_leaves):
        assert_close(g, np.asarray(e))
    # No gradient for the two temperatures outside the range of the clamp.
    temperature_grad = np.asarray(grads.blocks[0].attn.temperature)
    assert not temperature_grad[0, 0, :2].any() and temperature_grad[0, 0, 2:].all()

    expected_input_grads = jax.tree.map(lambda t: t.grad, inputs_t)
    assert jax.tree.structure(input_grads) == jax.tree.structure(expected_input_grads)
    for g, e in zip(
        jax.tree.leaves(input_grads), jax.tree.leaves(expected_input_grads)
    ):
        assert_close(g, e)
        assert np.asarray(g).any()


@needs_physicsnemo
def test_parity_at_initialization():
    """Unperturbed, every temperature sits on the lower bound of its clamp, where
    this port passes the gradient, as PyTorch did up to 2.13 and no longer does.
    The reference therefore gets its temperatures one rounding error inside the
    range, which gives it these gradients under any PyTorch."""
    config = CONFIGS["local"]
    torch.manual_seed(3)
    torch_model = make_torch_model(config, perturb=False)

    def is_temperature(name):
        return name.endswith("temperature")

    with torch.no_grad():
        for name, p in torch_model.named_parameters():
            if is_temperature(name):
                assert (p == 0.5).all()
                p.copy_(torch.nextafter(p, torch.ones_like(p)))
    jax_model = from_torch(make_jax_model(config, jr.key(0)), torch_model)
    jax_model = jax.tree_util.tree_map_with_path(
        lambda path, leaf: (
            jnp.full_like(leaf, 0.5) if is_temperature(torch_name(path)) else leaf
        ),
        jax_model,
    )
    inputs = make_inputs(config)

    torch_model(**to_torch(inputs)).square().sum().backward()
    grads = eqx.filter_grad(lambda m: jnp.sum(call(m, to_jax(inputs)) ** 2))(jax_model)

    expected = from_torch(jax_model, torch_model, grad=True)
    names = param_names(jax_model)
    got_leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array))
    expected_leaves = jax.tree.leaves(eqx.filter(expected, eqx.is_inexact_array))
    assert sum(map(is_temperature, names)) == 6
    for name, g, e in zip(names, got_leaves, expected_leaves, strict=True):
        assert_close(g, np.asarray(e))
        if is_temperature(name):
            assert np.asarray(g).all()


@needs_physicsnemo
def test_parity_in_float32():
    """Single precision, which the float64 mode of this file otherwise hides: the
    model must neither leave it nor lose the agreement."""
    config = CONFIGS["local"]
    torch.manual_seed(0)
    torch_model = make_torch_model(config)
    jax_model = from_torch(make_jax_model(config, jr.key(0)), torch_model)
    inputs = make_inputs(config)

    def to_float32(tree):
        return jax.tree.map(
            lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, tree
        )

    with torch.no_grad():
        expected = torch_model.float()(
            **jax.tree.map(lambda t: t.float(), to_torch(inputs))
        )
    got, grads = eqx.filter_value_and_grad(lambda m, i: jnp.sum(call(m, i) ** 2))(
        to_float32(jax_model), to_float32(to_jax(inputs))
    )
    out = call(to_float32(jax_model), to_float32(to_jax(inputs)))

    assert out.dtype == jnp.float32
    assert got.dtype == jnp.float32
    assert all(g.dtype == jnp.float32 for g in jax.tree.leaves(grads))
    assert_close(out, expected, tol=1e-4)


@needs_physicsnemo
def test_parity_without_the_context(model_pair):
    """A model built for a context, called without any, only self-attends."""
    torch_model, jax_model, inputs = model_pair
    if jax_model.context_builder.local_extractors is not None:
        pytest.skip("the local features need the geometry")
    inputs = {"local_embedding": inputs["local_embedding"]}

    with torch.no_grad():
        expected = torch_model(**to_torch(inputs))

    assert_close(call(jax_model, to_jax(inputs)), expected)


@pytest.fixture(scope="module", params=["context", "concat_project"])
def attention_pair(request):
    """The block-0 attention of each model (with the clamped temperatures), an
    input and a context."""
    config = CONFIGS[request.param]
    torch.manual_seed(0)
    torch_model = make_torch_model(config)
    jax_model = from_torch(make_jax_model(config, jr.key(0)), torch_model)
    torch.manual_seed(2)
    head_dim = config["n_hidden"] // config["n_head"]
    x = torch.randn(BATCH, NUM_POINTS[0], config["n_hidden"], dtype=torch.float64)
    context = torch.randn(BATCH, config["n_head"], 5, 2 * head_dim, dtype=torch.float64)
    return torch_model.blocks[0].Attn, jax_model.blocks[0].attn, x, context


def torch_attention_stages(attn, x, context):
    """The reference `_gale_forward_impl` for one input, returning every stage."""
    x_mid, fx_mid = attn.project_input_onto_slices(x)
    weights, tokens = attn._compute_slices_from_projections(
        attn.in_project_slice(x_mid), fx_mid
    )
    self_tokens = attn._compute_slice_attention_sdpa(tokens)
    cross_tokens = attn.compute_slice_attention_cross([tokens], context)[0]
    mixed = _mix_self_and_cross(
        self_tokens,
        cross_tokens,
        attn.state_mixing_mode,
        state_mixing=getattr(attn, "state_mixing", None),
        concat_project=getattr(attn, "concat_project", None),
    )
    out = attn._project_attention_outputs(mixed, weights)
    return weights, tokens, self_tokens, cross_tokens, mixed, out


@needs_physicsnemo
def test_parity_attention_stages(attention_pair):
    """Pin each stage separately, so that a regression localizes itself."""
    torch_attn, jax_attn, x, context = attention_pair
    with torch.no_grad():
        stages = torch_attention_stages(torch_attn, x, context)
        weights_t, tokens_t, self_t, cross_t, mixed_t, out_t = stages
        # The staging is the reference forward.
        assert_close(out_t, torch_attn((x,), context)[0])
        self_only_t = torch_attn((x,))[0]
    x, context, key = jnp.asarray(t2n(x)), jnp.asarray(t2n(context)), jr.key(0)

    weights, tokens = jax_attn.slice(x)
    assert_close(weights, weights_t)
    assert_close(tokens, tokens_t)

    self_tokens = jax_attn.self_attend(tokens)
    assert_close(self_tokens, self_t)

    cross_tokens = jax_attn.cross_attend(tokens, context)
    assert_close(cross_tokens, cross_t)

    mixed = jax_attn.mix(self_tokens, cross_tokens)
    assert_close(mixed, mixed_t)

    assert_close(jax_attn.deslice(mixed, weights, key=key, inference=True), out_t)
    assert_close(jax_attn(x, context, key=key, inference=True), out_t)
    assert_close(jax_attn(x, key=key, inference=True), self_only_t)


@needs_physicsnemo
def test_parity_context():
    """The context, part by part: per stream and scale, the geometry, the global
    embedding."""
    config = CONFIGS["multi_stream"]
    torch.manual_seed(0)
    torch_model = make_torch_model(config)
    jax_model = from_torch(make_jax_model(config, jr.key(0)), torch_model)
    inputs = make_inputs(config)
    head_dim = config["n_hidden"] // config["n_head"]
    num_parts = len(config["radii"]) * len(config["functional_dim"]) + 2

    with torch.no_grad():
        t = to_torch(inputs)
        context_t, local_t, _ = torch_model.context_builder.build_context(
            t["local_embedding"],
            t["local_positions"],
            t["geometry"],
            t["global_embedding"],
        )
    j = to_jax(inputs)
    context, local = jax_model.context_builder(
        j["local_positions"],
        geometry=j["geometry"],
        global_embedding=j["global_embedding"],
    )

    shape = (BATCH, config["n_head"], config["slice_num"], num_parts * head_dim)
    assert context.shape == shape
    for i in range(num_parts):
        part = slice(i * head_dim, (i + 1) * head_dim)
        assert_close(context[..., part], context_t[..., part])
    assert len(local) == len(local_t) == 2
    for got, expected in zip(local, local_t):
        assert_close(got, expected)
