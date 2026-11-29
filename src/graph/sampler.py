"""Causal NeighborLoader for phase graphs.

Causal protocol
---------------
* Every node type has an int64 ``time`` attribute.
* Edges may carry ``timestamp``; node-level temporal sampling uses
  ``time_attr="time"``.
* The benchmark protocol allows same-second neighbors:
      t_src <= t_dst
  Therefore ``strict_time=False`` is the default and input_time equals
  the seed transaction time.
* ``strict_time=True`` is retained only as an optional strict-past mode:
      t_src < t_dst
  It must not be enabled in the main benchmark protocol.
* Temporal sampling is disjoint: each seed owns its subgraph.

Backend requirement
-------------------
Temporal disjoint sampling requires ``pyg-lib``. We raise instead of
silently falling back to a non-temporal sampler.

``y_true`` is stripped from every mini-batch unless
``expose_true_labels=True``.
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import torch
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

from src.graph.builder import TXN

TIME_ATTR = "time"
TEMPORAL_STRATEGIES = ("uniform", "last")


class CausalityError(AssertionError):
    """A sampled mini-batch contains a node or edge from its seed's future."""


def has_pyg_lib() -> bool:
    import torch_geometric.typing as pyg_typing

    return bool(getattr(pyg_typing, "WITH_PYG_LIB", False))


def require_pyg_lib() -> None:
    if not has_pyg_lib():
        raise ImportError(
            "Temporal NeighborLoader needs 'pyg-lib' "
            "(torch-sparse cannot do disjoint/temporal sampling). "
            "Install the wheel matching your torch/CUDA build. "
            "Refusing to fall back to a non-temporal sampler."
        )


class DropAttributes:
    """Remove selected attributes from a node type."""

    def __init__(
        self,
        names: Sequence[str],
        node_type: str = TXN,
    ) -> None:
        self.names = tuple(names)
        self.node_type = node_type

    def __call__(self, batch: HeteroData) -> HeteroData:
        store = batch[self.node_type]

        for name in self.names:
            if name in store:
                del store[name]

        return batch


class ComposeTransforms:
    """Apply batch transforms in order."""

    def __init__(
        self,
        steps: Sequence[Callable[[HeteroData], HeteroData]],
    ) -> None:
        self.steps = list(steps)

    def __call__(self, batch: HeteroData) -> HeteroData:
        for step in self.steps:
            batch = step(batch)

        return batch


def _validate_graph_for_sampling(
    data: HeteroData,
    input_type: str,
) -> None:
    if input_type not in data.node_types:
        raise KeyError(
            f"Seed node type '{input_type}' not in graph."
        )

    for nt in data.node_types:
        t = data[nt].get(TIME_ATTR)

        if t is None:
            raise ValueError(
                f"Node type '{nt}' has no '{TIME_ATTR}'; "
                "temporal sampling needs it on every node type."
            )

        if t.dtype != torch.long:
            raise ValueError(
                f"'{nt}.{TIME_ATTR}' must be int64 "
                f"(got {t.dtype})."
            )

    if any(TIME_ATTR in store for store in data.edge_stores):
        raise ValueError(
            "Edges must not carry 'time'; use 'timestamp'. "
            "PyG temporal sampling uses node-level 'time'."
        )


def make_seed_time(
    data: HeteroData,
    seed_idx: Tensor,
    strict_time: bool = False,
    input_type: str = TXN,
) -> Tensor:
    """Return the temporal cutoff passed to NeighborLoader.

    Main benchmark protocol:
        strict_time=False -> input_time = seed_time
        sampled neighbors satisfy t_src <= t_dst.

    Optional strict-past protocol:
        strict_time=True -> input_time = seed_time - 1
        with integer-second timestamps, sampled neighbors satisfy
        t_src < t_dst.
    """
    t = data[input_type][TIME_ATTR][seed_idx]

    if strict_time:
        return t - 1

    return t.clone()


def build_neighbor_loader(
    data: HeteroData,
    num_neighbors: Sequence[int] | Mapping[object, Sequence[int]],
    batch_size: int,
    *,
    seed_mask: Tensor | None = None,
    shuffle: bool = False,
    strict_time: bool = False,
    temporal_strategy: str = "uniform",
    num_workers: int = 0,
    drop_last: bool = False,
    expose_true_labels: bool = False,
    input_type: str = TXN,
    batch_transforms: Sequence[
        Callable[[HeteroData], HeteroData]
    ] = (),
    check_backend: bool = True,
    **loader_kwargs,
) -> NeighborLoader:
    """Create a temporal, disjoint NeighborLoader.

    Args:
        data:
            A phase graph from GraphBuilder.build().
        num_neighbors:
            Fan-out per hop, e.g. [15, 10], or a dict keyed by edge type.
        batch_size:
            Number of seed transactions per mini-batch.
        seed_mask:
            Boolean mask over input_type nodes.
        shuffle:
            Whether to shuffle seed nodes.
        strict_time:
            False (default): allow same-time neighbors, t_src <= t_dst.
            True: strict-past neighbors only, t_src < t_dst.
        temporal_strategy:
            "uniform" or "last".
        expose_true_labels:
            Keep y_true in batches (evaluation/oracle only).
        batch_transforms:
            Transforms applied before y_true is stripped.
        check_backend:
            Raise if pyg-lib is unavailable.
    """
    if temporal_strategy not in TEMPORAL_STRATEGIES:
        raise ValueError(
            f"temporal_strategy must be one of {TEMPORAL_STRATEGIES}."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")

    if isinstance(num_neighbors, Sequence):
        if len(num_neighbors) == 0 or any(
            int(k) <= 0 for k in num_neighbors
        ):
            raise ValueError(
                "num_neighbors must be a non-empty list "
                "of positive integers."
            )

    if check_backend:
        require_pyg_lib()

    _validate_graph_for_sampling(data, input_type)

    if seed_mask is None:
        seed_mask = data[input_type].get("seed_mask")

        if seed_mask is None:
            raise ValueError(
                "No seed_mask given and the graph has none."
            )

    seed_idx = torch.nonzero(
        seed_mask,
        as_tuple=False,
    ).view(-1)

    if seed_idx.numel() == 0:
        raise ValueError("No seed nodes selected.")

    input_time = make_seed_time(
        data=data,
        seed_idx=seed_idx,
        strict_time=strict_time,
        input_type=input_type,
    )

    steps = list(batch_transforms)

    if not expose_true_labels:
        steps.append(
            DropAttributes(
                ("y_true",),
                node_type=input_type,
            )
        )

    transform = None

    if len(steps) == 1:
        transform = steps[0]
    elif len(steps) > 1:
        transform = ComposeTransforms(steps)

    return NeighborLoader(
        data,
        num_neighbors=(
            list(num_neighbors)
            if not isinstance(num_neighbors, Mapping)
            else dict(num_neighbors)
        ),
        input_nodes=(input_type, seed_idx),
        input_time=input_time,
        time_attr=TIME_ATTR,
        temporal_strategy=temporal_strategy,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        transform=transform,
        **loader_kwargs,
    )


def verify_batch_causality(
    batch: HeteroData,
    *,
    strict_time: bool = False,
    input_type: str = TXN,
) -> None:
    """Assert that sampled nodes and edges are not from the future.

    The node-level cutoff is the input_time passed to NeighborLoader.

    For strict_time=False:
        sampled node time <= seed transaction time.

    For strict_time=True:
        sampled node time < seed transaction time.

    Edge timestamps are checked against the actual seed transaction
    time. This allows a seed's own transaction edges to have the
    same timestamp as the seed.
    """
    store = batch[input_type]
    bs = int(store.batch_size)

    seed_time = store.seed_time

    if seed_time.numel() != bs:
        raise CausalityError(
            "seed_time and batch_size disagree."
        )

    if bs > store[TIME_ATTR].numel():
        raise CausalityError(
            "batch_size exceeds the number of seed-type nodes."
        )

    # Actual transaction time, not the possibly shifted input_time.
    actual_seed_time = store[TIME_ATTR][:bs]

    # Check sampled node times against the sampler cutoff.
    for nt in batch.node_types:
        ns = batch[nt]

        if "batch" not in ns:
            raise CausalityError(
                f"'{nt}' has no subgraph ids: "
                "sampling was not disjoint/temporal."
            )

        sub = ns.batch
        times = ns[TIME_ATTR]

        if sub.numel() != times.numel():
            raise CausalityError(
                f"'{nt}': batch ids and node times disagree."
            )

        if sub.numel() and (
            int(sub.min()) < 0 or int(sub.max()) >= bs
        ):
            raise CausalityError(
                f"'{nt}' contains invalid subgraph ids."
            )

        node_cutoff = torch.minimum(seed_time, actual_seed_time)
        if strict_time:
            later = (times > node_cutoff[sub]) | (times >= actual_seed_time[sub])
        else:
            later = times > node_cutoff[sub]

        # The first bs nodes of input_type are the seeds themselves.
        if nt == input_type:
            later[:bs] = False

        if later.any():
            raise CausalityError(
                f"{int(later.sum())} '{nt}' node(s) "
                "later than their seed."
            )

    # Check edge timestamps against the actual seed transaction time.
    # Same-time transaction edges are allowed by the <= protocol.
    for et in batch.edge_types:
        es = batch[et]

        if "timestamp" not in es:
            continue

        if es.edge_index.numel() == 0:
            continue

        src_type, _, dst_type = et
        src_index = es.edge_index[0]
        dst_index = es.edge_index[1]

        dst_batch = batch[dst_type].batch
        sub = dst_batch[dst_index]

        if sub.numel() != es.timestamp.numel():
            raise CausalityError(
                f"Edge type {et}: timestamp and edge count disagree."
            )

        if strict_time:
            seed_incident = torch.zeros_like(es.timestamp, dtype=torch.bool)
            if src_type == input_type:
                seed_incident = seed_incident | (src_index < bs)
            if dst_type == input_type:
                seed_incident = seed_incident | (dst_index < bs)
            bad_edge = torch.where(
                seed_incident,
                es.timestamp > actual_seed_time[sub],
                es.timestamp >= actual_seed_time[sub],
            )
        else:
            bad_edge = es.timestamp > actual_seed_time[sub]

        if bad_edge.any():
            raise CausalityError(
                f"Edge type {et}: edge later than the seed."
            )


__all__ = [
    "CausalityError",
    "DropAttributes",
    "ComposeTransforms",
    "has_pyg_lib",
    "require_pyg_lib",
    "make_seed_time",
    "build_neighbor_loader",
    "verify_batch_causality",
]