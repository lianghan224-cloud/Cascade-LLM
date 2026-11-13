"""Read-only cross-node communication edges from a parallel grid."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CrossNodeEdge:
    kind: str
    source_rank: int
    target_rank: int
    source_node: str
    target_node: str


def plan_cross_node_edges(grid, node_ids):
    grid = tuple(grid)
    node_ids = tuple(str(node) for node in node_ids)
    if len(grid) != len(node_ids) or not node_ids or any(not node for node in node_ids):
        raise ValueError("one nonempty node ID is required per rank")
    if tuple(rank.rank for rank in grid) != tuple(range(len(grid))):
        raise ValueError("parallel grid ranks must be ordered and contiguous")
    by_coordinate = {
        (rank.dp, rank.pp, rank.ep, rank.tp): rank
        for rank in grid
    }
    if len(by_coordinate) != len(grid):
        raise ValueError("parallel grid has duplicate coordinates")
    ep_count = 1 + max(rank.ep for rank in grid)
    edges = []
    for rank in grid:
        next_stage = by_coordinate.get((rank.dp, rank.pp + 1, rank.ep, rank.tp))
        if next_stage is not None and node_ids[rank.rank] != node_ids[next_stage.rank]:
            edges.append(CrossNodeEdge(
                "pp", rank.rank, next_stage.rank,
                node_ids[rank.rank], node_ids[next_stage.rank],
            ))
        for peer_ep in range(rank.ep + 1, ep_count):
            peer = by_coordinate.get((rank.dp, rank.pp, peer_ep, rank.tp))
            if peer is not None and node_ids[rank.rank] != node_ids[peer.rank]:
                edges.append(CrossNodeEdge(
                    "ep", rank.rank, peer.rank,
                    node_ids[rank.rank], node_ids[peer.rank],
                ))
                edges.append(CrossNodeEdge(
                    "ep", peer.rank, rank.rank,
                    node_ids[peer.rank], node_ids[rank.rank],
                ))
    return tuple(edges)
