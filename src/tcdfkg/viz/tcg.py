from __future__ import annotations
import math
from typing import Dict, Any, Iterable, Optional, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from tcdfkg.causality.tcg import load_tcg
from .utils import ensure_dir, default_figsize


def _tcg_to_nx(tcg: Dict[str, Any]) -> nx.DiGraph:
    G = nx.DiGraph()
    for e in tcg.get("edges", []):
        i, j = int(e["src"]), int(e["dst"])
        G.add_node(i); G.add_node(j)
        G.add_edge(i, j, score=float(e.get("score", 0.0)), lag=int(e.get("lag", 0)))
    return G


def plot_tcg(
    tcg: Dict[str, Any] | str,
    out_path: str,
    top_edges: Optional[int] = 200,
    node_labels: Optional[List[str]] = None,
    layout: str = "kamada_kawai",
    seed: int = 42,
    highlight_top: Optional[int] = 2,
) -> None:
    """
    Vẽ đồ thị TCG: màu & độ dày ∝ score, nhãn cạnh = lag.
    - tcg: dict hoặc path tới tcg.json
    - top_edges: vẽ tối đa bao nhiêu cạnh có score cao nhất (None = tất cả)
    - node_labels: danh sách tên cột (để hiển thị label nút)
    - layout: 'spring' | 'kamada_kawai'
    - highlight_top: số cạnh có score cao nhất sẽ được tô đậm (None hoặc 0 = tắt)
    """
    tcg_obj = load_tcg(tcg) if isinstance(tcg, str) else tcg
    G_full = _tcg_to_nx(tcg_obj)
    if G_full.number_of_edges() == 0:
        raise ValueError("TCG has no edges to plot.")

    # chọn top-k cạnh theo score
    E = [(u, v, d["score"]) for u, v, d in G_full.edges(data=True)]
    E = sorted(E, key=lambda x: x[2], reverse=True)
    highlight_edges: List[Tuple[int, int]] = []
    if highlight_top:
        limit = max(highlight_top, 0)
        highlight_edges = [(u, v) for (u, v, _) in E[:limit]]
    if top_edges is not None:
        keep = set((u, v) for (u, v, _) in E[:top_edges])
        G = G_full.edge_subgraph(keep).copy()
        if highlight_edges:
            highlight_edges = [e for e in highlight_edges if e in keep]
    else:
        G = G_full

    highlight_set = set(highlight_edges)

    # layout
    if layout == "spring":
        pos = nx.spring_layout(G, seed=seed, k=1 / math.sqrt(max(1, G.number_of_nodes())))
    else:
        pos = nx.kamada_kawai_layout(G)

    # node labels
    lab_map = {}
    if node_labels is not None:
        for i, name in enumerate(node_labels):
            if G.has_node(i):
                lab_map[i] = str(name)

    # style từ score
    scores = np.array([d["score"] for _, _, d in G.edges(data=True)], dtype=float)
    if scores.size == 0:
        scores = np.array([0.0])
    smin, smax = float(scores.min()), float(scores.max())
    norm = (scores - smin) / (smax - smin + 1e-12)
    widths = 0.5 + 2.5 * norm
    edge_width_map = {edge: width for edge, width in zip(G.edges(), widths)}

    # vẽ
    plt.figure(figsize=default_figsize(G.number_of_nodes(), base=(10, 8)))
    nx.draw_networkx_nodes(G, pos, node_size=200, node_color="#DDE8F8", linewidths=0.5, edgecolors="#4878CF")
    base_edges = [e for e in G.edges() if e not in highlight_set]
    if base_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=base_edges,
            edge_color="#9CB8FF",
            width=[edge_width_map[e] for e in base_edges],
            arrowsize=10,
            alpha=0.25,
        )

    highlight_edges = [e for e in G.edges() if e in highlight_set]
    if highlight_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=highlight_edges,
            edge_color="#E84A5F",
            width=[edge_width_map[e] + 2.0 for e in highlight_edges],
            arrowsize=18,
            alpha=0.95,
        )

        highlight_nodes = {n for edge in highlight_edges for n in edge}
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=list(highlight_nodes),
            node_color="#FEE2B3",
            node_size=320,
            linewidths=2.0,
            edgecolors="#E84A5F",
        )

    # nhãn nút
    if node_labels is None and G.number_of_nodes() <= 50:
        nx.draw_networkx_labels(G, pos, font_size=8)
    elif node_labels is not None and G.number_of_nodes() <= 100:
        nx.draw_networkx_labels(G, pos, labels=lab_map, font_size=7)

    # nhãn lag trên cạnh (chỉ khi đồ thị nhỏ)
    if G.number_of_edges() <= 80:
        if highlight_set:
            lag_edges = [e for e in G.edges() if e not in highlight_set]
        else:
            lag_edges = list(G.edges())
        if lag_edges:
            edge_labels = {(u, v): G.edges[(u, v)].get("lag", 0) for (u, v) in lag_edges}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)

    if highlight_edges:
        def _node_name(idx: int) -> str:
            if node_labels is None:
                return str(idx)
            return lab_map.get(idx, str(idx))

        hl_labels = {}
        for u, v in highlight_edges:
            delay = G.edges[(u, v)].get("lag", 0)
            hl_labels[(u, v)] = f"{_node_name(u)} → {_node_name(v)}\ndelay={delay}"

        nx.draw_networkx_edge_labels(
            G,
            pos,
            edge_labels=hl_labels,
            font_size=11,

            font_color="#B71C1C",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75),
            label_pos=0.55,
        )

    plt.axis("off")
    ensure_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
