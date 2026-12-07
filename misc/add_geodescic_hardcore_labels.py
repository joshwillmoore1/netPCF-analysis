
import numpy as np
import networkx as nx
import spacenet as sn


def add_geodesic_hardcore_labels(
    G,
    exclusion_radius=150,
    seed=15,
    label_name="hc_pattern",
    position_attr="position",
):
    """
    Assign A labels using geodesic random sequential inhibition.

    Every pair of A nodes has shortest-path distance >=
    exclusion_radius.

    All other nodes are labelled B.
    """

    rng = np.random.default_rng(seed)

    nodes = list(G.nodes)
    positions = {
        node: np.asarray(G.nodes[node][position_attr], dtype=float)
        for node in nodes
    }

    # Assign physical lengths to graph edges.
    H = G.copy()

    for u, v in H.edges:
        H[u][v]["physical_length"] = float(
            np.linalg.norm(positions[u] - positions[v])
        )

    # Random sequential inhibition.
    available = set(nodes)
    selected = []

    for node in rng.permutation(nodes):

        if node not in available:
            continue

        selected.append(node)

        # Exclude all nodes within R network distance.
        nearby = nx.single_source_dijkstra_path_length(
            H,
            node,
            cutoff=exclusion_radius,
            weight="physical_length"
        )

        available.difference_update(nearby.keys())

    selected_set = set(selected)

    labels = np.array([
        "A" if node in selected_set else "B"
        for node in nodes
    ])

    sn.utils.add_node_labels(
        G,
        labels,
        node_label_name=label_name
    )

    return labels, selected

