
import numpy as np
import networkx as nx
import scipy.sparse as sp

from scipy.integrate import solve_ivp

import spacenet as sn


def add_turing_labels(
    G,
    a=0.1,
    b=0.9,
    D_u=1.0,
    D_v=20.0,
    t_max=500,
    noise=0.02,
    fraction_A=0.3,
    seed=15,
    label_name="turing_label",
    position_attr="position",
    max_step=2.0,
):
    """
    Generate Schnakenberg reaction-diffusion patterns on a
    spatial network and label high-activator nodes A.

    All remaining nodes are labelled B.

    Returns
    -------
    labels : ndarray
        A/B labels aligned with list(G.nodes).
    u : ndarray
        Final activator concentrations.
    v : ndarray
        Final inhibitor concentrations.
    """

    rng = np.random.default_rng(seed)

    nodes = list(G.nodes)
    n = len(nodes)

    if n == 0:
        raise ValueError("Graph has no nodes.")

    # Node coordinates
    positions = np.asarray(
        [G.nodes[node][position_attr] for node in nodes],
        dtype=float
    )

    node_index = {node: i for i, node in enumerate(nodes)}

    # Construct a spatially weighted adjacency matrix.
    rows, cols, weights = [], [], []

    for node_i, node_j in G.edges:

        i = node_index[node_i]
        j = node_index[node_j]

        length = np.linalg.norm(
            positions[i] - positions[j]
        )

        if length <= 0:
            continue

        # Inverse-square weights approximate spatial diffusion.
        weight = 1.0 / length**2

        rows.extend([i, j])
        cols.extend([j, i])
        weights.extend([weight, weight])

    W = sp.csr_matrix(
        (weights, (rows, cols)),
        shape=(n, n)
    )

    # Positive semidefinite graph Laplacian
    degree = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(degree) - W

    # Normalise so diffusion parameters are easier to tune
    positive_degree = degree[degree > 0]

    if len(positive_degree):
        L = L / np.median(positive_degree)

    # Homogeneous equilibrium
    u_star = a + b
    v_star = b / (a + b)**2

    # Small random perturbations
    u0 = u_star + noise * rng.standard_normal(n)
    v0 = v_star + noise * rng.standard_normal(n)

    y0 = np.concatenate([u0, v0])

    def rhs(t, y):

        u = y[:n]
        v = y[n:]

        reaction = u*u*v

        du = (
            a - u + reaction
            - D_u * (L @ u)
        )

        dv = (
            b - reaction
            - D_v * (L @ v)
        )

        return np.concatenate([du, dv])

    solution = solve_ivp(
        rhs,
        (0, t_max),
        y0,
        method="BDF",
        rtol=1e-5,
        atol=1e-7,
        max_step=max_step
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    u = solution.y[:n, -1]
    v = solution.y[n:, -1]

    # Label top fraction of activator concentrations A
    threshold = np.quantile(u, 1 - fraction_A)

    labels = np.where(
        u >= threshold,
        "A",
        "B"
    )

    sn.utils.add_node_labels(
        G,
        labels,
        node_label_name=label_name
    )

    return labels, u, v
