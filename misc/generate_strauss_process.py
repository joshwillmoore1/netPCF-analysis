import numpy as np
from scipy.spatial import cKDTree


def generate_strauss_process(
    region_size=(1000, 1000),
    n_points=50,
    interaction_radius=155,
    gamma=0.01,
    n_iterations=200_000,
    seed=3
):
    """
    Generate a fixed-count Strauss Gibbs point pattern
    using Metropolis-Hastings relocation sampling.

    Parameters
    ----------
    region_size : tuple
        Width and height of observation window.

    n_points : int
        Fixed number of points.

    interaction_radius : float
        Strauss interaction radius.

    gamma : float
        Strauss interaction parameter:
          gamma = 1: conditional uniform process
          gamma = 0: hard-core limit
          0 < gamma < 1: spatial inhibition

    n_iterations : int
        Number of Metropolis-Hastings proposals.

    seed : int
        Random seed.

    Returns
    -------
    points : ndarray, shape (n_points, 2)
        Simulated Strauss point pattern.
    """

    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie between 0 and 1.")

    rng = np.random.default_rng(seed)

    width, height = region_size

    points = rng.uniform(
        [0, 0],
        [width, height],
        size=(n_points, 2)
    )

    R2 = interaction_radius**2

    for iteration in range(n_iterations):

        # Randomly choose a point to relocate.
        i = rng.integers(n_points)

        old_position = points[i].copy()

        # Propose a new location uniformly in the domain.
        new_position = rng.uniform(
            [0, 0],
            [width, height]
        )

        # Count interacting neighbours before and after.
        # Exclude the relocated point itself.
        other_points = np.concatenate(
            [points[:i], points[i+1:]],
            axis=0
        )

        old_count = np.count_nonzero(
            np.sum(
                (other_points - old_position)**2,
                axis=1
            ) < R2
        )

        new_count = np.count_nonzero(
            np.sum(
                (other_points - new_position)**2,
                axis=1
            ) < R2
        )

        delta_S = new_count - old_count

        if gamma == 0:
            accept = delta_S <= 0
        else:
            accept = (
                np.log(rng.random())
                < min(0.0, delta_S * np.log(gamma))
            )

        if accept:
            points[i] = new_position

    return points