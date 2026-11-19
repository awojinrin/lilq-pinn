# Halton points for the Poisson–Boltzmann networks (Addendum 3)

`halton_seed42.npz` holds the interior collocation points of the
Poisson–Boltzmann networks (`problems/poisson_boltzmann_nn.py`, Package 5,
Addendum 3, Section 3.3). It contains the first 49,000 points of the scrambled
Halton sequence of seed 42 (the collocation seed of every network run) that lie
inside the domain:

| Key | Contents |
|---|---|
| `x`, `y` | the points, in order (49,000 each) |
| `seed` | the scrambling seed (42) |
| `n` | the number of points (49,000 = 10 P at P = 4,900) |
| `scipy_version` | the SciPy version that drew them (1.17.0) |

The draw comes from `pb.halton(49000, 42)`, written by
`experiments.a3_networks.draw_points()` on the laptop. A network at size P
takes the first 10 P points; the deep network takes the first 30,250 (P = 3,025).

**Why the points are shipped:** as for Packages 4 and 5 (`data/package4`,
`data/package5`). Scrambled Halton points can depend on the SciPy version, so
the runs read this draw instead of drawing on the cluster. Grace's SciPy
(1.13.1) reproduced the shipped draws of seeds 0 to 2 exactly in both packages.
The Addendum 3 jobs compare seed 42 again as a record.
