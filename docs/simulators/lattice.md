# Lattice simulation

`BlendingSimulatorLattice` places spherical particles on a hexagonal close-packed (HCP) lattice. A particle comes to rest where it is
supported from below, by a rule that depends only on which lattice sites are filled, so the simulation is deterministic.

## Model

The lattice is made of layers of triangular lattices stacked in the order ABAB. Every site rests on three sites of the layer below. A
dropped particle starts on the highest free site above its drop position that touches the pile and falls:

1. If all three sites below it are filled (or lie outside the bed), it rests.
2. Otherwise it moves to the free site below that lies closest to its drop position.

On the uncompressed lattice a pile is a hexagonal pyramid: every two layers its level sets shrink by a regular hexagon of one diameter
side. The cone of the same height and volume has a slope of

$$
\tan\theta_\mathrm{native} = \frac{4}{3}\sqrt{\frac{\pi}{\sqrt{3}}}, \qquad \theta_\mathrm{native} = 60.89°,
$$

with the faces steeper (62.06°) and the edges flatter (58.52°). Since the resting rule depends only on which sites are filled,
compressing the lattice vertically keeps every pile and scales all slopes. The simulation compresses it by
$k = \tan 45° / \tan\theta_\mathrm{native}$, so that the equivalent cone stands at 45°; the faces then stand at 46.4° and the edges at
42.3°. The particles become spheroids that keep the particle volume $1/\mathrm{ppm3}$: with the close-packed volume $d^3/\sqrt{2}$ per
sphere of diameter $d$, compressed by $k$,

$$
d = \left(\frac{\sqrt{2}}{k \, \mathrm{ppm3}}\right)^{1/3},
$$

$1.36\,s$ for the particle size $s = \mathrm{ppm3}^{-1/3}$, so about 0.68 m at 8 particles per m³. Rows of the lattice lie
$\frac{\sqrt{3}}{2} d$ ($1.18\,s$) apart across the bed, layers $\sqrt{2/3}\, d\, k$ apart in height.

## Parameters

The lattice simulation has no parameters of its own: `lattice=True` in Python, `--lattice` on the C++ command line (part of
[blending-simulation](https://github.com/jcbachmann/blending-simulation), not of the pip packages), and the common bed size, reclaim
angle and `ppm3`. The angle of repose of 45° is fixed (other angles exist in C++ for tests only).

## Behavior

**Deterministic.** The same input always gives the same pile, without a seed.

**Hexagonal piles.** A pile of one point is a hexagonal pyramid with its faces 4° steeper than its edges. Its slope over all directions,
measured on the 500 m³ pile of the [overview](index), is about 44.1°.

**Reclaiming.** Each particle, taken as a box of its diameter and height, is reclaimed at the position of its center and spread over
the slices the reclaimer face cuts it in. The slices are one diameter wide.

**Walls.** Sites outside the bed act as filled sites, so the pile leans against the bed's edges. A particle that finds no free site on
the bed is left out.

## Cost

About the same per particle as the [fast simulation](fast): a Chevron stockpile of 2,500 m³ with 0.5 m particles takes milliseconds to
stack and reclaim, see [the cost figure](index.md#cost).

## Limits

* Piles are hexagonal, with faces and edges at different slopes; the orientation of the hexagon is fixed by the lattice.
* No circular stockpiles.
* The particle positions are quantized to the lattice, so the results change in steps as a drop position moves.
