# Fast simulation

`BlendingSimulatorFast` drops cubes on a square height grid and lets each one fall to lower neighbors until it rests. It is the default
simulator of `BslBlendingSimulator` and of the C++ command line program, which is part of
[blending-simulation](https://github.com/jcbachmann/blending-simulation) and not of the pip packages.

## Model

The bed is a grid of square columns, one particle size $s = \mathrm{ppm3}^{-1/3}$ wide, and every column holds a stack of cubes of edge
$s$. Its height $h$ counts the cubes in it. A particle is dropped on the column of its drop position and then falls step by step:

1. With the eight likelihood $p_8$, the step considers all 8 neighbors of the column (sides and diagonals); otherwise only the 4 side
   neighbors.
2. The neighbors are searched in a random rotation of a fixed order, and the particle moves to the lowest one if it is lower than the
   current column (the first of several equally low ones).
3. If no neighbor is lower, the particle rests: $h \leftarrow h + 1$.

One random number decides both the number of directions and the rotation of a step. With only side neighbors, piles become square
pyramids; with diagonals, octagonal cones. The mix of the two gives roughly round piles, see [the overview](index).

## Parameters

`eightLikelihood` (`eight` in `BslBlendingSimulator`, `--eight` on the command line)
: The likelihood $p_8$ of a step with 8 directions. By default (since release 2026.4) it is fitted to the detailed simulation for the
  particle size: 0.60, 0.60, 0.70, 0.75, 0.80 and 0.85 at 1, 4, 16, 64, 256 and 1,024 particles per m³, linear in
  $\log_4 \mathrm{ppm3}$ in between and constant outside. The fit uses Chevron, optimized and random depositions on a 59 m by 20 m bed.
  Releases up to 2026.3 used 0.87 at every particle size; pass `eight=0.87` to reproduce their results.

`eightHeightScale` (`eight_height_scale`, since 2026.4)
: If positive, replaces the constant likelihood with one that grows with the height $h_0$ of the column a particle is dropped on,
  counted in particles:

  $$
  p_8 = \max\left(0,\ 1 - \frac{c}{h_0}\right).
  $$

  The value 6.5 keeps round 45° piles from 16 particles per m³ up, at every resolution and pile size. 0 (the default) keeps the
  constant likelihood.

`seed`
: The seed of the random numbers. Without it, every run draws its own seed and cannot be repeated.

```{image} ../_generated/figures/sim_fast_eight.png
:class: only-light
:alt: The fitted eight likelihood rises from 0.60 at 1 particle per cubic meter to 0.85 at 1,024, below the constant 0.87 of older releases.
```

```{image} ../_generated/figures/sim_fast_eight-dark.png
:class: only-dark
:alt: The fitted eight likelihood rises from 0.60 at 1 particle per cubic meter to 0.85 at 1,024, below the constant 0.87 of older releases.
```

*The default eight likelihood, fitted to the detailed simulation at the marked levels, and the constant of releases up to 2026.3.*

## Behavior

**The angle of repose is not a parameter.** It follows from the eight likelihood, and with a constant likelihood also from the
resolution and the size of the pile: the likelihood is tried at every step, and a particle takes more steps on a finer grid and on a
larger pile, so piles steepen with `ppm3`. A 500 m³ pile stands at about 42° with 16 particles per m³ and about 47° with 4,096. The
likelihood scaled with the height keeps the expected number of 4-direction steps per particle the same and with it the angle. The pile
of the [overview](index) (500 m³, 8 particles per m³, fitted likelihood 0.65) stands at about 42.6°.

**The fitted likelihood matches the detailed simulation, not a fixed angle.** With it, the fast simulation agrees with the detailed one
about equally well at every level from 16 particles per m³ up; the constant 0.87 was right only at 1,024.

**Results are random.** Two seeds give different piles, and the reclaimed material differs accordingly. Average over several seeds
when comparing depositions, or use a deterministic simulator.

**Reclaiming.** A particle at the column center $x$ and height $y$ is reclaimed at $p = x - y/\tan\alpha$ and spread over the slices
the reclaimer face cuts the cube in. The slices are one particle size wide.

## Cost

The cost grows with the number of particles and the steps each one falls. A Chevron stockpile of 2,500 m³ takes milliseconds to stack
and reclaim with 0.5 m particles (20,000 particles) and on the order of a second with 0.1 m particles (2.5 million); see
[the cost figure](index.md#cost). One random number is drawn per fall step, from a fast generator (xoshiro256++).

## Limits

* The grid has only 8 directions, so piles are octagonal rather than round, most visibly at coarse resolutions.
* The angle of repose drifts with the resolution and the pile size unless `eight_height_scale` is set.
* The random fall makes the results noisy; derivatives with respect to the drop positions do not exist.
* The bed has walls: particles never leave it and pile up at its edges.
