# Detailed simulation

`BlendingSimulatorDetailed` simulates stacking with the discrete element method (DEM): every particle is a sphere that leaves the
stacker, falls, collides, slides and rolls on the pile and comes to rest. Reclaiming then cuts the settled pile at the reclaim angle. It
is the physically most complete and by far the most expensive simulator, the reference the others are compared with. Since release
2026.3 it uses its own DEM engine without external dependencies; releases up to 2026.2 used a rigid-body simulation with Bullet instead.

## Model

### Particles

Each particle stands for $V = 1/\mathrm{ppm3}$ m³ of bulk material, a coarse-grained parcel as is usual for DEM at the scale of
stockpiles. The radii are uniform within $\pm\sigma$ (`sizeSpread`, 10 %) around a mean $\bar r$ chosen so that the solid volume of the
particles is the packing fraction $\phi$ (`packingFraction`, 0.6) of the stacked bulk volume:

$$
\bar r = \left(\frac{3\,\phi\,V}{4\pi\,(1 + \sigma^2)}\right)^{1/3}.
$$

The settled pile then takes up about the stacked volume. At 0.5 m particles ($\mathrm{ppm3} = 8$) the mean diameter is about 0.52 m.

### Contacts

The contact model is the standard soft-sphere model of DEM codes:

* **Normal:** Hertz contact with viscous damping proportional to $\sqrt{\text{stiffness} \times \text{mass}}$, so that the coefficient of
  restitution does not depend on the impact speed. The damping is solved so that a head-on impact has exactly the given restitution.
  No attraction.
* **Tangential:** Mindlin's no-slip stiffness with damping, an elastic shear displacement kept over the lifetime of the contact, and
  Coulomb's friction limit. The elastic part is what lets a static pile hold a slope.
* **Rolling and twisting:** the elastic-plastic spring-dashpot model of Ai, Chen, Rotter and Ooi, "Assessment of rolling resistance
  models in discrete element simulations", Powder Technology 206(3), 269-282, 2011,
  [doi:10.1016/j.powtec.2010.09.030](https://doi.org/10.1016/j.powtec.2010.09.030), which lets spheres behave like irregular
  particles. The torque grows with the relative rotation up to `rollingFriction` times the effective radius times the normal force. It
  also resists twisting about the contact normal.
* **Ground:** the plane $y = 0$, with the same model.

Both particles of a contact receive exactly opposite forces, so momentum is conserved.

### Stacker

The material of each drop is released at the flow rate (`flowRate`, bulk m³/s) from a discharge `dischargeHeight` above the pile surface
at the stacker position: the boom luffs with the pile. The stream leaves the belt at `beltSpeed` along +z, over `beltWidth` in x, and is
aimed so that its center lands at the stacker position. It delivers the flow exactly at every particle size and is about the same size
at all particle sizes (about 1 m along z, the belt width in x). The flow rate sets the simulated time: 2,500 m³ at 1 m³/s take 2,500 s.

### Numerics

Semi-implicit Euler integration with a fixed time step of `timeStepFactor` (0.15) times the Rayleigh time of the smallest particle.
Particles slower than `restVelocity` for `restTime` fall asleep: they still support their neighbors but are not moved until a faster
particle touches them. Sleeping particles buried three diameters below the surface are fixed for good. The computing time thus goes to
the material in motion, a few hundred to a few thousand particles near the stream.

### Reclaiming

As in the other simulators, each particle is reclaimed where the face at the reclaim angle meets its center, spread over the slices the
face cuts it in (a box of its diameter), with its exact share of the stacked volume. The slices are one particle size wide.

## Parameters

`DetailedParameters` in C++, `detailed_parameters={...}` with the snake_case names in Python (for example `rolling_friction`), the
options in parentheses on the C++ command line, which is part of [blending-simulation](https://github.com/jcbachmann/blending-simulation)
and not of the pip packages.

| Parameter | Default | Meaning |
|---|---|---|
| `flowRate` (`--flow`) | 1 m³/s | Stacker flow; sets the simulated time |
| `dischargeHeight` (`--dischargeheight`) | 1.5 m | Height of the discharge above the pile |
| `beltSpeed` (`--beltspeed`) | 1 m/s | Horizontal speed of the discharged material along +z |
| `beltWidth` (`--beltwidth`) | 1.5 m | Width of the stream in x |
| `packingFraction` (`--packing`) | 0.6 | Solid fraction of the settled pile; sizes the particles |
| `sizeSpread` (`--sizespread`) | 0.1 | Relative spread of the radii |
| `density` (`--density`) | 2,600 kg/m³ | Density of the particle solid |
| `youngsModulus` (`--youngsmodulus`) | 2e8 Pa | Reduced stiffness, as common in DEM: overlaps of 1 to 2 % at the bottom of a 10 m pile |
| `poissonRatio` (`--poisson`) | 0.25 | |
| `restitution` (`--restitution`) | 0.3 | |
| `friction` (`--friction`) | 0.6 | Sliding friction between particles and with the ground |
| `rollingFriction` (`--rollingfriction`) | 0.4 | Rolling resistance; sets the angle of repose |
| `rollingDamping` (`--rollingdamping`) | 0.3 | Damping ratio of the rolling resistance |
| `timeStepFactor` (`--timestepfactor`) | 0.15 | Time step per Rayleigh time |
| `restVelocity`, `restTime` (`--restvelocity`, `--resttime`) | 0.05 m/s, 0.5 s | Sleeping |
| `skinFactor` (`--skinfactor`) | 0.4 | Skin of the neighbor pair list per largest radius |
| `threads` (`--threads`) | 1 | Threads of one simulation, 0 for all cores |

The material defaults describe a free-flowing bulk material with an angle of repose of about 45°, the angle all simulators here are
built for. `seed` sets the random numbers of the particle sizes and release points.

## Calibration

**Angle of repose.** The rolling resistance sets the angle; sliding friction matters little (0.4, 0.6 and 0.8 give 41.8°, 42.5° and
42.6° at a rolling resistance of 0.3). For a 500 m³ pile with 0.5 m particles (about 4,000):

| `rollingFriction` | 0.1 | 0.2 | 0.3 | 0.4 (default) | 0.5 |
|---|---|---|---|---|---|
| angle of repose | 36.2° | 38.6° | 42.5° | 45.7° ± 0.9° | 46.8° |
| packing fraction | 0.628 | 0.618 | 0.608 | 0.602 | 0.598 |

The pile of the [overview](index), the same setup with seed 1, measures 46.2°.

**Particle size.** Coarse particles pack more densely and form flatter, noisier slopes. With 1 m particles a 500 m³ pile is only about
8 diameters high and stands at about 41.6°; from 0.5 m on, the angle is 45.7° to 46.5° and the reclaimed quality and volume agree with
the finest levels of the fast simulation within the seed-to-seed noise. The packing keeps falling slightly with the particle size (0.60
at 0.5 m, 0.58 from 0.33 m on), so fine piles take up to 4 % more than the stacked volume; set `packingFraction` to 0.58 for particles
of 0.33 m and below.

**Numerics.** Time step factors of 0.1, 0.15 and 0.2 agree; 0.25 and 0.3 are unstable, because the Hertz contacts stiffen under the
weight of the pile. A flow of 2 m³/s or a rest velocity of 0.1 m/s stay within the noise and save time.

## Behavior

**Random, but reproducible.** The particle sizes and release points are random; with a `seed` the run repeats exactly, and the result does
not depend on the number of threads. Between seeds the quality spread (F1) of a Chevron stockpile varies by about 4 % with 1 m particles
and 3 % with 0.5 m particles, the deviation from the ideal stockpile (F2) by 3 % and 0.5 %.

**Physical stacking.** The stream has a width and a horizontal speed, material rolls down the slopes, and the packing is a result. A
horizontal discharge speed of 1 m/s moves a small pile by about 0.4 m along z.

**No walls.** Particles may leave the bed. Material more than a margin (the larger of 5 m and half the bed depth) beyond it is removed and
lost. Less than one particle of volume left over at the end of stacking is not stacked.

**Heights** (`get_heights`) are the top surface of the spheres, every particle raising the cells under it to the height of its cap.

## Cost

Seconds to minutes per run, growing a little faster than the particle count: finer particles need shorter time steps, and more particles
move on the larger surface. Measured during calibration on an 8-core processor:

| Run | 1 thread | 8 threads |
|---|---|---|
| 500 m³ pile, 0.5 m particles | 106 s | 36 s |
| Chevron of 2,500 m³ on a 59 m by 20 m bed, 1 m particles | 43 s | 27 s |
| The same, 0.5 m particles | | 160 s |

One run scales to about 3 threads, since the bookkeeping of the neighbor pairs is serial; several runs side by side scale fully. Use at
most one thread per physical core. [The cost figure](index.md#cost) shows the times measured while building this documentation.

## Limits

* The cost limits it to single runs and small studies; it is not a simulator for optimization loops.
* Particles are parcels of bulk material, not individual lumps, and their sizes are random and independent of the material: segregation
  by lump size is not modeled.
* The angle of repose depends on the particle size by a degree or two; calibrate `rollingFriction` for the particle size used when that
  matters.
* Not available in the Python wheels for macOS: there, `detailed=True` raises a `RuntimeError`.
