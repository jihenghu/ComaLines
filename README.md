# ComaLines

ComaLines is a Python project for submillimeter non-LTE radiative-transfer
modeling in layered cometary comae.

The first target is the ortho-H2O 557 GHz ground-state transition, represented
initially as a two-level system. The project starts with a physically valid
coma state container before adding line transfer, escape probability, and
spectral-grid solvers.

## Current Capabilities

- `Comae`: one-dimensional layered coma object.
- C-contiguous primitive level fractions and conservative level densities.
- Physical property profiles for gas temperature, total density, velocity,
  electron density, and electron temperature.
- Validation for shape, finite values, nonnegative densities/fractions, and
  level-fraction normalization.
- Built-in ortho-H2O 557 GHz two-level transition metadata.
- Context-level transition-rate helpers.
- Line optics, escape-probability transfer, frequency-grid profile averaging,
  and optional PyDISORT-backed transfer.
- Two-level non-LTE population iteration through `MCNonLTESolver`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements.txt
```

PyDISORT is optional. The constant-field and escape-probability examples below
do not require Torch or PyDISORT.

## Usage Flow

Every demo starts by building the physical context, choosing a line, and
computing the transition rates. The radiative-transfer backend can then be
swapped without changing the non-LTE population solver.

```python
import numpy as np

from comalines import (
    DISORTSolver,
    EscapeProbabilitySolver,
    H2O_ORTHO_557_GHZ,
    LineOptics,
    MCNonLTESolver,
    RTSolver,
    make_coma,
    transition_rates_for,
)

ncell = 21
initial_level_fractions = np.tile([0.95, 0.05], (ncell, 1))

coma = make_coma(
    ncell=ncell,
    r_inner=1.0e3,
    r_outer=1.0e8,
    r_h=2.5,
    q=3.0e26,
    level_fractions=initial_level_fractions,
)

line = H2O_ORTHO_557_GHZ
rates = transition_rates_for(coma=coma, line=line)

optics = LineOptics(coma=coma, line=line).evaluate()
print(optics.alpha.shape)  # one opacity value per coma layer
print(optics.tau.shape)    # cumulative optical depth per coma layer
```

After this common setup, choose one of the following transfer cases.

### Constant Radiation Field

Use this when testing the population iteration independent of radiative
transfer.

```python
transfer = RTSolver(default_mean_intensity=0.0)

solution = MCNonLTESolver(
    RTSolver=transfer,
    rates=rates,
    max_iterations=100,
    tolerance=1.0e-5,
    random_seed=1,
).run(coma=coma, line=line)
```

### Escape Probability

Use this for a fast local transfer approximation that does not require
PyDISORT.

```python
transfer = EscapeProbabilitySolver(
    model="LVG sphere",
    background_mean_intensity=0.0,
)

solution = MCNonLTESolver(
    RTSolver=transfer,
    rates=rates,
    max_iterations=100,
    tolerance=1.0e-5,
    random_seed=1,
).run(coma=coma, line=line)
```

### Monochromatic PyDISORT

Use this for the current PyDISORT-backed formal solver. This path evaluates one
frequency at the transition frequency, so `solution.mean_intensity` is a
monochromatic `J_nu[ncell]`.

```python
transfer = DISORTSolver(
    n_streams=16,
    allow_fallback=False,
)

solution = MCNonLTESolver(
    RTSolver=transfer,
    rates=rates,
    max_iterations=100,
    tolerance=1.0e-5,
    random_seed=1,
).run(coma=coma, line=line)
```

For PyDISORT runs, install the optional backend first:

```bash
pip install "torch>=2.7.0,<=2.7.1"
pip install -e repo/pydisort --no-deps
```

### Frequency-Grid PyDISORT

The frequency-grid solver keeps the same non-LTE call shape, but integrates the
per-bin transfer result over the line profile. In this path,
`solution.mean_intensity` is the profile-averaged `Jbar[ncell]`, not the
line-center `J_nu`.

```python
from comalines import FrequencyGridSolver, FrequencyGridSpec

transfer = FrequencyGridSolver(
    transfer=DISORTSolver(
        n_streams=16,
        allow_fallback=False,
    ),
    grid_spec=FrequencyGridSpec(
        sigma_span=8.0,
        samples_per_sigma=10,
    ),
)

solution = MCNonLTESolver(
    RTSolver=transfer,
    rates=rates,
    max_iterations=100,
    tolerance=1.0e-5,
    random_seed=1,
).run(coma=coma, line=line)
```

The target integration is:

```text
Jbar[i] = integral J_nu[i, nu] phi[i, nu] dnu
```

For a Gaussian first pass, use bins covering roughly `-8 sigma` to `+8 sigma`
around the Doppler-shifted layer centers with `0.1 sigma` spacing, then check
convergence by doubling the frequency sampling.

## Inspect Results

All transfer cases return an `NLTESolution`:

```python
print(solution.converged)
print(solution.iterations)
print(solution.mean_intensity.shape)
print(coma.prim)       # final level fractions
print(coma.density)    # final level densities
```

## Quick Check

```bash
python -m unittest discover -s tests
```
