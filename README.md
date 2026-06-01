# ComaLines

ComaLines is a Python project for submillimeter non-LTE radiative-transfer
modeling in layered cometary comae.

The first target is the ortho-H2O 557 GHz ground-state transition, represented
initially as a two-level system. The project starts with a physically valid
coma state container before adding line transfer, escape probability, and
spectral-grid solvers.

## Current Step

- `Comae`: one-dimensional layered coma object.
- C-contiguous primitive level fractions and conservative level densities.
- Physical property profiles for gas temperature, total density, velocity,
  electron density, and electron temperature.
- Validation for shape, finite values, nonnegative densities/fractions, and
  level-fraction normalization.

## Quick Check

```powershell
python -m unittest discover -s tests
```

