# SafeRetrofit

## Occupant-Specific Fall Risk in Accessible Home Retrofits:
A Code-Compliant Parametric Framework for Safety and Cost

SafeRetrofit is a research framework for occupant-specific
assessment and optimization of residential safety retrofits,
with an emphasis on nighttime bedroom-to-bathroom journeys.

## Technologies

- Python
- Blender
- IfcOpenShell
- Shapely
- Radiance / PyRadiance
- NumPy and SciPy
- NetworkX
- pymoo

## Current Implementation

- [x] AWS simulation infrastructure
- [x] Synthetic housing geometry
- [x] IFC building model generation
- [x] Blender visualization
- [x] Radiance analytical verification
- [x] ResPlan dataset integration
- [x] Metric coordinate normalization
- [x] Clearance-aware navigation
- [x] Residential lighting simulation
- [x] E01a: Structural retrofit generation
- [x] E01b: Fixtures and floor-feature generation
- [ ] E01c: Lighting retrofit verification
- [ ] E01d: Flooring material models
- [ ] Integrated retrofit generator
- [ ] Complete accessibility rule checker
- [ ] Occupant-specific gait model
- [ ] Fall mechanism and recovery simulation
- [ ] Cost-risk multi-objective optimization
- [ ] Ablation and generalization experiments

## Installation

Python 3.12 is recommended.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-lock.txt
    pip install -e .

## Dataset

ResPlan:
https://github.com/m-agour/ResPlan

External datasets are not distributed with this repository.

## Research Status

This repository contains an ongoing research implementation.
The current simulation results do not constitute clinically
validated fall-risk predictions or certified building compliance.
