# `blackbird-structures` — Structural FEA, Particles & Optimization

## Overview

`crates/blackbird-structures` provides the headless structural finite-element, dynamics, particle, and design-optimization capabilities of Project Blackbird. It depends only on `blackbird-core` and `blackbird-cad` (one-way aero coupling via saved pressure/Cp fields; never depends on `blackbird-solvers`).

## Modules

- `material`: Versioned JSON material library (`materials/*.json`, schema `0.1.0`) with cited MMPDS-01 / CMH-17 sources (`Al 7075-T6`, `Al 6061-T6`, `Steel 4340`, `Steel 4130`, `Ti-6Al-4V`, `CFRP Unidirectional`). Fails loudly on unknown materials or missing property blocks.
- `mesh`: Structured in-code mesh generators (`generate_hex8_box`), CAD surface `Tri3` conversion (`StructMesh::from_cad_surface`), and external-process Gmsh `.msh` v2.2 import (`run_gmsh_external`, `parse_gmsh_msh2` — never linked).
- `element`: `Bar2`, `Beam2` (3D Euler–Bernoulli), `Tri3` (CST membrane + Batoz DKT bending), `Tet4`, and `Hex8` (2x2x2 Gauss) stiffness/mass/thermal matrices + stress invariants (von Mises, principal stresses, Tresca).
- `assemble`, `solve`, `recover`, `preflight`: Global assembly, constraints (`Fixed`, `Pinned`, `Symmetry`, `DirichletBc`), multi-physics loads (point, distributed beam, face pressure, gravity, centrifugal, mapped aero pressure), `faer` direct & iterative CG/eigen solvers, deterministic SHA-256 receipts, and Legacy VTK export (`export_struct_vtk_legacy`).
- `thermal`: Modal natural frequencies, steady/transient conduction (convection + radiation), and one-way thermal stress.
- `buckling`, `fatigue`, `fracture`: Eigenvalue buckling (`Beam2` & DKT `Tri3`), ASTM E1049-85 rainflow + S-N + Goodman/Soderberg/Gerber fatigue, and LEFM (`K_I`, `J`-integral, max hoop angle, Paris-law post-processing).
- `nonlinear`, `composites`: Co-rotational large-deflection beams, bilinear von Mises plasticity, Neo-Hookean hyperelasticity, node-to-surface Coulomb penalty contact, and Classical Laminate Theory (CLT) with Max Stress, Max Strain, Tsai-Wu, and Hashin 2D failure criteria.
- `dynamics`: Harmonic frequency sweep (Rayleigh damping), PSD random vibration + Dirlik spectral moments, SRSS/CQC response spectrum, and Newmark-β transient integration.
- `explicit`, `particles`: Central-difference explicit integration (Courant `dt`, explicit mass scaling, Hertz sphere drop test, Taylor impact with erosion), DEM granular wall contact + Archard wear, and one-way Lagrangian DPM tracking.
- `optimize`: 2D SIMP topology optimization (OC + sensitivity filter) and sizing optimization.

## CLI Subcommands

```powershell
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct validate <scene.json>
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct run <scene.json>
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct modal <scene.json> --modes 6
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct thermal <thermal.json>
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct buckling <scene.json>
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct fatigue <fatigue.json>
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct fracture <fracture.json>
.\scripts\cargo-msvc.ps1 run --release --bin blackbird -- struct optimize --nx 18 --ny 6 --vol-frac 0.5
```
