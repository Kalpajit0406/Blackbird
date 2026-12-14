# complex_trainer_vlm — most-complex scene fixture (adversarial cycle 4)

One scene carrying every feature the VLM path consumes at once, used as
the adversarial stretch-loop base model. Run from the repo root:

```bash
blackbird scene validate cases/complex_trainer_vlm/scene.json
blackbird run            cases/complex_trainer_vlm/scene.json
blackbird selection list cases/complex_trainer_vlm/scene.json
blackbird aircraft build cases/complex_trainer_vlm/scene.json /tmp/complex-aircraft
blackbird run            cases/complex_trainer_vlm/drive_complex.rn
```

Contents: trainer assembly (swept 15° / dihedral 3° wing, fuselage,
2 nacelles, 2 propeller engines, materials), terrain (2 m / 300 m
hills), Dryden wind (6 m/s, TI 0.04) at 20 m flight height, mesh spec
(uniform h_max 0.5, group `solid`), named selections (`wing_sel`,
`solid_sel`), material assignment (`wing_sel` → Ti-6Al-4V), lighting
(sun + cloud).

Measured on the Linux VM (llvmpipe) at integration head `4a3c7df`:
headline cl 0.5641 / cd 0.01150 / cm −0.1512, attached_flow true.
That is a measured result, not a validation gate — no reference data
exists for this configuration.

Honest limits: VLM consumes the wing (planform + terrain upwash +
wind gust incidence); fuselage/nacelle/engine interference is not
modelled, material assignments are consumed by `aircraft build`, not
by the solve, and the mesh spec is consumed by `mesh generate`.
