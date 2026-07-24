# PG-MPO sweep

Mode: forward model + verify.
All runs offline (`use_mock`). Contract = the OmniScribble `{name: [[x,y,w,h]]}` output validates.

| scene | plan | objects | constraints | hard fails | total severity | verdict | contract | s |
|---|---|---|---|---|---|---|---|---|
| physic | llm | 2 | 24 | 0 | 3.788 | n/a | ok | 1.8 |
| physic2 | llm | 2 | 13 | 1 | 1.72 | n/a | ok | 0.6 |
| physic3 | llm | 2 | 18 | 0 | 0.857 | n/a | ok | 0.6 |
| physic4 | llm | 3 | 17 | 0 | 1.277 | n/a | ok | 0.7 |
| physic5 | llm | 3 | 19 | 0 | 2.182 | n/a | ok | 0.5 |
| physic6 | llm | 4 | 27 | 3 | 9.269 | n/a | ok | 0.5 |
| physic7 | geometry | 3 | 12 | 0 | 1.943 | n/a | ok | 1.0 |
| physic9 | geometry | 1 | 4 | 0 | 0.571 | n/a | ok | 0.1 |
| newton | geometry | 2 | 8 | 1 | 3.068 | n/a | ok | 0.4 |

## Per-constraint-class, across all scenes

| constraint | instances | failing | mean severity |
|---|---|---|---|
| airborne | 13 | 5 | 0.431 |
| at_rest | 17 | 3 | 0.237 |
| attach | 1 | 1 | 0.757 |
| contact_maintained | 1 | 1 | 0.931 |
| continuous_support | 17 | 2 | 0.372 |
| energy_non_increase | 24 | 0 | 0.000 |
| friction_cone | 1 | 0 | 0.000 |
| gravity_load | 31 | 0 | 0.000 |
| inside_canvas | 1 | 0 | 0.000 |
| momentum_transfer | 4 | 0 | 0.000 |
| no_penetrate | 17 | 0 | 0.267 |
| non_sliding | 4 | 0 | 0.094 |
| pivot | 1 | 1 | 0.990 |
| pre_contact_rest | 1 | 0 | 0.000 |
| restitution_law | 3 | 0 | 0.000 |
| stay_on_segment | 5 | 1 | 0.190 |
| target_velocity | 1 | 0 | 0.167 |

**Accepted (contract ok, no hard failures): 6/9.**
