# PG-MPO sweep

Mode: closed loop (verify + repair).
All runs offline (`use_mock`). Contract = the OmniScribble `{name: [[x,y,w,h]]}` output validates.

| scene | plan | objects | constraints | hard fails | total severity | verdict | contract | s |
|---|---|---|---|---|---|---|---|---|
| physic | llm | 2 | 24 | 0 | 2.743 | physical | ok | 63.6 |
| physic2 | llm | 2 | 13 | 0 | 0.282 | geometric | ok | 28.8 |
| physic3 | llm | 2 | 18 | 0 | 2.01 | physical | ok | 44.5 |
| physic4 | llm | 3 | 17 | 0 | 1.96 | semantic_conflict | ok | 0.5 |
| physic5 | llm | 3 | 19 | 0 | 2.438 | semantic_conflict | ok | 0.4 |
| physic6 | llm | 4 | 25 | 3 | 11.245 | semantic_conflict | ok | 0.7 |
| physic7 | llm | 3 | 12 | 0 | 1.226 | geometric | ok | 44.8 |
| physic9 | llm | 1 | 8 | 0 | 1.277 | clean | ok | 0.2 |
| newton | llm | 2 | 13 | 0 | 1.84 | geometric | ok | 12.6 |

## Per-constraint-class, across all scenes

| constraint | instances | failing | mean severity |
|---|---|---|---|
| airborne | 11 | 5 | 0.446 |
| at_rest | 19 | 6 | 0.365 |
| attach | 2 | 0 | 0.000 |
| contact_maintained | 1 | 1 | 0.903 |
| continuous_support | 18 | 2 | 0.338 |
| energy_non_increase | 23 | 0 | 0.017 |
| friction_cone | 1 | 0 | 0.000 |
| gravity_load | 30 | 0 | 0.000 |
| inside_canvas | 2 | 0 | 0.000 |
| momentum_transfer | 5 | 0 | 0.000 |
| no_penetrate | 17 | 0 | 0.155 |
| non_sliding | 5 | 0 | 0.279 |
| pivot | 3 | 1 | 0.335 |
| pre_contact_rest | 1 | 0 | 0.000 |
| restitution_law | 4 | 0 | 0.000 |
| stay_on_segment | 6 | 0 | 0.100 |
| target_velocity | 1 | 0 | 0.167 |

**Accepted (contract ok, no hard failures): 8/9.**
