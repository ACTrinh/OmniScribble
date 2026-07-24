# PG-MPO sweep

Mode: closed loop (verify + repair).
All runs offline (`use_mock`). Contract = the OmniScribble `{name: [[x,y,w,h]]}` output validates.

| scene | plan | objects | constraints | hard fails | total severity | verdict | contract | s |
|---|---|---|---|---|---|---|---|---|
| physic | llm | 2 | 24 | 0 | 2.743 | physical | ok | 63.0 |
| physic2 | llm | 2 | 13 | 0 | 0.963 | geometric | ok | 30.9 |
| physic3 | llm | 2 | 18 | 0 | 0.857 | clean | ok | 0.6 |
| physic4 | llm | 3 | 17 | 0 | 1.277 | physical | ok | 61.8 |
| physic5 | llm | 3 | 19 | 0 | 2.182 | clean | ok | 0.5 |
| physic6 | llm | 4 | 26 | 3 | 10.27 | semantic_conflict | ok | 0.5 |
| physic7 | llm | 3 | 12 | 0 | 2.515 | physical | ok | 117.2 |
| physic9 | llm | 1 | 8 | 0 | 1.277 | clean | ok | 0.2 |
| newton | llm | 2 | 13 | 2 | 2.493 | geometric | ok | 102.9 |
| butterfly | geometry | 1 | 4 | 0 | 0.001 | geometric | ok | 15.5 |
| physic8 | geometry | 4 | 18 | 0 | 2.976 | physical | ok | 151.4 |

## Per-constraint-class, across all scenes

| constraint | instances | failing | mean severity |
|---|---|---|---|
| airborne | 14 | 7 | 0.542 |
| at_rest | 20 | 4 | 0.253 |
| attach | 2 | 0 | 0.000 |
| contact_maintained | 1 | 1 | 0.903 |
| continuous_support | 20 | 2 | 0.271 |
| energy_non_increase | 26 | 0 | 0.000 |
| friction_cone | 1 | 0 | 0.000 |
| gravity_load | 36 | 0 | 0.000 |
| inside_canvas | 2 | 1 | 0.493 |
| momentum_transfer | 5 | 0 | 0.000 |
| no_penetrate | 23 | 0 | 0.135 |
| non_sliding | 6 | 0 | 0.134 |
| pivot | 3 | 3 | 0.976 |
| pre_contact_rest | 1 | 0 | 0.000 |
| restitution_law | 4 | 0 | 0.000 |
| stay_on_segment | 7 | 0 | 0.088 |
| target_velocity | 1 | 0 | 0.167 |

**Accepted (contract ok, no hard failures): 9/11.**
