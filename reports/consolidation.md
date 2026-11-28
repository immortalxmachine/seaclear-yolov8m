# Label consolidation (ordered keyword table)

Rule: lower-case name, first substring match in the ordered table wins, unmatched -> other.

| group | source_cats | instances |
|---|---|---|
| plastic | 15 | 8458 |
| metal | 4 | 1604 |
| foam | 1 | 1110 |
| other | 20 | 20383 |

## Per-category assignment

| id | name | group | instances |
|---|---|---|---|
| 9 | animal_sponge | foam | 1110 |
| 1 | can_metal | metal | 1130 |
| 11 | wreckage_metal | metal | 265 |
| 35 | cable_metal | metal | 149 |
| 7 | container_middle_size_metal | metal | 60 |
| 17 | animal_urchin | other | 6462 |
| 8 | animal_etc | other | 3749 |
| 25 | tire_rubber | other | 2556 |
| 5 | tube_cement | other | 1404 |
| 12 | unknown_instance | other | 1195 |
| 15 | animal_shells | other | 995 |
| 36 | animal_fish | other | 985 |
| 19 | brick_clay | other | 606 |
| 6 | plant | other | 472 |
| 38 | rov_vehicle_leg | other | 461 |
| 29 | branch_wood | other | 430 |
| 27 | rov_cable | other | 389 |
| 22 | clothing_fiber | other | 298 |
| 24 | boot_rubber | other | 161 |
| 26 | jar_glass | other | 62 |
| 39 | rov_bluerov | other | 58 |
| 28 | rov_tortuga | other | 55 |
| 40 | animal_starfish | other | 17 |
| 30 | furniture_wood | other | 15 |
| 33 | cardboard_paper | other | 13 |
| 10 | bottle_glass | plastic | 2331 |
| 16 | rope_fiber | plastic | 2039 |
| 4 | bottle_plastic | plastic | 1261 |
| 14 | net_plastic | plastic | 960 |
| 20 | bag_plastic | plastic | 882 |
| 18 | cup_plastic | plastic | 329 |
| 31 | snack_wrapper_plastic | plastic | 172 |
| 13 | pipe_plastic | plastic | 155 |
| 23 | cup_ceramic | plastic | 123 |
| 3 | container_plastic | plastic | 84 |
| 21 | sanitaries_plastic | plastic | 55 |
| 2 | tarp_plastic | plastic | 31 |
| 32 | lid_plastic | plastic | 20 |
| 34 | rope_plastic | plastic | 8 |
| 37 | snack_wrapper_paper | plastic | 8 |

Conversion: 31555 boxes written, 0 dropped (w or h <= 0 after clamping), 8610 images with >= 1 box.
