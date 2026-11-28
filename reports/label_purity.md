# Label-purity audit

- **plastic**: 4,501 / 8,458 (53.2%) is not plastic: bottle_glass 2,331, rope_fiber 2,039, cup_ceramic 123, snack_wrapper_paper 8 (paper: 4,501 / 8,458 = 53.2%).
- **foam**: animal_sponge only (1,110); no foam litter exists in SeaClear, the group is living sponge.
- **metal**: all 1,604 instances are metal.
- **other**: 5,115 / 20,383 (25.1%) is litter: tire_rubber 2,556, tube_cement 1,404, brick_clay 606, clothing_fiber 298, boot_rubber 161, jar_glass 62, furniture_wood 15, cardboard_paper 13 (paper: 5,115 / 20,383 = 25.1%).
- **other breakdown**: fauna/vegetation 13,110, litter in other 5,115, unknown 1,195, ROV parts 963 (paper: fauna/vegetation 13,110, litter 5,115, unknown 1,195, ROV parts 963).

## Per-category verdicts

| id | name | group | instances | verdict | subtype |
|---|---|---|---|---|---|
| 9 | animal_sponge | foam | 1110 | mismatched | living sponge in foam |
| 1 | can_metal | metal | 1130 | true-material |  |
| 11 | wreckage_metal | metal | 265 | true-material |  |
| 35 | cable_metal | metal | 149 | true-material |  |
| 7 | container_middle_size_metal | metal | 60 | true-material |  |
| 17 | animal_urchin | other | 6462 | non-litter | fauna/vegetation |
| 8 | animal_etc | other | 3749 | non-litter | fauna/vegetation |
| 25 | tire_rubber | other | 2556 | mismatched | litter in other |
| 5 | tube_cement | other | 1404 | mismatched | litter in other |
| 12 | unknown_instance | other | 1195 | unknown | unknown |
| 15 | animal_shells | other | 995 | non-litter | fauna/vegetation |
| 36 | animal_fish | other | 985 | non-litter | fauna/vegetation |
| 19 | brick_clay | other | 606 | mismatched | litter in other |
| 6 | plant | other | 472 | non-litter | fauna/vegetation |
| 38 | rov_vehicle_leg | other | 461 | non-litter | ROV parts |
| 29 | branch_wood | other | 430 | non-litter | fauna/vegetation |
| 27 | rov_cable | other | 389 | non-litter | ROV parts |
| 22 | clothing_fiber | other | 298 | mismatched | litter in other |
| 24 | boot_rubber | other | 161 | mismatched | litter in other |
| 26 | jar_glass | other | 62 | mismatched | litter in other |
| 39 | rov_bluerov | other | 58 | non-litter | ROV parts |
| 28 | rov_tortuga | other | 55 | non-litter | ROV parts |
| 40 | animal_starfish | other | 17 | non-litter | fauna/vegetation |
| 30 | furniture_wood | other | 15 | mismatched | litter in other |
| 33 | cardboard_paper | other | 13 | mismatched | litter in other |
| 10 | bottle_glass | plastic | 2331 | mismatched | glass in plastic |
| 16 | rope_fiber | plastic | 2039 | mismatched | fiber in plastic |
| 4 | bottle_plastic | plastic | 1261 | true-material |  |
| 14 | net_plastic | plastic | 960 | true-material |  |
| 20 | bag_plastic | plastic | 882 | true-material |  |
| 18 | cup_plastic | plastic | 329 | true-material |  |
| 31 | snack_wrapper_plastic | plastic | 172 | true-material |  |
| 13 | pipe_plastic | plastic | 155 | true-material |  |
| 23 | cup_ceramic | plastic | 123 | mismatched | ceramic in plastic |
| 3 | container_plastic | plastic | 84 | true-material |  |
| 21 | sanitaries_plastic | plastic | 55 | true-material |  |
| 2 | tarp_plastic | plastic | 31 | true-material |  |
| 32 | lid_plastic | plastic | 20 | true-material |  |
| 34 | rope_plastic | plastic | 8 | true-material |  |
| 37 | snack_wrapper_paper | plastic | 8 | mismatched | paper in plastic |
