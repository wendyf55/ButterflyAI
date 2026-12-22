# Pipeline evaluation: mixed_plants_2026-12-02_1400

Input: `data/splits/pipeline/test_mixed_plants.csv`, 138 photos. Plant cut-off 0.952, feeding threshold 0.5.
Models: `feeding_final_real_and_super_2026-10-01.keras`, `plant_multiclass_final_composite_and_plain_2026-10-27.keras`. TensorFlow 2.19.1.

Truth groups: feeding, target plant 20, feeding, other plant 56, non-feeding 62.

## Feeding step on its own

- Feeding photos called feeding (recall F): 0.789 (60/76; 95% CI 0.685-0.866)
- Non-feeding photos called non-feeding (recall N): 0.629 (39/62; 95% CI 0.505-0.738)

## Set-ups compared

Only 'full pipeline' is the method; the others show what each step adds.

| set-up | species labels given | right labels | label precision | target recall |
|---|---|---|---|---|
| plant only, no cut-off | 138 | 17 | 0.123 (17/138; 95% CI 0.078-0.188) | 0.850 (17/20; 95% CI 0.640-0.948) |
| plant only, cut-off | 48 | 14 | 0.292 (14/48; 95% CI 0.182-0.432) | 0.700 (14/20; 95% CI 0.481-0.855) |
| feeding filter, no cut-off | 83 | 17 | 0.205 (17/83; 95% CI 0.132-0.304) | 0.850 (17/20; 95% CI 0.640-0.948) |
| full pipeline | 38 | 14 | 0.368 (14/38; 95% CI 0.234-0.527) | 0.700 (14/20; 95% CI 0.481-0.855) |

| set-up | wrong species, target plant | labels on other plants | labels on non-feeding photos | photos with the right output |
|---|---|---|---|---|
| plant only, no cut-off | 3 | 56 | 62 | 0.123 (17/138; 95% CI 0.078-0.188) |
| plant only, cut-off | 1 | 21 | 12 | 0.355 (49/138; 95% CI 0.280-0.438) |
| feeding filter, no cut-off | 3 | 40 | 23 | 0.406 (56/138; 95% CI 0.327-0.489) |
| full pipeline | 1 | 16 | 7 | 0.558 (77/138; 95% CI 0.475-0.638) |

## Full pipeline: what happened to each photo

Right output: feeding on a target plant -> right species; feeding on another plant -> unsure; non-feeding -> not_feeding.

| truth | right species | wrong species | unsure | not_feeding |
|---|---|---|---|---|
| feeding, target plant | 14 (70.0%) | 1 (5.0%) | 5 (25.0%) | 0 (0.0%) |
| feeding, other plant | 0 (0.0%) | 16 (28.6%) | 24 (42.9%) | 16 (28.6%) |
| non-feeding | 0 (0.0%) | 7 (11.3%) | 16 (25.8%) | 39 (62.9%) |

## Full pipeline per target species (feeding photos only)

Shares are of that species' feeding photos. The last two columns count every photo labelled with that species, including non-feeding photos.

| species | feeding photos | right species | lost at feeding step | unsure | wrong species | labels given for this species | of which right |
|---|---|---|---|---|---|---|---|
| Asclepias_speciosa | 1 | 0.000 | 0.000 | 1.000 | 0.000 | 1 | 0 |
| Leucanthemum_vulgare | 12 | 0.667 | 0.000 | 0.250 | 0.083 | 9 | 8 |
| Anaphalis_margaritacea | 5 | 0.800 | 0.000 | 0.200 | 0.000 | 4 | 4 |
| Achillea_millefolium | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 1 | 1 |
| Cirsium_arvense | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 1 | 1 |
