# Pipeline evaluation: gold_2026-12-02_1359

Input: `data/splits/pipeline/test_gold.csv`, 2,162 photos. Plant cut-off 0.952, feeding threshold 0.5.
Models: `feeding_final_real_and_super_2026-10-01.keras`, `plant_multiclass_final_composite_and_plain_2026-10-27.keras`. TensorFlow 2.19.1.

Truth groups: feeding, target plant 2,141, feeding, other plant 0, non-feeding 21.

## Feeding step on its own

- Feeding photos called feeding (recall F): 0.873 (1,869/2,141; 95% CI 0.858-0.886)
- Non-feeding photos called non-feeding (recall N): 0.571 (12/21; 95% CI 0.365-0.755)

## Set-ups compared

Only 'full pipeline' is the method; the others show what each step adds.

| set-up | species labels given | right labels | label precision | target recall |
|---|---|---|---|---|
| plant only, no cut-off | 2162 | 1837 | 0.850 (1,837/2,162; 95% CI 0.834-0.864) | 0.858 (1,837/2,141; 95% CI 0.843-0.872) |
| plant only, cut-off | 1554 | 1478 | 0.951 (1,478/1,554; 95% CI 0.939-0.961) | 0.690 (1,478/2,141; 95% CI 0.670-0.710) |
| feeding filter, no cut-off | 1878 | 1652 | 0.880 (1,652/1,878; 95% CI 0.864-0.894) | 0.772 (1,652/2,141; 95% CI 0.753-0.789) |
| full pipeline | 1422 | 1361 | 0.957 (1,361/1,422; 95% CI 0.945-0.966) | 0.636 (1,361/2,141; 95% CI 0.615-0.656) |

| set-up | wrong species, target plant | labels on other plants | labels on non-feeding photos | photos with the right output |
|---|---|---|---|---|
| plant only, no cut-off | 304 | 0 | 21 | 0.850 (1,837/2,162; 95% CI 0.834-0.864) |
| plant only, cut-off | 65 | 0 | 11 | 0.684 (1,478/2,162; 95% CI 0.664-0.703) |
| feeding filter, no cut-off | 217 | 0 | 9 | 0.770 (1,664/2,162; 95% CI 0.751-0.787) |
| full pipeline | 54 | 0 | 7 | 0.635 (1,373/2,162; 95% CI 0.615-0.655) |

## Full pipeline: what happened to each photo

Right output: feeding on a target plant -> right species; feeding on another plant -> unsure; non-feeding -> not_feeding.

| truth | right species | wrong species | unsure | not_feeding |
|---|---|---|---|---|
| feeding, target plant | 1361 (63.6%) | 54 (2.5%) | 454 (21.2%) | 272 (12.7%) |
| feeding, other plant | 0 | 0 | 0 | 0 |
| non-feeding | 0 (0.0%) | 7 (33.3%) | 2 (9.5%) | 12 (57.1%) |

## Full pipeline per target species (feeding photos only)

Shares are of that species' feeding photos. The last two columns count every photo labelled with that species, including non-feeding photos.

| species | feeding photos | right species | lost at feeding step | unsure | wrong species | labels given for this species | of which right |
|---|---|---|---|---|---|---|---|
| Medicago_sativa | 211 | 0.479 | 0.265 | 0.237 | 0.019 | 107 | 101 |
| Leucanthemum_vulgare | 235 | 0.502 | 0.132 | 0.332 | 0.034 | 133 | 118 |
| Tripleurospermum_inodorum | 267 | 0.536 | 0.030 | 0.378 | 0.056 | 150 | 143 |
| Sisymbrium_loeselii | 113 | 0.549 | 0.186 | 0.248 | 0.018 | 67 | 62 |
| Achillea_millefolium | 165 | 0.570 | 0.127 | 0.261 | 0.042 | 99 | 94 |
| Apocynum_androsaemifolium | 118 | 0.636 | 0.144 | 0.169 | 0.051 | 77 | 75 |
| Anaphalis_margaritacea | 309 | 0.673 | 0.110 | 0.204 | 0.013 | 218 | 208 |
| Asclepias_speciosa | 82 | 0.695 | 0.146 | 0.146 | 0.012 | 61 | 57 |
| Cirsium_arvense | 576 | 0.781 | 0.116 | 0.094 | 0.009 | 455 | 450 |
| Ericameria_nauseosa | 65 | 0.815 | 0.077 | 0.077 | 0.031 | 55 | 53 |
