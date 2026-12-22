# Final plant model, tested once: plant_multiclass_final_composite_and_plain_2026-10-27.keras

'Unsure' cut-off: 0.952 (fixed before testing from xval multiclass_xval_2026-10-20_1536: lowest top score giving >= 97% accuracy on kept plain photos).

Sanity check (composites the model trained on, should be close to 1): accuracy 0.960

## Gold (2,162 real photos, all one of the 10 species)

| | without 'unsure' | with 'unsure' |
|---|---|---|
| photos given a species | 1.000 | 0.719 (1,554/2,162; 95% CI 0.699-0.737) |
| accuracy on photos given a species | 0.858 (1,854/2,162; 95% CI 0.842-0.872) | 0.958 (1,488/1,554; 95% CI 0.946-0.966) |
| **wrong species given** (share of all photos) | 0.142 (308/2,162; 95% CI 0.128-0.158) | 0.031 (66/2,162; 95% CI 0.024-0.039) |
| right species given (share of all photos) | 0.858 (1,854/2,162; 95% CI 0.842-0.872) | 0.688 (1,488/2,162; 95% CI 0.668-0.707) |
| 'unsure' (share of all photos) | 0 | 0.281 (608/2,162; 95% CI 0.263-0.301) |

Per species. Recall = share of that species' photos given the right species (without 'unsure').
'Kept' and 'accuracy on kept' are with 'unsure'.

| species | n | precision | recall | F1 | kept | accuracy on kept | precision on kept |
|---|---|---|---|---|---|---|---|
| Achillea_millefolium | 167 | 0.897 | 0.832 | 0.863 | 0.659 | 0.918 | 0.962 |
| Anaphalis_margaritacea | 310 | 0.862 | 0.868 | 0.865 | 0.739 | 0.974 | 0.949 |
| Apocynum_androsaemifolium | 122 | 0.872 | 0.893 | 0.883 | 0.787 | 0.938 | 0.968 |
| Asclepias_speciosa | 84 | 0.743 | 0.929 | 0.825 | 0.774 | 0.985 | 0.914 |
| Cirsium_arvense | 578 | 0.964 | 0.922 | 0.943 | 0.839 | 0.986 | 0.992 |
| Ericameria_nauseosa | 65 | 0.718 | 0.938 | 0.813 | 0.892 | 0.966 | 0.933 |
| Leucanthemum_vulgare | 240 | 0.831 | 0.758 | 0.793 | 0.604 | 0.917 | 0.905 |
| Medicago_sativa | 214 | 0.829 | 0.794 | 0.811 | 0.603 | 0.961 | 0.954 |
| Sisymbrium_loeselii | 115 | 0.872 | 0.887 | 0.879 | 0.670 | 0.961 | 0.949 |
| Tripleurospermum_inodorum | 267 | 0.738 | 0.790 | 0.763 | 0.599 | 0.906 | 0.942 |

Macro (average over species), without 'unsure': precision 0.833, recall 0.861, F1 0.844

## Mixed plants (24 of the 10 species, 114 other plants)

For an other plant, the right answer is 'unsure'. Without 'unsure' every other plant gets a wrong species.

| | without 'unsure' | with 'unsure' |
|---|---|---|
| other plants called 'unsure' (correct) | 0 | 0.728 (83/114; 95% CI 0.640-0.801) |
| other plants given one of the 10 species (wrong) | 1.000 | 0.272 (31/114; 95% CI 0.199-0.360) |
| target photos given the right species | 0.750 (18/24; 95% CI 0.551-0.880) | 0.625 (15/24; 95% CI 0.427-0.788) |
| target photos given a wrong species | 0.250 (6/24; 95% CI 0.120-0.449) | 0.083 (2/24; 95% CI 0.023-0.258) |
| target photos called 'unsure' | 0 | 0.292 (7/24; 95% CI 0.149-0.492) |

Top score, median: target photos 0.997, other plants 0.761

Species given to other plants that got past the cut-off:
- Apocynum_androsaemifolium: 11
- Sisymbrium_loeselii: 8
- Medicago_sativa: 8
- Asclepias_speciosa: 2
- Leucanthemum_vulgare: 1
- Achillea_millefolium: 1

