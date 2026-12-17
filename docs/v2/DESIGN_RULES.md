# Mined Medicinal-Chemistry Design Rules — AKT1 (CHEMBL4282)

- **Source:** ChEMBL_37 (`AKT1 (CHEMBL4282)` bioactivity, CC BY-SA 3.0)
- **Temporal scope (leakage-free):** mined strictly on prior compounds (`first_year <= 2015`, n=2734)
- **Rules exported:** 30 (every rule carries support count `n` and 95% confidence interval)

## Top Ranked Design Rules

| Rule ID | Transform (`LHS -> RHS`) | Support (n) | Mean Δ pChEMBL | 95% CI | Std |
|---|---|---:|---:|---|---:|
| `mmp_pchembl_value_001` | `C1CCC([*:1])CC1 -> C1CC([*:1])CCN1` | 3 | +2.253 | [+2.162, +2.345] | 0.081 |
| `mmp_pchembl_value_002` | `Cn1cc([*:1])cn1 -> COc1ncc([*:1])cc1F` | 3 | +1.880 | [+1.670, +2.090] | 0.185 |
| `mmp_pchembl_value_003` | `C1CCC([*:1])CC1 -> Fc1ccc([*:1])cc1Cl` | 3 | +1.983 | [+1.593, +2.374] | 0.345 |
| `mmp_pchembl_value_004` | `C1CC([*:1])CCN1 -> C1CN(CC[*:1])C1` | 3 | +1.663 | [+1.516, +1.811] | 0.130 |
| `mmp_pchembl_value_005` | `C1CCC([*:1])CC1 -> Cc1cc([*:1])ccc1F` | 3 | +1.703 | [+1.411, +1.995] | 0.258 |
| `mmp_pchembl_value_006` | `Nc1cc([*:1])ncn1 -> Nc1ncnc([*:1])c1Cl` | 5 | +1.624 | [+1.387, +1.861] | 0.270 |
| `mmp_pchembl_value_007` | `C1CC([*:1])CCN1 -> C1CCN(CC[*:1])C1` | 3 | +1.530 | [+1.363, +1.697] | 0.147 |
| `mmp_pchembl_value_008` | `C1CC([*:1])CCN1 -> C1CCN(CC[*:1])CC1` | 3 | +1.597 | [+1.294, +1.899] | 0.268 |
| `mmp_pchembl_value_009` | `OCC[*:1] -> CC(C)(C)NCC[*:1]` | 3 | +1.727 | [+1.246, +2.207] | 0.424 |
| `mmp_pchembl_value_010` | `OC[*:1] -> CC(C)(C)NC[*:1]` | 3 | +1.727 | [+1.246, +2.207] | 0.424 |
| `mmp_pchembl_value_011` | `Nc1cc([*:1])ncn1 -> Nc1ncnc([*:1])c1Br` | 6 | +1.388 | [+1.159, +1.617] | 0.286 |
| `mmp_pchembl_value_012` | `OCC[*:1] -> C1CN(CC[*:1])C1` | 6 | +1.660 | [+1.087, +2.233] | 0.716 |
| `mmp_pchembl_value_013` | `OC[*:1] -> C1CN(C[*:1])C1` | 6 | +1.660 | [+1.087, +2.233] | 0.716 |
| `mmp_pchembl_value_014` | `Cn1cc([*:1])cn1 -> COc1ccc([*:1])cn1` | 3 | +1.360 | [+1.085, +1.635] | 0.243 |
| `mmp_pchembl_value_015` | `C1CC(C[*:1])N1 -> C1CN(CC[*:1])C1` | 4 | +1.423 | [+1.078, +1.767] | 0.351 |
| `mmp_pchembl_value_016` | `C1CC([*:1])N1 -> C1CN(C[*:1])C1` | 4 | +1.423 | [+1.078, +1.767] | 0.351 |
| `mmp_pchembl_value_017` | `NC[*:1] -> O=C(N[*:1])c1ccccc1` | 3 | +1.600 | [+1.009, +2.191] | 0.522 |
| `mmp_pchembl_value_018` | `C1CC(C[*:1])N1 -> C1CCN(CC[*:1])C1` | 4 | +1.238 | [+0.996, +1.480] | 0.247 |
| `mmp_pchembl_value_019` | `C1CC([*:1])N1 -> C1CCN(C[*:1])C1` | 4 | +1.238 | [+0.996, +1.480] | 0.247 |
| `mmp_pchembl_value_020` | `Nc1cc([*:1])ncn1 -> N#Cc1c(N)ncnc1[*:1]` | 5 | +1.470 | [+0.989, +1.951] | 0.549 |
| `mmp_pchembl_value_021` | `OCC[*:1] -> C1CCC(NCC[*:1])C1` | 4 | +1.812 | [+0.984, +2.641] | 0.845 |
| `mmp_pchembl_value_022` | `OC[*:1] -> C1CCC(NC[*:1])C1` | 4 | +1.812 | [+0.984, +2.641] | 0.845 |
| `mmp_pchembl_value_023` | `FC1CN(CC[*:1])C1 -> C1CCN(CC[*:1])C1` | 3 | +1.383 | [+0.968, +1.798] | 0.367 |
| `mmp_pchembl_value_024` | `FC1CN(C[*:1])C1 -> C1CCN(C[*:1])C1` | 3 | +1.383 | [+0.968, +1.798] | 0.367 |
| `mmp_pchembl_value_025` | `FC1CN([*:1])C1 -> C1CCN([*:1])C1` | 3 | +1.383 | [+0.968, +1.798] | 0.367 |

## Worked Findings

- **mmp_pchembl_value_001:** Transform `C1CCC([*:1])CC1 -> C1CC([*:1])CCN1` shifts `pchembl_value` by +2.253 ± 0.091 (95% CI [+2.162, +2.345]) across n=3 pairs (top scaffold: `c1cc(CCCOc2cncc(-c3ccc4[nH]ncc4c3)c2)...`)
- **mmp_pchembl_value_002:** Transform `Cn1cc([*:1])cn1 -> COc1ncc([*:1])cc1F` shifts `pchembl_value` by +1.880 ± 0.210 (95% CI [+1.670, +2.090]) across n=3 pairs (top scaffold: `O=c1c(-c2cn[nH]c2)cc2cncnc2n1C1CCCCC1`)
- **mmp_pchembl_value_003:** Transform `C1CCC([*:1])CC1 -> Fc1ccc([*:1])cc1Cl` shifts `pchembl_value` by +1.983 ± 0.391 (95% CI [+1.593, +2.374]) across n=3 pairs (top scaffold: `c1cc(N2CCC(c3nc(C4CCCCC4)cn3CCN3CCC3)...`)
- **mmp_pchembl_value_004:** Transform `C1CC([*:1])CCN1 -> C1CN(CC[*:1])C1` shifts `pchembl_value` by +1.663 ± 0.147 (95% CI [+1.516, +1.811]) across n=3 pairs (top scaffold: `c1ccc(-c2cn(C3CCNCC3)c(C3CCN(c4ccncn4...`)
- **mmp_pchembl_value_005:** Transform `C1CCC([*:1])CC1 -> Cc1cc([*:1])ccc1F` shifts `pchembl_value` by +1.703 ± 0.292 (95% CI [+1.411, +1.995]) across n=3 pairs (top scaffold: `c1cc(N2CCC(c3nc(C4CCCCC4)cn3CCN3CCC3)...`)
- **mmp_pchembl_value_006:** Transform `Nc1cc([*:1])ncn1 -> Nc1ncnc([*:1])c1Cl` shifts `pchembl_value` by +1.624 ± 0.237 (95% CI [+1.387, +1.861]) across n=5 pairs (top scaffold: `c1ccc(-c2cn(CCN3CCCC3)c(C3CCN(c4ccncn...`)
- **mmp_pchembl_value_007:** Transform `C1CC([*:1])CCN1 -> C1CCN(CC[*:1])C1` shifts `pchembl_value` by +1.530 ± 0.167 (95% CI [+1.363, +1.697]) across n=3 pairs (top scaffold: `c1ccc(-c2cn(C3CCNCC3)c(C3CCN(c4ccncn4...`)
- **mmp_pchembl_value_008:** Transform `C1CC([*:1])CCN1 -> C1CCN(CC[*:1])CC1` shifts `pchembl_value` by +1.597 ± 0.303 (95% CI [+1.294, +1.899]) across n=3 pairs (top scaffold: `c1ccc(-c2cn(C3CCNCC3)c(C3CCN(c4ccncn4...`)
- **mmp_pchembl_value_009:** Transform `OCC[*:1] -> CC(C)(C)NCC[*:1]` shifts `pchembl_value` by +1.727 ± 0.480 (95% CI [+1.246, +2.207]) across n=3 pairs (top scaffold: `c1ccc(-c2c[nH]c(C3CCN(c4ccncn4)CC3)n2...`)
- **mmp_pchembl_value_010:** Transform `OC[*:1] -> CC(C)(C)NC[*:1]` shifts `pchembl_value` by +1.727 ± 0.480 (95% CI [+1.246, +2.207]) across n=3 pairs (top scaffold: `c1ccc(-c2c[nH]c(C3CCN(c4ccncn4)CC3)n2...`)

## Limitations

- **Single-cut MMP scope:** only single acyclic bond cuts (`rdMMPA.FragmentMol(maxCuts=1)`) are mined; scaffold hops and multi-site synergistic edits are not captured.
- **Context dependence:** aggregate Δ pChEMBL averages across heterogeneous assay formats and scaffolds; wide confidence intervals reflect context-specific activity cliffs.
- **Associational, not causal:** observational bioactivity pairs in ChEMBL reflect medicinal-chemist synthesis bias rather than randomized perturbations.
