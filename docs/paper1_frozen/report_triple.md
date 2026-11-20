# The triple arm (op_triple_v2, g1 reward) against the previous best (written 2026-11-20)

Seeds: small / medium 42-46 (42-44 first server, 45-46 second server), large 42-44 on 50 instances. Baselines: Kisialiou and adaptive, 3 evaluation seeds each. Unit = the dataset; one denominator (the new master denominator, section 1); all references of the new jobs were checked to be identical to the frozen ones.

## 1. Master table: mean ratio to the best (new master denominator, 1.0000 = best)

Rows with several seeds use the mean cost of the seeds on each dataset. 'min-fleet datasets' = on how many of the 50 datasets the run uses as few vessels as the best run of any method (mean over the seeds of the row). W/T/L = datasets on which the row is cheaper / equal / dearer than the 3-seed mean of Kisialiou.


### small (50 datasets)

| method | seeds | mean ratio | median | worst | min-fleet datasets | W/T/L vs Kisialiou (3-seed mean) |
|---|---|---|---|---|---|---|
| Kisialiou original | 3 | 1.0256 | 1.0001 | 1.3864 | 46.3 | 0/50/0 |
| Adaptive (first-fit in the pool) | 3 | 1.0246 | 1.0031 | 1.3795 | 47.0 | 7/1/42 |
| fixed fcr>reloc (1 run) | 1 | 1.0259 | 1.0024 | 1.3887 | 47.0 | 9/6/35 |
| v2 library | 5 | 1.0228 | 1.0002 | 1.3783 | 47.0 | 17/16/17 |
| g1 library | 5 | 1.0132 | 1.0002 | 1.3115 | 48.4 | 17/14/19 |
| triple, seeds 42-44 (first server; the previous run) | 3 | 1.0082 | 1.0003 | 1.2521 | 49.0 | 13/12/25 |
| triple, seeds 45-46 (second server) | 2 | 1.0052 | 1.0005 | 1.1919 | 49.5 | 11/17/22 |
| **triple, all seeds (new)** | 5 | 1.0070 | 1.0004 | 1.2280 | 49.2 | 14/12/24 |

Every triple run separately:

| run | seeds | mean ratio | median | worst | min-fleet datasets | W/T/L vs Kisialiou (3-seed mean) |
|---|---|---|---|---|---|---|
| g1 triple s42 | 1 | 1.0091 | 1.0003 | 1.3785 | 49.0 | 13/16/21 |
| g1 triple s43 | 1 | 1.0012 | 1.0001 | 1.0084 | 50.0 | 14/16/20 |
| g1 triple s44 | 1 | 1.0144 | 1.0004 | 1.3765 | 48.0 | 8/18/24 |
| g1 triple s45 | 1 | 1.0013 | 1.0001 | 1.0097 | 50.0 | 13/19/18 |
| g1 triple s46 | 1 | 1.0091 | 1.0004 | 1.3787 | 49.0 | 11/17/22 |


### medium (50 datasets)

| method | seeds | mean ratio | median | worst | min-fleet datasets | W/T/L vs Kisialiou (3-seed mean) |
|---|---|---|---|---|---|---|
| Kisialiou original | 3 | 1.0750 | 1.0021 | 1.3834 | 34.7 | 0/50/0 |
| Adaptive (first-fit in the pool) | 3 | 1.0873 | 1.0198 | 1.3851 | 34.3 | 5/0/45 |
| fixed fcr>reloc (1 run) | 1 | 1.0709 | 1.0061 | 1.3885 | 37.0 | 10/1/39 |
| v2 library | 5 | 1.0572 | 1.0025 | 1.3834 | 39.2 | 20/2/28 |
| g1 library | 5 | 1.0566 | 1.0041 | 1.3834 | 39.6 | 19/2/29 |
| triple, seeds 42-44 (first server; the previous run) | 3 | 1.0426 | 1.0060 | 1.3834 | 43.0 | 24/3/23 |
| triple, seeds 45-46 (second server) | 2 | 1.0381 | 1.0070 | 1.3662 | 43.5 | 22/3/25 |
| **triple, all seeds (new)** | 5 | 1.0408 | 1.0064 | 1.3651 | 43.2 | 24/2/24 |

Every triple run separately:

| run | seeds | mean ratio | median | worst | min-fleet datasets | W/T/L vs Kisialiou (3-seed mean) |
|---|---|---|---|---|---|---|
| g1 triple s42 | 1 | 1.0505 | 1.0074 | 1.3834 | 42.0 | 19/3/28 |
| g1 triple s43 | 1 | 1.0453 | 1.0045 | 1.3834 | 42.0 | 19/5/26 |
| g1 triple s44 | 1 | 1.0319 | 1.0031 | 1.3834 | 45.0 | 24/4/22 |
| g1 triple s45 | 1 | 1.0452 | 1.0067 | 1.3654 | 42.0 | 20/3/27 |
| g1 triple s46 | 1 | 1.0310 | 1.0054 | 1.3670 | 45.0 | 23/4/23 |


### large (50 datasets)

| method | seeds | mean ratio | median | worst | min-fleet datasets | W/T/L vs Kisialiou (3-seed mean) |
|---|---|---|---|---|---|---|
| Kisialiou original | 3 | 1.0318 | 1.0011 | 1.1514 | 38.7 | 0/50/0 |
| Adaptive (first-fit in the pool) | 3 | 1.0931 | 1.1038 | 1.2361 | 25.0 | 0/0/50 |
| fixed fcr>reloc (1 run) | 1 | 1.0563 | 1.0084 | 1.2706 | 35.0 | 5/0/45 |
| v2 library | 3 | 1.0366 | 1.0060 | 1.1978 | 38.0 | 5/0/45 |
| g1 library | 3 | 1.0398 | 1.0064 | 1.1980 | 36.7 | 6/0/44 |
| **triple, all seeds (new)** | 3 | 1.0318 | 1.0083 | 1.1540 | 40.3 | 8/0/42 |

Every triple run separately:

| run | seeds | mean ratio | median | worst | min-fleet datasets | W/T/L vs Kisialiou (3-seed mean) |
|---|---|---|---|---|---|---|
| g1 triple s42 | 1 | 1.0368 | 1.0068 | 1.2022 | 38.0 | 7/0/43 |
| g1 triple s43 | 1 | 1.0313 | 1.0084 | 1.1773 | 41.0 | 6/0/44 |
| g1 triple s44 | 1 | 1.0272 | 1.0086 | 1.1775 | 42.0 | 9/0/41 |


### Previous best against the new triple runs (new master denominator)

| size | previous best learned arm (lowest mean ratio) | its mean ratio | triple, all seeds | difference | Kisialiou 3 seeds | triple minus Kisialiou |
|---|---|---|---|---|---|---|
| small | triple, seeds 42-44 (first server; the previous run) | 1.0082 | 1.0070 | -0.0012 | 1.0256 | -0.0186 |
| medium | triple, seeds 42-44 (first server; the previous run) | 1.0426 | 1.0408 | -0.0018 | 1.0750 | -0.0342 |
| large | v2 library | 1.0366 | 1.0318 | -0.0048 | 1.0318 | +0.0000 |

Overall mean ratio over the three sizes (150 datasets, equal weight per size): Kisialiou original 1.0441; Adaptive (first-fit in the pool) 1.0683; v2 library 1.0389; g1 library 1.0366; triple, all seeds (new) 1.0265.


### Continuity check: the previous master denominator reproduces the 2026-11-16 report

| method | recomputed, previous master (small / medium / large) | docs/EXP12_CHAIN_ANALYSIS.md section 2 | equal to 4 decimals |
|---|---|---|---|
| Kisialiou | 1.0256 / 1.0671 / 1.0318 | 1.0256 / 1.0671 / 1.0318 | yes |
| Adaptive (no chain) | 1.0246 / 1.0793 / 1.0931 | 1.0246 / 1.0793 / 1.0931 | yes |
| g1 library | 1.0132 / 1.0487 / 1.0398 | 1.0132 / 1.0487 / 1.0398 | yes |
| v2 library | 1.0228 / 1.0492 / 1.0366 | 1.0228 / 1.0492 / 1.0366 | yes |

Adding the new triple runs lowers the denominator on some datasets, so every ratio in this report is higher than the same ratio in the 2026-11-16 report: for Kisialiou by +0.0000 / +0.0079 / +0.0000 (small / medium / large); compare rows within one table, never across the two reports.


## 2. Paired comparisons per dataset (seed-mean against seed-mean)

Geometric mean of cost A / cost B over the 50 datasets (below 1.0000 = A cheaper), 95% bootstrap interval resampling datasets, A cheaper / equal / dearer on that many datasets, exact Wilcoxon and sign test.


### small

| A | B | geometric mean cost A/B | 95% bootstrap CI (resampling datasets) | A cheaper / equal / dearer (datasets) | Wilcoxon p | sign test p |
|---|---|---|---|---|---|---|
| triple (5 seeds) | Kisialiou (3 seeds) | 0.9840 | 0.9677..0.9965 | 14/12/24 | 0.6462 | 0.1433 |
| triple (5 seeds) | g1 library (5 seeds) | 0.9947 | 0.9819..1.0025 | 9/9/32 | 0.0072 | 0.0004 |
| triple (5 seeds) | v2 library (5 seeds) | 0.9867 | 0.9690..0.9995 | 14/9/27 | 0.4486 | 0.0596 |
| triple (5 seeds) | Adaptive (3 seeds) | 0.9846 | 0.9707..0.9954 | 48/0/2 | <0.0001 | <0.0001 |
| triple (5 seeds) | fixed fcr>reloc (1 run) | 0.9842 | 0.9643..0.9992 | 32/3/15 | 0.0012 | 0.0186 |
| g1 library (5 seeds) | Kisialiou (3 seeds) | 0.9892 | 0.9799..0.9971 | 17/14/19 | 0.5601 | 0.8679 |
| triple seeds 45-46 (second server) | triple seeds 42-44 (first server) | 0.9972 | 0.9930..1.0001 | 21/12/17 | 0.5116 | 0.6271 |

Each triple seed against the Kisialiou 3-seed mean:

| A | B | geometric mean cost A/B | 95% bootstrap CI (resampling datasets) | A cheaper / equal / dearer (datasets) | Wilcoxon p | sign test p |
|---|---|---|---|---|---|---|
| g1 triple s42 | Kisialiou (3 seeds) | 0.9854 | 0.9691..0.9975 | 13/16/21 | 0.5223 | 0.2295 |
| g1 triple s43 | Kisialiou (3 seeds) | 0.9788 | 0.9584..0.9952 | 14/16/20 | 0.7484 | 0.3915 |
| g1 triple s44 | Kisialiou (3 seeds) | 0.9900 | 0.9739..1.0014 | 8/18/24 | 0.1150 | 0.0070 |
| g1 triple s45 | Kisialiou (3 seeds) | 0.9788 | 0.9586..0.9953 | 13/19/18 | 0.5608 | 0.4731 |
| g1 triple s46 | Kisialiou (3 seeds) | 0.9853 | 0.9682..0.9975 | 11/17/22 | 0.3429 | 0.0801 |


### medium

| A | B | geometric mean cost A/B | 95% bootstrap CI (resampling datasets) | A cheaper / equal / dearer (datasets) | Wilcoxon p | sign test p |
|---|---|---|---|---|---|---|
| triple (5 seeds) | Kisialiou (3 seeds) | 0.9697 | 0.9556..0.9832 | 24/2/24 | 0.0668 | 1.0000 |
| triple (5 seeds) | g1 library (5 seeds) | 0.9866 | 0.9761..0.9955 | 24/1/25 | 0.9921 | 1.0000 |
| triple (5 seeds) | v2 library (5 seeds) | 0.9861 | 0.9748..0.9960 | 16/2/32 | 0.3951 | 0.0293 |
| triple (5 seeds) | Adaptive (3 seeds) | 0.9590 | 0.9444..0.9727 | 50/0/0 | <0.0001 | <0.0001 |
| triple (5 seeds) | fixed fcr>reloc (1 run) | 0.9743 | 0.9551..0.9924 | 33/1/16 | 0.0073 | 0.0213 |
| g1 library (5 seeds) | Kisialiou (3 seeds) | 0.9829 | 0.9705..0.9942 | 19/2/29 | 0.9554 | 0.1934 |
| triple seeds 45-46 (second server) | triple seeds 42-44 (first server) | 0.9962 | 0.9799..1.0094 | 24/3/23 | 0.3102 | 1.0000 |

Each triple seed against the Kisialiou 3-seed mean:

| A | B | geometric mean cost A/B | 95% bootstrap CI (resampling datasets) | A cheaper / equal / dearer (datasets) | Wilcoxon p | sign test p |
|---|---|---|---|---|---|---|
| g1 triple s42 | Kisialiou (3 seeds) | 0.9774 | 0.9622..0.9915 | 19/3/28 | 0.5890 | 0.2430 |
| g1 triple s43 | Kisialiou (3 seeds) | 0.9728 | 0.9565..0.9877 | 19/5/26 | 0.4351 | 0.3713 |
| g1 triple s44 | Kisialiou (3 seeds) | 0.9610 | 0.9418..0.9785 | 24/4/22 | 0.0583 | 0.8830 |
| g1 triple s45 | Kisialiou (3 seeds) | 0.9731 | 0.9544..0.9896 | 20/3/27 | 0.6731 | 0.3817 |
| g1 triple s46 | Kisialiou (3 seeds) | 0.9607 | 0.9409..0.9784 | 23/4/23 | 0.0727 | 1.0000 |


### large

| A | B | geometric mean cost A/B | 95% bootstrap CI (resampling datasets) | A cheaper / equal / dearer (datasets) | Wilcoxon p | sign test p |
|---|---|---|---|---|---|---|
| triple (3 seeds) | Kisialiou (3 seeds) | 1.0002 | 0.9930..1.0065 | 8/0/42 | 0.0019 | <0.0001 |
| triple (3 seeds) | g1 library (3 seeds) | 0.9925 | 0.9807..1.0030 | 14/0/36 | 0.1208 | 0.0026 |
| triple (3 seeds) | v2 library (3 seeds) | 0.9956 | 0.9851..1.0048 | 10/0/40 | 0.0126 | <0.0001 |
| triple (3 seeds) | Adaptive (3 seeds) | 0.9448 | 0.9310..0.9578 | 50/0/0 | <0.0001 | <0.0001 |
| triple (3 seeds) | fixed fcr>reloc (1 run) | 0.9784 | 0.9605..0.9956 | 27/0/23 | 0.1976 | 0.6718 |
| g1 library (3 seeds) | Kisialiou (3 seeds) | 1.0078 | 0.9986..1.0171 | 6/0/44 | 0.0001 | <0.0001 |

Each triple seed against the Kisialiou 3-seed mean:

| A | B | geometric mean cost A/B | 95% bootstrap CI (resampling datasets) | A cheaper / equal / dearer (datasets) | Wilcoxon p | sign test p |
|---|---|---|---|---|---|---|
| g1 triple s42 | Kisialiou (3 seeds) | 1.0046 | 0.9956..1.0135 | 7/0/43 | 0.0001 | <0.0001 |
| g1 triple s43 | Kisialiou (3 seeds) | 0.9995 | 0.9909..1.0069 | 6/0/44 | 0.0004 | <0.0001 |
| g1 triple s44 | Kisialiou (3 seeds) | 0.9958 | 0.9855..1.0046 | 9/0/41 | 0.0024 | <0.0001 |


## 3. Fleet size versus polish, and search effort

The mean ratio is decided by the datasets on which a run saves a vessel. Pairs = run x dataset. 'At equal fleet' compares the costs only where both runs use the same number of vessels.


### small

| comparison | A has fewer / equal / more vessels than B | geometric mean cost A/B at equal fleet | A cheaper / equal / dearer at equal fleet |
|---|---|---|---|
| triple vs g1 library, same seed (matched) | 6/242/2 | 1.0004 | 37/96/109 |
| triple vs Kisialiou (every pair: 5 x 3 runs) | 44/705/1 | 1.0005 | 78/314/313 |
| g1 library vs Kisialiou (every pair: 5 x 3 runs) | 33/715/2 | 1.0000 | 150/356/209 |

Restarts of 300 iterations completed per dataset inside the same CPU budget (mean over datasets and seeds): triple 23.3; g1 library 80.4; Kisialiou 5 by definition.


### medium

| comparison | A has fewer / equal / more vessels than B | geometric mean cost A/B at equal fleet | A cheaper / equal / dearer at equal fleet |
|---|---|---|---|
| triple vs g1 library, same seed (matched) | 19/230/1 | 1.0010 | 93/17/120 |
| triple vs Kisialiou (every pair: 5 x 3 runs) | 139/605/6 | 1.0031 | 84/81/440 |
| g1 library vs Kisialiou (every pair: 5 x 3 runs) | 90/648/12 | 1.0020 | 82/59/507 |

Restarts of 300 iterations completed per dataset inside the same CPU budget (mean over datasets and seeds): triple 54.9; g1 library 262.4; Kisialiou 5 by definition.


### large

| comparison | A has fewer / equal / more vessels than B | geometric mean cost A/B at equal fleet | A cheaper / equal / dearer at equal fleet |
|---|---|---|---|
| triple vs g1 library, same seed (matched) | 19/122/9 | 1.0023 | 39/0/83 |
| triple vs Kisialiou (every pair: 3 x 3 runs) | 33/401/16 | 1.0058 | 10/0/391 |
| g1 library vs Kisialiou (every pair: 3 x 3 runs) | 30/376/44 | 1.0036 | 38/1/337 |

Restarts of 300 iterations completed per dataset inside the same CPU budget (mean over datasets and seeds): triple 202.2; g1 library 679.2; Kisialiou 5 by definition.


## 4. Seed spread and the two servers

| size | arm | seeds | mean ratio of each seed (new master denominator) | SD between seeds |
|---|---|---|---|---|
| small | triple | 5 | 1.0091 / 1.0012 / 1.0144 / 1.0013 / 1.0091 | 0.0057 |
| small | g1 library | 5 | 1.0168 / 1.0163 / 1.0158 / 1.0085 / 1.0084 | 0.0043 |
| small | v2 library | 5 | 1.0237 / 1.0087 / 1.0242 / 1.0285 / 1.0288 | 0.0082 |
| small | Kisialiou | 3 | 1.0340 / 1.0163 / 1.0265 | 0.0088 |
| small | Adaptive | 3 | 1.0250 / 1.0245 / 1.0242 | 0.0004 |
| medium | triple | 5 | 1.0505 / 1.0453 / 1.0319 / 1.0452 / 1.0310 | 0.0088 |
| medium | g1 library | 5 | 1.0555 / 1.0551 / 1.0546 / 1.0631 / 1.0549 | 0.0036 |
| medium | v2 library | 5 | 1.0588 / 1.0573 / 1.0537 / 1.0540 / 1.0621 | 0.0035 |
| medium | Kisialiou | 3 | 1.0791 / 1.0679 / 1.0780 | 0.0061 |
| medium | Adaptive | 3 | 1.0792 / 1.0924 / 1.0902 | 0.0071 |
| large | triple | 3 | 1.0368 / 1.0313 / 1.0272 | 0.0048 |
| large | g1 library | 3 | 1.0377 / 1.0470 / 1.0348 | 0.0064 |
| large | v2 library | 3 | 1.0274 / 1.0424 / 1.0400 | 0.0081 |
| large | Kisialiou | 3 | 1.0358 / 1.0373 / 1.0223 | 0.0082 |
| large | Adaptive | 3 | 1.0881 / 1.0946 / 1.0966 | 0.0045 |

Triple seeds 42-44 were trained and evaluated on the first server, 45-46 on the second (same CCX33 type; the second was 1-3% faster on the speed probe, about 0.02% in cost). The paired row 'seeds 45-46 against seeds 42-44' in section 2 is the check that the two servers agree.


## 5. By demand factor and time-window level (descriptive only: 3-17 datasets per cell)

Geometric mean of the triple (all seeds, seed-mean) over Kisialiou (3-seed mean) and over the g1 library, per group of datasets; W/T/L = triple cheaper / equal / dearer than Kisialiou.


### small

| group | datasets | triple / Kisialiou (geometric mean) | triple W/T/L vs Kisialiou | g1 library / Kisialiou | triple / g1 library |
|---|---|---|---|---|---|
| demand factor df 1 | 10 | 0.9828 | 2/0/8 | 0.9766 | 1.0064 |
| demand factor df 2 | 10 | 0.9500 | 3/0/7 | 0.9746 | 0.9747 |
| demand factor df 3 | 10 | 1.0001 | 3/2/5 | 0.9995 | 1.0006 |
| demand factor df 4 | 10 | 0.9999 | 4/2/4 | 1.0000 | 0.9999 |
| demand factor df 5 | 10 | 0.9881 | 2/8/0 | 0.9959 | 0.9922 |
| time window tw 000 | 10 | 0.9688 | 1/4/5 | 0.9944 | 0.9743 |
| time window tw 025 | 10 | 1.0009 | 2/1/7 | 1.0002 | 1.0007 |
| time window tw 050 | 10 | 1.0002 | 2/3/5 | 1.0000 | 1.0002 |
| time window tw 075 | 10 | 0.9890 | 3/3/4 | 0.9881 | 1.0009 |
| time window tw 100 | 10 | 0.9616 | 6/1/3 | 0.9640 | 0.9975 |


### medium

| group | datasets | triple / Kisialiou (geometric mean) | triple W/T/L vs Kisialiou | g1 library / Kisialiou | triple / g1 library |
|---|---|---|---|---|---|
| demand factor df 1 | 10 | 0.9818 | 4/0/6 | 0.9788 | 1.0031 |
| demand factor df 2 | 10 | 0.9697 | 5/0/5 | 0.9685 | 1.0012 |
| demand factor df 3 | 10 | 0.9707 | 3/0/7 | 0.9758 | 0.9948 |
| demand factor df 4 | 10 | 0.9562 | 6/0/4 | 0.9931 | 0.9627 |
| demand factor df 5 | 10 | 0.9704 | 6/2/2 | 0.9988 | 0.9716 |
| time window tw 000 | 10 | 0.9663 | 4/0/6 | 0.9916 | 0.9745 |
| time window tw 025 | 10 | 0.9861 | 2/0/8 | 0.9934 | 0.9926 |
| time window tw 050 | 10 | 0.9665 | 4/1/5 | 0.9937 | 0.9726 |
| time window tw 075 | 10 | 0.9716 | 6/1/3 | 0.9773 | 0.9942 |
| time window tw 100 | 10 | 0.9584 | 8/0/2 | 0.9592 | 0.9991 |


### large

| group | datasets | triple / Kisialiou (geometric mean) | triple W/T/L vs Kisialiou | g1 library / Kisialiou | triple / g1 library |
|---|---|---|---|---|---|
| demand factor df 1 | 10 | 0.9988 | 2/0/8 | 0.9942 | 1.0047 |
| demand factor df 2 | 10 | 1.0014 | 1/0/9 | 0.9884 | 1.0131 |
| demand factor df 3 | 10 | 1.0117 | 0/0/10 | 1.0039 | 1.0078 |
| demand factor df 4 | 10 | 1.0025 | 1/0/9 | 1.0137 | 0.9889 |
| demand factor df 5 | 10 | 0.9865 | 4/0/6 | 1.0394 | 0.9491 |
| time window tw 000 | 10 | 1.0061 | 1/0/9 | 1.0114 | 0.9948 |
| time window tw 025 | 10 | 1.0005 | 1/0/9 | 1.0013 | 0.9992 |
| time window tw 050 | 10 | 0.9991 | 1/0/9 | 1.0141 | 0.9853 |
| time window tw 075 | 10 | 0.9944 | 2/0/8 | 1.0096 | 0.9849 |
| time window tw 100 | 10 | 1.0006 | 3/0/7 | 1.0025 | 0.9981 |


## 6. What the triple policies play (logged restarts, sampled decisions)

Share of decisions per destroy / repair / improvement operator and per triple (48 possible). 'effective triples' = 1 / sum of squared shares (48 = uniform, 1 = one triple).


### small

| seed | decisions | top destroy | top repair | top improvement | top triple share | effective triples |
|---|---|---|---|---|---|---|
| s42 | 276272 | worst_visit_removal_kisialiou_small_v1 0.64 | first_fit_insertion_v1 0.64 | fleet_and_cost_reduction_kisialiou_v1 0.65 | 0.51 | 3.7 |
| s43 | 256490 | worst_visit_removal_kisialiou_small_v1 0.51 | first_fit_insertion_v1 0.63 | fleet_and_cost_reduction_kisialiou_v1 0.60 | 0.43 | 4.7 |
| s44 | 238951 | worst_visit_removal_kisialiou_small_v1 0.79 | first_fit_insertion_v1 0.68 | fleet_and_cost_reduction_kisialiou_v1 0.63 | 0.58 | 2.9 |
| s45 | 298806 | shaw_removal_kisialiou_small_v1 0.50 | first_fit_insertion_v1 0.40 | fleet_and_cost_reduction_kisialiou_v1 0.70 | 0.15 | 12.7 |
| s46 | 247819 | worst_visit_removal_kisialiou_small_v1 0.71 | first_fit_insertion_v1 0.72 | fleet_and_cost_reduction_kisialiou_v1 0.70 | 0.63 | 2.5 |

- all seeds, destroy: worst_visit_removal_kisialiou_small_v1 0.562, shaw_removal_kisialiou_small_v1 0.244, random_visit_removal_kisialiou_small_v1 0.194
- all seeds, repair: first_fit_insertion_v1 0.606, deep_greedy_rank_1 0.146, k_regret_2 0.136, k_regret_3 0.111
- all seeds, improvement: fleet_and_cost_reduction_kisialiou_v1 0.657, voyage_number_reduction_v1 0.147, deep_relocation_v10 0.130, deep_swap_v10 0.067


### medium

| seed | decisions | top destroy | top repair | top improvement | top triple share | effective triples |
|---|---|---|---|---|---|---|
| s42 | 300000 | shaw_removal_kisialiou_large_v1 0.77 | first_fit_insertion_v1 0.69 | fleet_and_cost_reduction_kisialiou_v1 0.74 | 0.59 | 2.8 |
| s43 | 300000 | worst_visit_removal_kisialiou_large_v1 0.38 | first_fit_insertion_v1 0.40 | fleet_and_cost_reduction_kisialiou_v1 0.61 | 0.16 | 14.0 |
| s44 | 300000 | random_visit_removal_kisialiou_large_v1 0.51 | first_fit_insertion_v1 0.63 | fleet_and_cost_reduction_kisialiou_v1 0.61 | 0.26 | 7.9 |
| s45 | 285182 | shaw_removal_kisialiou_large_v1 0.44 | first_fit_insertion_v1 0.72 | fleet_and_cost_reduction_kisialiou_v1 0.52 | 0.25 | 7.2 |
| s46 | 299319 | worst_visit_removal_kisialiou_large_v1 0.42 | first_fit_insertion_v1 0.53 | fleet_and_cost_reduction_kisialiou_v1 0.61 | 0.27 | 8.6 |

- all seeds, destroy: shaw_removal_kisialiou_large_v1 0.366, random_visit_removal_kisialiou_large_v1 0.345, worst_visit_removal_kisialiou_large_v1 0.289
- all seeds, repair: first_fit_insertion_v1 0.591, deep_greedy_rank_1 0.178, k_regret_3 0.119, k_regret_2 0.111
- all seeds, improvement: fleet_and_cost_reduction_kisialiou_v1 0.618, voyage_number_reduction_v1 0.284, deep_relocation_v10 0.064, deep_swap_v10 0.033


### large

| seed | decisions | top destroy | top repair | top improvement | top triple share | effective triples |
|---|---|---|---|---|---|---|
| s42 | 300000 | shaw_removal_kisialiou_large_v1 0.72 | first_fit_insertion_v1 0.77 | fleet_and_cost_reduction_kisialiou_v1 0.91 | 0.67 | 2.1 |
| s43 | 300000 | shaw_removal_kisialiou_large_v1 0.53 | first_fit_insertion_v1 0.43 | fleet_and_cost_reduction_kisialiou_v1 0.43 | 0.19 | 10.4 |
| s44 | 300000 | random_visit_removal_kisialiou_large_v1 0.86 | first_fit_insertion_v1 0.93 | fleet_and_cost_reduction_kisialiou_v1 0.91 | 0.80 | 1.6 |

- all seeds, destroy: shaw_removal_kisialiou_large_v1 0.442, random_visit_removal_kisialiou_large_v1 0.427, worst_visit_removal_kisialiou_large_v1 0.131
- all seeds, repair: first_fit_insertion_v1 0.710, k_regret_2 0.130, deep_greedy_rank_1 0.110, k_regret_3 0.050
- all seeds, improvement: fleet_and_cost_reduction_kisialiou_v1 0.750, voyage_number_reduction_v1 0.171, deep_relocation_v10 0.070, deep_swap_v10 0.009


Per-dataset table (rows = datasets, columns = methods, size-group and overall average rows): `output/exp12_analysis/triple/ratio_table_per_dataset_new_master.csv`
