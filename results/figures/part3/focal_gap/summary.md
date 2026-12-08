# Focal-gap experiment (metric depth, no alignment)

Settings: `pred` per-frame predicted focal; `median` one focal = median of per-frame predictions; `gt` GT focal; `video*` Depth Pro 2 video mode (own focal = median of first window / all-frame median / GT). `median_rescale_only` = per-frame depth multiplied by f_med/f_pred without re-running (diagnostic).

## dp2-h

| clip | setting | AbsRel ↓ | δ1 ↑ | RMSE ↓ | fx used (GT) | fx err % | scale bias | scale log-std | scale jump %/frame | gap closed (AbsRel) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bonn_balloon2 | pred | 0.3446 | 0.192 | 0.988 | 643 (543) | 18.5 | 1.324 | 0.048 | 2.11 | -0% |
| bonn_balloon2 | median | 0.3512 | 0.137 | 1.005 | 643 (543) | 18.5 | 1.317 | 0.038 | 0.99 | -3% |
| bonn_balloon2 | gt | 0.1416 | 0.943 | 0.459 | 543 (543) | 0.0 | 1.111 | 0.038 | 0.99 | 100% |
| bonn_balloon2 | video | 0.3236 | 0.159 | 0.921 | 643 (543) | 18.5 | 1.299 | 0.023 | 0.29 | 10% |
| bonn_balloon2 | video_median_all | 0.3241 | 0.157 | 0.923 | 643 (543) | 18.5 | 1.300 | 0.023 | 0.29 | 10% |
| bonn_balloon2 | video_gt | 0.1190 | 0.978 | 0.393 | 543 (543) | 0.0 | 1.097 | 0.023 | 0.29 | 111% |
| bonn_crowd2 | pred | 0.2767 | 0.538 | 0.783 | 639 (543) | 17.8 | 1.250 | 0.043 | 3.30 | -0% |
| bonn_crowd2 | median | 0.2908 | 0.488 | 0.812 | 639 (543) | 17.8 | 1.255 | 0.019 | 0.85 | -8% |
| bonn_crowd2 | gt | 0.0996 | 0.974 | 0.365 | 543 (543) | 0.0 | 1.065 | 0.019 | 0.85 | 100% |
| bonn_crowd2 | video | 0.2709 | 0.624 | 0.740 | 633 (543) | 16.6 | 1.233 | 0.011 | 0.26 | 3% |
| bonn_crowd2 | video_median_all | 0.2837 | 0.525 | 0.771 | 639 (543) | 17.8 | 1.245 | 0.011 | 0.26 | -4% |
| bonn_crowd2 | video_gt | 0.0917 | 0.978 | 0.335 | 543 (543) | 0.0 | 1.057 | 0.011 | 0.26 | 104% |
| bonn_person_tracking2 | pred | 0.2740 | 0.413 | 0.847 | 635 (543) | 17.0 | 1.283 | 0.056 | 2.43 | -0% |
| bonn_person_tracking2 | median | 0.2950 | 0.219 | 0.908 | 635 (543) | 17.0 | 1.288 | 0.018 | 0.75 | -13% |
| bonn_person_tracking2 | gt | 0.1078 | 0.985 | 0.367 | 543 (543) | 0.0 | 1.101 | 0.018 | 0.75 | 100% |
| bonn_person_tracking2 | video | 0.2981 | 0.168 | 0.911 | 645 (543) | 18.7 | 1.293 | 0.007 | 0.20 | -15% |
| bonn_person_tracking2 | video_median_all | 0.2796 | 0.284 | 0.857 | 635 (543) | 17.0 | 1.275 | 0.007 | 0.20 | -3% |
| bonn_person_tracking2 | video_gt | 0.0946 | 0.990 | 0.325 | 543 (543) | 0.0 | 1.089 | 0.007 | 0.20 | 108% |

**Mean over 3 clips**

| setting | AbsRel | δ1 | RMSE | fx err % | scale log-std | scale jump %/frame | AbsRel vs pred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pred | 0.2984 | 0.381 | 0.873 | 17.8 | 0.049 | 2.61 | +0.0% |
| median | 0.3123 | 0.281 | 0.908 | 17.8 | 0.025 | 0.86 | +4.7% |
| gt | 0.1163 | 0.967 | 0.397 | 0.0 | 0.025 | 0.86 | -61.0% |
| video | 0.2975 | 0.317 | 0.857 | 17.9 | 0.013 | 0.25 | -0.3% |
| video_median_all | 0.2958 | 0.322 | 0.850 | 17.8 | 0.013 | 0.25 | -0.9% |
| video_gt | 0.1018 | 0.982 | 0.351 | 0.0 | 0.013 | 0.25 | -65.9% |

Timing (s/frame, first clip): {'sec_per_frame_image': 0.09786350727081299, 'sec_per_frame_video': 0.09062927202744918}

## dp2-l

| clip | setting | AbsRel ↓ | δ1 ↑ | RMSE ↓ | fx used (GT) | fx err % | scale bias | scale log-std | scale jump %/frame | gap closed (AbsRel) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bonn_balloon2 | pred | 0.3863 | 0.076 | 1.080 | 643 (543) | 18.5 | 1.352 | 0.036 | 2.25 | -0% |
| bonn_balloon2 | median | 0.3931 | 0.044 | 1.098 | 643 (543) | 18.5 | 1.361 | 0.028 | 1.22 | -3% |
| bonn_balloon2 | gt | 0.1773 | 0.931 | 0.536 | 543 (543) | 0.0 | 1.148 | 0.028 | 1.22 | 100% |
| bonn_balloon2 | video | 0.3141 | 0.168 | 0.891 | 643 (543) | 18.5 | 1.297 | 0.015 | 0.28 | 35% |
| bonn_balloon2 | video_median_all | 0.3146 | 0.165 | 0.892 | 643 (543) | 18.5 | 1.297 | 0.015 | 0.28 | 34% |
| bonn_balloon2 | video_gt | 0.1122 | 0.978 | 0.371 | 543 (543) | 0.0 | 1.095 | 0.015 | 0.28 | 131% |
| bonn_crowd2 | pred | 0.2831 | 0.471 | 0.797 | 639 (543) | 17.8 | 1.258 | 0.043 | 3.32 | -0% |
| bonn_crowd2 | median | 0.2973 | 0.428 | 0.827 | 639 (543) | 17.8 | 1.262 | 0.017 | 0.82 | -8% |
| bonn_crowd2 | gt | 0.1054 | 0.975 | 0.374 | 543 (543) | 0.0 | 1.071 | 0.017 | 0.82 | 100% |
| bonn_crowd2 | video | 0.2481 | 0.727 | 0.702 | 633 (543) | 16.6 | 1.211 | 0.013 | 0.29 | 20% |
| bonn_crowd2 | video_median_all | 0.2607 | 0.659 | 0.732 | 639 (543) | 17.8 | 1.224 | 0.013 | 0.29 | 13% |
| bonn_crowd2 | video_gt | 0.0773 | 0.979 | 0.314 | 543 (543) | 0.0 | 1.039 | 0.013 | 0.29 | 116% |
| bonn_person_tracking2 | pred | 0.2986 | 0.284 | 0.914 | 635 (543) | 17.0 | 1.308 | 0.055 | 2.61 | -0% |
| bonn_person_tracking2 | median | 0.3202 | 0.086 | 0.977 | 635 (543) | 17.0 | 1.315 | 0.016 | 0.97 | -13% |
| bonn_person_tracking2 | gt | 0.1297 | 0.983 | 0.422 | 543 (543) | 0.0 | 1.123 | 0.016 | 0.97 | 100% |
| bonn_person_tracking2 | video | 0.2998 | 0.142 | 0.908 | 645 (543) | 18.7 | 1.291 | 0.007 | 0.22 | -1% |
| bonn_person_tracking2 | video_median_all | 0.2812 | 0.273 | 0.854 | 635 (543) | 17.0 | 1.273 | 0.007 | 0.22 | 10% |
| bonn_person_tracking2 | video_gt | 0.0959 | 0.990 | 0.323 | 543 (543) | 0.0 | 1.087 | 0.007 | 0.22 | 120% |

**Mean over 3 clips**

| setting | AbsRel | δ1 | RMSE | fx err % | scale log-std | scale jump %/frame | AbsRel vs pred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pred | 0.3227 | 0.277 | 0.930 | 17.8 | 0.045 | 2.73 | +0.0% |
| median | 0.3369 | 0.186 | 0.967 | 17.8 | 0.020 | 1.01 | +4.4% |
| gt | 0.1374 | 0.963 | 0.444 | 0.0 | 0.020 | 1.01 | -57.4% |
| video | 0.2873 | 0.346 | 0.834 | 17.9 | 0.012 | 0.27 | -11.0% |
| video_median_all | 0.2855 | 0.365 | 0.826 | 17.8 | 0.012 | 0.27 | -11.5% |
| video_gt | 0.0951 | 0.982 | 0.336 | 0.0 | 0.012 | 0.27 | -70.5% |

Timing (s/frame, first clip): {'sec_per_frame_image': 0.0960060184652155, 'sec_per_frame_video': 0.05424164208498868}

## moge2-l

| clip | setting | AbsRel ↓ | δ1 ↑ | RMSE ↓ | fx used (GT) | fx err % | scale bias | scale log-std | scale jump %/frame | gap closed (AbsRel) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bonn_balloon2 | pred | 0.1434 | 0.826 | 0.381 | 455 (543) | 16.2 | 0.877 | 0.046 | 1.93 | -0% |
| bonn_balloon2 | median | 0.1432 | 0.862 | 0.380 | 455 (543) | 16.2 | 0.882 | 0.028 | 0.92 | 0% |
| bonn_balloon2 | median_rescale_only | 0.1460 | 0.844 | 0.389 | 455 (543) | 16.2 | 0.879 | 0.034 | 0.95 | -3% |
| bonn_balloon2 | gt | 0.0538 | 0.973 | 0.208 | 543 (543) | 0.0 | 1.012 | 0.031 | 0.93 | 100% |
| bonn_crowd2 | pred | 0.1658 | 0.713 | 0.368 | 446 (543) | 17.8 | 0.853 | 0.041 | 2.47 | -0% |
| bonn_crowd2 | median | 0.1646 | 0.765 | 0.367 | 446 (543) | 17.8 | 0.858 | 0.026 | 1.38 | 2% |
| bonn_crowd2 | median_rescale_only | 0.1651 | 0.754 | 0.369 | 446 (543) | 17.8 | 0.846 | 0.038 | 1.03 | 1% |
| bonn_crowd2 | gt | 0.0954 | 0.924 | 0.253 | 543 (543) | 0.0 | 0.985 | 0.057 | 1.25 | 100% |
| bonn_person_tracking2 | pred | 0.1156 | 0.901 | 0.346 | 488 (543) | 10.1 | 0.896 | 0.054 | 2.18 | -0% |
| bonn_person_tracking2 | median | 0.1088 | 0.982 | 0.326 | 488 (543) | 10.1 | 0.896 | 0.021 | 1.26 | 8% |
| bonn_person_tracking2 | median_rescale_only | 0.1082 | 0.980 | 0.324 | 488 (543) | 10.1 | 0.899 | 0.020 | 1.29 | 9% |
| bonn_person_tracking2 | gt | 0.0351 | 0.993 | 0.145 | 543 (543) | 0.0 | 0.982 | 0.020 | 1.23 | 100% |

**Mean over 3 clips**

| setting | AbsRel | δ1 | RMSE | fx err % | scale log-std | scale jump %/frame | AbsRel vs pred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pred | 0.1416 | 0.813 | 0.365 | 14.7 | 0.047 | 2.19 | +0.0% |
| median | 0.1389 | 0.870 | 0.358 | 14.7 | 0.025 | 1.18 | -1.9% |
| median_rescale_only | 0.1398 | 0.859 | 0.361 | 14.7 | 0.031 | 1.09 | -1.3% |
| gt | 0.0614 | 0.963 | 0.202 | 0.0 | 0.036 | 1.14 | -56.6% |

Timing (s/frame, first clip): {'sec_per_frame_image': 0.15886174115267668}

## unidepthv2-l

| clip | setting | AbsRel ↓ | δ1 ↑ | RMSE ↓ | fx used (GT) | fx err % | scale bias | scale log-std | scale jump %/frame | gap closed (AbsRel) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bonn_balloon2 | pred | 0.0668 | 0.975 | 0.247 | 511 (543) | 5.8 | 0.977 | 0.029 | 1.22 | -0% |
| bonn_balloon2 | median | 0.0621 | 0.975 | 0.243 | 511 (543) | 5.8 | 0.984 | 0.018 | 0.76 | 216% |
| bonn_balloon2 | median_rescale_only | 0.0622 | 0.975 | 0.246 | 511 (543) | 5.8 | 0.987 | 0.017 | 0.79 | 213% |
| bonn_balloon2 | gt | 0.0646 | 0.974 | 0.260 | 543 (543) | 0.0 | 1.013 | 0.018 | 0.76 | 100% |
| bonn_crowd2 | pred | 0.0688 | 0.978 | 0.270 | 561 (543) | 3.4 | 1.016 | 0.028 | 1.44 | -0% |
| bonn_crowd2 | median | 0.0638 | 0.978 | 0.264 | 561 (543) | 3.3 | 1.016 | 0.020 | 0.81 | 63% |
| bonn_crowd2 | median_rescale_only | 0.0648 | 0.978 | 0.265 | 561 (543) | 3.3 | 1.009 | 0.026 | 0.77 | 50% |
| bonn_crowd2 | gt | 0.0608 | 0.978 | 0.251 | 543 (543) | 0.0 | 0.997 | 0.020 | 0.81 | 100% |
| bonn_person_tracking2 | pred | 0.0368 | 0.994 | 0.147 | 525 (543) | 3.4 | 0.997 | 0.028 | 0.87 | -0% |
| bonn_person_tracking2 | median | 0.0310 | 0.994 | 0.134 | 525 (543) | 3.3 | 0.993 | 0.014 | 0.73 | 135% |
| bonn_person_tracking2 | median_rescale_only | 0.0334 | 0.994 | 0.142 | 525 (543) | 3.3 | 0.994 | 0.019 | 0.79 | 79% |
| bonn_person_tracking2 | gt | 0.0325 | 0.994 | 0.141 | 543 (543) | 0.0 | 1.009 | 0.014 | 0.74 | 100% |

**Mean over 3 clips**

| setting | AbsRel | δ1 | RMSE | fx err % | scale log-std | scale jump %/frame | AbsRel vs pred |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pred | 0.0575 | 0.982 | 0.221 | 4.2 | 0.028 | 1.18 | +0.0% |
| median | 0.0523 | 0.982 | 0.213 | 4.1 | 0.017 | 0.76 | -9.1% |
| median_rescale_only | 0.0535 | 0.982 | 0.218 | 4.1 | 0.020 | 0.78 | -7.0% |
| gt | 0.0526 | 0.982 | 0.217 | 0.0 | 0.018 | 0.77 | -8.4% |

Timing (s/frame, first clip): {'sec_per_frame_image': 0.0960489186373624}

