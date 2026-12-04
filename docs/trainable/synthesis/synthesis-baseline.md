# Synthesis baseline

See README.md for the fields. Tools: {"vitis-run": "****** vitis-run v2024.1 (64-bit)", "vitis_hls": "Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2024.1 (64-bit)"}. Part xczu7ev-ffvc1156-2-e, io_parallel, SGD.

## plugin-defaults: first runs (projects)

training top with the loader of the test bench stubbed in the wrapper (before the guard of 352b9f2cc)

| design | precision | top | status | latency, tool-reported (cycles) | II | derived cycles (sum of modules, upper bound) | LUT | FF | DSP | BRAM18 | est. clock (ns) | top slack (ns) | softmax table | wall s / CPU s / peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jets_mlp | p16 | inference | does-not-fit ['DSP'] | 17-17 | 1 | - | 124186 (54%) | 45209 (10%) | 3218 (186%) | 4 (1%) | 3.629 | +0.02 | 1024 | 544 / - / 1.9 |
| jets_mlp | p16 | train-step | does-not-fit ['DSP'] | none reported | undef | 12083 | 187338 (81%) | 119772 (26%) | 4410 (255%) | 30 (5%) | 7.128 | -3.48 | 1024 | 1369 / 1320 / 3.32 |
| jets_mlp | p16 | train-step | tool-error (HLS 207-2972, HLS 207-3789, HLS 207-3690) | none reported | - | - | - | - | - | - | - | - | - | - / - / - |
| jets_mlp | w8 | inference | completed | 15-15 | 1 | - | 115378 (50%) | 13278 (3%) | 25 (1%) | 4 (1%) | 3.615 | +0.03 | 1024 | 383 / 354 / 1.2 |
| jets_mlp | w8 | train-step | does-not-fit ['DSP'] | none reported | undef | 12083 | 187210 (81%) | 109176 (24%) | 4410 (255%) | 30 (5%) | 7.128 | -3.48 | 1024 | 1408 / 1366 / 3.3 |
| jets_mlp | w8 | train-step | tool-error (HLS 207-2972, HLS 207-3789, HLS 207-3690, HLS 207-59) | none reported | - | - | - | - | - | - | - | - | - | 20 / 14 / 0.0 |
| grid_cnn | p16 | inference | completed | 76-78 | 49 | - | 50514 (22%) | 47569 (10%) | 171 (10%) | 3 (0%) | 3.583 | +0.07 | 1024 | 182 / 123 / 0.97 |
| grid_cnn | p16 | train-step | completed | none reported | undef | 6821 | 57088 (25%) | 39431 (9%) | 306 (18%) | 6 (1%) | 5.920 | -2.27 | 1024 | 201 / 178 / 1.5 |
| grid_cnn | p16 | train-step | tool-error (HLS 207-2972, HLS 207-3789, HLS 207-3690) | none reported | - | - | - | - | - | - | - | - | - | 40 / 19 / 0.57 |
| grid_cnn | w8 | inference | completed | 76-78 | 49 | - | 52701 (23%) | 47081 (10%) | 10 (1%) | 3 (0%) | 3.630 | +0.02 | 1024 | 121 / 107 / 0.98 |
| grid_cnn | w8 | train-step | completed | none reported | undef | 6821 | 57088 (25%) | 34622 (8%) | 306 (18%) | 6 (1%) | 5.920 | -2.27 | 1024 | 181 / 151 / 1.53 |
| grid_cnn | w8 | train-step | tool-error (HLS 207-2972, HLS 207-3789, HLS 207-3690) | none reported | - | - | - | - | - | - | - | - | - | 20 / 16 / 0.0 |

## plugin-defaults: final (projects-352b)

ReuseFactor 1, Latency strategy

| design | precision | top | status | latency, tool-reported (cycles) | II | derived cycles (sum of modules, upper bound) | LUT | FF | DSP | BRAM18 | est. clock (ns) | top slack (ns) | softmax table | wall s / CPU s / peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist_mlp | p16 | inference | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5409 / 5 / 2.01 |
| mnist_mlp | p16 | train-step | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5409 / 5 / 2.02 |
| mnist_mlp | w8 | inference | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5408 / 5 / 1.89 |
| mnist_mlp | w8 | train-step | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5408 / 4 / 1.89 |
| jets_mlp | p16 | train-step | does-not-fit ['DSP'] | none reported | undef | 12083 | 187426 (81%) | 119801 (26%) | 4410 (255%) | 30 (5%) | 7.128 | -3.48 | 1024 | 1126 / 1103 / 3.27 |
| jets_mlp | w8 | train-step | does-not-fit ['DSP'] | none reported | undef | 12083 | 187298 (81%) | 109205 (24%) | 4410 (255%) | 30 (5%) | 7.128 | -3.48 | 1024 | 945 / 923 / 3.26 |
| grid_cnn | p16 | train-step | completed | none reported | undef | 6822 | 57134 (25%) | 39432 (9%) | 306 (18%) | 6 (1%) | 5.920 | -2.27 | 1024 | 161 / 141 / 1.45 |
| grid_cnn | w8 | train-step | completed | none reported | undef | 6822 | 57134 (25%) | 34623 (8%) | 306 (18%) | 6 (1%) | 5.920 | -2.27 | 1024 | 161 / 135 / 1.53 |

## fitting: Resource strategy (projects-fit-b864)

Resource strategy, ReuseFactor by a budget of 864 multipliers: training does not synthesize

| design | precision | top | status | latency, tool-reported (cycles) | II | derived cycles (sum of modules, upper bound) | LUT | FF | DSP | BRAM18 | est. clock (ns) | top slack (ns) | softmax table | wall s / CPU s / peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist_mlp | p16 | inference | completed | 211-213 | 196 | - | 65244 (28%) | 64061 (14%) | 842 (49%) | 376 (60%) | 3.647 | +0.00 | 1024 | 362 / 333 / 1.8 |
| mnist_mlp | w8 | inference | completed | 211-213 | 196 | - | 65244 (28%) | 64061 (14%) | 840 (49%) | 191 (31%) | 3.647 | +0.00 | 1024 | 281 / 272 / 1.7 |
| jets_mlp | p16 | inference | completed | 39-42 | 8 | - | 54989 (24%) | 47892 (10%) | 785 (45%) | 289 (46%) | 3.617 | +0.03 | 1024 | 80 / 66 / 0.84 |
| jets_mlp | p16 | train-step | tool-error (SCHED 204-42) | none reported | - | - | - | - | - | - | - | - | 1024 | 241 / 227 / 1.58 |
| jets_mlp | w8 | inference | completed | 38-41 | 8 | - | 56831 (25%) | 46266 (10%) | 664 (38%) | 147 (24%) | 3.569 | +0.08 | 1024 | 80 / 61 / 1.0 |
| jets_mlp | w8 | train-step | tool-error (SCHED 204-42) | none reported | - | - | - | - | - | - | - | - | 1024 | 261 / 241 / 1.58 |
| grid_cnn | p16 | inference | completed | 78-78 | 53 | - | 48719 (21%) | 43467 (9%) | 171 (10%) | 3 (0%) | 3.583 | +0.07 | 1024 | 80 / 65 / 0.87 |
| grid_cnn | p16 | train-step | completed | none reported | undef | 4970 | 64061 (28%) | 32202 (7%) | 306 (18%) | 7 (1%) | 6.731 | -3.08 | 1024 | 141 / 129 / 1.36 |
| grid_cnn | w8 | inference | completed | 78-78 | 53 | - | 50938 (22%) | 42752 (9%) | 10 (1%) | 3 (0%) | 3.583 | +0.07 | 1024 | 80 / 65 / 0.87 |
| grid_cnn | w8 | train-step | completed | none reported | undef | 4969 | 59221 (26%) | 28592 (6%) | 306 (18%) | 6 (1%) | 6.731 | -3.08 | 1024 | 141 / 126 / 1.36 |

## fitting: Latency strategy (projects-fitlat-b864)

Latency strategy, ReuseFactor by a budget of 864 multipliers

| design | precision | top | status | latency, tool-reported (cycles) | II | derived cycles (sum of modules, upper bound) | LUT | FF | DSP | BRAM18 | est. clock (ns) | top slack (ns) | softmax table | wall s / CPU s / peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mnist_mlp | p16 | inference | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5414 / 5 / 1.96 |
| mnist_mlp | p16 | train-step | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5411 / 5 / 1.97 |
| mnist_mlp | w8 | inference | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5413 / 5 / 1.85 |
| mnist_mlp | w8 | train-step | cap-hit | none reported | - | - | - | - | - | - | - | - | 1024 | 5413 / 5 / 1.85 |
| jets_mlp | p16 | inference | completed | 31-31 | 8 | - | 142958 (62%) | 52586 (11%) | 785 (45%) | 4 (1%) | 3.621 | +0.03 | 1024 | 241 / 226 / 1.47 |
| jets_mlp | p16 | train-step | completed | none reported | undef | 12087 | 177224 (77%) | 59265 (13%) | 954 (55%) | 30 (5%) | 7.816 | -4.17 | 1024 | 744 / 723 / 2.37 |
| jets_mlp | p16 | train-forward | completed | none reported | undef | 30 | 143689 (62%) | 47298 (10%) | 790 (46%) | 2 (0%) | 7.971 | -4.32 | 1024 | 322 / 293 / 1.63 |
| jets_mlp | p16 | train-no-update | completed | none reported | undef | 3703 | 152944 (66%) | 63459 (14%) | 926 (54%) | 24 (4%) | 7.971 | -4.32 | 1024 | 342 / 315 / 1.9 |
| jets_mlp | p16 | train-with-update | completed | none reported | undef | 12087 | 177222 (77%) | 59265 (13%) | 954 (55%) | 30 (5%) | 7.816 | -4.17 | 1024 | 724 / 700 / 2.39 |
| jets_mlp | w8 | inference | completed | 15-15 | 2 | - | 115414 (50%) | 13273 (3%) | 25 (1%) | 4 (1%) | 3.615 | +0.03 | 1024 | 241 / 219 / 1.18 |
| jets_mlp | w8 | train-step | completed | none reported | undef | 12087 | 176968 (77%) | 54789 (12%) | 954 (55%) | 30 (5%) | 7.816 | -4.17 | 1024 | 764 / 733 / 2.43 |
| jets_mlp | w8 | train-forward | completed | none reported | undef | 21 | 116168 (50%) | 9829 (2%) | 30 (2%) | 2 (0%) | 8.028 | -4.38 | 1024 | 241 / 213 / 1.24 |
| jets_mlp | w8 | train-no-update | completed | none reported | undef | 3694 | 125463 (54%) | 25480 (6%) | 166 (10%) | 8 (1%) | 8.028 | -4.38 | 1024 | 261 / 247 / 1.41 |
| jets_mlp | w8 | train-with-update | completed | none reported | undef | 12087 | 176966 (77%) | 54789 (12%) | 954 (55%) | 30 (5%) | 7.816 | -4.17 | 1024 | 744 / 721 / 2.39 |
| grid_cnn | p16 | train-forward | completed | none reported | undef | 2423 | 24877 (11%) | 14970 (3%) | 176 (10%) | 2 (0%) | 5.920 | -2.27 | 1024 | 121 / 100 / 0.96 |
| grid_cnn | p16 | train-no-update | completed | none reported | undef | 4192 | 45207 (20%) | 28167 (6%) | 258 (15%) | 5 (1%) | 5.920 | -2.27 | 1024 | 141 / 127 / 1.1 |
| grid_cnn | p16 | train-with-update | completed | none reported | undef | 6822 | 57132 (25%) | 39432 (9%) | 306 (18%) | 6 (1%) | 5.920 | -2.27 | 1024 | 161 / 149 / 1.37 |
| grid_cnn | w8 | train-forward | completed | none reported | undef | 2422 | 26194 (11%) | 12917 (3%) | 15 (1%) | 2 (0%) | 6.088 | -2.44 | 1024 | 101 / 93 / 0.8 |
| grid_cnn | w8 | train-no-update | completed | none reported | undef | 4191 | 46539 (20%) | 26108 (6%) | 97 (6%) | 5 (1%) | 6.088 | -2.44 | 1024 | 141 / 130 / 1.07 |
| grid_cnn | w8 | train-with-update | completed | none reported | undef | 6822 | 57132 (25%) | 34623 (8%) | 306 (18%) | 6 (1%) | 5.920 | -2.27 | 1024 | 181 / 150 / 1.54 |

## fitting: Latency strategy, 12 ns (projects-fitlat-b864-clk12)

the same at a 12 ns target

| design | precision | top | status | latency, tool-reported (cycles) | II | derived cycles (sum of modules, upper bound) | LUT | FF | DSP | BRAM18 | est. clock (ns) | top slack (ns) | softmax table | wall s / CPU s / peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jets_mlp | p16 | inference | completed | 20-20 | 7 | - | 142690 (62%) | 26122 (6%) | 785 (45%) | 4 (1%) | 7.926 | +0.83 | 1024 | 302 / 286 / 1.34 |
| jets_mlp | p16 | train-step | completed | none reported | undef | 12068 | 174740 (76%) | 44999 (10%) | 954 (55%) | 30 (5%) | 20.413 | -11.65 | 1024 | 683 / 649 / 2.42 |

## fitting: Latency strategy, softmax table 16384 (projects-fitlat-ts16384-b864)

the same with the softmax table size of the paper configurations

| design | precision | top | status | latency, tool-reported (cycles) | II | derived cycles (sum of modules, upper bound) | LUT | FF | DSP | BRAM18 | est. clock (ns) | top slack (ns) | softmax table | wall s / CPU s / peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jets_mlp | p16 | inference | completed | 31-31 | 8 | - | 142958 (62%) | 52586 (11%) | 785 (45%) | 46 (7%) | 3.621 | +0.03 | 16384 | 463 / 448 / 1.51 |
| jets_mlp | p16 | train-step | completed | none reported | undef | 12087 | 177156 (77%) | 59248 (13%) | 954 (55%) | 54 (9%) | 7.816 | -4.17 | 16384 | 1107 / 1085 / 2.42 |
| jets_mlp | w8 | inference | completed | 15-15 | 2 | - | 115414 (50%) | 13273 (3%) | 25 (1%) | 46 (7%) | 3.615 | +0.03 | 16384 | 524 / 508 / 1.33 |
| jets_mlp | w8 | train-step | completed | none reported | undef | 12087 | 176900 (77%) | 54772 (12%) | 954 (55%) | 54 (9%) | 7.816 | -4.17 | 16384 | 885 / 865 / 2.41 |
| grid_cnn | p16 | inference | completed | 76-78 | 49 | - | 50514 (22%) | 47569 (10%) | 171 (10%) | 36 (6%) | 3.583 | +0.07 | 16384 | 141 / 118 / 1.09 |
| grid_cnn | p16 | train-step | completed | none reported | undef | 6821 | 57100 (25%) | 39435 (9%) | 306 (18%) | 30 (5%) | 5.920 | -2.27 | 16384 | 302 / 279 / 1.53 |
| grid_cnn | w8 | inference | completed | 76-78 | 49 | - | 52701 (23%) | 47081 (10%) | 10 (1%) | 36 (6%) | 3.630 | +0.02 | 16384 | 161 / 148 / 1.09 |
| grid_cnn | w8 | train-step | completed | none reported | undef | 6821 | 57100 (25%) | 34626 (8%) | 306 (18%) | 30 (5%) | 5.920 | -2.27 | 16384 | 322 / 291 / 1.54 |
