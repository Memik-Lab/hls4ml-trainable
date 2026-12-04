# Training under the Resource strategy (weights in block memory)

csynth only (no implementation, no board): Vitis HLS 2024.1, 5 ns target, io_parallel, SGD, plugin at development commit 7868ff9d6 (not in this repository, see the README of this folder). The
designs of this folder's records, in the ReuseFactors of its fitting configuration (jets MLP 16-64-32-32-5: 8, 8, 4, 1;
MNIST MLP 784-128-10: 196, 4), the same for both strategies; the top with `train` and `apply_update` fixed to true.
"16-bit" is `fixed<16,6>` everywhere, "8-bit" is `fixed<8,3>` weights with the rest at 16 bits. Every run below has an
estimated clock of 3.630 ns (+0.02 ns slack) on the xczu7ev. "Cycles" is the sum of the module latencies of one call (an upper bound).
"Fits" means every resource at 70 % of the part or below; "over budget" is above 70 % and at most 100 %. No design uses
URAM.

Under the Resource strategy a trained Dense layer keeps its weights in a two-port RAM
(`nnet_utils/nnet_dense_resource_ram.h`, see [NUMERICS.md](../NUMERICS.md)); the values are those of the Latency strategy
bit for bit (simulation: `test_trainable_resource.py`).

## xczu7ev-ffvc1156-2-e (230,400 LUT, 460,800 FF, 1,728 DSP, 624 BRAM18)

| design | weights | strategy | LUT | FF | DSP | BRAM18 | cycles | |
|---|---|---|---|---|---|---|---|---|
| jets | 16-bit | Latency | 178,394 (77 %) | 61,827 (13 %) | 954 (55 %) | 39 (6 %) | 12,087 | over budget |
| jets | 16-bit | Resource | 121,011 (53 %) | 71,311 (15 %) | 940 (54 %) | 308 (49 %) | 15,562 | fits |
| jets | 8-bit | Latency | 178,138 (77 %) | 57,351 (12 %) | 954 (55 %) | 39 (6 %) | 12,087 | over budget |
| jets | 8-bit | Resource | 114,209 (50 %) | 58,732 (13 %) | 940 (54 %) | 166 (27 %) | 15,562 | fits |
| MNIST | 16-bit | Resource | 59,374 (26 %) | 55,896 (12 %) | 856 (50 %) | 596 (96 %) | 306,899 | over budget |
| MNIST | 8-bit | Resource | 58,458 (25 %) | 47,162 (10 %) | 856 (50 %) | 411 (66 %) | 306,899 | fits |

## xcvu9p-flga2104-2-e (1,182,240 LUT, 2,364,480 FF, 6,840 DSP, 4,320 BRAM18)

| design | weights | strategy | LUT | FF | DSP | BRAM18 | clock ns | cycles | |
|---|---|---|---|---|---|---|---|---|---|
| jets | 16-bit | Latency | 181,059 (15 %) | 56,521 (2 %) | 954 (14 %) | 28 (1 %) | 3.493 | 12,085 | fits |
| jets | 16-bit | Resource | 121,449 (10 %) | 66,138 (3 %) | 940 (14 %) | 348 (8 %) | 3.548 | 15,558 | fits |
| jets | 8-bit | Latency | 179,267 (15 %) | 53,525 (2 %) | 954 (14 %) | 28 (1 %) | 3.493 | 12,085 | fits |
| jets | 8-bit | Resource | 114,640 (10 %) | 54,798 (2 %) | 940 (14 %) | 188 (4 %) | 3.548 | 15,558 | fits |
| MNIST | 16-bit | Resource | 59,193 (5 %) | 60,888 (3 %) | 856 (13 %) | 578 (13 %) | 3.565 | 306,897 | fits |
| MNIST | 8-bit | Resource | 58,277 (5 %) | 49,594 (2 %) | 856 (13 %) | 400 (9 %) | 3.565 | 306,897 | fits |

## The grid CNN (7x7x2 input, Conv3-MaxPool-Conv4-AvgPool-Dense3-softmax)

Plugin at development commit 4299b5e02, the same set-up. The budget of 864 multipliers leaves every ReuseFactor at 1, so the forward passes
are fully parallel under both strategies. Estimated clock 3.630 ns (xczu7ev) and 3.632 ns (xcvu9p).

| part | weights | strategy | LUT | FF | DSP | BRAM18 | cycles | |
|---|---|---|---|---|---|---|---|---|
| xczu7ev | 16-bit | Latency | 59,196 (26 %) | 43,809 (10 %) | 306 (18 %) | 10 (2 %) | 6,830 | fits |
| xczu7ev | 16-bit | Resource | 86,735 (38 %) | 52,535 (11 %) | 297 (17 %) | 10 (2 %) | 5,607 | fits |
| xczu7ev | 8-bit | Latency | 59,196 (26 %) | 39,000 (8 %) | 306 (18 %) | 10 (2 %) | 6,830 | fits |
| xczu7ev | 8-bit | Resource | 78,108 (34 %) | 42,828 (9 %) | 297 (17 %) | 10 (2 %) | 5,607 | fits |
| xcvu9p | 16-bit | Latency | 60,995 (5 %) | 40,380 (2 %) | 306 (4 %) | 5 (0 %) | 6,816 | fits |
| xcvu9p | 16-bit | Resource | 86,663 (7 %) | 44,233 (2 %) | 297 (4 %) | 5 (0 %) | 5,601 | fits |
| xcvu9p | 8-bit | Latency | 60,939 (5 %) | 36,419 (2 %) | 306 (4 %) | 5 (0 %) | 6,816 | fits |
| xcvu9p | 8-bit | Resource | 78,036 (7 %) | 38,127 (2 %) | 297 (4 %) | 5 (0 %) | 5,601 | fits |

At ReuseFactor 1 there is nothing to save by sharing: the Resource design takes more LUTs and fewer cycles. The point of
the strategy for training is a network whose weights do not fit as registers.

## What to read in them

* The MNIST training step did not finish synthesis under the Latency strategy within the limit of the records (90
  minutes); under Resource it finished in about 10.
* The backward pass and the update take the weights from the memory one at a time, so the input gradient of a layer takes
  as many cycles as it has weights: on jets 3,232 of the 3,475 cycles that Resource adds. A parallel input gradient from
  the same memory was probed and cost about 70,000 LUT in selections on one layer of 64 x 32.
* MNIST's block RAM is its first layer: 100,352 weights, their batch sums and their averaged gradients, and the cycles are
  mostly the three passes over them. With 16-bit weights it is above the 70 % line on the xczu7ev.
* Two loops of a design may stay at two cycles: the weight sums where the memory of the sums has too few ports (as under
  Latency), and the update of an output layer with ReuseFactor 1, whose weights are one wide word.

## Convolutions

A trained Conv2D layer of the Vitis backend takes its weights in a widened memory (see
[NUMERICS.md](../NUMERICS.md)). With hls4ml's kernel the forward pass of a trained convolution waited for its weights when
ReuseFactor was above 1: on a CNN of two convolutions (12x12x1, 4 and 8 filters, ReuseFactor 3 and 9) its initiation
interval was 6 and 16, and the training step took 12,744 cycles. With the widened memory it takes 11,398 (102,152 LUT);
the Latency strategy takes 14,950 (108,275 LUT).

## The four 16-bit designs again, on the kernels of this repository

The records above were made at the development commits named, whose kernels differ in detail from the ones in this
repository; the Resource kernels here come out a little smaller. The same designs (16-bit weights, `--fitting 864`, `--strategy` as named, the top with `train` and
`apply_update` fixed to true, Vitis HLS 2024.1, xczu7ev, 5 ns target, estimated clock 3.630 ns, +0.02 ns slack) were
synthesized again from this tree; the records are in brackets.

| design | strategy | LUT | FF | DSP | BRAM18 | cycles |
|---|---|---|---|---|---|---|
| jets | Latency | 178,394 (178,394) | 61,827 (61,827) | 954 (954) | 39 (39) | 12,087 (12,087) |
| jets | Resource | 118,051 (121,011) | 68,370 (71,311) | 936 (940) | 308 (308) | 15,526 (15,562) |
| grid CNN | Latency | 59,134 (59,196) | 43,801 (43,809) | 306 (306) | 10 (10) | 6,824 (6,830) |
| grid CNN | Resource | 84,008 (86,735) | 49,696 (52,535) | 293 (297) | 10 (10) | 5,566 (5,607) |

The 8-bit rows, MNIST and the xcvu9p were not run again.

## Not covered

1x1, depthwise and 1D convolutions, and the Conv2D of the Vivado backend, under the Resource strategy (they keep hls4ml's
kernels); place and route.

## Reproduce

```bash
python docs/trainable/synthesis/tools/make_designs.py jets_mlp mnist_mlp --out RUNS/resource --fitting 864 --strategy Resource
python docs/trainable/synthesis/tools/run_csynth.py RUNS/resource/jets_mlp-p16-train --variant update
```

The Latency rows are the same commands with `--strategy Latency`. For the xcvu9p, set the part in the project's
`project.tcl` before the run.
