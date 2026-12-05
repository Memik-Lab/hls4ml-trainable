# Numerics of a trainable project

Where a trainable project (`Model.Trainable: True`) behaves differently from stock hls4ml, or guards against a numerical problem
that fixed-point training meets, with the test that proves each point. A project that is not trained is converted exactly as
hls4ml converts it (`test_trainable_stock_equivalence.py`, `test_trainable_additive.py`); everything below applies to trainable
projects only, and where a key restores the stock behaviour it is named.

"Stock main" is upstream hls4ml at `b818bcee7`. Numbers for stock hls4ml come from runs on it; Vivado backend, `compile()` and
`predict()`. Test names are `file::test`; the tests are in `test/pytest/`. Libraries named for quantized layers: QKeras
(`qkeras-v3` 1.2.3, Keras 3.14.1) and HGQ2 (0.2.0, Keras 3.15.1).

## Softmax

### The distance to the largest logit wraps (stock) and saturates (trainable)

*Stock.* The stable softmax holds `x_max - x` in `ap_ufixed<W-1, I-1>` with truncation and wrap. A distance of `2^(I-1)` or
more wraps to a small one. A softmax over the identity with logits (4, 0, -4) at `fixed<8,4>` gives (0.5, 0.0093, 0.5), exact
(0.9817, 0.018, 0.0003); logits (16, 0, -16) at `fixed<16,6>` give (0.5, 0, 0.5), exact (1, 0, 0). Same in io_stream.

*Trainable.* The same type with `AP_SAT`, written by the project's own config template (upstream's is not edited). Bit for bit
what stock gives wherever stock did not wrap; a distance beyond the range is the largest one.

*Tests.* `test_trainable_softmax_range.py::test_far_apart_logits_keep_their_order`,
`::test_logits_that_do_not_wrap_give_what_hls4ml_gives` (against stock, bit for bit),
`::test_a_trainable_project_holds_the_distance_in_a_saturating_type`, `::test_a_project_that_is_not_trained_keeps_hls4mls_type`.

### Table precisions of the configuration are honoured

*Stock.* `LayerName.<softmax>.Precision.exp_table`, `inv_table` and `inv_inp` are read for no layer: the types stay
`fixed<18,8,RND,SAT>` whatever the configuration says; only `accum` applies.

*Trainable.* A value set for the layer, its type or the model applies. A value equal to hls4ml's default for that type is not a
setting (hls4ml's own config helper lists every default when the backend is named).

*Tests.* `test_trainable_softmax_precisions.py::test_the_table_precisions_apply_in_a_trainable_project`,
`::test_the_defaults_stay_where_nothing_is_set`, `::test_a_project_that_is_not_trained_is_converted_as_hls4ml_does`.

### Unbiased softmax tables by default; `SoftmaxTables: 'stock'`

*Stock.* The inverse table is addressed by the top 10 bits of the sum of the exponentials, held in `inv_inp_t`, `fixed<18,8>`.
Half of the table is for negative values and the positive half spans 0 to 128, so over sums of 1 to 10 a bin is 0.25 wide, and
it is read at its lower edge. Ten classes, `fixed<16,6>` logits from a normal distribution of standard deviation 2.5 (400
samples): the probabilities add up to 0.9990 to 1.2441 (mean 1.0758), a probability is off by up to 0.194, in io_parallel and
io_stream; with `table_size` 16384, 0.9990 to 1.0142 at sixteen times the table memory. The bias pushes every logit down in
training.

*Trainable.* Two things, both only in a trainable project and both nothing in the forward pass but the size of one table.

1. The address is rounded. Unless a type is set for the layer, `inv_inp` is `ufixed<N, I, RND_CONV, SAT>` with
   `I = ceil(log2(classes + 1))`, the integer bits that hold the largest sum (the whole table spans 0 to `2^I`), and `N` the
   address bits of the inverse table. Converting the sum to this type rounds it to the nearest table entry, ties to even, and
   the entry is that value. Ties to even matter: the sums are multiples of 2^-10 (the exponentials are held with 10 fraction
   bits), so a bin of 1024 entries holds 64 of them and the one exactly half a bin away is a tie; rounding it up always (`RND`)
   leaves the mean of sum(p) - 1 at -0.00037, and truncating (hls4ml's way) at +0.0044 (ten classes, random logits of standard
   deviation 2.5, 1024 entries; +0.078 in stock; the largest error of a probability 0.0097 against 0.0162 and, in stock, 0.199).
2. The inverse table has the entries the sums need (the sizing rule). With 1024 entries the rounded address still leaves a
   bias on trained models: the largest class has the exponential exactly 1, so the sum is at least 1 and, for a confident
   sample, its excess over 1 is below half a bin; it reads the entry for 1.0 and the probabilities add up to the sum, not to 1
   (only values above 1.0 occur there, so the errors do not cancel as they do around any other grid point). The mean of
   sum(p) - 1 is +5e-4 to +8e-4 on peaked and trained logits. It vanishes when the address is as fine as the grid of the sums:

       inverse-table address bits = ceil(log2(classes + 1)) + F, at most 16

   with F the smallest number of fraction bits of `exp_table_t`, `accum_t` and `inv_table_t` (the sums live on the grid of the
   coarser of the exponentials and the accumulator, and the entries cannot resolve more than their own fraction bits): 14 bits,
   16384 entries, for ten classes with the default types (10 fraction bits), 13 bits, 8192 entries, for five (jets); 7 + 10 = 17
   for 100 classes is capped at 16 (65536 entries); widening `accum_t` alone changes nothing, and widening all three types asks
   for more bits (4 + 16 = 20 would be about 1,024 BRAM18 for the inverse table) and hits the cap. The exp table keeps its size
   (`TableSize`, 1024 by default).

   Measured on the generated C++, mean of sum(p) - 1 over 10000 samples per set (random logits of standard deviation 2.5, and
   one random class raised by 4, 6, 8, 10 over that noise; for ten classes also the logits of a 784-128-10 MLP trained on MNIST,
   after 1 epoch (accuracy 0.945) and 3 epochs (0.968)):

   | classes | inverse table | random | +4 | +6 | +8 | +10 | MNIST ep 1 | MNIST ep 3 |
   |---|---|---|---|---|---|---|---|---|
   | 10 | 16384 (the rule) | +9e-7 | +5.7e-6 | -1.5e-6 | -1.9e-5 | -1.9e-5 | -1.6e-5 | -1.5e-5 |
   | 10 | 1024 (the previous default) | -2.9e-5 | +5.5e-5 | +1.9e-4 | +5.2e-4 | +7.1e-4 | +6.1e-4 | +8.3e-4 |
   | 5 | 8192 (the rule) | +2.7e-6 | +4.0e-6 | -4.9e-6 | -1.3e-5 | -1.2e-5 | | |
   | 5 | 1024 (the previous default) | +3.2e-6 | +8.6e-5 | +1.9e-4 | +3.2e-4 | +3.5e-4 | | |

   The rule is within 2e-5 on these sets (the test allows 2.5e-5: a mean over 10000 samples has a standard error of about 1e-5). The
   small negative rest, about -2e-5 on peaked logits, is the rounding of the inverse entries (2^-10); the entries were not made
   finer. The exp table's resolution is not the source of the bias (exp_table_t and accum_t with 16 fraction bits change
   nothing at 1024 entries), nor are the inverse entries (finer entries change nothing).

   Cost, csynth of the softmax (Vitis HLS 2024.1, xczu7ev, 5 ns; the forward top, identity Dense + softmax): ten classes
   BRAM18 6 -> 21 (+15, 2.4% of the part) with LUT 1657 -> 1598, FF, DSP (10), latency (7 cycles) and clock (3.63 ns) unchanged;
   five classes 4 -> 11 (+7). Growing the whole `TableSize` to 16384 instead costs +60 BRAM18, because the exp table is read once
   per class in the same cycle and is replicated.

   *How this changes existing trainable models.* Every trainable model with a softmax has an inverse table of 16 times (ten
   classes) or 8 times (five) the entries of before, so its probabilities change: by at most a few 1e-3 at an individual
   probability, and the sum of the probabilities moves from +5e-4 to +8e-4 above 1 (trained models) to within 2e-5 of it. The
   weights that a training run produces differ from those of a run before this change (results obtained with the previous default
   have to be produced again); the tests against Keras get closer, not further. The old size is
   `LayerName.<softmax>.InvTableSize: 1024`; `SoftmaxTables: 'stock'` is hls4ml's tables as before. A model that is not trained is
   untouched.

*Restoring stock.* `Model.SoftmaxTables: 'stock'`, or `LayerName.<softmax>.SoftmaxTables: 'stock'` for one layer, leaves `inv_inp`
and the sizes as hls4ml has them; the probabilities then equal a stock project's bit for bit.

*Explicit settings win.* `LayerName.<softmax>.InvTableSize` is the size of the inverse table (any value; above the cap it is the
user's responsibility: 65536 entries of 18 bits are 64 BRAM18). An explicit `TableSize` that is not hls4ml's default 1024 sets
both tables, as in hls4ml (a `TableSize` of 1024 is taken as unset: hls4ml's configuration helper writes it for every softmax;
`InvTableSize: 1024` asks for the small inverse table). A precision set with `LayerName.<softmax>.Precision.inv_inp` wins over the
rounding and leaves the sizes alone. Unknown values of `SoftmaxTables` are refused. `inv_table_size` reaches the generated
configuration because the pass of the plugin sets it before the configuration template runs, and the plugin's template keeps the
exp table at its own size (upstream gives the exp table of a signed input the size of the inverse one).

*Tests.* `test_trainable_softmax_rule.py`: `::test_the_inverse_table_has_as_many_entries_as_the_address_the_sums_need`,
`::test_ten_classes_get_16384_entries_and_five_get_8192`, `::test_many_classes_are_capped_at_16_address_bits`,
`::test_the_rule_reads_the_smallest_number_of_fraction_bits`, `::test_widening_all_three_types_hits_the_cap`,
`::test_an_explicit_size_always_wins`, `::test_a_type_given_for_the_sum_leaves_the_sizes_as_they_are`,
`::test_the_stock_key_keeps_hls4mls_sizes`, `::test_a_project_that_is_not_trained_keeps_hls4mls_sizes`,
`::test_the_probabilities_add_up_to_one_on_peaked_logits`, `::test_the_old_default_size_leaves_the_bias_on_peaked_logits`.
`test_trainable_softmax_bias.py`: `::test_the_default_of_a_trainable_project_adds_up_to_one`,
`::test_the_stock_key_gives_hls4mls_probabilities_bit_for_bit`, `::test_the_integer_bits_hold_the_largest_sum` (also the width, the
rounding and the saturation of the type), `::test_the_stock_key_leaves_the_type_of_hls4ml`,
`::test_a_type_given_for_the_layer_wins`, `::test_an_unknown_table_mode_is_refused`, and for configurations as users write them
(backend named, granularity 'model' and 'name', upstream's helper and the project's):
`::test_the_unbiased_default_holds_for_a_configuration_a_helper_wrote`, `::test_a_different_value_for_the_layer_still_wins`,
`::test_the_stock_key_gives_the_stock_tables_for_a_configuration_a_helper_wrote`,
`::test_the_probabilities_add_up_to_one_for_a_configuration_with_the_backend_named`; the mean and the largest error over 20000
logits in both io types and with explicit sizes: `::test_the_probabilities_have_no_systematic_bias_at_the_default_table_size`,
`::test_a_bigger_table_is_as_unbiased_and_more_exact`, `::test_an_explicit_table_size_gives_an_address_as_wide_as_the_table`.

### Narrow logits

*Without the guard.* hls4ml shrinks the softmax `table_size` to fit a narrow input (fewer than 10 bits) and stores the result as
text; the check of the softmax input took its logarithm and failed with a `TypeError`: a cross-entropy model with narrow logits
did not convert.

*Trainable.* The check reads the size as an integer. Logits of 6, 8 and 9 bits convert in both io types.

*Test.* `test_trainable_softmax_logit_width.py::test_a_trainable_softmax_with_logits_of_fewer_than_ten_bits_is_written`.

## Known effect, not changed: the cast of the error with ties up

*Effect.* The loss kernels cast the error `p - y` into the error type `grad_t` of the layer that feeds the loss, with that
type's own rounding. The plugin's default training types (`fixed<48,16,RND,SAT>`) round half up (`RND`), so a cast that drops
exactly one fraction bit rounds every odd code up: with a probability in `fixed<16,2>` (14 fraction bits) and an error in
`fixed<16,3>` (13 bits), half of the codes sit on a tie and gain 2^-14, and the error summed over the classes is biased upward.
Measured on the generated kernels (20000 samples of softmax outputs of random logits, one-hot labels): the mean of the sum of the
errors is +3.0e-4 for ten classes and +1.5e-4 for five with `RND` (-9.0e-6 and -2.6e-6 with `RND_CONV`, ties to even); with an
error type that keeps the 14 fraction bits nothing is dropped and the cast adds exactly 0. A cast of a backward kernel that
drops one bit (`IN_GRAD_T(acc)`, 14 to 13 fraction bits) gains +3.05e-5 per element under `RND` and +4e-8 under `RND_CONV`.
Where a cast drops more than one bit, ties are rarer and the bias smaller.

*Decision.* Left open (no accuracy gain shown in training): nothing in the plugin changes. The options, for when it matters: size
the error type with at least the fraction bits of the probability that feeds it (a refusal or an automatic widening at the loss),
round that one cast to nearest even, or make `RND_CONV` the default rounding of the four training types. A configuration that
keeps the fraction bits of the probabilities in the error type does not have the effect.

## The Resource strategy: the weights in memory

hls4ml's Resource kernels keep a layer's weights in ROM when `ReuseFactor` is above 1, and an update cannot write a ROM:
the training top did not pass synthesis. A **trained Dense layer** of the Resource strategy therefore takes a copy of
those kernels with the weights in a two-port RAM (`nnet_utils/nnet_dense_resource_ram.h`): the same operations in the
same order, so the forward pass is hls4ml's bit for bit. The backward pass and the update use that memory one weight at a
time: the input gradient takes `n_in * n_out` cycles per sample instead of about `n_in`.

The strategy keeps the weights transposed, (outputs, inputs); the kernels address them through `mat_index`, so the arithmetic
is that of the Latency strategy: training with the Resource strategy is training with the Latency strategy bit for bit (SGD
with or without momentum). Where the accumulator of a forward sum can overflow, the two strategies' forward passes may
differ, as they do in hls4ml: they add in different orders.

A **trained Conv2D layer** of the Resource strategy takes the same step with the Vitis backend
(`nnet_utils/nnet_conv2d_resource_ram.h`, a copy of hls4ml's `conv_2d_cl` Resource kernel with the weight memory widened so
that the forward pass reads what it needs in each cycle). The backward pass takes the input gradient as one loop over all the
terms, one weight a cycle, and the update walks the weights in storage order. The values are those of the Latency strategy.

Not covered: other layers (hls4ml's kernels, which do not pass synthesis when they are trained), and the Vivado backend for
convolutions. A frozen layer, a model that is not trained and the Latency strategy are written as before.

*Tests.* `test_trainable_resource.py` and `test_trainable_resource_conv.py`.

## The clock of the training step: `Model.ForwardStyle`

In an io_parallel project the generated `train_step` calls the layers one after the other, and the tool chains the end of a
Dense layer, a light layer (activation, pooling, softmax, add, normalization) and the start of the next layer in one state: the
estimated clock of the training step was 7.8 ns for the jets network and 5.9 ns for the CNN, against 3.6 ns for the inference
projects. `ForwardStyle` says how the forward chain is written. No style changes the arithmetic
(`test_trainable_forward_pipeline.py`: the layer calls are the same, and a trained network has the same weights bit for bit).

| value | what | measured (csynth, Vitis HLS 2024.1, xczu7ev, 5 ns target, the full training tops with the update; development line) |
|---|---|---|
| `registered` (default) | every call of a light layer goes through a function of its own with a latency of at least one cycle, so its output is registered | jets 7.82 to 3.63 ns, CNN 5.92 to 3.63 ns; DSP unchanged; LUT +0.7 % (jets) and +3.5 % (CNN); derived cycles unchanged (jets) and +2 (CNN) |
| `pipelined` | the forward chain is one pipelined function, as upstream writes `myproject()` | also 3.63 ns, but the convolutions unroll (CNN LUT 25k to 76k): an option, not the default |
| `chained` | the calls one after the other, as before | the clocks above |

Limit of `registered`: a Dense layer followed directly by a Dense layer is still chained. On the kernels of this repository the
four 16-bit designs of [synthesis/resource-training.md](synthesis/resource-training.md) have an estimated clock of 3.630 ns, and
the styles `chained` and `registered` measured again on them (jets 7.816 to 3.630 ns and 0.7 % more LUTs, CNN 5.920 to 3.630 ns
and 3.6 % more) are in the same file. The
default rows of [synthesis/synthesis-baseline.md](synthesis/synthesis-baseline.md) were made before this default existed and show
the clocks of `chained`.

## Pooling: the divisor has a type of its own

*Without the guard.* The backward pass of average pooling divides by the window size, and global average pooling by the
number of pixels, after converting that count into the gradient accumulator type. With too few integer bits the count
saturates (9 in 3 integer bits becomes 3.99) or wraps (9 becomes 1, 5 becomes -3), and the gradient is wrong.

*Trainable.* The divisor is held in a type with the accumulator's fraction bits and the integer bits that hold the largest count
(`autograd/divisor.h`). Where the accumulator held the count the quotient is bit for bit the old one.

*Tests.* `test_trainable_pool_divisor.py::test_the_window_divides_in_a_type_that_holds_its_size`,
`::test_global_average_pooling_divides_in_a_type_that_holds_the_pixel_count`,
`::test_a_wide_accumulator_gives_the_quotient_to_its_step`,
`::test_the_quotient_is_the_old_one_where_the_accumulator_holds_the_count` (5000 cases, bit for bit).

## Labels have a type of their own

*Without the guard.* The labels of the loss were held in the type of the output. An output of one integer bit (`fixed<10,1>`,
range [-1, 1), wrap) turned the label 1 into -1: the loss for the prediction 0.5 was 2.25 instead of 0.25.

*Trainable.* The label type has the output's fraction bits and rounding and the larger of the integer bits of the output and of
the loss gradient, saturating: a label beyond that range saturates instead of wrapping. Class indices (sparse labels) are
integers as before.

*Tests.* `test_trainable_label_type.py::test_a_label_outside_the_output_type_is_still_the_label`,
`::test_a_label_beyond_every_type_saturates_instead_of_wrapping`, `::test_the_label_keeps_the_fraction_bits_of_the_output`.

## Quantized layers

*Without the guard.* A quantized weight array has the quantizer's own type (`fixed<4,1,TRN,WRAP>` for QKeras
`quantized_bits(4, 0)`), and an update is written into it: truncated down a whole step, and wrapping at the end of the range.
One step of a 4-bit QKeras model left 9 of 18 kernel weights one step away from QKeras' own step (QKeras changed 3 visible
weights, the training 8); a saturating `quantized_relu` gave the layer before it an update of the wrong size (0.073 against
0.037).

*Trainable.* A hidden copy of higher precision, `<array>_hidden`, takes the update (the optimizer's rule works on it); the array
the forward and backward passes read is the layer's quantizer applied to it, rounded as the library rounds. The straight-through
rule of the library is followed: one step equals the library's own step.

- **Hidden format:** the quantizer's format with `HiddenBits` more fraction bits (default 16) and `HiddenIntegerBits` more integer
  bits (default 2), saturating; each update that saturates is counted in `<array>_saturations`. Both keys can be set per layer.
  A QKeras weight is unbounded, the hidden copy is not: a weight driven beyond the range saturates where QKeras would not.
- **Rules:** QKeras `quantized_bits` without scaling (nearest, ties to even, saturated, symmetric if asked), `binary(alpha=1)`
  (sign, 0 is +1; stored as one bit, 0 for -1, and the backward kernels read it as -1 or 1), `ternary(alpha=1)` (threshold 0.33,
  inclusive), and the `BinaryDense` and `TernaryDense` layers of hls4ml.
- **Layers:** Dense, Conv1D, Conv2D, depthwise and 1x1 convolutions, checked against QKeras in io_parallel; io_stream and the
  Resource strategy (transposed kernels) are checked for Dense.
- **`quantized_relu`:** its gradient is zero above its largest output (inclusive), as QKeras'.

*Still refused or warned about.* Power-of-two weights are refused. A binary or ternary quantizer that training has no rule for
is refused in a trained layer and accepted in a frozen one. The quantizers QKeras gives a layer by default, which have a scale,
are the next section; `alpha=1` is the unscaled quantizer of this one.

*Tests.* `test_trainable_quantized.py` (the mechanism against the straight-through rule in exact arithmetic, no library needed):
`::test_an_update_smaller_than_the_weight_step_is_not_lost`, `::test_an_update_does_not_wrap_at_the_end_of_the_range`,
`::test_training_follows_the_straight_through_rule`, `::test_the_visible_weight_is_the_quantizer_of_the_hidden_weight`,
`::test_a_hidden_weight_saturates_above_the_visible_format_and_is_counted`,
`::test_the_hidden_copy_in_streams_and_in_the_resource_strategy`, `::test_hidden_bits_can_be_set_for_one_layer`,
`::test_the_test_bench_dumps_the_hidden_copies_and_resumes_from_them`,
`::test_the_backward_pass_reads_a_one_bit_weight_as_minus_one_or_one`,
`::test_the_relu_backward_is_zero_above_the_largest_output_of_a_quantized_relu`.
`test_trainable_quantized_qkeras.py` (one step against QKeras' own): `::test_one_step_of_a_quantized_dense_model`,
`::test_one_step_of_a_quantized_convolution`, `::test_one_step_of_the_other_layers_with_a_hidden_copy`,
`::test_one_step_with_a_quantized_activation`, `::test_one_adam_step_of_a_quantized_dense_model`,
`::test_a_hidden_weight_driven_past_its_range_saturates_where_qkeras_would_not`, `::test_a_layer_scales_its_default_quantizers`.
`test_trainable_refusals.py` (binary and ternary: trained, frozen, refused).

## Quantizers with a scale (QKeras' default `alpha='auto_po2'`)

A QKeras layer whose kernel quantizer has no `alpha` (`quantized_bits(4, 0)`, `binary()`, `ternary()`) gets `alpha='auto_po2'`;
`'auto'` is the same without the power of two. hls4ml splits such a layer into the layer, which holds the *levels* (the quantized
kernel divided by its scale, with a zero bias), and an `ApplyAlpha` layer that multiplies by the scale of each output channel and
adds the bias. QKeras computes the scale from the current full-precision kernel at every forward pass.

*Without the guard.* Training refused it: `ApplyAlpha` had no backward kernel, and the hidden copy of the levels would have been
the wrong object (the array holds levels, QKeras trains the full-precision kernel, and the scale changes with it). The QKeras
facts the rule relies on, measured on `qkeras-v3` 1.2.3: the gradient of the loss with respect to the full-precision kernel is
`x^T dy` for every element, those beyond the range of the quantizer included (a weight of 3.0 against levels of at most 0.875): the
scale is a constant of the step; the scaled `quantized_bits` rounds half away from zero and clips symmetrically (0.0625, half a step
of the scale 2^-3, becomes 0.125; the unscaled one gives 0).

*Trainable.* Quantized layers keep the hidden copy of this page, which here holds the full-precision kernel in real units. The
gradient the optimizer sees is the gradient of the levels over the scale of the channel; after every update the scale of each
channel and the levels are computed from the hidden kernel (`quantized_bits`: `2 max|w| / levels`, then five rounds of
least squares with the power-of-two rounding of the scale; `binary`: the mean of `|w|`; `ternary`: `2 max|w| / 3` and the
threshold rounds of the library) and written, the levels into the array of the layer and the scales into that of the
`ApplyAlpha` layer, whose backward kernel passes `scale * dy` and does not train the scale. One step equals QKeras' own: outputs
1e-6, hidden weights 1e-4 of the largest update, the scales bit for bit (a power of two) and the quantized kernel bit for bit.
Dense, Conv1D and Conv2D layers, `auto_po2` and `auto`, io_parallel; the Resource strategy is checked for Dense.

- **Type of the scale:** a fixed type that holds every power of two of `Model.ScaleExponents` (default `[-8, 8]`), and of the
  scales of the layer at conversion, with `HiddenBits` fraction bits besides; not the exponent type hls4ml chooses (as wide as the
  scales of the initial weights need). A scale outside the range is clipped to it and counted in `<array>_saturations`.
- **Refused by name in a trained layer:** `scale_axis`, `elements_per_scale`, `min_po2_exponent`, `max_po2_exponent` (QKeras'
  `get_config` leaves these out, so they are read from the layer), a numeric `alpha` other than 1, stochastic rounding, a scale on
  the bias quantizer, and a scaled quantizer in any layer but Dense, Conv1D and Conv2D (depthwise and transposed convolutions).
  A layer that is not trained is accepted with any of them.
- **Where it can differ from QKeras:** QKeras computes in float32 and the firmware's refresh in `double`: where the logarithm of a
  scale lies within 1e-6 of a half-integer, the two can choose different powers of two. The tests use data with margin.

*Tests.* `test_trainable_quantized_scaled.py`: `::test_one_step_of_a_scaled_dense_model` (`quantized_bits` 4 and 8 bits, `'auto'`,
`binary`, `ternary`), `::test_one_step_of_a_scaled_convolution`, `::test_one_step_of_a_scaled_conv1d_model`,
`::test_a_step_that_changes_the_scale_of_a_channel`, `::test_one_adam_step_of_a_scaled_dense_model`,
`::test_a_scaled_layer_trains_over_several_steps_like_qkeras`, `::test_one_step_of_a_scaled_dense_model_in_the_resource_strategy`,
`::test_the_scale_stays_in_the_range_of_the_configuration_and_the_clipping_is_counted`,
`::test_the_scale_options_training_has_no_rule_for_are_refused_by_name`,
`::test_a_frozen_layer_with_a_scale_is_converted_and_trains_the_layers_before_it`,
`::test_scale_exponents_that_are_not_a_range_of_integers_are_refused`, `::test_a_scaled_layer_is_not_warned_about`; the facts of
QKeras: `::test_qkeras_is_straight_through_with_a_scale_and_takes_the_scale_as_a_constant`,
`::test_the_scaled_quantized_bits_rounds_half_away_from_zero`.

## HGQ2 layers

HGQ2 learns the bit width of every element while it trains; in the firmware the widths are fixed. Training here updates the
kernels and biases of `QDense`, `QConv1D` and `QConv2D` and no bit width.

*Without the guard.* Upstream's conversion hands over the quantized values of the kernel and bias as the weights, so the
full-precision values and the widths are lost, and the types are those that fit the values at conversion. Three things follow.
(1) The weights are trained as plain weights: with `Model.Precision` `fixed<48,16>`, a two-layer model with 6 fraction bits
(no activation quantizers, SGD, one step on 4 samples) has after the step weights up to 0.89 of a step away from HGQ2's own
quantized weights (kernels 0.77 and 0.50 steps, biases 0.20 and 0.89; with initial weights of about 0.05, a kernel 0.95 and a bias
4.00 steps off), because the firmware holds the updated weight where HGQ2 holds the quantizer of its updated latent weight. (2) With activation
quantizers, training does not start: `FixedPointQuantizer` has no backward kernel. (3) With `BitExact` on, the types of the
weights follow the values at conversion: weights of about 0.05 get `fixed<3,-3>` (range 0.0625) and weights of 0.9
`fixed<7,1>`, and an update outside the narrow range wraps.

*Trainable.* The plugin adds the latent kernel and bias and the per-element widths to the layer; each weight array gets a hidden
copy (see Quantized layers) with HGQ2's rule: the kernel is rounded half up and saturated symmetrically, per element, and its
gradient is 1 inside the range and 0 outside it (a weight beyond its range does not move); the bias wraps and its gradient is 1;
an element of no bits is 0 and does not move. `BitExact` is False in a trainable model (asking for True is refused), so the
types are the configured ones and the quantizer layers keep their declared widths element by element. One step equals HGQ2's
own step with the widths frozen: outputs 1e-6, hidden weights 1e-4 of the largest update, visible weights bit for bit.
Activation quantizers must wrap (their gradient is then 1, the identity backward of the quantizer layer); a saturating one is
refused. io_parallel, as upstream's quantizer layer.

*Restoring stock.* No key: a model that is not trained is converted as upstream does (the hook adds an attribute to the layer
and nothing else). Bit widths do not train.

*Tests.* `test_trainable_quantized_hgq2.py` (needs HGQ2 and Keras 3.15): `::test_one_step_of_an_hgq2_model` (6, 1 and 0
fraction bits), `::test_one_step_with_a_width_of_its_own_for_every_weight`,
`::test_a_weight_beyond_the_range_of_its_quantizer_does_not_move`,
`::test_the_converted_widths_are_the_declared_ones_not_those_of_the_initial_values`,
`::test_the_bit_exact_narrowing_cannot_be_asked_for_in_a_trainable_model`, `::test_a_saturating_activation_quantizer_is_refused`,
`::test_an_hgq2_layer_that_training_has_a_rule_for_is_not_warned_about`,
`::test_the_hook_on_the_hgq2_handlers_changes_nothing_but_an_attribute`;
`test_trainable_quantized_warnings.py::test_hgq2_weights_without_a_quantizer_are_named`.

## Warnings at conversion

Where one training step is not yet known to equal the library's own step, conversion issues a `QuantizedTrainingWarning` that
names the layer: a quantizer on the weights of a trained layer that has no hidden copy; a quantized activation other than a plain
`quantized_relu` (a leaky one, `quantized_bits` as an activation, `quantized_tanh` and `quantized_sigmoid` with the real
function); a quantized Dense on tokens (upstream's conversion turns it into a convolution and drops its quantizers: even
untrained, the forward pass differs from QKeras' by 0.0156 on stock main); HGQ2 layers other than `QDense`, `QConv1D` and
`QConv2D`. Frozen layers are not warned about.

*Tests.* `test_trainable_quantized_warnings.py` (all of the above, and no warning where there is nothing to say);
`test_trainable_quantized_qkeras.py::test_a_quantized_dense_on_tokens_is_warned_about`.
