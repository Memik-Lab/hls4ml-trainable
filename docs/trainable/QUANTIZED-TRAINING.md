# Training quantized layers

Training accepts quantized layers (QKeras v3, HGQ2) instead of refusing them. A quantized
layer trains a **hidden** precise weight; the forward pass reads the **visible** weight, the layer's quantizer applied to it;
the update goes into the hidden copy (straight-through). QONNX is out (the plugin
has no ONNX front end). The decisions are at the end. "Accepted" means:
one training step equals the library's own step; where a library deviates from plain straight-through, training follows the
library and a test says so by name.

## What happens today (measured before the first commit of this plan, one step against QKeras 1.2.3's own step)

| Model | Today | Measured |
|---|---|---|
| QKeras 4-bit weights (`quantized_bits(4,0)`) | accepted | the forward pass is exact; after one step 9 of 18 kernel weights are one step (0.125) off the quantizer applied to QKeras' weights: QKeras changed 3 visible weights, the firmware 8 |
| same format, updates smaller than its step (its rule, without QKeras) | accepted | an update is truncated down a whole step; after 4 samples, weights that should not have moved are 1 to 3 steps lower |
| same format, weight at the top of its range (without QKeras) | accepted | an upward update wraps: 0.875 becomes -0.375 |
| `QActivation(quantized_relu)` that saturates | accepted; fixed (step (c) below) | the layer before it got a wrong update (error 0.073, update 0.037): the plain ReLU backward passed the gradient where the output is saturated |
| leaky `quantized_relu` (`negative_slope`) | accepted | the converted forward pass already differs (0.10), and so does the update |
| `quantized_bits` as an activation | accepted | the conversion removes the layer: the forward pass differs |
| `quantized_tanh`, `quantized_sigmoid` with the real function | accepted | forward pass and update differ by a few percent |
| hard tanh and sigmoid, binary and ternary activations | refused (no kernel) | |
| a quantized Dense on tokens | accepted, warned | upstream's conversion drops its quantizers: even untrained, the forward pass differs (0.011) |
| binary, ternary with `alpha=1`; `BinaryDense`, `TernaryDense` | refused, now trained (step (b) below) | |
| QKeras default `binary()`, `ternary()`, `quantized_bits()` in a layer (scale `auto_po2`) | refused (`ApplyAlpha` has no backward kernel); fixed (section 5) | the scaled quantizer is a feature of its own |
| HGQ2 weights (`QDense`, `QConv1D`, `QConv2D`) | accepted, warned; fixed (step (d) below) | the converter passed the quantized values as ordinary weights; the widths came from the values at conversion |

Since the first commit of this plan, conversion warns (`QuantizedTrainingWarning`) and names each such layer; the commit that
fixes a case removes its warning. Fixed so far: the first three rows, for Dense and convolution layers (step (a) below).

The cause of the first three: the weight array has the quantizer's own type (`fixed<4,1,TRN,WRAP>`) and
`autograd::Optimizer` writes `W(w - lr * g)` into it.

## 1. Quantizers and the hls4ml types they become

| Front end, quantizer | hls4ml type of the visible weight | In the first step |
|---|---|---|
| QKeras `quantized_bits(b,i)`, `alpha` None or 1 | `fixed<b,i+1>` (`int<b>` if b = i); the type truncates and wraps, the values are rounded by QKeras | yes |
| QKeras `binary` | kernel: `xnor` (1 bit, 0 stands for -1); bias: `int<2>` | yes |
| QKeras `ternary` (threshold 0.33) | `int<2>` | yes |
| Keras 2 `BinaryDense`, `TernaryDense` (threshold 0.5) | `int<2>` | yes |
| QKeras `quantized_po2` | exponent weights | no, stays refused |
| QKeras `alpha="auto"`, `"auto_po2"` or a number | rescaled weights and an added `Alpha` layer | no, stays refused |
| QKeras stochastic quantizers, any other quantizer (upstream gives it `fixed<16,6>` and only prints a warning) | | no, refused by name |
| HGQ2 kernel and bias | no quantizer object upstream: values from `qkernel`, type derived from the **current values**; the plugin attaches the latent values and the per-element `(k, i, f)` | yes, step 4 |
| HGQ2 input and output quantizers | `FixedPointQuantizer` layers with per-element widths | yes (identity kind, widths as declared), step 4 |

Upstream's QKeras v3 converter handles `QDense`, `QConv1D`, `QConv2D`, the two transposed convolutions, `QDepthwiseConv2D`,
`QConv2DBatchnorm` and `QActivation`. The first step covers Dense, Conv1D, Conv2D, DepthwiseConv2D and `quantized_relu`;
`QConv2DBatchnorm`, transposed convolutions and the other activation quantizers stay refused.

## What QKeras' own step does (measured; this is what "the same step" means)

* `quantized_bits`: nearest with ties to even, saturated; gradient factor 1, also outside the range.
* `binary(alpha=1)`, `ternary(alpha=1)`: factor 1. `binary(0) = +1`.
* **`binary()` and `ternary()` with their default `alpha=None`: the gradient of the full-precision weight is multiplied by
  `1 - tanh(w)^2`.** Plain straight-through does not reproduce the library for the defaults.
* `quantized_relu`: the gradient is zero where the output is zero or saturated.
* The full-precision weights are not bounded.

## 2. Tests (written first)

| File | Needs | What it holds |
|---|---|---|
| `test_trainable_quantized.py` | nothing new | visible = quantizer(hidden) bit for bit; an update smaller than the weight step is not lost; no wrap at the end of the range; the hidden copy saturates two integer bits above the visible format and the saturations are counted; 48 steps equal to the straight-through rule computed in doubles; 4 bits, binary (2 bit and 1 bit), ternary |
| `test_trainable_quantized_qkeras.py` | qkeras-v3 | one SGD step, batch of 4, of Dense and Conv2D models against QKeras' step: outputs within 1e-6, hidden weights within **1e-4 of the largest update** of the tensor, visible weights bit for bit; 8 and 4 bits, binary and ternary with `alpha=1` and with the defaults (tanh factor), `quantized_relu`; QKeras' gradient factors, by name; a weight driven past the range saturates where QKeras' does not; po2 stays refused |
| `test_trainable_quantized_hgq2.py` | hgq2 | the same comparison at fixed bit widths (6, 1 and 0 fraction bits, a width of its own for every weight, weights beyond the range); the widths are the declared ones, not those of the initial values; `BitExact` cannot be asked for; saturating activation quantizers are refused; the hook changes nothing but an attribute |

Tests that waited for a mechanism were strict `xfail` restricted to `AssertionError` or `NotImplementedError`, so the suite
stayed green and a test that started passing had to be unmarked; none is left. The HGQ2 file runs in its own environment
(hgq2 0.2.0, keras 3.15.1) and is skipped in the one of the QKeras tests.

Names the tests assume: `Model.HiddenBits` (extra low-order bits), `Model.HiddenIntegerBits` (default 2), the arrays
`<weight>_hidden` and the counters `<weight>_saturations`.

## 3. What changes in the plugin

1. `validate.py`: the binary and ternary refusal goes; a list of the quantizers the firmware implements takes its place,
   and every other one is refused by name.
2. Storage: for each quantized weight array a second global array `<weight>_hidden`: the visible format with `HiddenBits`
   more fraction bits (default 16 until the sizing rule exists) and `HiddenIntegerBits` more integer bits (default 2),
   saturating, with a counter `<weight>_saturations` of the element updates that saturated. Its
   initial values are the full-precision weights (hls4ml keeps them as `data_unquantized`), written to
   `weights/<weight>_hidden.txt`, read by `load_initial_weights()`, dumped by the test bench. The update rounds into it to
   the nearest value, ties to even, until the specification says otherwise.
3. Update: one change in `autograd::Optimizer::update`, which every backward kernel already calls: the rule (SGD, Adam, ...)
   updates the hidden array, then the visible array is written as quantizer(hidden). The layer's training config says where
   the hidden arrays are and which quantizer applies. Kernel signatures stay.
4. Kernels: one function per quantizer rule; the backward of Dense and Conv must read a 1-bit kernel's 0 as -1.
5. Activations: a backward for `quantized_relu` that is zero where QKeras' is.
6. A model with no quantizer is generated byte for byte as today.

**Waits for the written specification:** the hidden bits per layer (sizing rule).

**Order of the commits, and which change arithmetic.** The warnings and the tests change none. (a, done) hidden copy and
refresh for `quantized_bits`: **changes arithmetic** of quantized models; (b, done) binary and ternary with `alpha=1` accepted: new models; (c, done)
`quantized_relu` backward: **changes arithmetic**; (d, done) HGQ2: **changes arithmetic** of trainable HGQ2 models only (hidden copy; bit-exact narrowing off). Models with no quantizer keep their arithmetic throughout.

## 4. HGQ2: learned bit widths, fixed at synthesis (done)

HGQ2 learns the bit width of every element while it trains; on the chip they are fixed. Training here updates the kernels
and biases only: no bit width moves and there is no EBOPs term in the loss. What was measured (hgq2 0.2.0, the tests are the
record):

* the kernel quantizer rounds half up and saturates symmetrically (`SAT_SYM`, `RND`), with a width per element (`kif`
  arrays); its gradient is 1 inside the range of the unrounded value and 0 outside it (a weight beyond the range does not move);
* the bias and the activation quantizers wrap, and their gradient is 1 everywhere;
* an element of no bits is 0 whatever the hidden value, and its gradient is 0.

How it is built:

* `hls4ml/trainable/hgq2.py` wraps upstream's Keras 3 handlers of `QDense`, `QConv1D` and `QConv2D` (registered by
  `register()`; nothing else about them changes) and adds `hgq_training` to the layer: the latent kernel and bias and the
  `(k, i, f)`, overflow and rounding of their quantizers. Upstream's handler passes only `qkernel` and so loses both.
* `Rule` has the kind `hgq`: per-element scale, range, modulus, rounding and an `active` table, written as constant tables
  in the hidden copy's C++. `masked` (the gradient is zero outside the range or for an element of no bits) is added to the
  hidden copy only where it applies (a layer whose quantizers all wrap and have bits keeps the unmasked code).
* `KeepDeclaredWidths` sets `BitExact` to False for a trainable model (True is refused): upstream's bit-exact pass narrows the
  weight and quantizer types to what the values at conversion need (`fixed<3,-3>` for weights of 0.05), and training changes
  the values. The quantizer layers keep their declared widths element by element.
* The identity backward of `FixedPointQuantizer` (`layers/quantizer.py`) is right for a wrapping quantizer; a saturating one
  is refused (`NotImplementedError`: its gradient is zero outside the range). io_parallel only, as upstream's layer.
* Needs its own environment: hgq2 0.2 asks for keras 3.15 or later, and upstream's QKeras v3 tests pin keras 3.14.1.

## 5. Scaled quantizers: alpha `auto_po2` and `auto` (plan, 2026-11-28; pieces 1 to 3 done together)

Decision (2026-11-28, "After HGQ2"): train the quantizers QKeras gives a layer by default. This is the common case: a
`QDense`, `QConv1D` or `QConv2D` whose kernel quantizer is `quantized_bits(b, i)`, `binary()` or `ternary()` gets `alpha='auto_po2'`.

**What hls4ml makes of it.** `qkeras_factorize_alpha` (upstream) splits the layer in two: the Dense or convolution layer keeps the
*levels* `q / scale` (type `fixed<4,1>` for 4 bits; `uint<1>` for binary; `int<2>` for ternary) with a zero bias, and an
`ApplyAlpha` layer after it computes `y = scale * z + bias` (a BatchNormalization with the scale per output channel; the bias moved
into it, with its own quantizer). The scale is stored as a power-of-two exponent (`int<2>` ... `int<4>`), its width taken from the
scales at conversion.

**What QKeras does (measured, qkeras-v3 1.2.3, `QDense` 4 to 3 with weights up to 3.0, SGD loss gradient against `x^T dy`).**

* The scale is computed from the *current latent weights* at every forward pass, per output channel (the last axis):
  `quantized_bits`: `2 max|w| / levels`, rounded to a power of two, then 5 rounds of `z = sign(w) min(floor(|w|/scale + 0.5), 2^(b-1) - 1)`,
  `scale = po2(sum(w z) / sum(z z))`; `binary`: `po2(sum(|w|) / n)` over the channel; `ternary`: 2 max|w| / 3, po2, then the
  threshold rounds of the library. With `auto` the same without the power of two.
* The gradient to the latent weights is exactly `x^T dy` for every element, weights beyond the range included, for
  `quantized_bits`, `binary` and `ternary`, with `auto_po2` and `auto`: plain straight-through; the scale is a constant of the step
  (`stop_gradient`). The scaled `quantized_bits` rounds half away from zero and clips symmetrically (not half to even as the unscaled
  one: the tests pin it).
* So one step is `w <- w - lr * x^T dy`, then the next forward pass has a new scale.

**What training has to do.** The firmware's Dense array holds levels, so the gradient it forms is `scale * x^T dy` (the backward
of `ApplyAlpha` passes `scale * dy`). The hidden copy must follow QKeras: it holds the **latent weight in real units**, receives
`g / scale[channel]`, and after the update the scale is recomputed from it, the levels refreshed, and the scale array rewritten.

1. **Hidden copy of a scaled layer.** Rule kind `scaled` (quantized_bits, binary, ternary; `auto_po2` or `auto`): `gradient()` divides
   by the channel's scale (the hook of `masked` generalised); `finish()` saturates the hidden values, computes the scales of every
   channel in `double` (the algorithms above), writes the scale array of the `ApplyAlpha` layer and the levels of the Dense array.
   The plugin wraps `qkeras_factorize_alpha` and records on the layer which `ApplyAlpha` layer receives the scale and the settings of
   the quantizer (the pass replaces the quantizer by its `alpha=1` version).
2. **`ApplyAlpha` backward.** `dx = scale * dy`; the bias is trained like any other (a hidden copy if its quantizer has a rule); the
   scale is never trained (`stop_gradient`): the optimizer skips it, the producer's refresh writes it. The Dense bias that hls4ml moved
   into the `ApplyAlpha` layer (zero in the Dense layer) is not trained there.
3. **Types of a trainable model.** The scale type may not come from the scales at conversion (training changes them): the plugin
   sets it, as a plain fixed type that holds every power of two of the range, not the exponent type, so the backward kernels read
   it as a number. Range `Model.ScaleExponents` (default `[-8, 8]`; QKeras' own `min_po2_exponent`/`max_po2_exponent` take
   precedence): a scale outside is clipped and the update counted in `<scale>_saturations`. The hidden copy has the integer bits of the
   levels' format plus the largest exponent plus `HiddenIntegerBits`, and the fraction bits of the format plus the smallest
   exponent's magnitude plus `HiddenBits`.
4. **Not covered, refused by name:** `scale_axis`, `elements_per_scale`, a numeric `alpha` other than 1 (a constant scale: a fixed
   `ApplyAlpha`, easy, a later piece if wanted), stochastic rounding, depthwise convolutions (QKeras scales along the depth
   multiplier), transposed convolutions (input alpha), `alpha=None` quantizers outside layers.

**Tests first** (strict `xfail`, as before; `test_trainable_quantized_qkeras.py`, one SGD step of Dense and Conv2D models against
QKeras' own, outputs 1e-6, hidden weights 1e-4 of the largest update, visible levels bit for bit, and the scale array equal):
`quantized_bits(4,0)`, `quantized_bits(8,0)`, `binary()`, `ternary()`, `quantized_bits(4,0,alpha='auto')`; a step that changes the
scale (the largest weight crosses a power of two), a step that does not; Adam; the scale clipped at the end of the range; refusals of
the options above (`test_trainable_quantized_scaled.py`; its passing tests pin the facts of QKeras this plan relies on: straight-through
gradient with a scale, the scale as a constant, the scaled rounding). The oracle is QKeras itself; a stand-in without the library, as
`test_trainable_quantized.py` has for the unscaled rule, is not planned for the first piece.

**Pieces, one commit each.** (1, done) tests, this plan; (2, done) the mechanism with scaled `quantized_bits` (`auto_po2`, `auto`),
Dense, Conv2D and Conv1D, and with it `binary` and `ternary`, whose algorithms are three branches of the same refresh
(`autograd/scaled.h`); each is covered by the same one-step tests. Each **changes the arithmetic of no model that trained before** (these were
refused), and each adds a section to `NUMERICS.md`.

**Residual risk, to be written in `NUMERICS.md`.** QKeras computes in float32, the firmware's refresh in `double`: where `log2` of
the scale lies within 1e-6 of a half-integer the two can choose different powers of two; the tests use data with margin.

## Decisions (2026-11-27)

1. `binary()` / `ternary()` with `alpha=None`: copy QKeras exactly, the `1 - tanh(w)^2` factor included.
2. Do not refuse what is trained wrong today, and do not train it silently: warn until each case is fixed.
3. The visible weight is rounded as the library rounds (QKeras: ties to even). The rounding mode is a property of the
   quantizer, not a fixed `Q_N`.
4. Hidden copy: integer bits of the visible format plus 2, saturating, with a counter of saturated updates; configurable.
