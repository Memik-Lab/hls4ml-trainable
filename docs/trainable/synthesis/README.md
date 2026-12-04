# Synthesis baseline: results and how to reproduce them

`synthesis-baseline.json` has one record per run (design, precision, configuration, top, attempt) and `synthesis-baseline.md` the
same as tables. `tools/` regenerates them: four steps, one command each.

## Reproduce: one command per step

Run these from the root of the repository, in the environment that provides Vitis HLS (`vitis-run` and `vitis_hls` on `PATH`; the
scripts never choose a module, a path or a license setting). `RUNS` is any folder for the projects (2 to 6 GB per set once
run, about 20 GB for all the sets).

1. Generate the projects (no tool runs; seconds). One folder per set:

   ```bash
   python docs/trainable/synthesis/tools/make_designs.py --out RUNS/projects-352b
   python docs/trainable/synthesis/tools/make_designs.py --out RUNS/projects-fitlat-b864 --fitting 864 --strategy Latency
   ```

   Other sets of the results: `--fitting 864 --strategy Resource` into `RUNS/projects-fit-b864`; `--fitting 864 --strategy Latency
   --table-size 16384 jets_mlp grid_cnn` into `RUNS/projects-fitlat-ts16384-b864`; the 12 ns pair is a copy with another clock:
   `python docs/trainable/synthesis/tools/clone_clock.py RUNS/projects-fitlat-b864/jets_mlp-p16-train
   RUNS/projects-fitlat-b864-clk12/jets_mlp-p16-train 12` (and the same for `-infer`).

2. Run csynth of a project (niced; stops the tool at 90 minutes or 48 GB, which is a cap-hit record). A project takes 1 to 25
   minutes; the MNIST ones with the Latency strategy hit the cap:

   ```bash
   python docs/trainable/synthesis/tools/run_csynth.py RUNS/projects-352b/jets_mlp-p16-train
   ```

   The tops with the flags fixed (fitting configuration): `... run_csynth.py RUNS/projects-fitlat-b864/jets_mlp-p16-train --variant update`
   (and `forward`, `noupdate`). A loop over the folders runs a whole set.

3. Collect one project into a record (printed as JSON; `report.py` does this for every project):

   ```bash
   python docs/trainable/synthesis/tools/collect.py RUNS/projects-352b/jets_mlp-p16-train
   ```

4. Write the JSON and the markdown of all the sets found under `RUNS`:

   ```bash
   python docs/trainable/synthesis/tools/report.py --runs RUNS --out docs/trainable/synthesis
   ```

The committed results also hold two kinds of record that this commit cannot regenerate: the runs of the first sets (`projects`,
trunk `7b517ebcf`, with the loader of the test bench stubbed in the wrapper: the stub is still written by `make_designs.py`) and
the four first compile attempts (tool-error, before the loader was guarded in `352b9f2cc`; made from the notes of the runs).

The commit ids in the records and in these files (`7b517ebcf`, `352b9f2cc`, `7868ff9d6`, `4299b5e02`) are commits of the
development history of the plugin, which is not part of this repository: they say which code made a record, they are not
commits here.

The default rows of `synthesis-baseline.md` (both attempts) were made before `Model.ForwardStyle` became `registered`: the
estimated clocks of their training tops (jets 7.128 ns, CNN 5.920 ns) are those of `chained`, the code of before; see
`NUMERICS.md`.

## Setup of the runs

- Tool: Vitis HLS 2024.1, csynth only (no implementation, no board), niced, one tool run at most 90 minutes and 48 GB. Part
  xczu7ev-ffvc1156-2-e (230,400 LUT, 460,800 FF, 1728 DSP, 624 BRAM18), clock target 5 ns unless the record says otherwise
  (clock uncertainty 27%, hls4ml's default: slack is the tool's, target minus uncertainty minus the estimated path).
- Designs: jets MLP 16-64-32-32-5, MNIST MLP 784-128-10, the CNN of the grid test networks (7x7x2 input,
  Conv3-MaxPool-Conv4-AvgPool-Dense3-softmax); io_parallel; SGD; categorical crossentropy; the output softmax with the plugin's
  tables (1024 entries, the address rounded to the nearest entry) unless the attempt says 16384.
- plugin-defaults: ReuseFactor 1, Latency strategy. fitting: the ReuseFactor of every Dense and Conv layer chosen by a budget of
  864 forward multipliers (half the part's DSPs): start at ReuseFactor 1 everywhere and, while the layers need more
  multipliers (weights divided by the factor, summed) than the budget, move the layer with the most multipliers to its next
  valid factor (hls4ml's list for the Resource strategy); the log of the choice is in each record. The same factors for the
  inference-only and the training design (equal settings). At the commits of these records the Resource strategy could not be used for
  training (the weights were forced to ROM above ReuseFactor 1: SCHED 204-42): those attempts are kept as tool-error
  records, and the fitting configuration of the records uses the Latency strategy. Dense layers train under the Resource
  strategy, and Conv2D layers of the Vitis backend, in later work: see
  [resource-training.md](resource-training.md).
- The training step is synthesized as four tops: train-step (train and apply_update are ports; the tool reports no latency for
  it), and train-forward, train-no-update, train-with-update (flags fixed inside, so the tool measures them separately; for
  the fitting configuration). Cycles per sample are the sum of the module latencies of such a top (derived_cycles, an upper
  bound); the cost of a batch update is train-with-update minus train-no-update.
- MNIST: all the training and Latency-strategy runs hit the 90-minute cap (cap-hit records): the 784x128 layer (ReuseFactor
  196 in the fitting configuration, 1 in the plugin defaults; the 128x10 layer has 4) does not finish unrolling in 90 minutes.
  This is a limit of the Latency strategy, not of training. The Resource-strategy inference-only runs
  (ReuseFactors 196 and 4) finished and are the reference.
- Inference-only projects are the stock hls4ml path (no plugin change); training tops: plugin commit in the record (`7b517ebcf`
  with the loader of the test bench stubbed in the wrapper, or `352b9f2cc`, which guards it).

## Fields of a record (synthesis-baseline.json)

- design (jets_mlp, mnist_mlp, grid_cnn), precision (p16: fixed<16,6> everywhere, gradients and optimizer state included; w8:
  weights fixed<8,3>, the rest fixed<16,6>), configuration (plugin-defaults: ReuseFactor 1, Latency strategy; fitting: the
  ReuseFactors of reuse_factor, chosen by the log in fitting), attempt (which set of runs it belongs to), top (inference; for a
  training design train-step = the top with train and apply_update as ports, train-forward, train-no-update and
  train-with-update = tops with the flags fixed), plugin_commit (of the training tops; inference projects are the stock
  path), tool_versions, part, clock_ns (target).
- status: completed; does-not-fit (csynth finished and a resource is above 100% of the part: see does_not_fit); tool-error
  (message_ids, first_message); cap-hit (90 minutes or 48 GB). timing_met: the tool's slack of the top is not negative.
- resources (LUT, FF, DSP, BRAM_18K, URAM) and available (the part), percent; estimated_clock_ns, target_clock_ns,
  top_slack_ns; latency_cycles_min/max and interval_min/max as the tool reports them (undef: the tool reports none);
  modules: the latency of each module under the top.
- derived_cycles: the sum of the latencies the tool reports for the modules under the top (run one after the other; the tool
  can chain states, so this is an UPPER BOUND). It is not a tool-reported latency and is never in the same field.
- softmax: exp_table_size, inv_table_size and the type that addresses the inverse table (the plugin default is 1024 entries;
  the paper configurations use 16384: attempt 'softmax table 16384').
- reuse_factor (per layer), strategy, fitting (multiplier_budget and the choice log).
- run: wall seconds, CPU seconds, peak memory, load average at start and end, start and end time (UTC), limits.
