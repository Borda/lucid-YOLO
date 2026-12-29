# WP-219 — torch 2.16 support

> Engineering log · [Phase 19 — Codebase audit remediation](https://borda.github.io/lucid-YOLO/engineering/phase-19-codebase-audit/)
>
> 🔗 Depends on [WP-218](https://borda.github.io/lucid-YOLO/work_packages/wp-218/) · Needed by none
>
> ⬅️ [WP-218](https://borda.github.io/lucid-YOLO/work_packages/wp-218/) · [Roadmap](https://borda.github.io/lucid-YOLO/ROADMAP/)


<a id="wp-219"></a>

## WP-219 — torch 2.16 support

**Finding.** CI on `main` went red on 2026-12-28 without a code change: the open `torch>=2.4` requirement resolved to torch 2.16.0, which removes `torch.jit.script` and `torch.jit.trace`. `fvcore.nn` scripts two focal losses while it is imported, `models/build.py` imported it at module level for the FLOP counter, and so nothing in the package imported. fvcore's last release is `0.1.5.post20221221`, so there is no version to move to. Behind the import error sat a second, unrelated break: two rotated-clipping parity tests, where the batched route no longer matched the scalar route bit for bit.

**FLOP counting.** `count_flops` runs the model under `torch.utils.flop_counter.FlopCounterMode`, a public API present since before the torch 2.4 floor, with formulas for batch norm and nearest-neighbour upsampling, the two operators fvcore priced and torch leaves at zero. The A29 convention is unchanged and now states its own tally. The counter watches dispatched operators instead of tracing a graph, so the adapter that flattened dataclass outputs for the tracer is gone, as is the warning filter the CLI held around fvcore's import. Each formula is registered under the operator packet and its default overload: torch 2.14.1 looks up the overload before deciding to decompose, and with the packet alone it silently counted both operators as zero.

**Polygon angles.** torch's CPU float32 `atan2` has a vectorized and a scalar kernel that differ in the last bits. On 2.14.1 a strided batch and a single row take the same kernel and a contiguous batch takes the other; on 2.16.0 it is the reverse. No layout is right on both, so `polygons_to_rboxes` evaluates the angle in float64 on CPU and narrows it. Over 20,000 random directions the float32 form disagreed between batch and single, and between the two releases, 1,284 times; the float64 form never did. Angles move by last-bit float32 rounding against earlier releases. Accelerator inputs keep their native dtype.

**Verification.**

- **Counts.** Before fvcore was removed, both counters were run on all four tasks, full and deployed, at all five scales on torch 2.14.1, and at scale `n` on 2.4.1 and 2.16.0: every total is integer-equal. `test_count_flops_prices_each_operator_family` pins each family's cost against a hand-written sum.
- **Suites.** `make gate` green on torch 2.14.1. The offline suite also passes on torch 2.16.0 under Python 3.13, in an environment installed from this tree without fvcore. The sweep of live and frozen goldens passes 50/50 on both, with no golden moved.
- **Red before.** On torch 2.16.0 the unmodified tree fails at import with `AttributeError: module 'torch.jit' has no attribute 'script'`. With only that import neutralised, `test_mixed_rotated_boxes_match_scalar_path_bits[64.0-40]` and `test_multiple_cpu_clips_share_clipping_and_refits` fail.
- **Wheel.** Installed alone with torch 2.16.0, all five commands print their help.
- **Not verified here.** CUDA and MPS on torch 2.16: `make gate-gpu` was not run. `test_jit_trace_keeps_native_data_dependencies` needs `torch.jit.trace` and is skipped where torch no longer has it.

