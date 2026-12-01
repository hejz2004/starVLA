# DualStream v1.2: stage 3 patch cross-attention Transformer

The baseline before this change is commit `c7ec399` on
`experiment/dualstream-bottleneck`.

This changes **step (3) of every interaction stage**, not the third insertion
location. Steps (1) and (2) still aggregate patches into shared tokens and
apply shared self-attention and its FFN. Write their updated shared states as S′.
For the incoming patch tokens P, step (3) is now:

```text
C  = o3(Attention(q3(LN_P(P)), k3(LN_S(S′)), v3(LN_S(S′))))
P1 = P + C
P2 = P1 + patch_FFN(LN_FFN(P1))
```

P2 replaces P in the subsequent ViT blocks, DeepStack readouts, and final merger.
The shared states returned by this stage remain S′. Each scene has independent
shared activations; images within a scene can exchange information.

The new mode has no gamma, gate MLP, or LayerScale. Its patch FFN has separate
parameters from the shared-token FFN: Linear(D, intermediate_size), GELU(tanh),
Linear(intermediate_size, D). LayerNorm uses eps=1e-6. The attention output
projection o3 maps concatenated head features to D. Attention dropout uses the
existing setting; no additional FFN or residual dropout is introduced.

## Near-zero initialization

In `cross_attention_ffn` mode, every stage initializes `o3.weight` and
`patch_ffn_fc2.weight` with Normal(mean=0, std=1e-4); their biases are zero.
The remaining interaction parameters and `shared_init` retain their existing
initialization. This makes the initial patch residual small without a gate;
it does not force exact identity or initialize all interaction weights near zero.

The two output Linear modules are marked during construction, and the model's
`_init_weights` hook applies the small initialization. Thus fresh full-model
construction and HF missing-parameter initialization when inheriting a native
VLM both use this rule. The production wrapper still initializes missing
`shared_init` separately. No unconditional reset runs after checkpoint loading:
matching saved weights and biases are preserved, including checkpoints created
before this initialization change. The state-dict schema is unchanged.

## Configuration and compatibility

The optimized LIBERO example enables this mode explicitly:
`examples/simBenchmarks/LIBERO/train_files/starvla_dualstream_libero_optimized.yaml`.
To use the same architecture with another configuration, set:

```yaml
framework:
  qwenvl:
    dual_stream:
      enabled: true
      fusion_mode: cross_attention_ffn
```

The optimized example sets peak learning rates to `1e-4` for
`visual.interaction_stages`, `visual.shared_init`, and `action_model`, and
`1e-5` for the remaining `qwen_vl_interface` parameters. The existing nested
parameter-group matching gives the specific module prefixes precedence.
Scheduler and other optimizer settings remain unchanged.

Shared-token count, insertion locations, and FFN width are unchanged in the
example: it still has 32 shared tokens. Set `num_shared_tokens: 64` explicitly
for the current 64-token experiments, or 128 for a 128-token experiment.
Committing this code does not submit or modify a training job.

Explicit `gated` and `add` modes retain their existing state-dict schemas and
forward behavior. Historical configurations that omit `fusion_mode` still
resolve to `gated`, so old checkpoints can be loaded without adding an FFN.
The new mode adds `norm_p3_ffn`, `patch_ffn_fc1`, and `patch_ffn_fc2` in each
interaction stage. Its exported HF configuration records the mode.

A gated/add checkpoint is not a strict checkpoint for the new architecture.
Switching an old checkpoint to the new mode requires intentional weight
transfer and initialization of the new FFN; it is not an exact training resume.
Native VLM initialization uses the existing missing-parameter initialization
path. The diagnostic `set_force_zero_gate(True)` retains its historical name
but bypasses the entire patch update, including the FFN, in the new mode.

## Validation

Local CPU validation used `/tmp/starvla-register-tests/bin/python`,
PyTorch 2.10.0+cu128 and Transformers 4.57.6. The 2026-12-01 pre-commit
CPU rerun covered the following six files: 47 tests passed and 8 CUDA-only
tests were skipped (`CUDA_VISIBLE_DEVICES` was empty). No GPU validation
was run in this pre-commit check:

```text
tests/test_dualstream_cross_attention_ffn.py
tests/test_dualstream_add_lr.py
tests/test_qwen3_vl_dual_stream.py
tests/test_dualstream_framework.py
tests/test_dualstream_visual_batching.py
tests/test_dualstream_attention_layout.py
```

The new tests compare against PyTorch's pre-norm TransformerDecoderLayer with
its extra self-attention branch disabled; check unchanged shared updates,
FP32/BF16 gradients through all interaction parameters, cross-view influence
and cross-scene isolation with equal/mixed scene lengths; verify complete
bypass parity with native vision, native-checkpoint missing-parameter
initialization, and saved-checkpoint round trips. These are tiny-model tests,
not training or LIBERO performance measurements.

Near-zero initialization validation additionally exercises the full tiny VLM
class in FP32 and BF16, both from scratch and through `from_pretrained` with a
native checkpoint. All inherited native weights must match exactly. A saved
checkpoint with deliberately enlarged output weights and nonzero output biases
must survive both HF loading (including the production wrapper's missing-key
handler) and strict `load_state_dict` without any changed tensor.

Measured per-stage `||P_out - P|| / ||P||` after native checkpoint inheritance
on the tiny two-stage model (seed 28, random image inputs):

| dtype | stage 0 | stage 1 |
| --- | --- | --- |
| FP32 | 0.00046931 | 0.00046531 |
| BF16 | 0.00025527 | 0.00029123 |

These magnitudes depend on model width and feature statistics; they are not
measurements of the production 2B VLM or guarantees of training performance.
