"""Patch Transformer semantics, scene isolation, and checkpoint compatibility."""
import copy

import pytest
import torch
from torch import nn
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLVisionConfig

from starVLA.model.modules.vlm.QWen3DualStream import _QWen3DualStream_VL_Interface
from starVLA.model.modules.vlm.qwen3_vl_dual.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLVisionModel,
)


def config(mode="cross_attention_ffn"):
    cfg = Qwen3VLVisionConfig(
        depth=2, hidden_size=32, num_heads=4, intermediate_size=64,
        out_hidden_size=32, patch_size=2, temporal_patch_size=2,
        spatial_merge_size=2, deepstack_visual_indexes=[0], num_position_embeddings=16,
    )
    cfg._attn_implementation = "sdpa"
    cfg.batch_vision_attention = True
    cfg.dual_stream = dict(
        enabled=True, fusion_mode=mode, num_shared_tokens=128,
        interaction_indexes=[0, 1], num_heads=4, intermediate_size=64,
    )
    return cfg


@pytest.mark.parametrize("batched", [False, True])
def test_matches_pytorch_decoder_without_self_attention(batched):
    """Use PyTorch's Transformer block as an independent attention/FFN oracle."""
    torch.manual_seed(7)
    model = Qwen3VLVisionModel(config()).eval()
    stage = model.interaction_stages["0"]
    # Steps 1/2 must be unchanged relative to the historical direct-add mode.
    old = Qwen3VLVisionModel(config("add")).eval().interaction_stages["0"]
    missing, unexpected = stage.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {
        "norm_p3_ffn.weight", "norm_p3_ffn.bias", "patch_ffn_fc1.weight",
        "patch_ffn_fc1.bias", "patch_ffn_fc2.weight", "patch_ffn_fc2.bias",
    }
    assert not any("gate_" in name for name, _ in stage.named_parameters())
    prefix = (2,) if batched else ()
    private = torch.randn(*prefix, 7, 32)
    shared = torch.randn(*prefix, 128, 32)
    updated_shared, actual = stage(private, shared)
    expected_shared, _ = old(private, shared)
    torch.testing.assert_close(updated_shared, expected_shared, rtol=0, atol=0)

    reference = nn.TransformerDecoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, dropout=0,
        activation=nn.GELU(approximate="tanh"), layer_norm_eps=1e-6,
        batch_first=True, norm_first=True,
    ).eval()
    with torch.no_grad():
        # Remove only the decoder's extra self-attention sublayer.
        reference.self_attn.out_proj.weight.zero_()
        reference.self_attn.out_proj.bias.zero_()
        reference.multihead_attn.in_proj_weight.copy_(
            torch.cat([stage.q3.weight, stage.k3.weight, stage.v3.weight])
        )
        reference.multihead_attn.in_proj_bias.copy_(
            torch.cat([stage.q3.bias, stage.k3.bias, stage.v3.bias])
        )
    reference.multihead_attn.out_proj.load_state_dict(stage.o3.state_dict())
    reference.norm2.load_state_dict(stage.norm_p3.state_dict())
    reference.norm3.load_state_dict(stage.norm_p3_ffn.state_dict())
    reference.linear1.load_state_dict(stage.patch_ffn_fc1.state_dict())
    reference.linear2.load_state_dict(stage.patch_ffn_fc2.state_dict())
    expected = reference(private, stage.norm_s3(updated_shared))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    # Both zero output projections must leave the original patch residual.
    with torch.no_grad():
        stage.o3.weight.zero_()
        stage.o3.bias.zero_()
        stage.patch_ffn_fc2.weight.zero_()
        stage.patch_ffn_fc2.bias.zero_()
    _, identity = stage(private, shared)
    torch.testing.assert_close(identity, private, rtol=0, atol=0)


@pytest.mark.parametrize("grids", [
    [[1, 4, 4]] * 4,  # Equal-length batched scenes.
    [[1, 4, 4], [1, 2, 2], [1, 4, 2]],  # Mixed lengths, singleton scene.
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cross_view_gradients_scene_isolation_and_full_bypass(grids, dtype):
    torch.manual_seed(11)
    model = Qwen3VLVisionModel(config())
    # Standalone vision construction does not call post_init; the enclosing
    # VLM normally does so. Exercise the actual initialization in this test.
    model.post_init()
    model = model.to(dtype=dtype).eval()
    grid = torch.tensor(grids)
    sizes = grid.prod(dim=-1).tolist()
    scene_end = sum(sizes[:2])
    counts = [2, len(grids) - 2]
    pixels = torch.randn(sum(sizes), 24, dtype=dtype, requires_grad=True)
    output, deepstack = model(pixels, grid, scene_image_counts=counts)
    loss = output[:4].float().square().mean() + deepstack[0][:4].float().square().mean()
    loss.backward()
    # Task gradients cross views within the scene, but never across scenes.
    assert pixels.grad[sizes[0]:scene_end].float().norm() > 0
    assert pixels.grad[scene_end:].abs().max() == 0
    for name, param in model.named_parameters():
        if name == "shared_init" or name.startswith("interaction_stages."):
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            assert param.grad.float().norm() > 0, name

    base_cfg = config()
    base_cfg.dual_stream = {"enabled": False}
    base = Qwen3VLVisionModel(base_cfg).to(dtype=dtype).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items()
                         if k != "shared_init" and not k.startswith("interaction_stages.")}, strict=True)
    model.set_force_zero_gate(True)
    with torch.no_grad():
        actual, actual_deepstack = model(pixels, grid, scene_image_counts=counts)
        expected, expected_deepstack = base(pixels, grid, scene_image_counts=counts)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, b in zip(actual_deepstack, expected_deepstack):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_missing_parameters_initialize_and_checkpoint_roundtrip(tmp_path):
    cfg = config()
    base_cfg = copy.deepcopy(cfg)
    base_cfg.dual_stream = {"enabled": False}
    base = Qwen3VLVisionModel(base_cfg)
    base.save_pretrained(tmp_path / "base")
    model, info = Qwen3VLVisionModel.from_pretrained(
        tmp_path / "base", config=cfg, output_loading_info=True,
    )
    assert not info["unexpected_keys"]
    assert set(info["missing_keys"]) == {
        name for name in model.state_dict()
        if name == "shared_init" or name.startswith("interaction_stages.")
    }
    for stage in model.interaction_stages.values():
        for linear in [stage.patch_ffn_fc1, stage.patch_ffn_fc2]:
            assert torch.isfinite(linear.weight).all()
            assert linear.weight.norm() > 0
            assert linear.bias.abs().max() == 0
        torch.testing.assert_close(stage.norm_p3_ffn.weight, torch.ones(32))

    model.save_pretrained(tmp_path / "new")
    exported_cfg = Qwen3VLVisionConfig.from_pretrained(tmp_path / "new")
    restored, info = Qwen3VLVisionModel.from_pretrained(
        tmp_path / "new", config=exported_cfg, output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert restored.dual_stream_config["fusion_mode"] == "cross_attention_ffn"
    for name, param in model.state_dict().items():
        torch.testing.assert_close(param, restored.state_dict()[name], rtol=0, atol=0)


def test_historical_config_without_mode_still_uses_gated_schema():
    cfg = config()
    del cfg.dual_stream["fusion_mode"]
    legacy = Qwen3VLVisionModel(cfg)
    legacy.load_state_dict(Qwen3VLVisionModel(config("gated")).state_dict(), strict=True)
    assert legacy.dual_stream_config["fusion_mode"] == "gated"


def vlm_config():
    cfg = Qwen3VLConfig(
        vision_config=config().to_dict(),
        text_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
            pad_token_id=0,
        ),
        image_token_id=41, video_token_id=43, vision_start_token_id=40, vision_end_token_id=42,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def assert_near_zero_init(visual):
    for stage in visual.interaction_stages.values():
        for layer in (stage.o3, stage.patch_ffn_fc2):
            assert torch.isfinite(layer.weight).all()
            assert 0.8e-4 < layer.weight.float().std().item() < 1.2e-4
            assert layer.bias.count_nonzero() == 0
        # Only the patch-residual output projections change initialization.
        for layer in (stage.q1, stage.o1, stage.o2, stage.ffn_fc2,
                      stage.q3, stage.k3, stage.v3, stage.patch_ffn_fc1):
            assert 0.016 < layer.weight.float().std().item() < 0.024
        torch.testing.assert_close(stage.norm_p3_ffn.weight, torch.ones_like(stage.norm_p3_ffn.weight))
    assert 0.016 < visual.shared_init.float().std().item() < 0.024


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fresh_vlm_has_near_zero_patch_residuals(dtype):
    torch.manual_seed(27)
    model = Qwen3VLForConditionalGeneration(vlm_config()).to(dtype=dtype).eval()
    assert_near_zero_init(model.model.visual)
    private = torch.randn(2, 32, 32, dtype=dtype)
    shared = model.model.visual.shared_init.unsqueeze(0).expand(2, -1, -1)
    stage = model.model.visual.interaction_stages["0"]
    _, output = stage(private, shared)
    ratio = (output.float() - private.float()).norm() / private.float().norm()
    print(f"fresh {dtype}: patch relative update={ratio.item():.8g}")
    assert 0 < ratio < 0.001


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_vlm_loading_and_trained_checkpoint_preservation(tmp_path, dtype):
    torch.manual_seed(28)
    cfg = vlm_config()
    native_cfg = copy.deepcopy(cfg)
    native_cfg.vision_config.dual_stream = {"enabled": False}
    native = Qwen3VLForConditionalGeneration(native_cfg).to(dtype=dtype)
    native.save_pretrained(tmp_path / "native")
    loaded, info = Qwen3VLForConditionalGeneration.from_pretrained(
        tmp_path / "native", config=cfg, dtype=dtype, output_loading_info=True,
    )
    assert not info["unexpected_keys"]
    assert set(info["missing_keys"]) == set(loaded.state_dict()) - set(native.state_dict())
    # Match the production wrapper's post-load missing-parameter handling.
    _QWen3DualStream_VL_Interface._init_missing_dual_stream_params(
        loaded.model.visual, info["missing_keys"],
    )
    assert_near_zero_init(loaded.model.visual)
    for name, value in native.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)

    # Measure actual patch updates after inheriting a native VLM checkpoint.
    ratios = []
    def capture_update(stage, args, output):
        before, after = args[0].float(), output[1].float()
        ratios.append(((after - before).norm() / before.norm()).item())
    handles = [s.register_forward_hook(capture_update)
               for s in loaded.model.visual.interaction_stages.values()]
    try:
        with torch.no_grad():
            loaded.model.visual(torch.randn(64, 24, dtype=dtype),
                                torch.tensor([[1, 4, 4]] * 4), scene_image_counts=[2, 2])
    finally:
        for handle in handles:
            handle.remove()
    print(f"native load {dtype}: per-stage patch relative updates={ratios}")
    assert len(ratios) == 2 and all(0 < ratio < 0.01 for ratio in ratios)

    # Deliberately move far away from near-zero init to catch accidental resets
    # of a trained checkpoint, including nonzero learned output biases.
    with torch.no_grad():
        for stage in loaded.model.visual.interaction_stages.values():
            for layer in (stage.o3, stage.patch_ffn_fc2):
                layer.weight.normal_(mean=0.01, std=0.03)
                layer.bias.fill_(0.125)
    loaded.save_pretrained(tmp_path / "trained")
    restored, info = Qwen3VLForConditionalGeneration.from_pretrained(
        tmp_path / "trained", dtype=dtype, output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    _QWen3DualStream_VL_Interface._init_missing_dual_stream_params(
        restored.model.visual, info["missing_keys"],
    )
    # The training framework also supports strict state_dict checkpoint loading.
    strict = Qwen3VLForConditionalGeneration(copy.deepcopy(cfg)).to(dtype=dtype)
    strict.load_state_dict(loaded.state_dict(), strict=True)
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
        torch.testing.assert_close(strict.state_dict()[name], value, rtol=0, atol=0)
