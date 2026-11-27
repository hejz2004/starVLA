"""Direct-add behavior, checkpoint compatibility, and disjoint nested LR groups."""
import copy
import unittest

import torch
from omegaconf import OmegaConf
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

from starVLA.model.modules.vlm.qwen3_vl_dual.modeling_qwen3_vl import Qwen3VLVisionModel
from starVLA.model.modules.vlm.QWen3DualStream import _QWen3DualStream_VL_Interface
from starVLA.training.trainer_utils.trainer_tools import build_param_lr_groups


def config(mode):
    cfg = Qwen3VLVisionConfig(depth=2, hidden_size=32, num_heads=4, intermediate_size=64,
        out_hidden_size=32, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
        deepstack_visual_indexes=[0], num_position_embeddings=16)
    cfg._attn_implementation = 'sdpa'
    cfg.batch_vision_attention = True
    cfg.dual_stream = dict(enabled=True, fusion_mode=mode, num_shared_tokens=128,
        interaction_indexes=[0, 1], num_heads=4, intermediate_size=64)
    return cfg


class DirectAddTest(unittest.TestCase):
    def test_add_equals_unit_gate_and_has_cross_view_gradients(self):
        torch.manual_seed(7)
        add = Qwen3VLVisionModel(config('add')).eval()
        gated = Qwen3VLVisionModel(config('gated')).eval()
        missing, unexpected = gated.load_state_dict(add.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(missing and all('gate_' in key for key in missing))
        self.assertFalse(any('gate_' in name for name, _ in add.named_parameters()))
        with torch.no_grad():
            for stage in gated.interaction_stages.values():
                stage.gate_mlp.fc2.weight.zero_()
                stage.gate_mlp.fc2.bias.fill_(100.)
        pixels = torch.randn(48, 24, requires_grad=True)
        grid = torch.tensor([[1, 4, 4]] * 3)
        a, _ = add(pixels, grid, scene_image_counts=[3])
        b, _ = gated(pixels, grid, scene_image_counts=[3])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a[:4].square().mean().backward()
        for value in [add.shared_init.grad, add.interaction_stages['0'].k1.weight.grad,
                      add.interaction_stages['1'].o3.weight.grad, pixels.grad[16:]]:
            self.assertIsNotNone(value)
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.norm().item(), 0)
        # The same intervention cannot cross views after fusion is bypassed.
        add.zero_grad(set_to_none=True);pixels.grad = None
        add.set_force_zero_gate(True)
        out, _ = add(pixels, grid, scene_image_counts=[3]);out[:4].square().mean().backward()
        self.assertEqual(pixels.grad[16:].abs().max().item(), 0)

    def test_add_missing_init_and_strict_checkpoint_roundtrip(self):
        model = Qwen3VLVisionModel(config('add'))
        missing = ['model.visual.' + k for k in model.state_dict()
                   if k == 'shared_init' or k.startswith('interaction_stages.')]
        _QWen3DualStream_VL_Interface._init_missing_dual_stream_params(model, missing)
        exported = Qwen3VLVisionConfig.from_dict(model.config.to_dict())
        restored = Qwen3VLVisionModel(exported)
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(restored.dual_stream_config['fusion_mode'], 'add')
        self.assertEqual(tuple(restored.shared_init.shape), (128, 32))
        self.assertTrue(all(torch.isfinite(p).all() for p in restored.parameters()))


class NestedLearningRateTest(unittest.TestCase):
    def test_child_and_parameter_overrides_are_unique_and_order_independent(self):
        model = torch.nn.Module()
        model.vlm = torch.nn.Module()
        model.vlm.visual = Qwen3VLVisionModel(config('add'))
        model.vlm.language = torch.nn.Linear(32, 32)
        model.action = torch.nn.Linear(32, 8)
        rules = {'base': 3e-5, 'vlm': 1e-5, 'vlm.visual': 1e-4,
                 'vlm.visual.interaction_stages': 1e-5, 'vlm.visual.shared_init': 1e-5, 'action': 1e-4}
        expected = {}
        for name, param in model.named_parameters():
            expected[id(param)] = 1e-4 if name.startswith('action.') or (
                name.startswith('vlm.visual.') and not name.startswith(('vlm.visual.interaction_stages.', 'vlm.visual.shared_init'))
            ) else 1e-5
        for ordered in [rules, dict(reversed(list(rules.items())))]:
            groups = build_param_lr_groups(model, OmegaConf.create({'trainer': {'learning_rate': ordered}}))
            ids = [id(p) for g in groups for p in g['params']]
            self.assertEqual(len(ids), len(set(ids)))
            actual = {id(p): g['lr'] for g in groups for p in g['params']}
            self.assertEqual(actual, expected)
            torch.optim.AdamW(groups)  # rejects duplicate group membership

    def test_invalid_lr_path_fails_instead_of_silent_fallback(self):
        with self.assertRaisesRegex(ValueError, 'not found'):
            build_param_lr_groups(torch.nn.Linear(2, 2), OmegaConf.create(
                {'trainer': {'learning_rate': {'base': 1e-5, 'typo': 1e-4}}}))


if __name__ == '__main__':
    unittest.main()
