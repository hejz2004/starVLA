"""Regression coverage for extending a full-state run with a new cosine origin."""
import copy
import math
import unittest
from types import SimpleNamespace
import torch
from starVLA.training.trainer_utils.group_cosine import cosine_per_group, align_resumed_cosine


class RestartCosineTests(unittest.TestCase):
    def build(self, start=100000, total=200000):
        ps = [torch.nn.Parameter(torch.ones(1)) for _ in range(2)]
        opt = torch.optim.AdamW([{"params": [ps[0]], "lr": 1e-5},
                                {"params": [ps[1]], "lr": 1e-4}])
        sch = cosine_per_group(opt, 5000, total, 1e-6, start_step=start)
        for p in ps:
            p.grad = torch.ones_like(p)
        opt.step()
        return opt, sch

    def test_original_schedule_unchanged(self):
        opt, sch = self.build(start=0, total=100000)
        for peak, fn in zip(sch.base_lrs, sch.lr_lambdas):
            for step in [0, 1, 2500, 5000, 45000, 99999, 100000]:
                expected = (peak * step / 5000 if step < 5000 else
                            1e-6 + (peak-1e-6)*0.5*(1+math.cos(math.pi*(step-5000)/95000)))
                self.assertAlmostEqual(peak*fn(step), expected, places=14)

    def test_restart_preserves_optimizer_moments_and_global_step(self):
        opt, sch = self.build()
        before = copy.deepcopy(opt.state_dict()["state"])
        sch.last_epoch = 100000
        sch._step_count = 100001
        for g in opt.param_groups:
            g["lr"] = 1e-6
        lrs = align_resumed_cosine(SimpleNamespace(scheduler=sch), opt, 100000, 100000)
        self.assertEqual(lrs, [0., 0.])
        for k, values in before.items():
            for name, value in values.items():
                torch.testing.assert_close(value, opt.state_dict()["state"][k][name])
        opt.step()
        sch.step()
        self.assertEqual(sch.last_epoch, 100001)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-5/5000, places=15)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 1e-4/5000, places=15)
        for peak, fn in zip(sch.base_lrs, sch.lr_lambdas):
            self.assertAlmostEqual(peak*fn(105000), peak)
            self.assertAlmostEqual(peak*fn(200000), 1e-6)

    def test_later_resume_does_not_repeat_warmup(self):
        opt, sch = self.build()
        sch.last_epoch = 115000
        sch._step_count = 115001
        expected = align_resumed_cosine(sch, opt, 115000, 100000)
        saved_opt, saved_sch = copy.deepcopy(opt.state_dict()), copy.deepcopy(sch.state_dict())
        opt2, sch2 = self.build()
        opt2.load_state_dict(saved_opt)
        sch2.load_state_dict(saved_sch)
        actual = align_resumed_cosine(sch2, opt2, 115000, 100000)
        self.assertEqual(actual, expected)
        opt.step(); sch.step()
        opt2.step(); sch2.step()
        self.assertEqual(sch.get_last_lr(), sch2.get_last_lr())

    def test_reject_misaligned_checkpoint(self):
        opt, sch = self.build()
        with self.assertRaises(ValueError):
            align_resumed_cosine(sch, opt, 100000, 100000)


if __name__ == "__main__":
    unittest.main()
