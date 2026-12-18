import json
import numpy as np
import pytest
import torch
from PIL import Image
from starVLA.robocasa_contract import MINMAX_CONTRACT, minmax_action
from starVLA.dataloader.robocasa_native import normalize_action, decode_action, RoboCasaNativeDataset, ACTION_ORDER
from starVLA.dataloader.gr00t_lerobot.transform.state_action import Normalizer
from examples.simBenchmarks.Robocasa_365.eval_files.model2robocasa365_interface import PolicyWarper, CAMERAS, ACTION_SLICES


def test_all_action_fields_match_upstream_minmax():
    rng = np.random.default_rng(7)
    raw = rng.uniform(-1, 1, (50, 12)).astype(np.float32)
    raw[:, 4] = rng.choice([-1, 1], 50)
    raw[:, 11] = rng.choice([-1, 1], 50)
    raw[:, 3] = 0
    lo = np.array([-1.] * 12, np.float32); hi = -lo.copy()
    lo[10] = hi[10] = 0
    stats = dict(min=lo.tolist(), max=hi.tolist(), normalization_mode="min_max")
    upstream = Normalizer(mode="min_max", statistics=dict(min=lo.tolist(), max=hi.tolist()))
    expected = upstream.forward(torch.from_numpy(raw[:, ACTION_ORDER])).numpy()
    got = normalize_action(raw, stats)
    np.testing.assert_allclose(got, expected, atol=1e-7)
    assert set(got[:, 6]) == {-1, 1} and set(got[:, 11]) == {-1, 1}
    # Inverse must preserve upstream extrapolation; constants restore zero.
    predicted = rng.uniform(-1.5, 1.5, (50, 12)).astype(np.float32)
    np.testing.assert_allclose(decode_action(predicted, stats),
                               upstream.inverse(torch.from_numpy(predicted)).numpy(), atol=1e-7)
    np.testing.assert_allclose(decode_action(got, stats), raw[:, ACTION_ORDER], atol=1e-7)


def test_horizon50_no_state_and_episode_boundary(tmp_path):
    cache = tmp_path / "arrays" / "task"; cache.mkdir(parents=True)
    raw = np.zeros((120, 12), np.float32); raw[:, 5] = np.arange(120) / 120
    raw[:, 4] = -1; raw[:, 11] = 1
    for k, a in dict(action=raw, state=np.zeros((120, 16)), timestamp=np.tile(np.arange(60)/20, 2),
                     instruction=np.repeat([0, 1], 60)).items():
        np.save(cache / (k + ".npy"), a)
    manifest = dict(source_root=str(tmp_path), cache_root=str(tmp_path/"arrays"),
        contract=dict(name=MINMAX_CONTRACT, action_horizon=50, include_state=False, state_dim=0),
        statistics=dict(action=dict(min=[-1]*12, max=[1]*12, normalization_mode="min_max")),
        tasks=[dict(name="task", instructions={"0":"first","1":"second"}, episodes=[
            dict(start=0, length=60, windows=11, videos=[]),
            dict(start=60, length=60, windows=11, videos=[])])], summary=dict(windows=22))
    path = tmp_path/"manifest.json"; path.write_text(json.dumps(manifest))
    ds = RoboCasaNativeDataset(path)
    row = ds.get_at(0, 1, 10)
    assert "state" not in row and row["lang"] == "second"
    assert row["action"].shape == (50, 12)
    np.testing.assert_allclose(row["action"][:, 0], np.arange(70, 120)/120, atol=1e-7)
    with pytest.raises(IndexError): ds.get_at(0, 1, 11)


def test_new_checkpoint_serving_and_default_execute16_without_state(monkeypatch):
    from deployment.model_server import policy_norm_processor as mod
    contract = dict(name=MINMAX_CONTRACT, action_representation="native_controller_commands",
        action_order=["eef_position_3","eef_rotvec_3","gripper_1","base_torso_4","control_mode_1"],
        binary_dims=[6,11], include_state=False, state_dim=0, action_horizon=50,
        action_start_offset=0, camera_order=list(CAMERAS), image_size=[224,224], n_action_steps_eval=16)
    stats = dict(action=dict(min=[-1]*12,max=[1]*12,normalization_mode="min_max"),
                 proprio=dict(normalization_mode="none"),action_contract=contract)
    monkeypatch.setattr(mod, "read_mode_config", lambda _: ({}, {"robocasa365_native": stats}))
    proc = mod.PolicyNormProcessor("unused.pt")
    normalized = np.zeros((50,12),np.float32); normalized[:,6] = -1; normalized[:,11] = 1
    decoded = proc.unapply_actions(normalized)
    assert (decoded[:,6] == -1).all() and (decoded[:,11] == 1).all()
    assert proc.state_keys == []
    class Client:
        def get_server_metadata(self):
            return dict(action_chunk_size=50, training_obs_image_size=[224,224],
                action_keys=list(ACTION_SLICES),default_unnorm_key="robocasa365_native",
                action_contract=proc.action_contract)
        def predict_action(self, data):
            self.query = data
            return {"data":{"actions":decoded[None]}}
    client = Client(); policy = PolicyWarper(client=client)
    obs = {"annotation.human.task_description":["Open the right drawer."]}
    obs.update({"video."+cam:np.zeros((1,1,224,224,3),np.uint8) for cam in CAMERAS})
    out = policy.step(obs)["actions"]
    assert policy.n_action_steps == 16
    assert "state" not in client.query["examples"][0]
    assert out["action.gripper_close"].shape == (1,16,1)
    assert (out["action.gripper_close"] == -1).all()
