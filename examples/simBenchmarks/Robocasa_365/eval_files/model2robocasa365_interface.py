"""RoboCasa365 checkpoint-bound client: three RGB views and native OSC12 actions."""
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image
from starVLA.robocasa_contract import LEGACY_CONTRACT, MINMAX_CONTRACT, normalize_state

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
STATE_KEY_ORDER = (
    "state.base_position", "state.base_rotation",
    "state.end_effector_position_relative", "state.end_effector_rotation_relative",
    "state.gripper_qpos",
)
STATE_DIMS = (3, 4, 3, 4, 2)
ACTION_SLICES = {
    "action.end_effector_position": (0, 3),
    "action.end_effector_rotation": (3, 6),
    "action.gripper_close": (6, 7),
    "action.base_motion": (7, 11),
    "action.control_mode": (11, 12),
}


def validate_metadata(meta, image_size, n_action_steps, unnorm_key=None):
    contract = meta.get("action_contract", {})
    version = contract.get("name")
    if version not in (LEGACY_CONTRACT, MINMAX_CONTRACT):
        raise ValueError(f"Unsupported RoboCasa contract: {version}")
    aligned = version == MINMAX_CONTRACT
    horizon = 50 if aligned else 16
    state_mode = contract.get("state_normalization", {}).get("normalization_mode", "min_max")
    state_dim = 0 if aligned else 16
    expected = {
        "name": version,
        "action_representation": "native_controller_commands",
        "action_order": ["eef_position_3", "eef_rotvec_3", "gripper_1", "base_torso_4", "control_mode_1"],
        "binary_dims": [6, 11], "include_state": not aligned, "state_dim": state_dim,
        "action_horizon": horizon, "action_start_offset": 0,
    }
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"Incompatible RoboCasa contract {key}: {contract.get(key)!r} != {value!r}")
    if tuple(contract.get("camera_order", ())) != CAMERAS:
        raise ValueError("Expected left/right/wrist cameras in training order")
    if list(contract.get("image_size", [])) != list(image_size):
        raise ValueError("Requested image size differs from checkpoint")
    if list(meta.get("training_obs_image_size", [])) != list(image_size):
        raise ValueError("Training config and image contract disagree")
    if meta.get("action_chunk_size") != horizon or not 1 <= n_action_steps <= horizon:
        raise ValueError(f"Expected horizon {horizon} and 1..{horizon} executed actions per query")
    if list(meta.get("action_keys", [])) != list(ACTION_SLICES):
        raise ValueError("Server action field order differs from native-v1")
    if unnorm_key is not None and unnorm_key != meta.get("default_unnorm_key"):
        raise ValueError("Requested normalization differs from the advertised contract")
    stats = contract.get("state_normalization", {})
    if aligned:
        if state_mode != "none":
            raise ValueError("No-state checkpoint must advertise state normalization none")
        return contract
    if state_mode != "min_max":
        raise ValueError(f"Unsupported state normalization: {state_mode}")
    lo, hi = np.asarray(stats.get("min", [])), np.asarray(stats.get("max", []))
    if lo.shape != (16,) or hi.shape != (16,) or not np.isfinite([lo, hi]).all() or np.any(hi < lo):
        raise ValueError("Missing/invalid checkpoint state min/max")
    return contract


class PolicyWarper:
    """Consumes batched Gym observations with one observation-time axis.

    State normalization happens here exactly once. The server denormalizes actions;
    the Gym converter thresholds decoded native gripper/mode commands.
    """
    def __init__(self, policy_ckpt_path: Optional[str] = None, unnorm_key=None,
                 host="127.0.0.1", port=5678, image_size=(224, 224),
                 n_action_steps=None, *, client=None):
        if client is None:
            from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
            client = WebsocketClientPolicy(host, port)
        self.client = client
        self.image_size = tuple(image_size)
        self.metadata = client.get_server_metadata()
        if n_action_steps is None:
            n_action_steps = self.metadata.get("action_contract", {}).get("n_action_steps_eval", 8)
        self.n_action_steps = n_action_steps
        self.contract = validate_metadata(self.metadata, self.image_size, n_action_steps, unnorm_key)
        if policy_ckpt_path and Path(self.metadata.get("ckpt_path", "")).resolve() != Path(policy_ckpt_path).resolve():
            raise ValueError("Connected server is serving a different checkpoint")
        self.unnorm_key = unnorm_key or self.metadata["default_unnorm_key"]

    def reset(self, task_description=None):
        # No temporal ensemble/cache: each request starts from a fresh observation.
        pass

    def close(self):
        self.client.close()

    def step(self, observations: Dict, inference_seeds=None, **_) -> Dict:
        instructions = observations["annotation.human.task_description"]
        if isinstance(instructions, str):
            instructions = [instructions]
        batch = len(instructions)
        if not batch or any(not isinstance(s, str) for s in instructions):
            raise ValueError("One language instruction is required per batch item")
        normalized = None
        if self.contract["include_state"]:
            parts = []
            for key, dim in zip(STATE_KEY_ORDER, STATE_DIMS):
                x = np.asarray(observations[key], dtype=np.float32)
                if x.shape != (batch, 1, dim):
                    raise ValueError(f"{key}: expected [B,1,{dim}], got {x.shape}")
                parts.append(x)
            state = np.concatenate(parts, axis=-1)
            if not np.isfinite(state).all():
                raise ValueError("Nonfinite state")
            normalized = normalize_state(state, self.contract["state_normalization"])
        views = []
        for camera in CAMERAS:
            x = np.asarray(observations["video." + camera])
            if x.ndim != 5 or x.shape[:2] != (batch, 1) or x.shape[-1] != 3 or x.dtype != np.uint8:
                raise ValueError(f"{camera}: expected uint8 [B,1,H,W,3], got {x.shape}/{x.dtype}")
            views.append(x)
        examples = [
            {"image": [np.asarray(Image.fromarray(v[b, 0]).resize(self.image_size)) for v in views],
             "lang": instructions[b]}
            for b in range(batch)
        ]
        if normalized is not None:
            for b, example in enumerate(examples):
                example["state"] = normalized[b]
        payload = {"examples": examples, "unnorm_key": self.unnorm_key, "do_sample": False}
        if inference_seeds is not None:
            if self.metadata.get("inference_rng") != "per-example-seed-v1":
                raise ValueError("Server does not support schedule-independent action noise")
            payload["inference_seeds"] = list(inference_seeds)
        response = self.client.predict_action(payload)
        actions = np.asarray(response["data"]["actions"], dtype=np.float32)
        horizon = self.contract["action_horizon"]
        if actions.shape != (batch, horizon, 12) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite [B,{horizon},12] actions, got {actions.shape}")
        if self.contract["name"] == LEGACY_CONTRACT and not np.isin(actions[..., [6, 11]], [0, 1]).all():
            raise ValueError("Server must decode gripper/mode to 0/1")
        return {"actions": {k: actions[:, :self.n_action_steps, s:e]
                            for k, (s, e) in ACTION_SLICES.items()}}
