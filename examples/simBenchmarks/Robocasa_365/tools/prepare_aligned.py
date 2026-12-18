"""Derive native min/max, no-state, horizon-50 assets from audited raw arrays."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from starVLA.robocasa_contract import MINMAX_CONTRACT


def prepare(source_manifest, output):
    source = Path(source_manifest)
    result = copy.deepcopy(json.loads(source.read_text()))
    assert result["contract"]["name"] == "robocasa365-native-v1"
    assert result["summary"]["tasks"] == 50
    assert result["summary"]["episodes"] == 25307
    stats = result["statistics"]
    assert stats["action"]["normalization_mode"] == "min_max_binary"
    stats["action"]["normalization_mode"] = "min_max"
    stats["proprio"]["normalization_mode"] = "none"
    c = result["contract"]
    c.update(name=MINMAX_CONTRACT, include_state=False, state_dim=0,
             state_normalization="none", action_horizon=50, n_action_steps_eval=16,
             binary_encoding="min_max -1/+1 labels; inverse then Gym threshold >=0.5",
             normalization="global target50 min_max all action fields")
    stats["action_contract"] = copy.deepcopy(c)
    windows = 0
    for task in result["tasks"]:
        task_windows = 0
        for ep in task["episodes"]:
            ep["windows"] = max(0, ep["length"] - 50 + 1)
            task_windows += ep["windows"]
        assert task_windows > 0, task["name"]
        windows += task_windows
        for key in ("action", "state", "timestamp", "instruction"):
            assert (Path(result["cache_root"]) / task["name"] / (key + ".npy")).is_file()
    result["summary"]["windows"] = windows
    result["derived_from"] = {"path": str(source),
                              "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                              "raw_arrays_unchanged": True,
                              "full_dataset_extrema_reused": True}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({"contract": c, "summary": result["summary"]}))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source-manifest", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    prepare(a.source_manifest, a.output)
