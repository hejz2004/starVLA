"""Audit all target50 low-dimensional rows and build immutable mmap assets."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from starVLA.dataloader.robocasa_native import CAMERAS, ACTION_ORDER, BINARY_DIMS, KEY

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source-root",required=True); p.add_argument("--output",required=True)
    a=p.parse_args(); root=Path(a.source_root); out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True); cache=out/"arrays"; cache.mkdir(exist_ok=True)
    tasks=[]; frames=episodes=windows=0
    amin=np.full(12,np.inf);amax=-amin.copy()
    smin=np.full(16,np.inf);smax=-smin.copy()
    identities=[]
    for d in sorted(root.glob("*-v3")):
        info=json.loads((d/"meta/info.json").read_text())
        assert info["fps"]==20 and info["features"]["action"]["shape"]==[12]
        mod=json.loads((d/"meta/modality.json").read_text())
        for key, span in {"base_motion":(0,4),"control_mode":(4,5),"end_effector_position":(5,8),"end_effector_rotation":(8,11),"gripper_close":(11,12)}.items():
            assert (mod["action"][key]["start"],mod["action"][key]["end"])==span
        columns=["action","observation.state","timestamp","episode_index","frame_index","index","annotation.human.task_description"]
        tables=[]
        for f in sorted((d/"data").glob("*/*.parquet")):
            tables.append(pq.read_table(f,columns=columns,use_threads=False))
            identities.append({"path":str(f.relative_to(root)),"bytes":f.stat().st_size,"sha256":hashlib.file_digest(f.open("rb"),"sha256").hexdigest()})
        import pyarrow as pa
        table=pa.concat_tables(tables)
        array=lambda k: np.asarray(table[k].combine_chunks().to_pylist())
        act=array("action").astype(np.float32); state=array("observation.state").astype(np.float32)
        ts=array("timestamp").astype(np.float64); eid=array("episode_index").astype(np.int64)
        frame_idx=array("frame_index").astype(np.int64)
        assert len(act)==info["total_frames"]
        assert np.array_equal(array("index"),np.arange(len(act)))
        assert np.isfinite(act).all() and np.isfinite(state).all()
        assert np.isin(act[:,[4,11]],[-1,1]).all(), (d,"non-binary command")
        model_act=act[:,list(ACTION_ORDER)]
        amin=np.minimum(amin,model_act.min(0));amax=np.maximum(amax,model_act.max(0))
        smin=np.minimum(smin,state.min(0));smax=np.maximum(smax,state.max(0))
        td=cache/d.name; td.mkdir(exist_ok=True)
        for key,val in {"action":act,"state":state,"timestamp":ts,"instruction":array("annotation.human.task_description").astype(np.int32)}.items():
            np.save(td/(key+".npy"),val)
        tt=pq.read_table(d/"meta/tasks.parquet",use_threads=False).to_pylist()
        instructions={str(int(t["task_index"])):t["__index_level_0__"] for t in tt}
        eps=[]
        for f in sorted((d/"meta/episodes").glob("*/*.parquet")):
            for e in pq.read_table(f,use_threads=False).to_pylist():
                start,end=int(e["dataset_from_index"]),int(e["dataset_to_index"])
                n=int(e["length"]); ident=int(e["episode_index"])
                assert end-start==n and np.all(eid[start:end]==ident)
                assert np.array_equal(frame_idx[start:end],np.arange(n))
                assert np.allclose(np.diff(ts[start:end]),0.05,atol=1e-4)
                videos=[]
                for cam in CAMERAS:
                    key="observation.images."+cam; prefix="videos/"+key+"/"
                    vp=info["video_path"].format(video_key=key,chunk_index=int(e[prefix+"chunk_index"]),file_index=int(e[prefix+"file_index"]))
                    videos.append({"path":str(Path(d.name)/vp),"from_timestamp":float(e[prefix+"from_timestamp"])})
                count=max(0,n-16+1)
                assert count>0
                eps.append({"episode_index":ident,"start":start,"length":n,"windows":count,"videos":videos})
                episodes+=1;windows+=count
        assert len(eps)==info["total_episodes"]
        tasks.append({"name":d.name,"episodes":eps,"instructions":instructions})
        frames+=len(act)
        print("AUDITED",len(tasks),d.name,len(act),len(eps),flush=True)
    assert len(tasks)==50 and frames==14957899 and episodes==25307
    contract={"name":"robocasa365-native-v1","action_representation":"native_controller_commands",
              "action_order":["eef_position_3","eef_rotvec_3","gripper_1","base_torso_4","control_mode_1"],
              "source_action_order":list(ACTION_ORDER),"binary_dims":list(BINARY_DIMS),
              "binary_encoding":"0/1; threshold >0.5; gym wrapper maps to -1/+1",
              "camera_order":list(CAMERAS),"image_size":[224,224],"include_state":True,
              "state_dim":16,"state_normalization":"global_min_max","action_horizon":16,
              "action_start_offset":0,"n_action_steps_eval":8,"fps":20,
              "window_policy":"full chunks only; no episode crossing; no padding",
              "normalization":"global target50 min_max continuous, binary gripper/mode"}
    stats={"action":{"min":amin.tolist(),"max":amax.tolist(),"binary_dims":list(BINARY_DIMS),"normalization_mode":"min_max_binary"},
           "proprio":{"min":smin.tolist(),"max":smax.tolist(),"normalization_mode":"min_max"},
           "action_contract":contract,"num_trajectories":episodes,"num_transitions":frames}
    result={"source_root":str(root),"cache_root":str(cache),"contract":contract,"statistics":stats,"tasks":tasks,
            "source_identities":identities,"summary":{"tasks":50,"episodes":episodes,"frames":frames,"windows":windows}}
    (out/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["summary"]),flush=True)

if __name__=="__main__":main()
