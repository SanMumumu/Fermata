"""One local Qwen instance for ACT and one bounded conditional Code-Agent call."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from PIL import Image
import torch

from rua_dualmode.sim.robotwin.code_agent import DualModePolicy
from rua_dualmode.server.model import CKPT


def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--adapter",required=True)
    p.add_argument("--case-manifest");p.add_argument("--decoder-policy");a=p.parse_args()
    checkpoint=Path(a.checkpoint).resolve();adapter=Path(a.adapter).resolve()
    decoder=json.loads(Path(a.decoder_policy).read_text()) if a.decoder_policy else None
    if decoder:assert decoder["status"]=="frozen_before_generation" and decoder["decoder"]=="finite_program_catalog"
    manifest=json.loads((adapter.parent/"manifest.json").read_text())
    assert manifest["status"]=="completed" and manifest["optimization_steps"]>0
    assert max(manifest["act_disabled_adapter_max_errors"])==max(manifest["act_after_generation_max_errors"])==0
    assert manifest["shared_base_storage_preserved"] and manifest["act_head_frozen"]
    assert hashlib.sha256((adapter/"adapter_model.safetensors").read_bytes()).hexdigest()==manifest["adapter_sha256"]
    proof=None
    if a.case_manifest:
        proof=json.loads(Path(a.case_manifest).read_text())
        assert proof["scope"]=="conditional_reentry" and proof["valid_expert_witness"]
        assert not proof["return_state_success"] and proof["remaining_action_budget"]>0
        assert str(checkpoint) in proof["allowed_checkpoints"]
    if checkpoint==CKPT.resolve():assert proof,"Original requires an admitted conditional state; no native baseline evaluation"
    else:
        training=json.loads((checkpoint.parent.parent/"manifest.json").read_text())
        assert training["status"]=="completed" and training["head_weight_delta_l2"]>0
    output=sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        policy=DualModePolicy(checkpoint);policy.attach_adapter(adapter,trainable=False)
    pickle.dump({"ready":True,"audit":policy.audit,"adapter_sha256":manifest["adapter_sha256"],
                 "shared_framework_instances":1,"mode_contract":"ACT adapter disabled; Agent same backbone with LoRA"},output);output.flush()
    act_calls=agent_calls=0
    while True:
        try:request=pickle.load(sys.stdin.buffer)
        except EOFError:break
        if request is None:break
        assert len(request["image"])==3
        images=[Image.fromarray(np.asarray(x,dtype=np.uint8)) for x in request["image"]]
        if request["mode"]=="act":
            assert set(request)=={"mode","image","lang"},"ACT must receive RGB and language only"
            act_calls+=1
            if proof:assert act_calls<=(proof["remaining_action_budget"]+49)//50
            torch.cuda.synchronize();tick=time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):pred=policy.act(images,request["lang"])
            torch.cuda.synchronize()
            result={"actions":policy.codec.unnormalize(pred),"normalized_actions":pred,"inference_seconds":time.perf_counter()-tick}
            assert result["actions"].shape==(50,14) and np.isfinite(result["actions"]).all()
        else:
            assert request["mode"]=="agent" and set(request)=={"mode","image","lang","robot","signal"}
            agent_calls+=1;assert agent_calls<=1,"This worker is a single conditional intervention, not a native Agent evaluator"
            with contextlib.redirect_stdout(sys.stderr):result=policy.generate(images,request["lang"],request["robot"],request["signal"],
                program_catalog=decoder["programs"] if decoder else None)
        pickle.dump(result,output);output.flush()


if __name__=="__main__":main()
