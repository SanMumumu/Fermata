"""Shared-backbone Code-Agent interface and a small, auditable public robot DSL."""
import ast
from contextlib import nullcontext
import hashlib
import json
import time

import numpy as np
from PIL import Image
import torch

from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import robot_measurements

SYSTEM = """You control a RoboTwin dual-arm robot during a bounded recovery.
Use only the three current RGB images, measured robot joints/grippers and the supplied public monitor signal.
Output only one Python code block, with these calls in order:
inspect()
optionally at most two correct(...) calls
verify()
return_act()
clear_contact opens the left gripper and moves its measured end effector 0.03m backward and 0.025m up, keeping orientation.
canonicalize moves the measured right end effector 0.05m up to the robot's fixed front orientation, preserving the grip.
correct(arm="left" or "right", kind="pose", delta=(dx,dy,dz), quat=(w,x,y,z)) requests a measured-EEF-relative translation and a unit world quaternion. Translation norm must be <=0.35m. Omit quat to keep orientation.
correct(arm="left" or "right", kind="gripper", value=0 or 1) holds measured arms and requests a binary close/open.
Use no correction when ACT should continue directly. Do not import, read files, access simulator objects, change scores, loop or invent APIs.
All physical controls share the episode limit. These commands operate robot kinematics only; no hidden object or door poses are available."""


def parse_program(text):
    code=text.strip()
    if code.startswith("```python\n") and code.endswith("```"):code=code[10:-3].strip()
    assert len(code)<=2048,"Program too long"
    tree=ast.parse(code,mode="exec");calls=[]
    for statement in tree.body:
        assert isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call)
        call=statement.value
        assert isinstance(call.func,ast.Name) and not call.args and all(k.arg is not None for k in call.keywords)
        assert len({k.arg for k in call.keywords})==len(call.keywords)
        values={k.arg:ast.literal_eval(k.value) for k in call.keywords}
        if call.func.id=="correct":
            assert values.get("arm") in ("left","right")
            kind=values.get("kind")
            if kind in ("clear_contact","canonicalize"):
                assert set(values)=={"arm","kind"}
                assert (values["arm"],kind) in (("left","clear_contact"),("right","canonicalize"))
            elif kind=="gripper":
                assert set(values)=={"arm","kind","value"} and type(values["value"]) in (int,float) and values["value"] in (0,1)
            elif kind=="pose":
                assert set(values) in ({"arm","kind","delta"},{"arm","kind","delta","quat"})
                delta=np.asarray(values["delta"],dtype=float)
                assert delta.shape==(3,) and np.isfinite(delta).all() and np.linalg.norm(delta)<=.35
                if "quat" in values:
                    quat=np.asarray(values["quat"],dtype=float)
                    assert quat.shape==(4,) and np.isfinite(quat).all() and abs(np.linalg.norm(quat)-1)<1e-3
            else:raise ValueError("Unsupported public correction")
        else:
            assert call.func.id in ("inspect","verify","return_act") and not values
        calls.append({"name":call.func.id,"arguments":values})
    names=[c["name"] for c in calls]
    assert names[0]=="inspect" and names[-2:]==["verify","return_act"] and names[1:-2]==["correct"]*(len(names)-3) and 3<=len(names)<=5
    return code,calls


def messages(images,instruction,public,signal):
    allowed=("actual_joint_vector","commanded_joint_vector","actual_gripper_normalized","left_ee_pose","right_ee_pose")
    assert set(public)<=set(allowed)|{"actual_gripper_qpos"},"Reject extra non-public context"
    state={k:np.asarray(public[k]).round(4).tolist() for k in allowed}
    content=[{"type":"image","image":im if isinstance(im,Image.Image) else Image.fromarray(np.asarray(im,dtype=np.uint8))} for im in images]
    content.append({"type":"text","text":json.dumps({"task":instruction,"measured_robot":state,"public_monitor":signal},ensure_ascii=False)})
    return [{"role":"system","content":[{"type":"text","text":SYSTEM}]},{"role":"user","content":content}]


def public_robot_context(robot):
    return {**robot_measurements(robot),"left_ee_pose":np.asarray(robot.get_left_ee_pose()),
            "right_ee_pose":np.asarray(robot.get_right_ee_pose())}


class DualModePolicy:
    def __init__(self,checkpoint):
        # Simulation uses a separate environment; the physical DSL must not
        # import the StarVLA training/model dependencies.
        from rua_dualmode.server.model import load_model, ActionCodec
        from pathlib import Path
        self.framework,self.audit=load_model(checkpoint)
        self.vlm=self.framework.qwen_vl_interface
        self.codec=ActionCodec(Path(checkpoint).parent.parent)
        self.has_adapter=False

    def attach_adapter(self,path=None,rank=16,trainable=False):
        from peft import LoraConfig,PeftModel,get_peft_model
        assert not self.has_adapter
        self.framework.requires_grad_(False)
        if path is None:
            config=LoraConfig(r=rank,lora_alpha=rank*2,lora_dropout=0.,bias="none",task_type="CAUSAL_LM",
                target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)")
            self.vlm.model=get_peft_model(self.vlm.model,config)
        else:self.vlm.model=PeftModel.from_pretrained(self.vlm.model,path,is_trainable=trainable)
        self.has_adapter=True

    @torch.inference_mode()
    def act(self,images,instruction):
        gate=self.vlm.model.disable_adapter() if self.has_adapter else nullcontext()
        self.framework.eval()
        with gate:
            return self.framework.predict_action(examples=[{"image":images,"lang":instruction}])["normalized_actions"][0]

    @torch.inference_mode()
    def generate(self,images,instruction,public,signal,maximum_tokens=192,program_catalog=None):
        assert self.has_adapter
        self.vlm.model.eval()
        batch=self.vlm.processor.apply_chat_template(messages(images,instruction,public,signal),tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt").to(self.vlm.model.device)
        options={}
        if program_catalog is not None:
            assert len(program_catalog)>=2
            paths=[self.vlm.processor.tokenizer.encode("```python\n"+parse_program(code)[0]+"\n```<|im_end|>",
                    add_special_tokens=False) for code in program_catalog]
            prompt_tokens=batch.input_ids.shape[-1]
            def allowed_tokens(batch_id,input_ids):
                prefix=input_ids[prompt_tokens:].tolist()
                allowed={path[len(prefix)] for path in paths if len(path)>len(prefix) and path[:len(prefix)]==prefix}
                assert allowed,"Generated prefix left the frozen program catalog"
                return sorted(allowed)
            options["prefix_allowed_tokens_fn"]=allowed_tokens
            maximum_tokens=min(maximum_tokens,max(map(len,paths)))
        tick=time.perf_counter()
        result=self.vlm.model.generate(**batch,max_new_tokens=maximum_tokens,do_sample=False,**options)
        torch.cuda.synchronize()
        tokens=result[:,batch.input_ids.shape[-1]:]
        text=self.vlm.processor.batch_decode(tokens,skip_special_tokens=True)[0]
        return {"text":text,"generated_tokens":tokens.numel(),"generation_seconds":time.perf_counter()-tick,
                "decoder":"finite_program_catalog" if program_catalog is not None else "free_greedy",
                "program_choices":len(program_catalog) if program_catalog is not None else None}


def execute_program(env,text,maximum_controls=40,after_control=None):
    code,calls=parse_program(text)
    start=env.take_action_cnt;started=time.perf_counter();events=[]
    executor=NativeExecutor(env,after_control=after_control,maximum_controls=min(maximum_controls,env.step_lim-start))
    returned=False;terminated=False
    try:
        for call in calls:
            tick=time.perf_counter();name=call["name"];args=call["arguments"]
            event={"tool":name,"arguments":args,"counter_before":env.take_action_cnt}
            events.append(event)
            if name in ("inspect","verify"):
                env.get_obs()
                public=public_robot_context(env.robot)
                event["public_measurement"]={k:np.asarray(v).tolist() for k,v in public.items()}
                event["rgb_sha256"]={c:hashlib.sha256(env.now_obs["observation"][c]["rgb"].tobytes()).hexdigest() for c in ("head_camera","left_camera","right_camera")}
            elif name=="correct":
                if args["kind"]=="clear_contact":
                    assert env.task_name=="open_microwave"
                    executor.primitive(env.open_gripper("left"))
                    executor.primitive(env.move_by_displacement("left",y=-.03,z=.025))
                elif args["kind"]=="canonicalize":
                    assert env.task_name=="hanging_mug"
                    from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
                    executor.primitive(env.move_by_displacement("right",z=.05,quat=GRASP_DIRECTION_DIC["front"]))
                elif args["kind"]=="gripper":
                    primitive=env.open_gripper(args["arm"]) if args["value"]==1 else env.close_gripper(args["arm"])
                    executor.primitive(primitive)
                else:
                    dx,dy,dz=map(float,args["delta"])
                    executor.primitive(env.move_by_displacement(args["arm"],x=dx,y=dy,z=dz,quat=args.get("quat")))
            else:returned=True
            event.update(counter_after=env.take_action_cnt,wall_seconds=time.perf_counter()-tick)
    except TaskCompleted:
        terminated=True
        events[-1].update(counter_after=env.take_action_cnt,terminated_by_benchmark=True)
    except Exception as exc:
        events[-1].update(counter_after=env.take_action_cnt,error=repr(exc))
    return {"program":code,"events":events,"returned_act":returned,"terminated_by_benchmark":terminated,
        "native_controls":len(executor.actions),"initial_counter":start,"final_counter":env.take_action_cnt,
        "actions":np.asarray(executor.actions).reshape(-1,14),"planning_seconds":executor.planning_seconds,
        "control_seconds":executor.control_seconds,"wall_seconds":time.perf_counter()-started,
        "input_scope":"RGB, measured robot state and public monitor only; no task object truth"}
