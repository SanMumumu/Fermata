"""One StarVLA framework instance for native action chunks and generation."""
from rua_dualmode.paths import CHECKPOINT_DIR, RUA_ROOT
import json
from rua_dualmode.server.native_forward import native_forward
from pathlib import Path
from threading import RLock

import numpy as np
from PIL import Image
import torch

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from vla_eval.model_servers.starvla_local import libero_examples

ROOT = RUA_ROOT
MODELS = {'PI': ('Qwen3-VL-PI-LIBERO-4in1', 'Qwen3-VL-4B-Instruct', 100000),
          'OFT': ('Qwen3-VL-OFT-LIBERO-4in1', 'Qwen3-VL-4B-Instruct', 50000),
          'GR00T': ('Qwen2.5-VL-GR00T-LIBERO-4in1', 'Qwen2.5-VL-3B-Instruct', 30000)}


def multimodal_messages(messages):
    return [{**msg, 'content':[{'type':'text','text':msg['content']}]}
            if isinstance(msg['content'],str) else msg for msg in messages]


def program_backbone(name):
    from rua_dualmode.libero.benchmark.libero_plus.config import require_legacy
    require_legacy()
    if name != 'Qwen':
        return StarVLAPolicy(name)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    root = CHECKPOINT_DIR / 'Qwen3-VL-4B-Instruct'
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        root, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    return QwenControl(model, AutoProcessor.from_pretrained(root))


class QwenControl:
    def __init__(self, model, processor):
        from types import SimpleNamespace
        self.vlm = SimpleNamespace(model=model, processor=processor)
        self.framework = model
        self.mode_lock = RLock()
        self.has_adapter = False

    def attach_agent_adapter(self, **kwargs):
        StarVLAPolicy.attach_agent_adapter(self, **kwargs)


class StarVLAPolicy:
    def __init__(self, name, *, plus_permit=None):
        from rua_dualmode.libero.benchmark.libero_plus.config import require_legacy, require_permit
        if plus_permit is None:
            require_legacy()
        elif name == "OFT":
            require_permit(plus_permit, "policy")
        else:
            raise PermissionError("Plus policy permits select the shared OFT release only")
        release, backbone, step = MODELS[name]
        checkpoint = CHECKPOINT_DIR/release/'checkpoints'/f'steps_{step}_pytorch_model.pt'
        overrides = [f'framework.qwenvl.base_vlm={CHECKPOINT_DIR / backbone}']
        if name == 'PI':
            overrides.append('framework.action_model.diffusion_model_cfg.use_canonical_forward=false')
        self.native = PolicyServerWrapper(str(checkpoint), use_bf16=True, config_overrides=overrides)
        self.framework = self.native._framework
        self.vlm = self.framework.qwen_vl_interface
        self.name = name
        self.mode_lock = RLock()
        self.has_adapter = False
        if name == 'PI':
            assert self.framework.action_model.model.config.use_canonical_forward is False

    @torch.inference_mode()
    def action_batch(self, observations):
        return native_forward(self, observations, libero_examples)

    def attach_agent_adapter(self, path=None, rank=16, trainable=False):
        from peft import LoraConfig, PeftModel, get_peft_model
        with self.mode_lock:
            if self.has_adapter:
                raise ValueError('An agent adapter is already active')
            self.framework.requires_grad_(False)
            if path is None:
                config=LoraConfig(r=rank,lora_alpha=rank*2,lora_dropout=0.0,bias='none',
                    target_modules=r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)',
                    task_type='CAUSAL_LM')
                self.vlm.model=get_peft_model(self.vlm.model,config)
            else:
                self.vlm.model=PeftModel.from_pretrained(self.vlm.model,path,is_trainable=trainable)
            self.has_adapter=True

    def act(self, observation, instruction, history=()):
        return self.action_batch([{**observation, 'task_description':instruction}])[0]

    @torch.inference_mode()
    def generate(self, messages, max_new_tokens=256):
        processor = self.vlm.processor
        features = processor.apply_chat_template(multimodal_messages(messages), tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors='pt').to(self.vlm.model.device)
        with self.mode_lock:
            result = self.vlm.model.generate(**features, max_new_tokens=max_new_tokens, do_sample=False)
        tokens = result[:, features.input_ids.shape[-1]:]
        return processor.batch_decode(tokens, skip_special_tokens=True)[0], tokens.numel()

    def agent(self, observation, instruction, tool_schema, execution_history=(), max_new_tokens=256):
        schema=tool_schema if isinstance(tool_schema,str) else json.dumps(tool_schema,ensure_ascii=False)
        content=[]
        for value in observation['images'].values():
            image=value if isinstance(value,Image.Image) else Image.fromarray(np.asarray(value,dtype=np.uint8))
            content.append({'type':'image','image':image.convert('RGB')})
        public_state=observation.get('proprio',observation.get('robot_state',observation.get('state')))
        if public_state is not None:
            if isinstance(public_state,np.ndarray):public_state=public_state.tolist()
            content.append({'type':'text','text':'Measured robot state: '+json.dumps(public_state,ensure_ascii=False)})
        content.append({'type':'text','text':instruction})
        messages=[{'role':'system','content':schema},*execution_history,{'role':'user','content':content}]
        return self.generate(messages, max_new_tokens)

    def architecture(self):
        model = self.vlm.model
        text = model.model.language_model
        head = getattr(self.framework, 'action_model', None)
        dit = getattr(head, 'model', None)
        return dict(framework=type(self.framework).__name__, vlm=type(model).__name__,
                    language_layers=len(text.layers), vision_blocks=len(model.model.visual.blocks),
                    embedding_shape=list(model.get_input_embeddings().weight.shape),
                    output_head_shape=list(model.get_output_embeddings().weight.shape),
                    tied_embeddings=model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr(),
                    action_expert=type(head).__name__, action_blocks=len(getattr(dit, 'transformer_blocks', [])),
                    latent_width=getattr(dit,'inner_dim',None), flow_steps=getattr(head,'num_inference_timesteps',None),
                    canonical_forward=getattr(getattr(dit,'config',None),'use_canonical_forward',None),
                    heads=getattr(getattr(dit,'config',None),'num_attention_heads',None),
                    parameters=sum(p.numel() for p in self.framework.parameters()), **self.native.metadata)
