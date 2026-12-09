"""Release-file identity checks and the historical PI tensor audit."""

import hashlib
import json
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audit_pi():
    import torch
    from safetensors import safe_open

    root=Path('models')
    p=next(root.glob('*PI*/checkpoints/*.pt'))
    state=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
    embed=state['qwen_vl_interface.model.model.language_model.embed_tokens.weight']
    head=state['qwen_vl_interface.model.lm_head.weight']
    rows=torch.linspace(0,embed.shape[0]-1,4096).long()
    qwen=root/'Qwen3-VL-4B-Instruct'
    mapping=json.loads((qwen/'model.safetensors.index.json').read_text())['weight_map']
    key='model.language_model.embed_tokens.weight'
    with safe_open(qwen/mapping[key],framework='pt',device='cpu') as f:
        base=f.get_tensor(key)[rows].float()
    sample=embed[rows].float()
    wm={'checkpoint_tensor_count':len(state),'embedding_dtype':str(embed.dtype),'shape':list(embed.shape),
        'tied_in_serialized_storage':embed.data_ptr()==head.data_ptr(),'head_exactly_equals_embed':torch.equal(head,embed),
        'sampled_vocab_rows':len(rows),'relative_embedding_drift':float((sample-base).norm()/base.norm()),
        'sampled_median_row_cosine':float(torch.nn.functional.cosine_similarity(sample,base).median())}
    Path('runs/pi_embedding_audit.json').write_text(json.dumps(wm,indent=2)+'\n')
    print(wm)


if __name__ == "__main__":
    audit_pi()
