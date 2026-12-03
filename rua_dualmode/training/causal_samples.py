"""Build only the prefix visible at decision time. Keep the real receipt as a separate annotation."""
import hashlib
import json
from pathlib import Path
import sqlite3

import torch
from PIL import Image
from rua_dualmode.libero.agent_harness.contract import compact_system, xml_target, xml_action


def target_text(message):
    parts=[]
    reason=message.get('reasoning_content')
    if reason:
        parts.append('<think>\n'+reason+'\n</think>')
    visible=message.get('content')
    if isinstance(visible,str) and visible.strip():
        parts.append(visible)
    for call in message.get('tool_calls',[]):
        code=call['function']['arguments']['input']
        parts.append('```python\n'+code+'\n```')
    return '\n'.join(parts)


class CausalSamples:
    def __init__(self, index, compact=False):
        self.compact=compact
        self.index=sqlite3.connect(Path(index)/'views.sqlite')
        self.index.row_factory=sqlite3.Row
        self.path=Path(json.loads((Path(index)/'manifest.json').read_text())['source'])
        self.source=self.path.open('rb')

    def read(self,offset):
        self.source.seek(offset)
        return self.source.readline()

    def public_message(self,message):
        role=message['role']
        if self.compact and role=='system':
            return {'role':'system','content':[{'type':'text','text':compact_system(message['content'])}]}
        if role=='assistant':
            content=[{'type':'text','text':xml_target(message) if self.compact else target_text(message)}]
        else:
            raw=message['content']
            raw=[{'type':'text','text':raw}] if isinstance(raw,str) else raw
            content=[]
            for part in raw:
                if part['type']=='image':
                    with Image.open(self.path.parent.parent/part['image']) as image:
                        content.append({'type':'image','image':image.convert('RGB').resize((224,224))})
                elif part['type']=='text':
                    content.append({'type':'text','text':part['text']})
                else:
                    raise ValueError(f"Unhandled public content {part['type']}")
        if role=='tool':
            role='user'
            content=[{'type':'text','text':'Python execution result:\n'},*content]
        return {'role':role,'content':content}

    def encode(self,entry,processor):
        raw=self.read(entry['offset'])
        assert hashlib.sha256(raw).hexdigest()==entry['line_hash']
        row=json.loads(raw)
        index=entry['message_index']
        current=row['messages'][index]
        assert current['tool_calls'][0]['id']==entry['call_id']
        receipt=json.loads(self.read(entry['receipt_offset']))['messages'][entry['receipt_index']]
        assert receipt['role']=='tool' and receipt['tool_call_id']==entry['call_id']
        messages=[self.public_message(m) for m in row['messages'][:index]]
        batch=processor.apply_chat_template(messages,tokenize=True,return_tensors='pt',return_dict=True,
                                            add_generation_prompt=True)
        tok=processor.tokenizer
        prefix_len=batch.input_ids.shape[1]
        target=xml_target(current) if self.compact else target_text(current)
        labels=tok.encode(target+'<|im_end|>',add_special_tokens=False,return_tensors='pt')
        decoded=tok.decode(labels[0],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert current['reasoning_content'] in decoded
        code=current['tool_calls'][0]['function']['arguments']['input']
        if self.compact:
            assert xml_action(decoded)[1]==code
        else:
            assert code in decoded
        batch['input_ids']=torch.cat([batch.input_ids,labels],dim=1)
        batch['attention_mask']=torch.ones_like(batch.input_ids)
        return batch,prefix_len,labels

    def select(self,split,count,seed):
        import random
        rows=list(self.index.execute('select * from paired where split=? order by episode,call_id',(split,)))
        random.Random(seed).shuffle(rows)
        seen=set()
        selected=[]
        for row in rows:
            if row['episode'] not in seen:
                seen.add(row['episode'])
                selected.append(dict(row))
                if len(selected)==count:break
        return selected
