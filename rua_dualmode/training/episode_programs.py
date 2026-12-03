"""Prepare matched teacher programs with native execution evidence and causal public context."""
from rua_dualmode.paths import CAPTAIN_ROOT, RUA_ROOT
import base64
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from rua_dualmode.libero.agent_harness import program_wire as program_wire
from rua_dualmode.libero.evaluation.serve_dual import public_chat

ROOT = RUA_ROOT
OFFICIAL = CAPTAIN_ROOT / 'harness/src'
sys.path.insert(0, str(OFFICIAL))
from captain_harness.react.chat_llm import cap_images, responses_to_chat_messages

TOOLS = [{'type': 'function', 'function': {'name': 'python'}}]


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


class EpisodePrograms:
    def __init__(self, root, encoding):
        self.encoding = encoding
        self.items = {}
        self.decisions = {}
        self.motion = {}
        self.files = {}
        for episode in json.loads((root/'manifest.json').read_text()):
            if not episode['strict_success'] or episode['split'] != 'training-only':
                raise ValueError('Expected a training-only strict success')
            key = Path(episode['source']).name
            source = root/key
            self.files[key] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in source.glob('*.jsonl')}
            items = {}
            image_urls = {}
            for entry in records(source/'public_items.jsonl'):
                item = entry['item']
                for field in ('content', 'output'):
                    parts = item.get(field)
                    if not isinstance(parts, list):
                        continue
                    for part in parts:
                        if part.get('type') != 'image':
                            continue
                        image = Path(part['image'])
                        digest = part['sha256']
                        if digest not in image_urls:
                            data = image.read_bytes()
                            assert hashlib.sha256(data).hexdigest() == digest
                            image_urls[digest] = 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')
                        part.clear()
                        part.update(type='input_image', image_url=image_urls[digest])
                items[entry['id']] = item
            self.items[key] = items
            self.decisions[key] = {r['request']: r for r in records(source/'decisions.jsonl')}
            self.motion[key] = {r['request'] for r in records(source/'program_to_native.jsonl')
                                if r['physical'] and r['executed']}

    def selected(self):
        selected = []
        for episode, motion in self.motion.items():
            decisions = self.decisions[episode]
            # Keep original decision boundaries. A program with three native moves remains one target.
            requests = sorted({1, max(decisions), *motion, *(r-1 for r in motion if r > 1)})
            selected.extend({'episode': episode, 'request': r, 'physical_program': r in motion, 'split': 'train'}
                            for r in requests)
        random.Random(42).shuffle(selected)
        return selected

    def encode(self, entry, processor):
        name, request = entry['episode'], entry['request']
        row = self.decisions[name][request]
        if len(row['target_programs']) != 1 or not row['target_reasoning']:
            raise ValueError((name, request, 'missing unique program/rationale'))
        target = row['target_programs'][0]
        if max(row['visible_item_ids']) >= target['result_item']:
            raise ValueError((name, request, 'future item in prefix'))
        items = [self.items[name][i] for i in row['visible_item_ids']]
        messages = responses_to_chat_messages(None, items, history_reasoning=True)
        cap_images(messages, 12)
        prefix = public_chat(messages, TOOLS, compact=True, program_encoding=self.encoding)
        features = processor.apply_chat_template(prefix, tokenize=True, return_tensors='pt',
                                                return_dict=True, add_generation_prompt=True)
        body = program_wire.program_from_message({
            'reasoning_content': '\n'.join(row['target_reasoning']), 'content': '',
            'tool_calls': [{'function': {'name': 'python', 'arguments': {'input': target['source']}}}]})
        compiled_teacher = compile(body, '<teacher program>', 'exec')
        del compiled_teacher
        wire = program_wire.serialize(body, self.encoding)
        opening = program_wire.opening(self.encoding)
        if program_wire.ending(self.encoding) in wire[len(opening):-len(program_wire.ending(self.encoding))]:
            raise ValueError((name, request, 'terminator in teacher payload'))
        tok = processor.tokenizer
        prefill_ids = tok.encode(opening, add_special_tokens=False, return_tensors='pt')
        labels = tok.encode(wire[len(opening):] + '<|im_end|>', add_special_tokens=False, return_tensors='pt')
        actual = tok.decode(torch.cat([prefill_ids, labels], dim=1)[0], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
        assert actual.endswith('<|im_end|>') and program_wire.deserialize(actual[:-len('<|im_end|>')], self.encoding) == body
        prefix_length = features.input_ids.shape[1] + prefill_ids.shape[1]
        features['input_ids'] = torch.cat([features.input_ids, prefill_ids, labels], dim=1)
        features['attention_mask'] = torch.ones_like(features.input_ids)
        return features, prefix_length, labels
