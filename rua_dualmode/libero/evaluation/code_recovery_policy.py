"""Drive one versioned recovery program from public observations and completed Lite calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from rua_dualmode.libero.agent_harness.code_recovery.runtime import ProgramSession
from rua_dualmode.libero.agent_harness.code_recovery.validator import ProgramError
from rua_dualmode.libero.agent_harness.physical_teacher import task_targets
from rua_dualmode.libero.recovery import code_teacher as code_teacher


class ProgramDecisions:
    """One instance per fork. Its only inputs are also available at deployment."""

    def __init__(self, directory, variant, *, policy=None, skills=None, fixed_source=None, teacher_model=code_teacher.SOURCE_MODEL):
        self.directory = Path(directory)
        self.variant = variant
        self.policy = policy
        self.teacher_model = teacher_model
        self.skills = skills
        self.fixed_source = fixed_source
        self.attempts = []
        self.session = None
        self.issued = []

    def _save(self):
        path = self.directory / 'code_attempts.jsonl'
        tmp = path.with_suffix('.new')
        with tmp.open('w') as stream:
            for item in self.attempts:
                stream.write(json.dumps(item, allow_nan=False) + '\n')
        tmp.replace(path)

    def _generate(self, obs, actions, turns):
        previous = [r['source'] for r in self.attempts]
        target = task_targets(obs.instruction)[0][0]
        if self.variant == 'Program-Teacher':
            if previous:
                first = self.attempts[-1]['first_turn']
                result = code_teacher.revise_program(obs.instruction, previous[-1], turns[first:], source_model=self.teacher_model)
            else:
                result = code_teacher.generate_program(obs.instruction, obs.proprio, actions, source_model=self.teacher_model)
            return result, self.teacher_model, None
        if self.variant == 'Fixed-Library':
            return (self.fixed_source(obs.instruction), target), 'fixed_library_rule', None
        source = self.policy.code(obs, actions, turns, previous)
        return (source, target), self.policy.identity['adapter_sha256'], self.policy.calls[-1]['id']

    def next_call(self, obs, actions, turns):
        if len(turns) != len(self.issued):
            raise ValueError('Unmatched sequence of completed Lite calls')
        if turns and turns[-1]['program'] != self.issued[-1]:
            raise ValueError('Received a different tool decision')
        if self.session is not None:
            try:
                call = self.session.next_call(turns[-1]['receipt'])
            except ProgramError as exc:
                self.attempts[-1]['execution_error'] = str(exc)
                call = None
            if call is not None:
                return self._emit(call)
            self.session = None
            self._save()
        may_revise = self.variant in {'Code-C2','Code-C3','Program-Teacher'}
        limit = 2 if may_revise else 1
        while len(self.attempts) < limit:
            call = self._start(obs, actions, turns)
            if call is not None:
                return self._emit(call)
            if self.variant not in {'Code-C2', 'Code-C3'}:
                break
        return None

    def _start(self, obs, actions, turns):
        i = len(self.attempts)
        start = time.monotonic()
        pair, model, request = self._generate(obs, actions, turns)
        end = time.monotonic()
        if pair is None:
            return None
        source, target = pair
        digest = hashlib.sha256(source.encode()).hexdigest()
        folder = self.directory / 'code_sources'
        folder.mkdir(exist_ok=True)
        path = folder / f'{i:03d}-{digest}.py'
        with path.open('x') as file:
            file.write(source)
        row = dict(attempt=i, sample_kind='repair' if i else 'generation',
                   revision_of=i-1 if i else None, source=source, source_file=str(path.relative_to(self.directory)),
                   source_model=model, code_sha256=digest, target=target, request_id=request,
                   first_turn=len(turns), last_turn=len(turns)-1, validation={'ok':False},
                   start_mono_s=start, end_mono_s=end, skill_calls=[])
        self.attempts.append(row)
        try:
            self.session = ProgramSession(source, target=target, skills=self.skills)
            row['validation'] = {'ok':True}
            call = self.session.next_call()
        except ProgramError as exc:
            row['validation' if not row['validation']['ok'] else 'execution_error'] = (
                {'ok':False, 'error':str(exc)} if not row['validation']['ok'] else str(exc))
            self.session = None
            call = None
        self._save()
        return call

    def _emit(self, call):
        row = self.attempts[-1]
        row['last_turn'] = len(self.issued)
        skill = getattr(self.session, 'current_skill', None)
        if skill is not None:
            row['skill_calls'].append({'turn':len(self.issued), 'skill':skill})
        self.issued.append(call)
        self._save()
        return call
