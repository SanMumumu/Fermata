"""Serve deterministic programs through the already leased lane's public teacher mailbox."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, require_permit
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import Observation
from rua_dualmode.libero.evaluation.code_recovery_policy import ProgramDecisions
from rua_dualmode.libero.recovery import code_teacher as code_teacher


def reply(driver, folder):
    data = json.loads((folder/'request.json').read_text())
    key = data.pop('id')
    if fingerprint(data) != key:
        raise ValueError('Public request digest mismatch')
    images = []
    for name in ('front.png', 'wrist.png'):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != data['images_sha256'][name]:
            raise ValueError('Public image digest mismatch')
        with Image.open(path) as image:
            images.append(np.asarray(image.convert('RGB'))[:, ::-1].copy())
    obs = Observation(*images, np.array(data['proprio']), data['task'])
    call = driver.next_call(obs, data['executed_actions'], data['turns'])
    # The session-teacher transport requires one literal per request. Mark
    # transport handoffs separately from calls emitted by program source.
    if call is None:
        call = "return_act('program ended')"
        with (folder/'transport_handoff.json').open('x') as f:
            json.dump({'turn':len(data['turns']), 'program':call}, f)
    tmp = folder / 'decision.tmp'
    with tmp.open('x') as f:
        json.dump({'id':key, 'program':call}, f)
    tmp.rename(folder/'decision.json')


def serve_job(spool, out, permit, job_file, skill_teacher=None, source_model=code_teacher.SOURCE_MODEL, guard_repair=None):
    if skill_teacher:
        from rua_dualmode.libero.evaluation.code_skill_teacher import SkillTeacher
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        rule = skill_teacher["rule"]
        library = FrozenSkillLibrary.load(skill_teacher["library"], expected_digest=rule["library_digest"])
    if guard_repair:
        from rua_dualmode.libero.recovery.code_guard_teacher import GuardRepairTeacher, FAMILY
        registered = Path(guard_repair["file"])
        if skill_teacher or source_model!=FAMILY or hashlib.sha256(registered.read_bytes()).hexdigest()!=guard_repair["sha256"]:
            raise ValueError("Guard repair enrollment mismatch")
        guards = json.loads(registered.read_text())
    drivers = {}
    finished = [job_file.with_suffix(ext) for ext in ('.done','.failed','.returned')]
    while not any(f.is_file() for f in finished):
        require_permit(permit, 'fork')
        if not job_file.is_file() and not job_file.with_suffix('.active').is_file():
            # Coordinator atomically transitions .job -> .active -> .done.
            if any(f.is_file() for f in finished):
                break
            raise FileNotFoundError(job_file)
        for request in sorted(spool.glob('*/*/request.json')):
            folder = request.parent
            if (folder/'decision.json').is_file():
                continue
            room = folder.parent
            if room not in drivers:
                if guard_repair:
                    drivers[room] = GuardRepairTeacher(room, guards)
                elif skill_teacher:
                    drivers[room] = SkillTeacher(room,library,rule)
                else:
                    drivers[room] = ProgramDecisions(room,'Program-Teacher',teacher_model=source_model)
            reply(drivers[room], folder)
        time.sleep(.2)
    for branch in out.glob('*/TA'):
        path = branch/'session_teacher.jsonl'
        if not path.exists():
            continue
        calls = [json.loads(s) for s in path.read_text().splitlines()]
        rooms = {Path(c['request']).parents[1] for c in calls}
        if len(rooms) != 1 or not next(iter(rooms)).resolve().is_relative_to(spool.resolve()):
            raise ValueError('Ambiguous session history')
        room, = rooms
        files = ['code_attempts.jsonl','code_sources']
        if skill_teacher:
            files += ['skill_teacher_rule.json','skill_teacher_choices.jsonl']
        if guard_repair:
            files.append("guard_replay.json")
        for name in files:
            dest = branch/name
            dest.symlink_to((room/name).resolve(strict=True), target_is_directory=(name=='code_sources'))
    if any(path.exists() for path in finished[1:]):
        raise RuntimeError('One or more enrolled forks was interrupted')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--permit',type=Path,required=True)
    args=p.parse_args()
    specs=json.loads(args.manifest.read_text())
    with ThreadPoolExecutor(len(specs)) as pool:
        jobs=[pool.submit(serve_job,Path(s['spool']),Path(s['out']),args.permit,Path(s['job']),s.get('skill_teacher'),
                          s.get('source_model',code_teacher.SOURCE_MODEL),s.get('guard_repair')) for s in specs]
        for job in jobs:
            job.result()


if __name__=='__main__':
    main()
