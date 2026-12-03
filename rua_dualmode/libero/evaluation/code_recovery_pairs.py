"""Audit source-to-tool execution, frozen model requests, and exact counterfactual matches."""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from rua_dualmode.libero.agent_harness.code_recovery.interpreter import ProgramSession
from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import _effects
from rua_dualmode.libero.agent_harness.code_recovery.validator import ProgramError
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.lite import write_json

MATCH=('state_hash','design_sha256','first_proposal_sha256','tick_budget','wall_budget_s')


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit_program(branch, library=None):
    branch=Path(branch)
    r=audit_arm(branch/'result.json')
    inv=json.loads((branch.parent/'invocation.json').read_text())
    events=records(branch/'option_events.jsonl')
    live=records(branch/'lite_calls.jsonl') if events else []
    attempts=records(branch/'code_attempts.jsonl')
    require(len(live)==len(events), 'Missing original Lite receipt')
    for item,e in zip(live,events):
        require(item['program']==e['program'] and item['before_tick']==e['tick'] and item['after_tick']==e['after_tick']
                and all(item[k]==v for k,v in e['receipt'].items()), 'Altered tool execution')
    model_calls={c['id']:c for c in r['policy_calls'] if c['mode']=='CODE' and c['ok']}
    source_ids=[]
    per_attempt=[]
    variant=inv.get('variant') or 'Program-Teacher'
    require((variant=='Program-Teacher' and r['arm']=='TA') or
            (variant!='Program-Teacher' and r['arm']=='A4' and
             (variant==r['policy'].get('adapter_variant') or
              variant=='Fixed-Library' and r['policy'].get('adapter_variant')=='Code-C3')),
            'Policy source or transport mismatch')
    cursor=0
    steps=0
    n_repairs=0
    static_repairs=0
    skill_effects={k["name"]:k["validated_effect"] for k in library.catalog()} if library else {}
    for index,a in enumerate(attempts):
        source=a['source']
        sha=hashlib.sha256(source.encode()).hexdigest()
        path=branch/a['source_file']
        require(sha==a['code_sha256']==file_sha256(path) and a['attempt']==index and
                a['revision_of']==(index-1 if index else None) and a['first_turn']==cursor and
                a['sample_kind']==('repair' if index else 'generation'), 'Attempt provenance mismatch')
        if a['request_id'] is not None:
            req=model_calls[a['request_id']]
            require(req.get('canonical_program',req['raw_program'])==source and
                    a['source_model']==r['policy']['adapter_sha256'], 'Function differs from frozen model output')
            source_ids.append(a['request_id'])
        else:
            require(variant in ('Program-Teacher','Fixed-Library'), 'Unattributed student program')
        if cursor:
            require(a['start_mono_s']>=events[cursor-1]['end_mono_s'], 'Repair precedes real feedback')
        if a['last_turn']>=cursor:
            require(a['end_mono_s']<=events[cursor]['start_mono_s'], 'Tool precedes generated source')
        try:
            session=ProgramSession(source,target=a['target'],skills=library)
        except ProgramError:
            require(not a['validation']['ok'] and a['last_turn']==cursor-1, 'Invalid program executed')
            per_attempt.append({'kind':a['sample_kind'],'valid':False,'physical_steps':0,'tools':0,
                                'source_sha256':sha,'ast_sha256':None,'measured_effects':[],'skills':[]})
            continue
        require(a['validation']['ok'] and a['last_turn']<len(events), 'Unverified or missing call')
        prev=None
        executed_skills=[]
        by_skill=defaultdict(list)
        for j in range(cursor,a['last_turn']+1):
            e=events[j]
            require(session.next_call(prev)==e['program'], 'Replay disagrees with issued tool')
            if session.current_skill is not None:
                executed_skills.append({'turn':j,'skill':session.current_skill})
                by_skill[session.current_skill].append(e)
            if r['arm']=='A4':
                require(e['request_id']==a['request_id'], 'Atomic tool has the wrong source request')
            prev=e['receipt']
            steps+=prev['steps']
        try:
            pending=session.next_call(prev)
        except ProgramError as exc:
            require(a.get('execution_error')==str(exc), 'Unrecorded DSL runtime error')
        else:
            if pending is not None:
                design=json.loads((branch/'design.json').read_text())
                require(index+1==len(attempts) and
                        (r['handoff']['done'] or r['option_deadline_error'] or
                         r['option_calls']==design['program_calls']),
                        'Program stopped without a budget, terminal state or source decision')
        if index and cursor<=a['last_turn']:
            previous=attempts[index-1]
            if previous['last_turn']>=previous['first_turn']:
                n_repairs+=1
            elif not previous['validation']['ok']:
                static_repairs+=1
        require(executed_skills==a['skill_calls'],'Recorded skill does not own these tool calls')
        span=events[cursor:a['last_turn']+1]
        ast_sha=hashlib.sha256(ast.dump(session.program.function,include_attributes=False).encode()).hexdigest()
        skills=[]
        for alias,owned in by_skill.items():
            effects=_effects(owned)
            if (r['handoff']['done'] and r['official_final_success'] and
                    owned[-1]['after_tick']==r['handoff']['tick'] and any(e['receipt']['executed'] for e in owned)):
                effects.add('complete_task')
            skills.append(dict(alias=alias,expected=skill_effects[alias],observed=sorted(effects),
                               meets_postcondition=skill_effects[alias] in effects))
        per_attempt.append(dict(kind=a['sample_kind'],valid=True,code_sha256=a['code_sha256'],
            source_sha256=sha,ast_sha256=ast_sha,measured_effects=sorted(_effects(span)),skills=skills,
            physical_steps=sum(t['receipt']['steps'] for t in span),tools=len(span),
            verification=[t['receipt'] for t in span if t['receipt']['call']=='verify']))
        cursor=a['last_turn']+1
    require(set(model_calls)==set(source_ids) and len(source_ids)==len(set(source_ids)),
            'Missing or duplicated model request')
    if cursor!=len(events):
        require(cursor==len(events)-1 and events[-1]['program']=="return_act('program ended')" and
                not events[-1]['receipt']['steps'], 'Undeclared physical action')
        key=branch/'transport_handoff.json'
        if r['arm']=='TA':
            handoff=records(branch/'session_teacher.jsonl')[-1]
            key=Path(handoff['request']).parent/'transport_handoff.json'
        require(json.loads(key.read_text())=={'turn':cursor,'program':events[-1]['program']},'Unmarked host handoff')
    require(steps==r['option_ticks'],'Unattributed physical steps')
    for preceding,current in zip(per_attempt,per_attempt[1:]):
        current['source_changed']=current['source_sha256']!=preceding['source_sha256']
        current['ast_changed']=(current['ast_sha256']!=preceding['ast_sha256']
                                if current['valid'] and preceding['valid'] else None)
        current['new_measured_effects']=sorted(set(current['measured_effects'])-set(preceding['measured_effects']))
    code_requests=[c for c in r['policy_calls'] if c['mode']=='CODE']
    return r,dict(variant=variant, attempts=len(attempts), attempt_metrics=per_attempt,
                  tool_successes=sum(e['receipt']['ok'] for e in events),
                  source_tool_calls=cursor, source_tool_successes=sum(e['receipt']['ok'] for e in events[:cursor]),
                  host_handoffs=len(events)-cursor,
                  model_requests=len(code_requests), model_failed_requests=sum(not c['ok'] for c in code_requests),
                  model_rpc_s=sum(c['rpc_s'] for c in code_requests),
                  model_inference_s=sum(c.get('inference_s',0) for c in code_requests),
                  requested_handoffs=1, physical_mode_switches=int(steps>0)*(1+int(r['suffix_ticks']>0)),
                  actual_return_to_native=bool(r['suffix_ticks']), valid=sum(a['validation']['ok'] for a in attempts),
                  feedback_repairs=n_repairs, static_repairs=static_repairs, model_tokens=sum(c['tokens'] for c in model_calls.values()),
                  generation_wall_s=sum(a['end_mono_s']-a['start_mono_s'] for a in attempts),
                  tool_calls=len(events), physical_steps=steps, official_success=r['success'],
                  option_wall_s=r['option_wall_s'], suffix_ticks=r['suffix_ticks'], total_wall_s=r['wall_s'],
                  restore_wall_s=r['restore_wall_s'],fork_including_restore_s=r['end_to_end_s'],
                  skill_calls=[x for a in attempts for x in a['skill_calls']])


def compare(branch, controls, library=None):
    candidate, evidence=audit_program(branch,library)
    invocation=json.loads((Path(branch).parent/'invocation.json').read_text())
    stack=invocation.get('source_sha256',{}) | invocation.get('physical_sources',{})
    from rua_dualmode.libero.evaluation.causal_physical_recovery import LITE_COMMON, MODE_FILES
    physical_files=(*LITE_COMMON,*MODE_FILES['physical_fusion'])
    by_arm={}
    for p in controls:
        item=audit_arm(Path(p))
        arm=item['arm']
        require(arm in {'A0','A1','A2','A3','A4'} and arm not in by_arm,'Ambiguous cheap arm')
        require(all(item[k]==candidate[k] for k in MATCH),'Different snapshot, proposal or budgets')
        if arm in {'A3','A4'}:
            inv=json.loads((Path(p).parents[1]/'invocation.json').read_text())
            require(inv['perception_mode']=='physical_fusion','Unequal physical tool stack')
            actual=inv['source_sha256'] | inv.get('physical_sources',{})
            require(all(k in stack and actual.get(k)==stack[k] for k in physical_files),
                    'Different physical harness implementations')
            if arm=='A3':
                require((item['teacher'] or {}).get('variant')=='physical_t1','Wrong fixed geometry policy')
            if arm=='A4':
                require(item['policy'].get('adapter_variant')=='S5','Expected pretrained single-step S5')
        by_arm[arm]=item
    complete=set(by_arm)=={'A0','A1','A2','A3','A4'}
    return dict(instance=candidate['instance'],original_task=candidate['original_task'],split=candidate['split'],
                source=str(Path(branch).resolve()),state_hash=candidate['state_hash'], evidence=evidence,
                controls={k:{'success':r['success'],'option_ticks':r['option_ticks'],'wall_s':r['wall_s'],
                             'tool_calls':r['option_calls'],'option_wall_s':r['option_wall_s'],
                             'restore_wall_s':r['restore_wall_s'],'fork_including_restore_s':r['end_to_end_s'],
                             'output_tokens':sum(q.get('tokens',0) for q in r['policy_calls'] if q['mode']!='ACT'),
                             'policy_inference_s':sum(q.get('inference_s',0) for q in r['policy_calls'])}
                          for k,r in by_arm.items()},
                complete=complete,delta_vs_native=int(candidate['success'])-int(by_arm['A0']['success']) if 'A0' in by_arm else None,
                exclusive_terminal_candidate=(bool(candidate['success'] and candidate['option_ticks'] and
                        candidate['suffix_ticks'] and not any(r['success'] for r in by_arm.values()))
                        if complete and evidence['variant'] not in {'Program-Teacher','Fixed-Library'} else None))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--branch',type=Path,required=True)
    p.add_argument('--controls',type=Path,nargs='*',default=[])
    p.add_argument('--library',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    skills=None
    if a.library:
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        skills=FrozenSkillLibrary.load(a.library)
    write_json(a.out,compare(a.branch,a.controls,skills))


if __name__=='__main__':
    main()
