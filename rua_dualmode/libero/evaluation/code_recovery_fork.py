"""Run a frozen Code-Recovery LoRA and its native OFT suffix on one strictly restored fork."""
from rua_dualmode.paths import LIBERO_PKG
import argparse
from pathlib import Path
import json
import os

from rua_dualmode.libero.agent_harness.lite_wire import record_decision
from rua_dualmode.libero.benchmark.libero_plus.config import CHECKOUT, ROOT, require_permit, require_prefix, revision, verify_checkout
from rua_dualmode.libero.benchmark.libero_plus.preflight import check_environment
from rua_dualmode.libero.benchmark.libero_plus.rpc import Transport
from rua_dualmode.libero.benchmark.libero_plus.task_registry import Registry
from rua_dualmode.libero.evaluation.code_recovery_policy import ProgramDecisions
from rua_dualmode.libero.evaluation.fork_libero_plus import fork_video
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.lite import evaluate_arm, write_json


def arm_contract(variant, identity, library_path=None, fixed_rules_path=None):
    """Deployment identity shared by the blind freeze, enrollment and real fork executor."""
    provenance={'code_revision':revision(ROOT),'variant':variant,'policy':identity,
                'library_sha256':file_sha256(library_path) if library_path else None,
                'fixed_rules_sha256':file_sha256(fixed_rules_path) if fixed_rules_path else None,
                'perception_mode':'physical_fusion','source_sha256':{
                    str(f.relative_to(ROOT)):file_sha256(f) for f in [
                        *sorted((LIBERO_PKG / 'agent_harness/code_recovery').glob('*.py')),
                        LIBERO_PKG / 'evaluation/code_recovery_fork.py',LIBERO_PKG / 'evaluation/code_recovery_policy.py',
                        LIBERO_PKG / 'state_forking/lite.py',LIBERO_PKG / 'agent_harness/lite_recovery.py',
                        LIBERO_PKG / 'agent_harness/physical_bundle.py',LIBERO_PKG / 'agent_harness/physical_progress.py',
                        LIBERO_PKG / 'agent_harness/physical_control.py']}}
    from rua_dualmode.libero.evaluation.causal_physical_recovery import lock_contract
    stack, _ = lock_contract(ROOT, 'physical_fusion')
    provenance['source_sha256'].update(stack['harness'])
    provenance['source_sha256'].update({
        rel: file_sha256(ROOT/rel) for rel in ('evaluation/serve_code_recovery.py',
            'training/code_recovery_contract.py','agent_harness/physical_teacher.py',
            'agent_harness/lite_units.py','dual_mode/policy.py','evaluation/code_fixed_library.py',
            'evaluation/code_skill_teacher.py')})
    return provenance


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--permit',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--rpc-url',required=True)
    p.add_argument('--fork',type=Path,required=True)
    p.add_argument('--arm',choices=('A0','A4'),default='A4')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--library',type=Path)
    p.add_argument('--fixed-rules',type=Path)
    p.add_argument('--option-steps',type=int,choices=(32,64,128),default=128)
    p.add_argument('--program-calls',type=int,default=16)
    p.add_argument('--suffix-steps',type=int,default=16)
    p.add_argument('--freeze',type=Path,help='Immutable pre-test checkpoint, library, rules and enrollment record')
    args=p.parse_args(argv)
    for scope in ('fork','policy','perception'):
        require_permit(args.permit,scope)
    require_prefix('sim')
    check_environment()
    verify_checkout(CHECKOUT)
    os.environ['PLUS_EXACT_GLASS']='1'
    from rua_dualmode.libero.agent_harness.physical_bundle import PhysicalFusionRecovery
    from rua_dualmode.libero.agent_harness.physical_native_prefix import attach_native_sensors
    from rua_dualmode.libero.benchmark.libero_plus.reset_adapter import PlusWorld
    from rua_dualmode.libero.evaluation.serve_code_recovery import CodeClient, code_identity

    meta=json.loads((args.fork/'fork.json').read_text())
    ctx=meta['context']['spec']
    spec,=Registry(CHECKOUT).select([f"{ctx['suite']}/{ctx['instance_id']}"])
    skills=None
    choose=None
    feedback_rule=None
    if args.library:
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        skills=FrozenSkillLibrary.load(args.library)
    identity=code_identity(args.checkpoint,skills)
    variant=identity['adapter_variant']
    if args.fixed_rules:
        from rua_dualmode.training.code_recovery_contract import select_fixed_skill
        rules=json.loads(args.fixed_rules.read_text())
        if skills is None or variant!='Code-C3':
            raise ValueError('Fixed selector comparison requires the same C3 service and frozen library')
        from rua_dualmode.libero.evaluation.code_fixed_library import validate_rules
        validate_rules(rules,skills)
        variant='Fixed-Library'
        if isinstance(rules,dict):
            feedback_rule=rules
        else:
            def choose(instruction):
                return select_fixed_skill(instruction,rules,skills)
    if (skills is not None) != (variant in {'Code-C3','Fixed-Library'}):
        raise ValueError('Frozen validated skills are required only for library arms')
    provenance=arm_contract(variant,identity,args.library,args.fixed_rules)
    if meta['context']['split']=='test':
        if args.freeze is None:
            raise ValueError('An independent test requires the precommitted frozen protocol')
        from rua_dualmode.libero.evaluation.code_recovery_holdout import authorize
        authorize(args.freeze, variant, provenance, args.fork)
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/'invocation.json',provenance)
    branch=args.out/args.arm
    client=CodeClient(identity, Transport(args.rpc_url))
    driver=ProgramDecisions(branch,variant,policy=client,skills=skills,fixed_source=choose)

    class Routed:
        recovery_request = {}

        def __getattr__(self,name):
            return getattr(client,name)

        @property
        def deadline(self):
            return client.deadline

        @deadline.setter
        def deadline(self,value):
            client.deadline=value

        def lite(self,obs,history,turns):
            call=driver.next_call(obs,history,turns)
            self.recovery_request = {}
            if call is not None and driver.attempts[-1]['request_id'] is not None:
                req=client.calls[-1]
                if req['mode']!='CODE' or req['id']!=driver.attempts[-1]['request_id']:
                    raise ValueError('Physical tool is not owned by the active Code request')
                self.recovery_request=req
            if call is None:
                call="return_act('program ended')"
                write_json(branch/'transport_handoff.json',{'turn':len(turns),'program':call})
            return call

    def factory(s,directory):
        w=PlusWorld.open(s,CHECKOUT,directory,args.permit,scope='fork')
        try:
            return attach_native_sensors(w,args.fork,directory,args.permit) if args.arm=='A4' else w
        except BaseException:
            w.close()
            raise

    def make_lite(world,directory,protocol):
        nonlocal driver
        if feedback_rule is not None:
            from rua_dualmode.libero.evaluation.code_fixed_library import FixedFeedbackPolicy
            driver=FixedFeedbackPolicy(directory,skills,feedback_rule)
        return PhysicalFusionRecovery(world,directory,args.permit,scope='fork',
            control_steps=protocol['option_steps'],program_calls=protocol['program_calls'],
            suffix_steps=protocol['suffix_steps'])
    evaluate_arm(args.fork,branch,spec,args.arm,Routed(),factory,option_steps=args.option_steps,
                 program_calls=args.program_calls,suffix_steps=args.suffix_steps,record_world=fork_video,
                 make_lite=make_lite,record_decision=record_decision)


if __name__=='__main__':
    main()
