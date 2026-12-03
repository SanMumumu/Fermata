"""Capture the policy's initial physics state on the host, after all native calibration."""

import hashlib
from rua_dualmode.libero.evaluation.agent_record import ControlRecording
import json
import os
from pathlib import Path
import numpy as np
from captain_harness.server import env_server


def record_start(built, out):
    state=np.asarray(built.env.get_sim_state())
    np.save(out/'initial_physics.npy',state)
    controller=built.env.robots[0].controller
    control={}
    for key,value in vars(controller).items():
        if isinstance(value,np.ndarray):
            control[key]=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    report={'state_sha256':hashlib.sha256(state.tobytes()).hexdigest(),
            'controller_arrays':control,'sim_time':float(built.env.sim.data.time),
            'control_hz':built.env.env.control_freq,'instruction':built.task}
    (out/'initial_physics.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    fork=Path(os.environ['CAP_OFT_FORK']) if os.environ.get('CAP_OFT_FORK') else None
    if fork is not None or os.environ.get('CAP_NATIVE_START')=='1':
        from rua_dualmode.libero.evaluation.native_start import calibrate_before_native_reset
        calibrate_before_native_reset(fork)
    suffix=os.environ.get('CAP_FORK_RETURN_SPEC')
    if suffix:
        if fork is None:
            raise ValueError('A checked fork is required')
        from rua_dualmode.router.common_suffix import attach, install_agent_close
        install_agent_close()
    route=os.environ.get('CAP_MODE_CONFIG')
    if route:
        from rua_dualmode.libero.state_forking.dispatch import Dispatch, install_server
        install_server()
    original=env_server.build_libero_episode
    def capture(args,out,log):
        built=original(args,out,log)
        if fork is not None:
            meta=json.loads((fork/'fork.json').read_text())
            index=args.seed-1000 if meta.get('fresh_dir') else args.init_state_index
            if (args.suite,args.task_id,index,built.task)!=(meta['suite'],meta['task_id'],meta['init'],meta['instruction']):
                raise ValueError('Fork and CaPtain task do not match')
        record_start(built,out)
        recorder=ControlRecording(built.env,out)
        if suffix:
            attach(built,recorder,out,Path(suffix))
        if route:
            built.env._online_dispatch=Dispatch(built,recorder,out,Path(route))
        return built
    env_server.build_libero_episode=capture
    raise SystemExit(env_server.main())
