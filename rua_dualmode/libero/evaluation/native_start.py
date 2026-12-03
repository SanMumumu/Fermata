"""Run native CaPtain force calibration, then reset to the ten-step StarVLA comparison start."""
from dataclasses import replace
import numpy as np
from captain_harness.adapters.capx import environment
from captain_harness.adapters.libero.backend import LiberoActionBackend


def calibrate_before_native_reset(fork=None):
    adapter=environment.CapXLiberoEnvironmentAdapter
    original_reset=adapter.reset
    original_position=environment.reset_to_seeded_init_state
    calibrate=LiberoActionBackend.calibrate_contact_residual

    def reset_once(self,seed):
        measured=[]
        def measure(backend):
            result=calibrate(backend)
            measured.append(result)
            return result
        def position(env,states,**kwargs):
            reset=original_position(env,states,settling_steps=0,**kwargs)
            if fork is not None:
                from rua_dualmode.libero.state_forking.reset_layout import install
                install(env,fork)
            for _ in range(10):obs,_,_,_=env.step([0.]*6+[-1.])
            if fork is not None:
                from rua_dualmode.libero.state_forking.captain_start import replay_prefix
                obs=replay_prefix(env,obs,fork,seed)
            return replace(reset,observation=obs)
        # One simulator/episode per host process. Restore both class hooks even on startup failure.
        try:
            LiberoActionBackend.calibrate_contact_residual=measure
            original_reset(self,seed)
            if len(measured)!=1:raise RuntimeError('Missing episode-specific force calibration')
            LiberoActionBackend.calibrate_contact_residual=lambda backend:measured[0]
            environment.reset_to_seeded_init_state=position
            return original_reset(self,seed)
        finally:
            LiberoActionBackend.calibrate_contact_residual=calibrate
            environment.reset_to_seeded_init_state=original_position
    adapter.reset=reset_once
