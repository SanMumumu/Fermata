"""Record the two public cameras and the native action at every control tick, after calibration."""
import atexit
import json
import imageio.v2 as imageio
import numpy as np


class ControlRecording:
    def __init__(self,env,path):
        self.env=env
        self.path=path
        self.original=env.step
        self.frames=imageio.get_writer(path/'control_ticks.mp4',fps=20,codec='libx264',quality=7,
                                        ffmpeg_params=['-threads','2'])
        self.commands=[];self.times=[]
        self.on_tick=None
        self.frame(env.env._get_observations(force_update=True))
        env.step=self.step
        atexit.register(self.close)

    def frame(self,obs):
        self.frames.append_data(np.ascontiguousarray(np.concatenate([obs[k][::-1,::-1] for k in (
                         'agentview_image','robot0_eye_in_hand_image')],axis=1)))

    def step(self,action):
        ret=self.original(action)
        self.commands.append(np.array(action,copy=True));self.times.append(float(self.env.sim.data.time))
        self.frame(ret[0])
        if self.on_tick is not None:
            self.on_tick(ret[0],len(self.commands))
        return ret

    def close(self):
        if self.frames is None:return
        self.env.step=self.original
        self.frames.close();self.frames=None
        np.savez_compressed(self.path/'native_actions.npz',actions=np.asarray(self.commands,dtype=np.float64).reshape(-1,7),
                            sim_time=np.asarray(self.times))
        (self.path/'control_recording.json').write_text(json.dumps({'control_hz':20,'actions':len(self.commands),
                                  'frames':len(self.commands)+1,'simulated_action_s':len(self.commands)/20})+'\n')
