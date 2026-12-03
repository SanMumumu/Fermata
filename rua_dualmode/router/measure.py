"""Measure EGL image deviations independently from exact physics, controller, and timing equality."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from rua_dualmode.libero.state_forking.native import digest, restore

PIXELS = {'agentview','wrist'}
IMAGE_CACHE = {'env/_obs_cache/agentview_image','env/_obs_cache/robot0_eye_in_hand_image',
               'observable/agentview_image/_current_observed_value','observable/robot0_eye_in_hand_image/_current_observed_value'}


def image_error(old,new):
    if old.shape!=new.shape or old.dtype!=np.uint8 or new.dtype!=np.uint8:
        raise ValueError('Expected identically shaped uint8 RGB')
    delta=np.abs(old.astype(np.int16)-new.astype(np.int16))
    return {'different_channels':int(np.count_nonzero(delta)), 'max_abs_uint8':int(delta.max()),
            'channel_values':int(delta.size)}


def measured_restore(fork, expected, output):
    deviations=[]
    def check_difference(group,key,old,new):
        if (group in ('history','public') and key in PIXELS) or (group=='host' and key in IMAGE_CACHE):
            deviations.append({'position':'fork','group':group,'field':key,**image_error(old,new)})
        else:
            raise ValueError('Nonvisual boundary mismatch: '+group+'/'+key)
    start=time.monotonic()
    world=restore(fork,compare=check_difference)
    ready=time.monotonic()
    actions=np.load(expected/'suffix.npy',allow_pickle=False)
    reference=json.loads((expected/'expected.json').read_text())
    assert len(actions)==len(reference)==16
    actual_views=[world.public()]
    try:
        with np.load(expected/'reference_public.npz',allow_pickle=False) as images:
            for i,(action,row) in enumerate(zip(actions,reference),1):
                world.step(action)
                sig=world.signatures();pub=world.public();actual_views.append(pub)
                assert world.done==row['done'] and world.reward==row['reward']
                for group in ('host','public'):
                    assert set(sig[group])==set(row[group])
                    for key in sig[group]:
                        if sig[group][key]==row[group][key]:continue
                        if group=='host' and key in IMAGE_CACHE:
                            # Cache values are unflipped renderer images. Check the actual pixel array,
                            # not only the public-facing array that could have a different sampling time.
                            raw=world.host()[key]
                            camera='wrist' if 'eye_in_hand' in key else 'agentview'
                            same_time_pixels=images[camera][i][::-1,::-1]
                            if digest(same_time_pixels)!=row[group][key]:
                                raise ValueError(f'Cache comparison has a different sample time: {i}/{key}')
                            info=image_error(same_time_pixels,raw)
                        elif group=='public' and key in PIXELS:
                            info=image_error(images[key][i],pub[key])
                        else:
                            raise ValueError(f'Nonvisual continuation mismatch: step {i}/{group}/{key}')
                        deviations.append({'position':i,'group':group,'field':key,**info})
            for k in ('agentview','wrist','proprio'):
                assert len(images[k])==len(actual_views)
            evidence={k:np.stack([v[k] for v in actual_views]) for k in actual_views[0]}
            np.savez_compressed(output/'restored_public.npz',**evidence)
        report={'complete':True,'fork':str(fork),'steps':len(actions),
                'all_fields_bit_exact':not deviations,'nonvisual_fields_bit_exact':True,
                'per_field_deviations':deviations,'restore_s':ready-start,
                'continuation_s':time.monotonic()-ready}
        (output/'measured.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:world.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fork',type=Path);p.add_argument('expected',type=Path)
    p.add_argument('output',type=Path);a=p.parse_args()
    measured_restore(a.fork,a.expected,a.output)
