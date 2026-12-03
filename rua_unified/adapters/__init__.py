"""Thin Public-API Simulator Adapters (`EmbodimentEnvBridge` implementations).

All adapters strictly use public camera observations, robot joint proprioception,
and public robot actuation interfaces. Zero privileged simulator queries and
zero per-task logic are permitted.
"""

from rua_unified.adapters.libero_bridge import LiberoPublicBridge
from rua_unified.adapters.robodojo_bridge import RoboDojoPublicBridge
from rua_unified.adapters.robotwin_bridge import RoboTwinPublicBridge

__all__ = [
    "LiberoPublicBridge",
    "RoboDojoPublicBridge",
    "RoboTwinPublicBridge",
]
