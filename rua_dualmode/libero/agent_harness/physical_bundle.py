"""Shared public pixel selections, release geometry and carried-object checks."""
from rua_dualmode.libero.agent_harness.physical_pixels import PhysicalPixelMixin
from rua_dualmode.libero.agent_harness.physical_progress import PhysicalProgressMixin
from rua_dualmode.libero.agent_harness.physical_release import ReleaseGeometryMixin
from rua_dualmode.libero.agent_harness.physical_payload import CrossViewLoadAwareRecovery


class PhysicalPixels(PhysicalPixelMixin, ReleaseGeometryMixin, PhysicalProgressMixin, CrossViewLoadAwareRecovery):
    """Use the same calibrated pixel-to-surface interface for teachers and students."""

from rua_dualmode.libero.agent_harness.physical_native_prefix import NativePrefixPatchRecovery


class PhysicalFusionRecovery(PhysicalPixelMixin, NativePrefixPatchRecovery):
    """Use validated pixel selections and independently measured pre-handoff and in-option RGB-D history."""
