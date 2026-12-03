"""Fixed selectors for paired comparisons with the same frozen Code-C3 library."""
from rua_dualmode.libero.evaluation.code_skill_teacher import SkillTeacher, contract
from rua_dualmode.training.code_recovery_contract import select_fixed_skill


def validate_rules(rules, library):
    if isinstance(rules, list):
        select_fixed_skill("", rules, library)
    elif rules != contract(library):
        raise ValueError("Fixed observation rule differs from the prescribed library or selector version")


class FixedFeedbackPolicy(SkillTeacher):
    """Apply the original supervision teacher's rule to the student's current public inputs."""

    def _generate(self, obs, actions, turns):
        decision, _, request = super()._generate(obs, actions, turns)
        return decision, "fixed_library_rule", request
