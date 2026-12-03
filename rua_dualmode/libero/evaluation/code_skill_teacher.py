"""A deterministic teacher for exercising frozen skill aliases on public fork observations."""
import ast
import json
from pathlib import Path

from rua_dualmode.libero.agent_harness.physical_teacher import task_targets
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint
from rua_dualmode.libero.evaluation.code_recovery_policy import ProgramDecisions
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.lite import write_json

SOURCE_MODEL = "deterministic_public_skill_teacher_v1"


def contract(library):
    # Roles come from the measured effect. Lexical ordering only breaks ties.
    aliases = {}
    fixed_targets = {}
    for entry in sorted(library.catalog(), key=lambda item: item["name"]):
        name = entry["name"]
        aliases.setdefault(entry["validated_effect"], name)
        program = library.program(name)
        for node in ast.walk(program.function):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == program.parameter):
                fixed_targets[name] = node.value.value.removeprefix("the visible ")
    return {"version": SOURCE_MODEL, "library_digest": library.digest, "aliases": aliases,
            "fixed_targets":fixed_targets,
            "narrow_aperture_m": .025, "known_fixture_suffixes": ["handle", "knob"],
            "repair": "retry localization/constraint mismatch via measured approach; hand off on blocked motion",
            "source_sha256": file_sha256(Path(__file__))}


class SkillTeacher(ProgramDecisions):
    def __init__(self, room, library, rule):
        super().__init__(room, "Program-Teacher", skills=library)
        if rule != contract(library):
            raise ValueError("Skill teacher or frozen library differs from registered rule")
        self.rule = rule
        write_json(Path(room) / "skill_teacher_rule.json", rule)

    def _generate(self, obs, actions, turns):
        names, goal = task_targets(obs.instruction)
        target = names[0]
        if self.attempts:
            start = self.attempts[-1]["first_turn"]
            last = turns[-1]["receipt"] if len(turns) > start else {}
            if last.get("call") != "inspect":
                effect = None
                reason = "no measured localization or register correction to retry"
            else:
                effect = "approach_visible_surface"
                reason = "last inspection returned without executing a correction"
        else:
            narrow = abs(obs.proprio[6] - obs.proprio[7]) < self.rule["narrow_aperture_m"]
            fixture = target.endswith(tuple(self.rule["known_fixture_suffixes"]))
            effect = "open_jaws" if goal and narrow and not fixture else "approach_visible_surface"
            reason = "measured narrow aperture in placement" if effect == "open_jaws" else "visible target alignment"
        alias = self.rule["aliases"].get(effect)
        expected = self.rule["fixed_targets"].get(alias)
        if expected and target.casefold() != expected.casefold():
            reason = "source assigns a different fixed inspection target"
            alias = None
        body = f"return {alias}(target)" if alias else "return_act('no matching local skill')"
        source = f"def recover(target):\n    {body}"
        with (self.directory / "skill_teacher_choices.jsonl").open("a") as stream:
            stream.write(json.dumps({"attempt": len(self.attempts), "effect":effect, "alias":alias,
                                     "reason":reason, "target":target, "rule_digest":fingerprint(self.rule)}) + "\n")
        return (source, target), SOURCE_MODEL, None
