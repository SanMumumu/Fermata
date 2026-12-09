#!/usr/bin/env bash
# Remove the internal `.agent/` playbooks (and this script) before the public release.
#   scripts/strip_agent_dir_for_release.sh           # dry run: list what would be removed
#   scripts/strip_agent_dir_for_release.sh --apply   # git rm -r .agent + this script (commit afterwards)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
SELF="scripts/strip_agent_dir_for_release.sh"
if [ ! -d .agent ]; then
  echo "[strip] .agent/ not present; nothing to do."
  exit 0
fi
echo "[strip] files that will be removed:"
git ls-files .agent "$SELF" | sed 's/^/  /'
if [ "${1:-}" != "--apply" ]; then
  echo "[strip] dry run only; re-run with --apply to remove them."
  exit 0
fi
git rm -r -q --cached .agent "$SELF" 2>/dev/null || true
rm -rf .agent
rm -f "$SELF"
grep -rnI --exclude-dir=.git -e "\.agent/" README.md README_zh.md 2>/dev/null && \
  echo "[strip] WARNING: README still references .agent/; update it before committing." || true
echo "[strip] done. Review 'git status' and commit, e.g.:"
echo "        git commit -m 'chore: strip internal .agent playbooks before public release'"
