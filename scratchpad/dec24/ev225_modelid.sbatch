#!/bin/bash
# ev225: the proposer smoke asked for claude-opus-5-5 and the run's own calls.jsonl says
# claude-opus-5 answered. Which flag causes the substitution -- and is it a substitution at
# all, or only how the reply is reported? A search whose proposer is not the model its brief
# names is the same defect as LLM_MODEL defaulting to sonnet for 139 cells.
#
# It replays evoloop's exact argv (model/evoloop/model/claude_code.py build_argv), with and
# without --effort, and prints the key of modelUsage, which is the model that actually ran.
#SBATCH --job-name=ev225mid
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev225_modelid_%j.log
#SBATCH --export=NONE
set -u
export HOME=/grid/wsbs/home_norepl/christen
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export TMPDIR=/tmp/$USER/tmp; mkdir -p "$TMPDIR"
C="$HOME/.local/bin/claude"

probe () {   # $1 = label, rest = extra args
  local label="$1"; shift
  local out="$TMPDIR/ev225_$label.json"
  echo "Reply with exactly: OK" | timeout 180 "$C" --print --output-format json --tools "" \
      --strict-mcp-config --disable-slash-commands --system-prompt "You answer in one word." \
      "$@" >"$out" 2>"$out.err"
  python3 - "$out" "$label" <<'PY' || echo "  $label: no JSON ($(tail -c 200 "$out.err"))"
import json, sys
d = json.load(open(sys.argv[1]))
if isinstance(d, list):
    d = [x for x in d if isinstance(x, dict) and x.get("type") == "result"][-1]
print("  %-34s answered=%s  result=%r  err=%s" % (sys.argv[2], list((d.get("modelUsage") or {}).keys()),
                                                  str(d.get("result"))[:20], d.get("is_error")))
PY
}

echo "cli: $("$C" --version 2>&1)"
probe "opus-5-5_no_effort"            --model claude-opus-5-5
probe "opus-5-5_effort_medium"        --model claude-opus-5-5 --effort medium
probe "opus-5-5_effort_medium_nosess" --model claude-opus-5-5 --effort medium --no-session-persistence
probe "opus-5_effort_medium"          --model claude-opus-5   --effort medium
echo
echo "does this CLI know the flags evoloop sends?"
"$C" --help 2>&1 | grep -E -- "--effort|--no-session-persistence|--tools|--strict-mcp-config|--disable-slash-commands" || echo "  (none of them listed)"
