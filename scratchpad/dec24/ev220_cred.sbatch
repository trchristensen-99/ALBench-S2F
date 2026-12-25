#!/bin/bash
# ev220: does the agent backend work from INSIDE a batch job, and which model answers?
#
# WHY THIS IS A JOB AND NOT A LOGIN-NODE COMMAND. The question is not "can I call the CLI",
# it is "can an unattended multi-day arm call it". A batch job gets --export=NONE from
# evoloop, a different HOME view and no interactive session, and we have already lost an
# evoloop run at 49 of 52 designs to "You've hit your session limit". So the probe runs where
# the proposer will run.
#SBATCH --job-name=ev220cred
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev220_cred_%j.log
#SBATCH --export=NONE
set -u
export HOME=/grid/wsbs/home_norepl/christen
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export TMPDIR=/tmp/$USER/tmp; mkdir -p "$TMPDIR"
CLAUDE_BIN="$HOME/.local/bin/claude"

echo "== environment =="
echo "host=$(hostname)  user=$USER  home=$HOME"
for V in CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CONFIG_DIR; do
  if [ -n "${!V:-}" ]; then echo "$V is SET in the job environment (${#V} name, value hidden)"; else echo "$V is unset"; fi
done
echo "credentials file: $(ls -la $HOME/.claude/.credentials.json 2>&1)"
echo "cli: $("$CLAUDE_BIN" --version 2>&1)"

echo
echo "== does --model take an Opus 5 id? =="
for M in claude-opus-5-5 claude-opus-5 claude-opus-4-5; do
  OUT="$TMPDIR/ev220_$M.json"
  if echo "Reply with exactly: OK" | timeout 180 "$CLAUDE_BIN" --print --output-format json \
       --tools "" --strict-mcp-config --disable-slash-commands --model "$M" >"$OUT" 2>"$OUT.err"; then
    # Which model actually answered, and what it cost: modelUsage is keyed by the real id.
    python3 - "$OUT" <<'PY' 2>/dev/null || head -c 400 "$OUT"
import json, sys
d = json.load(open(sys.argv[1]))
if isinstance(d, list):
    d = [x for x in d if isinstance(x, dict) and x.get("type") == "result"][-1]
print("  asked=%s  answered=%s  result=%r  cost=%s  is_error=%s"
      % (sys.argv[1].split("ev220_")[-1][:-5], list((d.get("modelUsage") or {}).keys()),
         str(d.get("result"))[:40], d.get("total_cost_usd"), d.get("is_error")))
PY
  else
    echo "  $M FAILED: $(tail -c 300 "$OUT.err" 2>/dev/null) $(tail -c 300 "$OUT" 2>/dev/null)"
  fi
done

echo
echo "== session/quota wording, for the pause logic =="
echo "evoloop treats a reply matching 'hit your ... limit|limit resets|quota|billing' as"
echo "QuotaExhausted and pauses every agent call until the named reset time."
