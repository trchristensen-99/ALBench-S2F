#!/bin/bash
# ev226: a one-word reply came back as claude-opus-5-5; the smoke's real writer calls (12.7k
# in, 9.0k out) came back as claude-opus-5. Does the id change with the SIZE of the request,
# or is `model` in calls.jsonl just the largest entry of a modelUsage that has several? The
# whole modelUsage map is printed, not one key.
#SBATCH --job-name=ev226mid
#SBATCH --partition=cpuq
#SBATCH --account=cshlsbs
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --output=/grid/koo/home/christen/nov25_extra/logs/ev226_modelid2_%j.log
#SBATCH --export=NONE
set -u
export HOME=/grid/wsbs/home_norepl/christen
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export TMPDIR=/tmp/$USER/tmp; mkdir -p "$TMPDIR"
C="$HOME/.local/bin/claude"
OUT=$TMPDIR/ev226.json
printf 'Write a PyTorch nn.Module for a 1D dilated residual CNN over (batch, 4, 240) one-hot DNA returning (batch, 2). Give the full class, then three sentences on why that receptive field suits 200-bp regulatory sequence.\n' \
 | timeout 600 "$C" --print --output-format json --tools "" --strict-mcp-config \
   --disable-slash-commands --no-session-persistence --effort medium \
   --system-prompt "You write model code." --model claude-opus-5-5 >"$OUT" 2>"$OUT.err"
python3 - "$OUT" <<'PY' || { echo "no JSON:"; tail -c 400 "$OUT.err"; }
import json, sys
d = json.load(open(sys.argv[1]))
if isinstance(d, list):
    d = [x for x in d if isinstance(x, dict) and x.get("type") == "result"][-1]
print("asked      : claude-opus-5-5")
print("modelUsage : %s" % json.dumps(d.get("modelUsage") or {}, indent=1)[:1200])
print("usage      : %s" % json.dumps(d.get("usage") or {})[:300])
print("cost       : %s  is_error=%s  chars=%d" % (d.get("total_cost_usd"), d.get("is_error"), len(str(d.get("result") or ""))))
PY
