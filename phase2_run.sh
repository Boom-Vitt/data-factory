#!/bin/bash
# usage: phase2_run.sh <name> <categories-csv>   e.g.  phase2_run.sh A cyber,llm,coding,ocr,vlm,sharealike,platform_restricted
#        nohup ./phase2_run.sh A cyber,llm,coding,ocr,vlm,sharealike,platform_restricted >/dev/null 2>&1 & disown
#        nohup ./phase2_run.sh B asr,youtube_standard >/dev/null 2>&1 & disown
# The pid in ~/data-factory-staging/<name>.pid is a long-lived supervisor (phase2_loop.py, exec'd so the pid is the same):
# tiers 1->2->3, then incremental rounds forever. It exits only on SIGTERM (0), NAS floor (3) or a crash (1).
# Stop gracefully: kill -TERM $(cat ~/data-factory-staging/<name>.pid)   Resume: run the same command again (state-driven).
NAME=$1; ONLY=$2; D="$(cd "$(dirname "$0")" && pwd)"; PY=~/.venvs/phase2/bin/python; PIDF=~/data-factory-staging/$NAME.pid
mkdir -p ~/data-factory-staging ~/nas-models/data-factory/phase2/logs
OLD=$(cat "$PIDF" 2>/dev/null)
echo $$ > "$PIDF"   # take the pid file first so the watcher never sees a dead pid while an older runner is wound down
if [ -n "$OLD" ] && [ "$OLD" != "$$" ] && kill -0 "$OLD" 2>/dev/null; then
  KIDS=$(pgrep -P "$OLD"); kill -TERM "$OLD" 2>/dev/null   # old wrapper first (so it cannot restart its child), then the child: graceful flush
  for k in $KIDS; do kill -TERM "$k" 2>/dev/null; done
  for i in $(seq 1 180); do kill -0 "$OLD" 2>/dev/null || { for k in $KIDS; do kill -0 "$k" 2>/dev/null && continue 2; done; break; }; sleep 5; done
fi
exec "$PY" "$D/phase2_loop.py" "$NAME" "$ONLY"
