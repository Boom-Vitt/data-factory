#!/bin/bash
# usage: phase2_run.sh <name> <categories-csv>   e.g.  phase2_run.sh A cyber,llm,coding   (run with nohup ... & disown)
# Resumable: re-running continues from state. Log on NAS. Stop gracefully: kill -TERM $(cat ~/data-factory-staging/<name>.pid)
NAME=$1; ONLY=$2; PY=~/.venvs/phase2/bin/python; D="$(cd "$(dirname "$0")" && pwd)"
LOGD=~/nas-models/data-factory/phase2/logs; mkdir -p "$LOGD" ~/data-factory-staging; echo $$ > ~/data-factory-staging/$NAME.pid
for i in 1 2 3 4 5 6; do
  $PY "$D/phase2_harvest.py" --only "$ONLY" --tier "${3:-1,2}" >> "$LOGD/$NAME-$(date +%Y%m%d).log" 2>&1 && break
  echo "attempt $i failed $(date)" >> "$LOGD/$NAME-$(date +%Y%m%d).log"; sleep 300
done
