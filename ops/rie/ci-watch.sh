#!/bin/sh
# RIE CI poller — automation shell action (no model cost, survives app restarts).
# Watched runs live in /tmp/rie-ci-watch.watches (one run id per line; the
# coordinator edits that file). Appends transitions to /tmp/rie-ci-watch.log,
# pings the desktop on completion. When every watched run is completed the
# script DISPOSES of its own automation via the `orca`-free path: it writes
# ALLDONE once and stops doing work (the coordinator deletes the automations
# on its next wake).
WATH=/tmp/rie-ci-watch.watches
LOG=/tmp/rie-ci-poll.log
STATE=/tmp/rie-ci-watch.state
[ -f "$WATH" ] || exit 0
[ -f "$STATE" ] || : >"$STATE"
ALL=1
for RUN in $(cat "$WATH"); do
  LINE=$(gh run view "$RUN" -R joryirving/XeStrata --json status,conclusion \
    --jq '"\(.status) \(.conclusion // "-")"' 2>/dev/null) || continue
  [ "${LINE%% *}" != completed ] && ALL=0
  PREV=$(awk -v r="$RUN" '$1==r {print $2" "$3}' "$STATE" | head -1)
  if [ "$LINE" != "$PREV" ]; then
    grep -v "^$RUN " "$STATE" >"$STATE.new" 2>/dev/null || : >"$STATE.new"
    echo "$RUN $LINE" >>"$STATE.new" && mv "$STATE.new" "$STATE"
    echo "$(date -u +%FT%TZ) run $RUN -> $LINE" >>"$LOG"
    if [ "${LINE%% *}" = completed ]; then
      osascript -e "display notification \"run $RUN: $LINE\" with title \"RIE CI\"" 2>/dev/null
    fi
  fi
done
if [ "$ALL" = 1 ] && ! grep -q ALLDONE "$STATE"; then
  echo "ALLDONE $(date -u +%FT%TZ)" >>"$STATE"
  echo "$(date -u +%FT%TZ) ALLWATCHED DONE" >>"$LOG"
fi
tail -200 "$LOG" >"$LOG.t" 2>/dev/null && mv "$LOG.t" "$LOG"
exit 0
