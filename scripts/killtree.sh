#!/usr/bin/env bash
# Kills a process and all its descendants (SIGTERM, then SIGKILL after 15 s): stops a collect.sh run cleanly.
tree() { local p; for p in $(pgrep -P "$1"); do tree "$p"; done; echo "$1"; }
PIDS=$(tree "$1"); kill -TERM $PIDS 2>/dev/null; sleep 15; kill -KILL $PIDS 2>/dev/null; true
