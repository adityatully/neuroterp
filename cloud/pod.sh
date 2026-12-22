#!/bin/bash
# Runs on the Mac. Usage: bash cloud/pod.sh <command>
#   connect "ssh root@IP -p PORT -i KEY"   remember the pod (RunPod: Connect > SSH over exposed TCP)
#   setup [hours]    set the pod up; it stops itself after [hours] (default 2)
#   push             send the saved answers the checks need, and the exp 04 vector once a pull has saved it
#   check            rebuild the exp 04 vector if it is missing, then exp 12's checks (must reproduce exp 08's saved answers)
#   timer HOURS      move the auto-stop to HOURS from now
#   pull             copy artifacts and results to ~/neuroterp_cloud, then compare checksums
#   run "CMD"        run one command on the pod
#   stop             stop the pod now (then press Terminate on the website)
set -euo pipefail
cd "$(dirname "$0")/.."; CONF=cloud/.pod; BK=~/coe9_backup/neuroterp; DEST=~/neuroterp_cloud; A=/workspace/artifacts/neuroterp
if [ "${1:-}" = connect ]; then
  H=$(grep -oE '[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+' <<< "$2" | head -1); P=$(sed -nE 's/.*-p *([0-9]+).*/\1/p' <<< "$2")
  [ -n "$H" ] && [ -n "$P" ] || { echo "need the 'SSH over exposed TCP' command (it has an IP and -p PORT)"; exit 1; }
  printf 'H=%s\nP=%s\n' "$H" "$P" > $CONF; echo "saved $H port $P"; exit 0
fi
[ -f $CONF ] || { echo "run connect first"; exit 1; }; . $CONF
S="ssh -p $P -i $HOME/.ssh/id_ed25519 -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$PWD/cloud/.known_hosts"
case "${1:-}" in
  setup) $S "$H" "bash -s -- ${2:-2}" < cloud/setup.sh ;;
  push)  $S "$H" "mkdir -p $A/responses $A/exp08"
         rsync -az -e "$S" $BK/responses/baseline "$H:$A/responses/"
         rsync -az -e "$S" $BK/exp08/ "$H:$A/exp08/"
         V=$DEST/artifacts/exp04_facts_vector.pt; [ -f "$V" ] && { rsync -az -e "$S" "$V" "$H:$A/"; echo "sent the saved exp 04 vector"; }
         echo "pushed" ;;
  check) $S "$H" 'cd /data/coe9/neuroterp && { [ -f /data/coe9/artifacts/neuroterp/exp04_facts_vector.pt ] && echo "exp 04 vector already here, not rebuilt" || bash experiments/04_neuron_steering/run.sh; }; grep -E "CHECK|^BLOCK|top-k|Error" results/exp04/facts_vector.txt
           echo ----; bash experiments/12_which_of_20/run.sh --checks; tail -14 results/exp12/sample.txt' ;;
  timer) $S "$H" "echo \$(( \$(date +%s) + $(awk "BEGIN{print int($2*3600)}") )) > /workspace/stop_at; date -d @\$(cat /workspace/stop_at)" ;;
  pull)  mkdir -p "$DEST/artifacts" "$DEST/results"
         for d in artifacts results; do
           [ $d = artifacts ] && src=$A/ || src=/workspace/neuroterp/results/
           rsync -az --exclude lenses -e "$S" "$H:$src" "$DEST/$d/"
           out=$(rsync -aznc --exclude lenses --out-format=%n -e "$S" "$H:$src" "$DEST/$d/") || { echo "FAIL $d: could not compare, do NOT terminate"; exit 1; }
           n=$(grep -vc '/$' <<< "$out" || true); [ -n "$out" ] || n=0
           [ "$n" = 0 ] && echo "OK $d: every file matches" || { echo "FAIL $d: $n files differ, do NOT terminate"; exit 1; }
         done; du -sh "$DEST" ;;
  run)   $S "$H" "$2" ;;
  stop)  $S "$H" 'echo 0 > /workspace/stop_at; sleep 40; tail -3 /workspace/autostop.log' || true ;;
  *) sed -n '2,11p' "$0" ;;
esac
