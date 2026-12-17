#!/bin/bash
# Runs under a single user unit. The active ULD unit retains exclusive GPU use.
set -eu
umask 077
cd "$(dirname "$0")/.."
end=${1:?ISO deadline required}
limit=$(date --date="$end" +%s)
py="$PWD/../CGQP/.venv/bin/python"
can_run() {
    test "$(( $(date +%s) + 40 ))" -lt "$limit"
}
mains() {
    for type in /sys/class/power_supply/*/type; do
        if [[ $(cat "$type") == "Mains" && $(cat "${type%/type}/online") == "1" ]]; then return 0; fi
    done
    return 1
}
tries=0
echo "$(date -Is) queued after ULD until $end"
while can_run; do
    if systemctl --user is-active --quiet causalbridge-uld.service || ! mains; then
        sleep 10
        continue
    fi
    if ! flock -n direct/run.lock true; then sleep 10; continue; fi
    if [[ ! -f local-runs/uld-01/complete.json ]]; then
        echo "$(date -Is) resuming the existing ULD job"
        if "$py" -Bu -m ranked.run >>local-runs/uld-01/train.log 2>&1; then tries=0; continue; fi
    else
        echo "$(date -Is) launching matched learning curves"
        if "$py" -Bu -m campaign.train --until "$end"; then exit 0; fi
    fi
    if mains; then
        tries=$((tries + 1))
        if [[ $tries -ge 3 ]]; then echo "Repeated failure, preserving checkpoints"; exit 1; fi
    fi
    sleep 30
done
