#!/bin/bash
# One bounded service. Never promote an incomplete group.
set -eu
cd "$(dirname "$0")/.."
out="$PWD/local-runs/papers-03"
py="$PWD/../CGQP/.venv/bin/python"
end=$(date --date='2026-12-19T18:00:00+05:30' +%s)
ulimit -c 0
time_left() { test "$(( end - $(date +%s) ))" -gt 135; }
while systemctl --user is-active --quiet causalbridge-papers-warm3.service; do
    time_left || exit 0
    sleep 3
done
for check in x sim release uld alm arms sim-release; do test -s "$out/checks-$check.json"; done
declare -A errors=()
job() {
    time_left || exit 0
    local name="$1-$2-$3" code=0
    if [[ "$1" == train_release ]]; then name="$1-$2"; fi
    if [[ -v "errors[$name]" ]]; then return 0; fi
    echo "$(date -Is) job $*"
    "$py" -Bu -m "faithful.$1" "${@:2}" || code=$?
    if [[ $code == 75 ]]; then exit 0; fi
    if [[ $code == 0 ]] && time_left; then
        "$py" -Bu -m faithful.summarize || echo "$(date -Is) summary failed" >> "$out/failures.log"
    fi
    if [[ $code != 0 ]]; then
        errors[$name]=1
        echo "$(date -Is) failed $* rc=$code" | tee -a "$out/failures.log"
    fi
}
opd() {
    local seed=$1 first=$2 other=$3
    job train_sim sft "$seed"
    if test -s "$out/$seed-opd640-sft-20.dev.json"; then
        job train_sim "$first" "$seed"
        job train_sim "$other" "$seed"
    fi
}
# Compare released losses first. Complete cohorts before extending the budget.
test -s "$out/101-opd640-sft-20.dev.json"
job train_release alm 790
job train_release uld 790
job train_release nemo 790
job train_x pkl 101 790
job train_x pkl_fixed 101 790
if test -s "$out/101-opd640-sft-20.dev.json"; then
    job train_sim simct 101
    job train_sim simple 101
fi
for seed in 101 211 307; do
    job train_x pkl "$seed" 3910
    job train_x hkl "$seed" 3910
done
for method in alm uld nemo; do job train_release "$method" 3910; done
opd 211 simple simct
opd 307 simct simple
for seed in 101 211 307; do job train_x pkl_fixed "$seed" 3910; done
for gate in 7820 19540; do
    for method in pkl hkl pkl_fixed; do
        for seed in 101 211 307; do job train_x "$method" "$seed" "$gate"; done
    done
done
echo "$(date -Is) queue complete"
