#!/bin/bash
# Fetch only the source files referenced by CUDA audits, into ignored storage.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p local-runs/source-02
cd local-runs/source-02
fetch() {
    local repo=$1 revision=$2 path=$3 dest=$4 expected=$5
    mkdir -p "$(dirname "$dest")"
    if [[ ! -f "$dest" ]]; then
        curl -fsSL --retry 3 "https://raw.githubusercontent.com/$repo/$revision/$path" -o "$dest.part"
        echo "$expected  $dest.part" | sha256sum --check -
        mv "$dest.part" "$dest"
    fi
    echo "$expected  $dest" | sha256sum --check -
}
rl=200dc86e48e6688fec3456ed964e4d2bc46c4915
sim=cf0f33a0e6c967d4b74ea32b2dba12be01b73b9e
kit=bcacdef43fb01397ff562ed397bddf9c20273194
f=nemo_rl/algorithms/x_token/loss_utils.py
fetch NVIDIA-NeMo/RL "$rl" "$f" "RL-$rl/$f" f0af9799bfbf56500957a69884ce3befb2b0157ff69baa845e6de022d95d731c
f=nemo_rl/algorithms/loss/loss_functions.py
fetch NVIDIA-NeMo/RL "$rl" "$f" "RL-$rl/$f" c5e6decdb1b6c4d18caa583ef3778f3e239f6e01acec923b7c32edd68a048a22
f=kdflow/algorithms/span_ctkd.py
fetch sunjie279/SimCT "$sim" "$f" "SimCT-$sim/$f" a83bc75c4f297c7f13e9eac809647c8c9dc228b9a3fdf90eb413d30bfc94795a
f=kdflow/loss/reverse_kl_div.py
fetch sunjie279/SimCT "$sim" "$f" "SimCT-$sim/$f" abca69fdbe4f7d90a7ca990300189147230cce8f20d589c934d88f0b63c4edf6
f=tokenkit/training/losses.py
fetch bminixhofer/tokenkit "$kit" "$f" "tokenkit-$kit/$f" e846f6f797430ae6e06d674a80b949e16a000dc734d8824e5f46806553bf4ca3
f=tokenkit/utils.py
fetch bminixhofer/tokenkit "$kit" "$f" "tokenkit-$kit/$f" 305f3e08aee049da9f16d35fde27a9ae143858733426871c1b9bed56f1e1b6d4
fetch Nicolas-BZRD/llm-recipes ab6e79800d28a1820348d72fc43ad964bb51ac29 models/distillation_model.py uld.py 9ef650ddad3ea5b00a6fc3fd6da08b131855db0c0e45f8ba262311f7943e4b57
