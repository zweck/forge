#!/usr/bin/env bash
# Fetch the Linux x86-64 compiler into this checkout only.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -sm) != 'Linux x86_64' ]]; then
    echo 'This download is for Linux x86-64. Set BLOOD to a compatible compiler instead.' >&2
    exit 1
fi
mkdir -p .toolchain
dest=.toolchain/blood-0.0.23
if [[ -e "$dest" ]]; then
    echo "$dest already exists. Leaving it unchanged." >&2
    "$dest/blood" --version
    exit 0
fi
tmp=$(mktemp -d .toolchain/download.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
url=https://github.com/anomalyco/blood/releases/download/v0.0.23/blood-0.0.23-linux-x86_64.tar.gz
digest=22bc7b4896607dfc0d69dab91db54416b94367b81646e77d12054f682866ec9a
curl -fLsS --retry 2 --proto '=https' --proto-redir '=https' "$url" -o "$tmp/blood.tar.gz"
echo "$digest  $tmp/blood.tar.gz" | sha256sum --check -
mkdir "$tmp/bin"
tar -xzf "$tmp/blood.tar.gz" -C "$tmp/bin"
mv -T "$tmp/bin" "$dest"
"$dest/blood" --version
