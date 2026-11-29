#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
input=artifacts/input/phone.mp4
url=https://media.githubusercontent.com/media/Ziro21/SpatialScene3D/64e9e88a39fc6e35930f30e7de88f22361c62720/assets/videos/video3.mp4
sha=1f13117f58518633517d6a4201cc0871aac4ae6cda4c926ffb586aa71fb475f3

mkdir -p "$(dirname "$input")"
if [ ! -e "$input" ]; then
    temporary=$(mktemp "$input.XXXXXX")
    trap 'rm -f "$temporary"' EXIT HUP INT TERM
    curl --fail --location --retry 2 --output "$temporary" "$url"
    printf '%s  %s\n' "$sha" "$temporary" | shasum -a 256 -c
    mv "$temporary" "$input"
fi
printf '%s  %s\n' "$sha" "$input" | shasum -a 256 -c
