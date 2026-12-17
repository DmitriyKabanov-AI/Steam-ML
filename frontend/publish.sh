#!/bin/sh
# Vite currently produces index.html and flat, content-hashed files in assets/.
# Keep old assets for browsers that still have the previous HTML open.
set -eu
src=${RADAR_BUILD_DIR:-/dist}
dst=${RADAR_PUBLISH_DIR:-/publish}
test -s "$src/index.html"
test -d "$src/assets"
mkdir -p "$dst/assets"

publish_file() {
    source=$1
    target=$2
    if [ -f "$target" ] && cmp -s "$source" "$target"; then
        return 0
    fi
    tmp=$(mktemp "${target}.tmp.XXXXXX")
    if cp "$source" "$tmp" && chmod 0644 "$tmp" && mv -f "$tmp" "$target"; then
        return 0
    fi
    rm -f "$tmp"
    return 1
}

# Validate the expected output before switching the page. A failed build never
# reaches this script. A failed asset copy leaves the previous HTML in place.
for asset in "$src"/assets/*; do
    if [ ! -f "$asset" ]; then
        echo "Unexpected or empty Vite assets directory: $asset" >&2
        exit 1
    fi
    publish_file "$asset" "$dst/assets/${asset##*/}"
done
publish_file "$src/index.html" "$dst/index.html"
printf '%s\n' 'React frontend published successfully.'
