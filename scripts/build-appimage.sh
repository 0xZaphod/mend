#!/usr/bin/env bash
# Builds dist/Mend-<version>-<arch>.AppImage from a release build.
# Needs: cargo, curl. Fetches appimagetool on first use (into ~/.cache/mend-build),
# or uses $APPIMAGETOOL if set.
set -euo pipefail
cd "$(dirname "$0")/.."

ARCH="${ARCH:-x86_64}"
VERSION="$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)"
TOOLS="${XDG_CACHE_HOME:-$HOME/.cache}/mend-build"
APPDIR="target/appimage/Mend.AppDir"
OUT="dist/Mend-${VERSION}-${ARCH}.AppImage"

cargo build --release

AIT="${APPIMAGETOOL:-$TOOLS/appimagetool-${ARCH}.AppImage}"
if [[ ! -x "$AIT" ]]; then
  mkdir -p "$TOOLS"
  curl -fL -o "$AIT" "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-${ARCH}.AppImage"
  chmod 0755 "$AIT"
fi

rm -rf "$APPDIR"
install -Dm0755 target/release/mend "$APPDIR/usr/bin/mend"
# Dawn (WebGPU) is the only shared library we ship; the binary's rpath includes $ORIGIN/../lib.
install -Dm0644 "$(readlink -f target/release/libwebgpu_dawn.so)" "$APPDIR/usr/lib/libwebgpu_dawn.so"
install -Dm0644 packaging/mend.desktop "$APPDIR/usr/share/applications/mend.desktop"
for s in 32 64 128 256 512; do
  install -Dm0644 "assets/icon-$s.png" "$APPDIR/usr/share/icons/hicolor/${s}x${s}/apps/mend.png"
done
install -Dm0644 assets/icon.svg "$APPDIR/usr/share/icons/hicolor/scalable/apps/mend.svg"
cp packaging/mend.desktop "$APPDIR/mend.desktop"
cp assets/icon-256.png "$APPDIR/mend.png"
cp assets/icon-256.png "$APPDIR/.DirIcon"
cat > "$APPDIR/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/mend" "$@"
RUN
chmod 0755 "$APPDIR/AppRun"
chmod -R a+rX "$APPDIR"

mkdir -p dist
# Build to a temp file and rename it into place: overwriting the file in place would
# crash (SIGBUS) any copy of the AppImage that is currently running from it.
TMP_OUT="$OUT.tmp"
rm -f "$TMP_OUT"
# --appimage-extract-and-run: works without FUSE (containers, CI).
ARCH="$ARCH" "$AIT" --appimage-extract-and-run "$APPDIR" "$TMP_OUT"
mv -f "$TMP_OUT" "$OUT"
echo "Built $OUT"
