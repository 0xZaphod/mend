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

# Tells AppImage update tools where new versions are: the .zsync of the latest release.
UPDATE_INFO="gh-releases-zsync|0xZaphod|mend|latest|Mend-*-${ARCH}.AppImage.zsync"

# Build under the final name (the .zsync records it) in a temporary directory, then move
# into place: overwriting the file directly would crash (SIGBUS) any copy of the
# AppImage that is currently running from it.
mkdir -p dist
ROOT="$PWD"
NAME="$(basename "$OUT")"
TMP_DIR="$(mktemp -d "$ROOT/dist/.build.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
# --appimage-extract-and-run: works without FUSE (containers, CI).
(cd "$TMP_DIR" && ARCH="$ARCH" "$AIT" --appimage-extract-and-run -u "$UPDATE_INFO" "$ROOT/$APPDIR" "$NAME")
mv -f "$TMP_DIR/$NAME" "$OUT"
# appimagetool generates it when given update information (it bundles zsyncmake).
mv -f "$TMP_DIR/$NAME.zsync" "$OUT.zsync"
echo "Built $OUT"
