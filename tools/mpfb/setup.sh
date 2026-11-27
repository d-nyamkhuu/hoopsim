#!/usr/bin/env bash
# Fetch the CC0 MakeHuman asset packs hoopsim uses and (unless --data-only) install the MPFB 2.0.18
# extension into Blender ($HOOPSIM_BLENDER or `blender` on PATH).
#
# Usage:
#   tools/mpfb/setup.sh              # fetch CC0 data + install MPFB extension into Blender
#   tools/mpfb/setup.sh --data-only  # fetch CC0 data only (no Blender needed; e.g. for --no-mpfb)
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_ONLY=0
if [ "${1:-}" = "--data-only" ]; then
  DATA_ONLY=1
fi

ASSETS="${HOOPSIM_ASSETS_DIR:-$PWD/assets}"
MPFB_SHA256="c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad"
MPFB_URL="https://extensions.blender.org/download/sha256:${MPFB_SHA256}/add-on-mpfb-v2.0.18.zip"
ZIP="${ASSETS}/addons/mpfb-2.0.18.zip"

mkdir -p "${ASSETS}/addons/mpfb_src" "${ASSETS}/mh_packs" "${ASSETS}/mh_data/data" "${ASSETS}/humans"

# 1) MPFB extension archive (GPL-3.0 code, CC0 base mesh/targets/rig data)
if [ ! -f "$ZIP" ]; then
  curl -fL -o "$ZIP" "$MPFB_URL" \
    || { echo "Download MPFB 2.0.18 manually from https://extensions.blender.org/add-ons/mpfb/ into $ZIP" >&2; exit 1; }
fi
echo "${MPFB_SHA256}  ${ZIP}" | sha256sum -c -
unzip -qo "$ZIP" 'data/*' -d "${ASSETS}/addons/mpfb_src"

if [ "$DATA_ONLY" -eq 0 ]; then
  if [ -n "${HOOPSIM_BLENDER:-}" ]; then
    # shellcheck disable=SC2206
    BL=($HOOPSIM_BLENDER)
  elif command -v blender >/dev/null 2>&1; then
    BL=(blender)
  else
    echo "Blender not found on PATH. Install Blender 5.3, set HOOPSIM_BLENDER, or pass --data-only." >&2
    exit 1
  fi
  "${BL[@]}" -b --factory-startup -noaudio --command extension install-file -r user_default -e "$ZIP"
fi

# 2) CC0 MakeHuman asset packs (skins, hair, eyebrows, eyelashes, eyes, sneakers)
for p in makehuman_system_assets skins01 skins02 hair01; do
  f="${p}_cc0.zip"
  if [ ! -f "${ASSETS}/mh_packs/$f" ]; then
    curl -fL -o "${ASSETS}/mh_packs/$f" "https://files.makehumancommunity.org/asset_packs/$p/$f" \
      || curl -fL -o "${ASSETS}/mh_packs/$f" "https://files2.makehumancommunity.org/asset_packs/$p/$f"
  fi
  unzip -qo "${ASSETS}/mh_packs/$f" -d "${ASSETS}/mh_data/data"
done

if [ "$DATA_ONLY" -eq 1 ]; then
  echo "MakeHuman CC0 assets (data-only) ready in ${ASSETS}"
else
  echo "MPFB + MakeHuman CC0 assets ready in ${ASSETS}"
fi
