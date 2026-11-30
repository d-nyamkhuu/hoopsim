# All-in-one hoopsim container: headless Blender 5.3 (bundled Python 3.13),
# ffmpeg, Python dependencies, hoopsim CLI/library, MPFB 2.0.18, and CC0 MakeHuman assets.
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t hoopsim .
#
# Run (CPU or NVIDIA GPU with --gpus all):
#   docker run --rm --gpus all -e HOOPSIM_DEVICE=gpu \
#     -v "$PWD/out:/work/out" \
#     ghcr.io/d-nyamkhuu/hoopsim-blender:5.3.0 \
#     hoopsim generate --out /work/out/clip1 --seed 1 --duration 8 --quality draft
#
# Licensing note: hoopsim source code is MIT-licensed. This container image also bundles
# Blender 5.3 (GPL-3.0), MPFB 2.0.18 (GPL-3.0 code / CC0 data), MakeHuman CC0 asset packs,
# Poly Haven CC0 HDRIs, and CMU Graphics Lab mocap curves (see README.md and docs/ASSETS.md).
FROM ghcr.io/astral-sh/uv:0.11.3 AS uv

FROM ubuntu:24.04

ARG BLENDER_SERIES=5.3
ARG BLENDER_VERSION=5.3.0
ARG BLENDER_SHA256=dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05
ARG MPFB_SHA256=c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad
ARG MH_SYSTEM_SHA256=b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107
ARG MH_SKINS01_SHA256=7495ab99287053bd19ff1636114e64b608994d9f7437fea6cc75ea387f96dba9
ARG MH_SKINS02_SHA256=1613f1ef3afca53094511d26620ed7cf1d2dedc29ed3d384d60bdebe250698ae
ARG MH_HAIR01_SHA256=49445d69848a313ec41a9970f6a0fe4bcf925c9f1c6ef40a76f119c2e07940c9

ENV DEBIAN_FRONTEND=noninteractive \
    BLENDER_SERIES=${BLENDER_SERIES} \
    BLENDER_USER_EXTENSIONS=/opt/blender-extensions \
    HOOPSIM_BLENDER=blender \
    HOOPSIM_ASSETS_DIR=/opt/hoopsim/assets \
    PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl unzip xz-utils ffmpeg fonts-dejavu-core \
        libgl1 libegl1 libglx-mesa0 libgl1-mesa-dri mesa-vulkan-drivers libvulkan1 \
        libx11-6 libxext6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxrandr2 \
        libxinerama1 libxcursor1 libxkbcommon0 libxkbcommon-x11-0 libsm6 libice6 \
        libwayland-client0 libdecor-0-0 libfontconfig1 libfreetype6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Blender 5.3.0 (includes bundled Python 3.13)
RUN curl -fsSL -o /tmp/blender.tar.xz \
        "https://download.blender.org/release/Blender${BLENDER_SERIES}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender

COPY --from=uv /uv /uvx /usr/local/bin/

# Install hoopsim runtime + verification libraries into Blender's bundled Python 3.13
# while pinning Blender's bundled NumPy version so C-extension ABIs remain intact.
RUN set -eux; \
    BLENDER_PY=$(echo /opt/blender/${BLENDER_SERIES}/python/bin/python3.*); \
    NUMPY_VER=$("$BLENDER_PY" -c "import numpy; print(numpy.__version__)"); \
    uv pip install --system --break-system-packages --no-cache --python "$BLENDER_PY" \
        "numpy==${NUMPY_VER}" \
        "pillow>=10" \
        "opencv-python-headless>=4.9" \
        "scipy>=1.11" \
        "trimesh>=4.0" \
        "pycocotools>=2.0.7" \
        "matplotlib>=3.7"; \
    ln -sf "$BLENDER_PY" /usr/local/bin/python

# Bake MPFB 2.0.18 (GPL-3.0 code / CC0 base data) and CC0 MakeHuman skin/hair/shoe packs
RUN set -eux; \
    mkdir -p /opt/blender-extensions \
             /opt/hoopsim/assets/addons/mpfb_src \
             /opt/hoopsim/assets/mh_data/data \
             /opt/hoopsim/assets/humans; \
    curl -fsSL -o /tmp/mpfb.zip \
        "https://extensions.blender.org/download/sha256:${MPFB_SHA256}/add-on-mpfb-v2.0.18.zip"; \
    echo "${MPFB_SHA256}  /tmp/mpfb.zip" | sha256sum -c -; \
    unzip -qo /tmp/mpfb.zip 'data/*' -d /opt/hoopsim/assets/addons/mpfb_src; \
    blender -b --factory-startup -noaudio --command extension install-file -r user_default -e /tmp/mpfb.zip; \
    rm -f /tmp/mpfb.zip; \
    for ps in "makehuman_system_assets:${MH_SYSTEM_SHA256}" "skins01:${MH_SKINS01_SHA256}" \
              "skins02:${MH_SKINS02_SHA256}" "hair01:${MH_HAIR01_SHA256}"; do \
        p="${ps%%:*}"; sum="${ps#*:}"; f="${p}_cc0.zip"; \
        curl -fsSL -o "/tmp/$f" "https://files.makehumancommunity.org/asset_packs/$p/$f" \
          || curl -fsSL -o "/tmp/$f" "https://files2.makehumancommunity.org/asset_packs/$p/$f"; \
        echo "${sum}  /tmp/$f" | sha256sum -c -; \
        unzip -qo "/tmp/$f" -d /opt/hoopsim/assets/mh_data/data; \
        rm -f "/tmp/$f"; \
    done; \
    chmod -R a+rX /opt/blender-extensions /opt/hoopsim/assets; \
    chmod -R a+rwx /opt/hoopsim/assets/humans

# Copy hoopsim source and committed assets (HDRIs, 3D crowd, CMU mocap)
WORKDIR /opt/hoopsim
COPY pyproject.toml LICENSE README.md /opt/hoopsim/
COPY hoopsim /opt/hoopsim/hoopsim
COPY assets/hdri /opt/hoopsim/assets/hdri
COPY assets/crowd /opt/hoopsim/assets/crowd
COPY assets/mocap /opt/hoopsim/assets/mocap

RUN set -eux; \
    BLENDER_PY=$(echo /opt/blender/${BLENDER_SERIES}/python/bin/python3.*); \
    uv pip install --system --break-system-packages --no-cache --no-deps --python "$BLENDER_PY" -e /opt/hoopsim; \
    ln -sf /opt/blender/${BLENDER_SERIES}/python/bin/hoopsim /usr/local/bin/hoopsim; \
    hoopsim list >/dev/null; \
    blender -b --factory-startup -noaudio --python-exit-code 1 --python-expr \
        "import addon_utils, hoopsim, numpy, PIL, cv2, scipy, trimesh; \
         mods = [m.__name__ for m in addon_utils.modules()]; \
         assert 'bl_ext.user_default.mpfb' in mods, f'MPFB missing: {mods}'; \
         print('HOOPSIM_CONTAINER_OK', hoopsim.__version__, numpy.__version__)"

LABEL org.opencontainers.image.source="https://github.com/d-nyamkhuu/hoopsim" \
      org.opencontainers.image.description="All-in-one hoopsim container: Blender ${BLENDER_VERSION} (GPL-3.0), MPFB 2.0.18 (GPL-3.0/CC0), MakeHuman CC0 assets, and hoopsim (MIT)" \
      org.opencontainers.image.licenses="MIT AND GPL-3.0-or-later AND CC0-1.0"

WORKDIR /work
CMD ["hoopsim", "--help"]
