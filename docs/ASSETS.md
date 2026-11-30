# Third-Party Assets & Licensing

`sim2rim`'s source code is licensed under the **[MIT License](../LICENSE)**. Third-party tools and datasets used with `sim2rim` retain their own licenses as documented below.

## Licensing Summary

| Component | Source | License | Included in Git? | Included in Docker Image? |
| :--- | :--- | :--- | :---: | :---: |
| `sim2rim` source code | This repository | **MIT** | Yes | Yes |
| Blender 5.3.0 | [blender.org](https://www.blender.org) | **GPL-3.0-or-later** | No | Yes |
| MPFB 2.0.18 extension code | [extensions.blender.org/add-ons/mpfb](https://extensions.blender.org/add-ons/mpfb/) | **GPL-3.0-or-later** | No | Yes |
| MakeHuman base mesh, targets, rig, skin/hair/shoe packs | [makehumancommunity.org](https://static.makehumancommunity.org/assets/assetpacks.html) | **CC0-1.0** | No *(fetched via `tools/mpfb/setup.sh`)* | Yes |
| 3D crowd meshes (`assets/crowd/c1_*.npz`) | Derived from MakeHuman CC0 packs (`tools/build_crowd.py`) | **CC0-1.0** | Yes | Yes |
| Environment HDRIs (`assets/hdri/`) | [Poly Haven](https://polyhaven.com/hdris) | **CC0-1.0** | Yes | Yes |
| Motion-capture libraries (`assets/mocap/*.npz`) | [CMU Graphics Lab Mocap DB](http://mocap.cs.cmu.edu) | Free for all uses; no direct resale *(NSF EIA-0196217)* | Yes | Yes |
| Courts, team logos, kits, balls, sponsor boards | Generated procedurally (`sim2rim/assets/`) | **MIT** *(fictional)* | Generated at runtime | Generated at runtime |

> **Container redistribution note:** While `sim2rim` source code is MIT-licensed, the prebuilt Docker image (`ghcr.io/d-nyamkhuu/sim2rim-blender:5.3.0`) bundles Blender 5.3 and MPFB 2.0.18 (both GPL-3.0). Anyone redistributing that container image must comply with the GPL-3.0 terms for those bundled components.

---

## Environment HDRIs (`assets/hdri/`)

| Asset | Source | License | Used For |
| :--- | :--- | :--- | :--- |
| `assets/hdri/indoor/gym_01_2k.hdr` | https://polyhaven.com/a/gym_01 | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/school_hall_2k.hdr` | https://polyhaven.com/a/school_hall | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/crossfit_gym_2k.hdr` | https://polyhaven.com/a/crossfit_gym | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/events_hall_interior_2k.hdr` | https://polyhaven.com/a/events_hall_interior | CC0 | World lighting / background (indoor) |
| `assets/hdri/indoor/empty_warehouse_01_2k.hdr` | https://polyhaven.com/a/empty_warehouse_01 | CC0 | World lighting / background (indoor) |
| `assets/hdri/outdoor/netball_court_2k.hdr` | https://polyhaven.com/a/netball_court | CC0 | World lighting / background (outdoor) |
| `assets/hdri/outdoor/park_parking_2k.hdr` | https://polyhaven.com/a/park_parking | CC0 | World lighting / background (outdoor) |
| `assets/hdri/outdoor/abandoned_parking_2k.hdr` | https://polyhaven.com/a/abandoned_parking | CC0 | World lighting / background (outdoor) |
| `assets/hdri/outdoor/belfast_sunset_2k.hdr` | https://polyhaven.com/a/belfast_sunset | CC0 | World lighting / background (outdoor) |

All other textures (court floors, jerseys, balls, crowd, ad boards) are generated procedurally by `sim2rim/assets/textures.py` and `sim2rim/assets/floors.py`; brand and team names are generated from random syllables.

---

## Spectators (`assets/crowd/c1_*.npz`)

Derived meshes built with `tools/build_crowd.py` from the CC0 MakeHuman packs listed below (`makehuman_system_assets`, `hair01`, `skins`): bodies, skins, clothes (`male_casualsuit01-06`, `male_worksuit01`, `male_elegantsuit01`, `female_casualsuit01-02`, `female_sportsuit01`, `female_elegantsuit01`, `shoes01-06`), and hair. Textures are baked to vertex colors; no MPFB code is contained in the files. License of the result: **CC0-1.0**. Players and referees also wear `shoes02/04/05/06` from the same CC0 pack (fitted at bake time).

---

## Motion Capture (`assets/mocap/`)

### Locomotion (`assets/mocap/locomotion.npz`, ~84 KB, built by `tools/build_mocap_lib.py`)

Derived from the **CMU Graphics Lab Motion Capture Database** (`mocap.cs.cmu.edu`), ASF/AMC files:
* Walk: `16_15`, `08_02`, `35_01`, `35_02`, `39_01`
* Jog: `16_35`, `16_36`, `02_03`, `38_03`, `35_17`, `35_18`
* Run: `09_01`–`09_03`, `35_19`, `35_20`
* Fast run: `16_45`, `16_46`, `16_55`
* Defensive side-to-side: `102_26`–`102_28`, `141_32`
* Backwards: `141_31`

Stores per-gait-phase angles and unit bone directions across 16 subject variants (version 2) so different players use distinct CMU subjects rather than sharing one averaged cycle.

### Ball Actions (`assets/mocap/actions.npz`, built by `tools/build_mocap_actions.py`)

Uses the same CMU source and terms. Contains phase-sampled arm directions from basketball shoot (`124_03`), free throw (`124_04`), jump shot (`124_05`), layup (`124_06`), forward dribble (`06_02`), catch and throw (`143_20`), and throw and catch (`141_11`). Pass variants adapt the throwing captures to the simulated ball target.

### CMU Database Terms & Attribution

Terms quoted from `mocap.cs.cmu.edu`:
> *"This dataset of motions is free for all uses."* / *"You may include this data in commercially-sold products, but you may not resell this data directly, even in converted form."*

Requested acknowledgement (keep with anything published from this project):
> *"The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."*

---

## Motion Reference Material (not redistributed)

Some hand-keyed action poses in `sim2rim/sim/motion.py` and `action_capture.py` (layup carry, floater off-arm,
screen stance, chest-pass follow-through) were tuned by measuring joint angles in a commercial Unity
animation pack (Studio33 Interactive Basketball) and in broadcast footage, using the offline tools under
`tools/realism/`. Only hand-written numeric pose parameters live in this repository; no animation data, meshes,
frames or converted clips from those sources are committed, bundled in the Docker image, or downloaded at runtime.
All motion data that ships with sim2rim is the CMU set described above.

---

## Generated Graphics

Team names, emblems, wordmarks, sponsor panels, banners, kit lettering, and floor surfaces are drawn by `sim2rim/assets/naming.py`, `sim2rim/assets/logos.py`, `sim2rim/assets/kits.py`, and `sim2rim/assets/floors.py` from random syllables and procedural geometry. Blocklists filter names that collide with real cities, clubs, brands, or three-letter club codes; the lists are best-effort, so review generated names before publishing a dataset.

---

## Human Bodies (MakeHuman CC0 Data & MPFB 2.0.18)

| Asset | Source | License | Used For |
| :--- | :--- | :--- | :--- |
| `mpfb-2.0.18.zip` (SHA-256 `c075b3e9…`) → `assets/addons/mpfb_src/data/` | https://extensions.blender.org/add-ons/mpfb/ | **Data (base mesh, targets, rigs, weights): CC0-1.0**; MPFB *code*: **GPL-3.0** | Base mesh `3dobjs/base.obj`, macro targets (`targets/macrodetails/**`), game-engine rig + skin weights (`rigs/standard/*.game_engine.json`) |
| `makehuman_system_assets_cc0.zip` | https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html | **CC0-1.0** | Skins (young/middle-age × african/asian/caucasian), hair (`short01/02/04`, `afro01`, `ponytail01`, `braid01`), eyebrows, eyelashes, eyes + iris textures, sneakers |
| `skins01_cc0.zip`, `skins02_cc0.zip` | https://static.makehumancommunity.org/assets/assetpacks/skins01.html, `skins02.html` | **CC0-1.0** | Extra skins (`mindfront` African middle-age male, Aksel) |
| `hair01_cc0.zip` | https://static.makehumancommunity.org/assets/assetpacks/hair01.html | **CC0-1.0** | Hair (`cortu_short_messy_hair`, `rehmanpolanski_hair_bun_brown`, `elvs_french_braid_variation`) |

These packs are baked into the prebuilt Docker image (`docker/Dockerfile`) or downloaded locally to `assets/mh_data/data/` via `tools/mpfb/setup.sh`.

When MPFB is installed, `sim2rim/render/mpfb_bake.py` invokes MPFB's `HumanService` inside Blender once per body variant to fit hair, eyebrows, eyelashes, eyes, and shoes and caches plain NumPy arrays in `assets/humans/v5x_*.npz`; rendering itself does not require MPFB once cached. Without MPFB (`--no-mpfb`, or when the extension is absent), the pure-NumPy path in `sim2rim/assets/humans.py` parses the CC0 base data directly (identical body shape to <0.1 mm, without hair cards or photographic skin textures). Engine-only simulation (`sim2rim simulate`) requires neither Blender nor MakeHuman data.
