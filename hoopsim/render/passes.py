"""Render passes: BVH ray-cast visibility/amodal labels, Workbench ID pass, and auto-exposure metering."""
from __future__ import annotations

import json
import math
import os

import bpy
import numpy as np

from hoopsim.camera import distort_pixels, project
from hoopsim.core.geom import srgb_to_linear
from hoopsim.core.skeleton import J
from hoopsim.render.bl_dsl import get_verts, is_occluder_excluded, temp_scene_overrides
from hoopsim.render.card_alpha import ALPHA_CUT, face_alpha_coverage, polygon_uv_at, sample_alpha

KP_TOL = np.full(len(J), 0.12)
for _n in ("pelvis", "spine", "chest", "neck", "l_hip", "r_hip", "l_shoulder", "r_shoulder"):
    KP_TOL[J[_n]] = 0.32
for _n in ("l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe"):
    KP_TOL[J[_n]] = 0.10


ALPHA_CARD_KINDS = ("hair", "eyebrows", "eyelashes")  # card_material(): texture alpha cuts the quads in RGB
_ID_CUT_ATTR, _ID_CUT_GROUP = "hoopsim_id_cut", "HoopsimIdAlphaCut"


def _cast_ray_to_point(scene, deps, origin: tuple[float, float, float], point, dist_bias: float = 0.0, cards=None):
    """First hit towards `point`; with `cards`, hits on transparent texels of alpha-cut cards are passed through."""
    cx, cy, cz = origin
    dx, dy, dz = float(point[0]) - cx, float(point[1]) - cy, float(point[2]) - cz
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    inv = 1.0 / dist if dist > 1e-9 else 0.0
    d = (dx * inv, dy * inv, dz * inv)
    hit, loc, _nrm, idx, hob, _mat = scene.ray_cast(deps, origin, d, distance=dist + dist_bias)
    if cards is not None:
        o, travelled = origin, 0.0
        for _ in range(16):
            if not (hit and cards.transparent(hob, idx, loc)):
                break
            travelled += math.sqrt(sum((float(loc[i]) - o[i]) ** 2 for i in range(3))) + 1e-4
            remaining = dist + dist_bias - travelled
            if remaining <= 0:
                hit = False
                break
            o = tuple(float(loc[i]) + d[i] * 1e-4 for i in range(3))
            hit, loc, _nrm, idx, hob, _mat = scene.ray_cast(deps, o, d, distance=remaining)
    return hit, loc, hob, dist


def _alpha_image(ob):
    """Image whose Alpha output drives the material's Alpha (card_material / decal_material), if any."""
    for slot in ob.material_slots:
        nt = getattr(slot.material, "node_tree", None)
        if nt is None:
            continue
        for link in nt.links:
            if (link.from_node.type == "TEX_IMAGE" and link.from_socket.name == "Alpha" and link.to_socket.name == "Alpha"
                    and link.from_node.image is not None):
                return link.from_node.image
    return None


def card_alpha_sources(objs, kinds=ALPHA_CARD_KINDS) -> dict[str, dict]:
    """Per alpha-cut card object: texture alpha (Blender row order) and loop topology/UVs of its mesh.

    Optional refinement: on any API surprise it logs and returns {} (cards then act as solid quads, as before)."""
    try:
        return _card_alpha_sources(objs, kinds)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        print(f"[hoopsim] card alpha unavailable ({exc!r}); treating hair/brow/lash cards as solid", flush=True)
        return {}


def _card_alpha_sources(objs, kinds) -> dict[str, dict]:
    out, images = {}, {}
    for ob in objs:
        if ob.type != "MESH" or ob.get("hoopsim_card") not in kinds or (img := _alpha_image(ob)) is None:
            continue
        key = img.as_pointer()
        if key not in images:
            images[key] = None
            n_px = len(img.pixels) if getattr(img, "alpha_mode", "STRAIGHT") != "NONE" else 0  # len() loads the buffer
            w, h = img.size
            if n_px and w * h and n_px // (w * h) == 4:
                px = np.empty(n_px, np.float32)
                img.pixels.foreach_get(px)
                alpha = px.reshape(h, w, 4)[..., 3].copy()
                images[key] = alpha if float(alpha.min()) < ALPHA_CUT else None
        me = ob.data
        if images[key] is None or not me.uv_layers or not len(me.polygons):
            continue
        nl, npoly = len(me.loops), len(me.polygons)
        uv, lv = np.empty(nl * 2, np.float32), np.empty(nl, np.int32)
        ls, lt = np.empty(npoly, np.int32), np.empty(npoly, np.int32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        me.loops.foreach_get("vertex_index", lv)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        out[ob.name] = dict(ob=ob, alpha=images[key], loop_start=ls, loop_total=lt, loop_vert=lv,
                            loop_uv=uv.reshape(-1, 2), n_verts=len(me.vertices))
    return out


class CardAlphaTest:
    """Decides whether a ray hit on an alpha-cut card lands on a transparent texel (evaluated mesh, cached per frame)."""

    def __init__(self, cards: dict[str, dict], deps):
        self.cards, self.deps, self._world = cards, deps, {}

    def new_frame(self) -> None:
        self._world.clear()

    def _positions(self, name: str, info: dict) -> np.ndarray:
        if (P := self._world.get(name)) is None:
            oe = info["ob"].evaluated_get(self.deps)
            me = oe.to_mesh()
            try:
                P = get_verts(me, np.float64) if len(me.vertices) == info["n_verts"] else np.zeros((0, 3))
            finally:
                oe.to_mesh_clear()
            M = np.array(oe.matrix_world)
            P = self._world[name] = P @ M[:3, :3].T + M[:3, 3]
        return P

    def transparent(self, hob, idx, loc) -> bool:
        info = self.cards.get(hob.name) if hob is not None else None
        if info is None or not 0 <= idx < len(info["loop_start"]):
            return False
        P = self._positions(hob.name, info)
        if not len(P):
            return False
        s, n = int(info["loop_start"][idx]), int(info["loop_total"][idx])
        uv = polygon_uv_at(P[info["loop_vert"][s:s + n]], info["loop_uv"][s:s + n], tuple(loc))
        return float(sample_alpha(info["alpha"], uv)) < ALPHA_CUT


def id_alpha_cuts(objs) -> tuple[list, list]:
    """ID-pass handling of alpha-cut cards: (objects to hide, [(hair object, faces to drop)]).

    Workbench's flat OBJECT colour cannot alpha-test, so the full quads would be drawn. Eyebrows/eyelashes lie on the
    face (same ID) and are hidden; hair drops faces whose mean texture alpha is below 50%."""
    cards = card_alpha_sources(objs)
    hide = [info["ob"] for info in cards.values() if info["ob"].get("hoopsim_card") != "hair"]
    cuts = []
    for info in cards.values():
        if info["ob"].get("hoopsim_card") == "hair":
            drop = face_alpha_coverage(info["alpha"], info["loop_total"], info["loop_uv"]) < ALPHA_CUT
            if drop.any():
                cuts.append((info["ob"], drop))
    return hide, cuts


def label_frame_range(ctx) -> tuple[int, int]:
    """0-based, half-open range of frames `label_pass` records (matches each record's "frame")."""
    T = ctx.n_frames
    return (ctx.frame_start - 1 if ctx.frame_start else 0), (min(ctx.frame_end, T) if ctx.frame_end else T)


def id_colors(people, ball, hoops, floor) -> dict[str, tuple[int, int, int]]:
    table: dict[str, tuple[int, int, int]] = {}
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ob.color = (0.0, 0.0, 0.0, 1.0)
    vals = [(r, g, b) for r in range(20, 256, 47) for g in range(20, 256, 47) for b in range(20, 256, 47)]
    np.random.default_rng(3).shuffle(vals)
    idx = 0

    def assign(ob, key: str) -> None:
        nonlocal idx
        if key not in table:
            table[key], idx = vals[idx], idx + 1
        c = srgb_to_linear(np.array(table[key]) / 255.0)
        ob.color = (float(c[0]), float(c[1]), float(c[2]), 1.0)

    for pe in people:
        for ob in pe["objs"]:
            assign(ob, f"person_{pe['pid']}")
    assign(ball, "ball")
    for key, ob in hoops.items():
        assign(ob, key)
    assign(floor, "floor")
    return table


def label_pass(ctx, people, ball, hoops) -> list[dict]:
    s, deps = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    cfg, gt, T = ctx.cfg, ctx.gt, ctx.n_frames
    Wpx, Hpx = cfg["width"], cfg["height"]
    K, R, t, joints, cam_pos = gt["cam_K"], gt["cam_R"], gt["cam_t"], gt["joints"], gt["cam_pos"]
    lenses, rng = (gt["dist_coeffs"] if "dist_coeffs" in gt else None), np.random.default_rng(1)

    groups = {ob.name: f"person_{pe['pid']}" for pe in people for ob in pe["objs"]}
    groups[ball.name] = "ball"
    groups.update({ob.name: k for k, ob in hoops.items()})
    skinned = {n for n in groups if any(m.type == "ARMATURE" for m in bpy.data.objects[n].modifiers)}
    local = {n: get_verts(bpy.data.objects[n].data) for n in groups if n not in skinned}
    person_bbox_objs = [[ob for i, ob in enumerate(pe["objs"]) if i == 0 or (
        not ob.get("hoopsim_decal") and ob.get("hoopsim_card") not in ("eyes", "eyelashes", "eyebrows"))] for pe in people]
    landmarks, overrides = {}, {}
    if "rig_positions" not in gt:
        for pe in people:
            if pe["objs"]:
                if "landmarks" in pe["objs"][0]:
                    landmarks[pe["pid"]] = json.loads(pe["objs"][0]["landmarks"])
                if "kp_override" in pe["objs"][0]:
                    overrides[pe["pid"]] = json.loads(pe["objs"][0]["kp_override"])

    bench = [ob for ob in bpy.data.objects if ob.get("ignore_category")]
    samples = {}
    for ob in bench:
        if ob.data.name not in samples:
            verts = ob.data.vertices
            samples[ob.data.name] = np.array([tuple(verts[int(i)].co) for i in np.linspace(0, len(verts) - 1, 16, dtype=int)])

    hidden = [(ob, ob.hide_viewport) for ob in bpy.data.objects if is_occluder_excluded(ob, ctx.glass)]
    for ob, _ in hidden:
        ob.hide_viewport = True
    card_srcs = card_alpha_sources([ob for pe in people for ob in pe["objs"]])
    cards = CardAlphaTest(card_srcs, deps) if card_srcs else None

    (f0, f1), head_top_idx, out_frames = label_frame_range(ctx), J["head_top"], []
    try:
        for fi in range(f0, f1):
            s.frame_set(fi + 1)
            if cards is not None:
                cards.new_frame()
            Kf, Rf, tf = K[fi], R[fi], t[fi]
            origin = tuple(float(x) for x in cam_pos[fi])
            rec = {"frame": fi, "objects": {}, "sideline_people": []}

            def proj(X):
                uv, z = project(Kf, Rf, tf, X)
                on_sensor = (uv >= 0).all(1) & (uv < [Wpx, Hpx]).all(1)
                if lenses is not None:
                    uv = distort_pixels(Kf, uv, lenses[fi])
                return uv, z, (z > 0.05) & on_sensor & (uv >= 0).all(1) & (uv < [Wpx, Hpx]).all(1)

            def world_verts(ob):
                oe = ob.evaluated_get(deps)
                M = np.array(oe.matrix_world)
                if ob.name in skinned:
                    me = oe.to_mesh()
                    P = get_verts(me)
                    oe.to_mesh_clear()
                else:
                    P = local[ob.name]
                return P @ M[:3, :3].T + M[:3, 3]

            def record(key: str, P, n_samples: int, kps=None, tol=None):
                uv, z, visible = proj(P)
                front = z > 0.05
                if not np.any(front):
                    rec["objects"][key] = dict(in_view=False)
                    return
                uvf, inside = uv[front], visible[front]
                x0, y0 = uvf.min(0)
                x1, y1 = uvf.max(0)
                d = dict(in_view=bool(np.any(inside)), bbox_amodal=[float(x0), float(y0), float(x1), float(y1)],
                         truncation=float(1 - inside.mean()), depth=float(np.median(z[front])))
                if np.any(inside):
                    cand = np.where(front)[0][inside]
                    vis = occ = 0
                    for p in P[cand[rng.choice(len(cand), min(n_samples, len(cand)), replace=False)]]:
                        hit, loc, hob, _ = _cast_ray_to_point(s, deps, origin, p, -0.01, cards)
                        if not hit:
                            vis += 1
                        elif groups.get(hob.name) == key:
                            if sum((float(loc[i]) - float(p[i])) ** 2 for i in range(3)) < 0.0009:
                                vis += 1
                        else:
                            occ += 1
                    d["occlusion"], d["n_samples"] = float(occ / max(vis + occ, 1)), int(vis + occ)
                if kps is not None:
                    _, _, kin = proj(kps)
                    cx, cy, cz = origin
                    kv = []
                    for i, p in enumerate(kps):
                        if not kin[i]:
                            kv.append(0)
                        else:
                            hit, loc, hob, dist = _cast_ray_to_point(s, deps, origin, p, cards=cards)
                            if not hit:
                                kv.append(2)
                            else:
                                g = groups.get(hob.name)
                                dd = dist - math.sqrt((float(loc[0]) - cx) ** 2 + (float(loc[1]) - cy) ** 2 + (float(loc[2]) - cz) ** 2)
                                kv.append(2 if ((g == key and (dd < (0.16 if tol is None else tol[i]) or (i == head_top_idx and hob.get("hoopsim_card") == "hair")))
                                                or (g is None and dd < 0.05)) else 1)
                    d["kp_vis"] = kv
                rec["objects"][key] = d

            for ob in bench:
                M = np.asarray(ob.evaluated_get(deps).matrix_world)
                corners = np.asarray(ob.bound_box) @ M[:3, :3].T + M[:3, 3]
                uv, z, _ = proj(corners)
                if z.max() <= 0.05 or (uv.max(0) < 0).any() or (uv.min(0) >= [Wpx, Hpx]).any():
                    continue
                surface = samples[ob.data.name] @ M[:3, :3].T + M[:3, 3]
                for pt in surface[proj(surface)[2]]:
                    hit, _, first, _ = _cast_ray_to_point(s, deps, origin, pt, 0.02, cards)
                    if hit and first.name == ob.name:
                        rec["sideline_people"].append(dict(category=ob["ignore_category"], corners=corners.tolist()))
                        break

            for k, pe in enumerate(people):
                parts, kps, kp3d = [world_verts(ob) for ob in person_bbox_objs[k]], joints[fi, k].copy(), {}
                if (lm := landmarks.get(pe["pid"])):
                    for jn, vids in lm.items():
                        kps[J[jn]] = parts[0][vids].mean(0)
                        kp3d[jn] = [round(float(x), 4) for x in kps[J[jn]]]
                if (ovr := overrides.get(pe["pid"])):
                    for jn, arr in ovr.items():
                        kps[J[jn]] = np.asarray(arr[fi])
                        kp3d[jn] = [round(float(x), 4) for x in arr[fi]]
                tol = KP_TOL.copy()
                for jn in (lm or {}):
                    tol[J[jn]] = 0.04
                record(f"person_{pe['pid']}", np.concatenate(parts), 40, kps=kps, tol=tol)
                if kp3d:
                    rec["objects"][f"person_{pe['pid']}"]["kp3d"] = kp3d

            record("ball", world_verts(ball), 24)
            for key, ob in hoops.items():
                if key.startswith(("rim", "backboard")):
                    record(key, world_verts(ob), 16)
            out_frames.append(rec)
            if fi % 50 == 0:
                ctx.log(f"labels frame {fi}/{T}")
    finally:
        for ob, prev_hidden in hidden:
            ob.hide_viewport = prev_hidden
    return out_frames


def _settable(obj, vals: dict) -> dict:
    """Drop (and log) settings this Blender build does not have; values are not probed (setting view_transform
    can reset `look`, so a probe-and-restore would not be side-effect free)."""
    missing = [k for k in vals if not hasattr(obj, k)]
    if missing:
        print(f"[hoopsim] ID pass: {type(obj).__name__} has no {', '.join(missing)}; left as is", flush=True)
    return {k: v for k, v in vals.items() if k not in missing}


def _id_cut_group():
    ng = bpy.data.node_groups.get(_ID_CUT_GROUP)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(_ID_CUT_GROUP, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    sel = ng.nodes.new("GeometryNodeInputNamedAttribute")
    sel.data_type, sel.inputs["Name"].default_value = "BOOLEAN", _ID_CUT_ATTR
    cut = ng.nodes.new("GeometryNodeDeleteGeometry")
    cut.domain = "FACE"
    ng.links.new(gi.outputs["Geometry"], cut.inputs["Geometry"])
    ng.links.new(sel.outputs["Attribute"], cut.inputs["Selection"])
    ng.links.new(cut.outputs["Geometry"], go.inputs["Geometry"])
    return ng


def _add_id_cut(ob, drop) -> object | None:
    """Render-only Geometry Nodes modifier deleting `drop` faces (viewport/ray casts keep the full mesh)."""
    mod = None
    try:
        attr = ob.data.attributes.get(_ID_CUT_ATTR) or ob.data.attributes.new(_ID_CUT_ATTR, "BOOLEAN", "FACE")
        attr.data.foreach_set("value", np.asarray(drop, bool))
        mod = ob.modifiers.new("hoopsim_id_alpha_cut", "NODES")
        mod.node_group = _id_cut_group()
        mod.show_viewport, mod.show_render = False, True
        return mod
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"[hoopsim] ID pass: alpha cut unavailable for {ob.name} ({exc!r}); drawing full cards", flush=True)
        if mod is not None:
            ob.modifiers.remove(mod)
        return None


def render_id_pass(frames_dir: str, hide, alpha_cuts=()) -> None:
    """Workbench flat-colour instance pass. `alpha_cuts`: [(object, faces to drop)] from `id_alpha_cuts`."""
    s = bpy.context.scene
    render = dict(engine="BLENDER_WORKBENCH", dither_intensity=0, use_motion_blur=False, film_transparent=True,
                  filepath=os.path.join(frames_dir, "id_"), resolution_percentage=100, use_compositing=False, use_sequencer=False)
    shading = dict(light="FLAT", color_type="OBJECT", show_object_outline=False, show_cavity=False, show_shadows=False,
                   show_specular_highlight=False, show_xray=False, use_dof=False)
    settings = [
        (s.render, render),
        (s.display.shading, shading),
        (s.display, dict(render_aa="OFF")),
        (s.view_settings, dict(view_transform="Standard", look="None", exposure=0, gamma=1, use_curve_mapping=False)),
        (s.render.image_settings, dict(file_format="PNG", color_mode="RGBA", color_depth="8", compression=15,
                                       color_management="FOLLOW_SCENE")),
    ]
    if getattr(s.display_settings, "display_device", "sRGB") != "sRGB":  # factory default; only touched if changed
        settings.insert(0, (s.display_settings, dict(display_device="sRGB")))
    settings = [(obj, _settable(obj, vals)) for obj, vals in settings]
    mods = []
    try:
        for ob, drop in alpha_cuts:
            if (mod := _add_id_cut(ob, drop)) is not None:
                mods.append((ob, mod))
        with temp_scene_overrides(settings, hide=hide):
            bpy.ops.render.render(animation=True)
    finally:
        for ob, mod in mods:
            ob.modifiers.remove(mod)
            if (attr := ob.data.attributes.get(_ID_CUT_ATTR)) is not None:
                ob.data.attributes.remove(attr)


def auto_exposure(ctx, s) -> None:
    rc = ctx.cfg["render"]
    if not rc.get("auto_exposure", True):
        return
    base = {"arena": 0.43, "gym": 0.41, "practice": 0.41, "outdoor": 0.43}.get(ctx.cfg["env"]["type"], 0.42)
    target = rc.get("exposure_target", base) * 2 ** (0.35 * rc.get("exposure", 0.0))
    tmp = os.path.join(ctx.clip_dir, f"_meter_{os.getpid()}.png")  # unique: label/RGB processes may share clip_dir
    ox, oy = getattr(ctx, "overscan", None) or (0, 0)
    sample_t = (
        (s.eevee, {"taa_render_samples": min(s.eevee.taa_render_samples, 6)})
        if s.render.engine == "BLENDER_EEVEE"
        else (s.cycles, {"samples": 6, "use_denoising": False})
    )
    settings = [(s.render, dict(resolution_percentage=20, use_motion_blur=False, filepath=tmp)),
                (s.render.image_settings, dict(file_format="PNG")), sample_t]
    s.frame_set(max(1, ctx.n_frames // 2))
    try:
        with temp_scene_overrides(settings):
            slope, prev = 0.10, None
            for it in range(5):
                if it == 0:
                    bpy.ops.render.render(write_still=True)
                else:
                    bpy.data.images["Render Result"].save_render(tmp, scene=s)
                img = bpy.data.images.load(tmp, check_existing=False)
                px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
                img.pixels.foreach_get(px)
                ww, hh = int(img.size[0]), int(img.size[1])
                bpy.data.images.remove(img)
                lum = np.clip(px.reshape(hh, ww, 4)[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0, 1)
                if ox or oy:  # meter the W x H frame only, not the lens-distortion overscan border
                    x0 = int(round(ox * ww / (ctx.cfg["width"] + 2 * ox)))
                    y0 = int(round(oy * hh / (ctx.cfg["height"] + 2 * oy)))
                    lum = lum[y0:hh - y0, x0:ww - x0]
                    hh, ww = lum.shape
                m = float(0.5 * lum.mean() + 0.5 * lum[hh // 4: hh - hh // 4, ww // 4: ww - ww // 4].mean())
                if ctx.cfg["env"]["type"] == "outdoor":
                    c, fi = ctx.court, s.frame_current - 1
                    x, y = np.meshgrid(np.linspace(-c.half_length, c.half_length, 45), np.linspace(-c.half_width, c.half_width, 25))
                    uv, z = project(ctx.gt["cam_K"][fi], ctx.gt["cam_R"][fi], ctx.gt["cam_t"][fi], np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))))
                    uv *= [ww / ctx.cfg["width"], hh / ctx.cfg["height"]]
                    if (ok := (z > 0) & ((uv >= 0) & (uv < [ww, hh])).all(axis=1)).any():
                        xx, yy = uv[ok].astype(int).T
                        m = float(0.85 * lum[hh - 1 - yy, xx].mean() + 0.15 * m)
                if prev is not None and abs(prev[1]) > 0.05:
                    slope = float(np.clip((m - prev[0]) / prev[1], 0.03, 0.25))
                ctx.log(f"auto exposure: mean {m:.3f} target {target:.3f} exposure {s.view_settings.exposure:+.2f}")
                if abs(m - target) < 0.015:
                    break
                ev = float(np.clip((target - m) / slope, -2.0, 2.0))
                prev = (m, ev)
                s.view_settings.exposure += ev
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
