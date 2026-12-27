"""Export real MuJoCo 3D visual meshes, textures, rigid-body poses, and step-by-step Rollout chunks for Three.js WebGL."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco
import numpy as np
from PIL import Image
import trimesh

if '/workspace/emb_env/LIBERO' not in sys.path:
    sys.path.insert(0, '/workspace/emb_env/LIBERO')

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

ROOT = Path('/workspace/embodiq')
NPZ_ROOT = ROOT / 'results' / 'sample_videos_n10'
OUT_DIRS = [ROOT / 'src' / 'embodiq' / 'web' / 'static' / 'replays3d', ROOT / 'demo' / 'replays3d']

FEATURED_EPISODES = [
    (3, 6),
    (3, 1),
    (0, 4),
    (9, 4),
    (9, 8),
]


def _save_texture_jpg(m, tex_id: int, fname: str) -> bool:
    if tex_id < 0 or tex_id >= m.ntex:
        return False
    h = int(m.tex_height[tex_id])
    w = int(m.tex_width[tex_id])
    c = int(m.tex_nchannel[tex_id]) if hasattr(m, 'tex_nchannel') else 3
    adr = int(m.tex_adr[tex_id])
    raw = np.asarray(m.tex_data[adr: adr + h * w * c], dtype=np.uint8)
    if raw.size != h * w * c:
        return False
    img_arr = raw.reshape((h, w, c))
    mode = 'RGBA' if c == 4 else ('RGB' if c == 3 else 'L')
    img = Image.fromarray(img_arr, mode=mode).convert('RGB')
    if max(w, h) > 512:
        img.thumbnail((512, 512), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=86, optimize=True)
    jpg_bytes = buf.getvalue()
    for out_dir in OUT_DIRS:
        (out_dir / fname).write_bytes(jpg_bytes)
    return True


def _primitive_trimesh(gtype: int, size: np.ndarray) -> trimesh.Trimesh | None:
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return trimesh.creation.box(extents=[2.0 * sx, 2.0 * sy, 2.0 * sz])
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return trimesh.creation.cylinder(radius=sx, height=2.0 * sy, sections=20)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return trimesh.creation.capsule(radius=sx, height=2.0 * sy, count=[12, 12])
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return trimesh.creation.icosphere(subdivisions=2, radius=sx)
    return None


def _extract_mujoco_mesh(m, mesh_id: int, max_faces: int = 9000) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    v_adr = int(m.mesh_vertadr[mesh_id])
    v_num = int(m.mesh_vertnum[mesh_id])
    f_adr = int(m.mesh_faceadr[mesh_id])
    f_num = int(m.mesh_facenum[mesh_id])
    verts = np.asarray(m.mesh_vert[v_adr: v_adr + v_num], dtype=np.float32)
    faces = np.asarray(m.mesh_face[f_adr: f_adr + f_num], dtype=np.int32)

    tc_adr = int(m.mesh_texcoordadr[mesh_id]) if hasattr(m, 'mesh_texcoordadr') else -1
    if tc_adr >= 0 and hasattr(m, 'mesh_texcoord') and m.mesh_texcoord.shape[0] > 0:
        tc_num = int(m.mesh_texcoordnum[mesh_id])
        tcoords = np.asarray(m.mesh_texcoord[tc_adr: tc_adr + tc_num], dtype=np.float32)
        ftc = np.asarray(m.mesh_facetexcoord[f_adr: f_adr + f_num], dtype=np.int32)
        # Keep exact UV face corners without vertex clustering so wood/basket/bowl textures never streak across UV seams
        exp_v = verts[faces.reshape(-1)].astype(np.float32)
        exp_uv = tcoords[ftc.reshape(-1)].copy().astype(np.float32)
        exp_uv[:, 1] = 1.0 - exp_uv[:, 1]
        exp_f = np.arange(f_num * 3, dtype=np.uint32).reshape((-1, 3))
        return exp_v, exp_f, exp_uv

    if f_num > max_faces:
        bbox = np.ptp(verts, axis=0)
        pitch = float(np.max(bbox)) / 56.0 if np.max(bbox) > 0 else 0.003
        grid_idx = np.floor((verts - verts.min(axis=0)) / max(pitch, 1e-5)).astype(np.int64)
        _, inv = np.unique(grid_idx, axis=0, return_inverse=True)
        new_v = np.zeros((inv.max() + 1, 3), dtype=np.float32)
        counts = np.bincount(inv).astype(np.float32)[:, None]
        np.add.at(new_v, inv, verts)
        new_v /= np.maximum(counts, 1.0)
        nf = inv[faces]
        keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        return new_v, nf[keep].astype(np.uint32), None

    return verts, faces.astype(np.uint32), None


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float32)
    if len(faces) == 0:
        return normals
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(norms, 1e-8)
    return normals


def _mat_to_quat_xyzw(mat9: np.ndarray) -> list[float]:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(mat9, dtype=np.float64))
    # MuJoCo returns (w, x, y, z) -> convert to Three.js (x, y, z, w)
    return [round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 4), round(float(q[0]), 4)]


def export_scene(env, task_id: int, task_desc: str) -> tuple[dict, bytes, list[int]]:
    m = env.sim.model._model
    d = env.sim.data._data
    mujoco.mj_forward(m, d)

    vis_geoms = [i for i in range(m.ngeom) if int(m.geom_group[i]) in (1, 2)]
    tex_cache: dict[int, int] = {}
    textures: list[str] = []
    mesh_cache: dict[tuple[str, int], dict] = {}
    bin_chunks: list[bytes] = []
    byte_offset = 0

    def push_bytes(arr: np.ndarray) -> tuple[int, int]:
        nonlocal byte_offset
        raw = arr.tobytes()
        pad = (4 - (len(raw) % 4)) % 4
        if pad:
            raw += b'\x00' * pad
        off = byte_offset
        bin_chunks.append(raw)
        byte_offset += len(raw)
        return off, len(arr)

    geoms_meta = []
    dynamic_geoms: list[int] = []

    for gid in vis_geoms:
        bid = int(m.geom_bodyid[gid])
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f'body_{bid}'
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f'geom_{gid}'
        gtype = int(m.geom_type[gid])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue  # Skip infinite floor plane; workspace tabletop stands cleanly like RUA
        is_bg = (bid == 0)
        if is_bg and ('wall' in gname.lower() or gtype == int(mujoco.mjtGeom.mjGEOM_MESH)):
            # Exclude huge off-table background room walls/kitchen clutter so tabletop & robot are crisp and fast
            continue

        matid = int(m.geom_matid[gid])
        rgba = (m.mat_rgba[matid] if matid >= 0 else m.geom_rgba[gid]).astype(float).tolist()
        rgba = [round(x, 3) for x in rgba]
        tex_idx = None
        if matid >= 0:
            tid = int(m.mat_texid[matid, 1]) if m.mat_texid.ndim == 2 else int(m.mat_texid[matid])
            if tid >= 0:
                if tid not in tex_cache:
                    fname = f'task{task_id}_tex{len(textures)}.jpg'
                    if _save_texture_jpg(m, tid, fname):
                        tex_cache[tid] = len(textures)
                        textures.append(fname)
                tex_idx = tex_cache.get(tid)

        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[gid])
            if mid < 0:
                continue
            mkey = ('mesh', mid)
            if mkey not in mesh_cache:
                verts, faces, uvs = _extract_mujoco_mesh(m, mid, max_faces=9000)
                if len(faces) == 0:
                    continue
                norms = _compute_vertex_normals(verts, faces)
                v_off, v_cnt = push_bytes(verts.astype(np.float32))
                n_off, _ = push_bytes(norms.astype(np.float32))
                uv_off = push_bytes(uvs.astype(np.float32))[0] if uvs is not None else None
                f_off, f_cnt = push_bytes(faces.astype(np.uint32).reshape(-1))
                mesh_cache[mkey] = {
                    'v_off': v_off, 'v_cnt': v_cnt, 'n_off': n_off, 'uv_off': uv_off,
                    'f_off': f_off, 'f_cnt': f_cnt,
                }
            buf_ref = mesh_cache[mkey]
        else:
            tm = _primitive_trimesh(gtype, m.geom_size[gid])
            if tm is None:
                continue
            verts = np.asarray(tm.vertices, dtype=np.float32)
            faces = np.asarray(tm.faces, dtype=np.uint32)
            norms = _compute_vertex_normals(verts, faces)
            # Box UV mapping for textured table top
            uvs = None
            if tex_idx is not None:
                mn, mx = verts.min(axis=0), verts.max(axis=0)
                span = np.maximum(mx - mn, 1e-5)
                uvs = ((verts[:, :2] - mn[:2]) / span[:2]).astype(np.float32)
            v_off, v_cnt = push_bytes(verts)
            n_off, _ = push_bytes(norms)
            uv_off = push_bytes(uvs)[0] if uvs is not None else None
            f_off, f_cnt = push_bytes(faces.reshape(-1))
            buf_ref = {'v_off': v_off, 'v_cnt': v_cnt, 'n_off': n_off, 'uv_off': uv_off, 'f_off': f_off, 'f_cnt': f_cnt}

        is_static = bname in {'world', 'table', 'living_room_table_col', 'mount0_torso', 'mount0_pedestal', 'wine_rack_1_main', 'white_cabinet_1_base', 'microwave_1_main'}
        if not is_static:
            dynamic_geoms.append(gid)

        # Polish tabletop wood color fallback if texture has neutral white multiplier
        if 'table_leg' in gname and tex_idx is None:
            rgba = [0.76, 0.68, 0.56, 1.0]
        elif 'akita_black_bowl' in bname and tex_idx is None:
            rgba = [0.16, 0.16, 0.18, 1.0]

        geoms_meta.append({
            'gid': gid,
            'body': bname,
            'name': gname,
            'dynamic': not is_static,
            'rgba': rgba,
            'tex': tex_idx,
            'pos': [round(float(x), 4) for x in d.geom_xpos[gid]],
            'quat': _mat_to_quat_xyzw(d.geom_xmat[gid]),
            **buf_ref,
        })

    # Compute agentview camera pose & table center for Three.js presets
    table_z = 0.88
    for g in geoms_meta:
        if 'table' in g['body']:
            table_z = max(table_z, g['pos'][2])
    cameras = {}
    for cname in ('agentview', 'frontview', 'sideview', 'birdview'):
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cname)
        if cid >= 0:
            cameras[cname] = {
                'pos': [round(float(x), 4) for x in d.cam_xpos[cid]],
                'quat': _mat_to_quat_xyzw(d.cam_xmat[cid]),
            }

    scene_doc = {
        'schema': 'embodiq/scene3d/1',
        'task_id': task_id,
        'task_description': task_desc,
        'bin_file': f'scene_task{task_id}.bin',
        'target': [0.02, 0.0, round(float(table_z + 0.08), 3)],
        'cameras': cameras,
        'textures': textures,
        'geoms': geoms_meta,
    }
    return scene_doc, b''.join(bin_chunks), dynamic_geoms


def extract_method_trajectory(env, npz_path: Path, dynamic_geoms: list[int], stride: int = 2) -> dict:
    m = env.sim.model._model
    d = env.sim.data._data
    with np.load(npz_path, allow_pickle=False) as z:
        sim_states = z['sim_states']
        actions = z['actions']
        proprio = z['proprio']
        query_t = z['query_t']
        query_lat = z['query_latency_s']
        num_valid = z['num_valid']

    total_steps = int(len(actions))
    sample_indices = list(range(0, len(sim_states), stride))
    if sample_indices[-1] != len(sim_states) - 1:
        sample_indices.append(len(sim_states) - 1)

    frames = []
    nq, nv = int(m.nq), int(m.nv)
    for idx in sample_indices:
        st = sim_states[idx]
        # robosuite flattened state starts with time (1 scalar), then qpos (nq), then qvel (nv) if len == 1+nq+nv
        offset = 1 if len(st) == (1 + nq + nv) else 0
        d.qpos[:] = st[offset: offset + nq]
        mujoco.mj_kinematics(m, d)
        frame_poses = []
        for gid in dynamic_geoms:
            pos = d.geom_xpos[gid]
            quat = _mat_to_quat_xyzw(d.geom_xmat[gid])
            frame_poses.extend([round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4), *quat])
        frames.append(frame_poses)

    def pose_from_proprio(p_row: np.ndarray) -> dict:
        # proprio: [eef_x, eef_y, eef_z, axis_angle_x, y, z, gripper_q0, gripper_q1]
        grip_cm = round(float(abs(p_row[6]) + abs(p_row[7])) * 100.0, 2) if len(p_row) >= 8 else 0.0
        return {
            'xyz_cm': [round(float(p_row[0]) * 100.0, 1), round(float(p_row[1]) * 100.0, 1), round(float(p_row[2]) * 100.0, 1)],
            'rpy_rad': [round(float(p_row[3]), 2), round(float(p_row[4]), 2), round(float(p_row[5]), 2)],
            'gripper_cm': grip_cm,
        }

    turns = []
    for qi, t0 in enumerate(query_t.tolist()):
        t_start = int(t0)
        t_end = int(query_t[qi + 1]) - 1 if (qi + 1) < len(query_t) else max(0, total_steps - 1)
        seg = actions[t_start: t_end + 1]
        net_delta = seg.sum(axis=0) if len(seg) else np.zeros(7)
        grip_val = float(seg[-1, 6]) if len(seg) else 0.0
        after_idx = min(len(proprio) - 1, t_end + 1)
        turns.append({
            'turn': qi + 1,
            'step_start': t_start,
            'step_end': t_end,
            'n_steps': int(max(1, t_end - t_start + 1)),
            'valid_chunk': int(num_valid[qi]) if qi < len(num_valid) else 8,
            'latency_ms': round(float(query_lat[qi]) * 1000.0, 1),
            'delta_xyz': [round(float(net_delta[0]), 2), round(float(net_delta[1]), 2), round(float(net_delta[2]), 2)],
            'delta_rpy': [round(float(net_delta[3]), 2), round(float(net_delta[4]), 2), round(float(net_delta[5]), 2)],
            'gripper_cmd': 'CLOSE' if grip_val > 0 else 'OPEN',
            'after': pose_from_proprio(proprio[after_idx]),
        })

    return {
        'total_steps': total_steps,
        'stride': stride,
        'frame_steps': sample_indices,
        'dynamic_geoms': dynamic_geoms,
        'start_pose': pose_from_proprio(proprio[0]),
        'turns': turns,
        'frames': frames,
    }


def main() -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()['libero_10']()
    by_task: dict[int, list[int]] = {}
    for tid, eidx in FEATURED_EPISODES:
        by_task.setdefault(tid, []).append(eidx)

    manifest_items = []
    for tid, ep_list in by_task.items():
        task_desc = suite.get_task(tid).language
        env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(tid), camera_heights=128, camera_widths=128)
        scene_doc, bin_bytes, dyn_geoms = export_scene(env, tid, task_desc)
        for out_dir in OUT_DIRS:
            (out_dir / f'scene_task{tid}.json').write_text(json.dumps(scene_doc, separators=(',', ':')), encoding='utf-8')
            (out_dir / f'scene_task{tid}.bin').write_bytes(bin_bytes)
        print(f'[3D EXPORT] Task {tid}: geoms={len(scene_doc["geoms"])}, dyn={len(dyn_geoms)}, bin={len(bin_bytes)/1024:.1f} KB, json={len(json.dumps(scene_doc))/1024:.1f} KB')

        for eidx in ep_list:
            fp_npz = NPZ_ROOT / 'fp16' / 'episodes' / 'libero_10' / f'task{tid}' / f'ep{eidx:03d}.npz'
            rtn_npz = NPZ_ROOT / 'rtn_uniform' / 'episodes' / 'libero_10' / f'task{tid}' / f'ep{eidx:03d}.npz'
            fp_traj = extract_method_trajectory(env, fp_npz, dyn_geoms, stride=2)
            rtn_traj = extract_method_trajectory(env, rtn_npz, dyn_geoms, stride=2)
            ep_doc = {
                'schema': 'embodiq/replay3d/1',
                'sample_id': f'libero_10:t{tid}:e{eidx}',
                'suite': 'libero_10',
                'task_id': tid,
                'episode_idx': eidx,
                'task_description': task_desc,
                'scene_json': f'scene_task{tid}.json',
                'methods': {
                    'fp16': {
                        'label': 'FP16 (Baseline)',
                        'success': True,
                        'video': f'/videos/task{tid}_ep{eidx:03d}_fp16.mp4',
                        **fp_traj,
                    },
                    'rtn_uniform': {
                        'label': 'RTN (W4G128)',
                        'success': False,
                        'video': f'/videos/task{tid}_ep{eidx:03d}_rtn.mp4',
                        **rtn_traj,
                    },
                },
            }
            ep_bytes = json.dumps(ep_doc, separators=(',', ':')).encode('utf-8')
            for out_dir in OUT_DIRS:
                (out_dir / f'task{tid}_ep{eidx:03d}.json').write_bytes(ep_bytes)
            print(f'  -> task{tid}_ep{eidx:03d}.json: {len(ep_bytes)/1024:.1f} KB (fp16={fp_traj["total_steps"]} steps/{len(fp_traj["turns"])} turns, rtn={rtn_traj["total_steps"]} steps/{len(rtn_traj["turns"])} turns)')
            manifest_items.append({
                'sample_id': f'libero_10:t{tid}:e{eidx}',
                'task_id': tid,
                'episode_idx': eidx,
                'task_description': task_desc,
                'file': f'task{tid}_ep{eidx:03d}.json',
                'scene': f'scene_task{tid}.json',
                'fp16_steps': fp_traj['total_steps'],
                'rtn_steps': rtn_traj['total_steps'],
            })
        env.close()

    manifest = {'schema': 'embodiq/replays3d_manifest/1', 'default_sample': 'libero_10:t3:e6', 'episodes': manifest_items}
    for out_dir in OUT_DIRS:
        (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[3D EXPORT] Completed all scenes & paired 3D episodes!')


if __name__ == '__main__':
    main()
