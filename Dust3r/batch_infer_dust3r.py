#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
import torch
import subprocess
import sys
from itertools import combinations

# Opzionale: abilita fallback automatico di operatori non supportati su MPS
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Scegli il device
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Configurazione thread: solo in CPU; evita set_num_interop_threads su Mac/MPS
if device == "cpu":
    try:
        torch.set_num_threads(min(8, os.cpu_count() or 8))
    except Exception as e:
        print(f"[WARN] set_num_threads non applicato: {e}")
else:
    print(f"Skipping thread configuration for device: {device}")

# DUSt3R
from typing import Any
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

import yaml
import cv2


# ====
# Utilità intrinseche
# ====

def load_intrinsics_yaml(path):
    """
    Carica intrinseche e distorsione da YAML in convenzione OpenCV.
    Restituisce:
    - K (3x3)
    - D (8,) in ordine OpenCV [k1, k2, p1, p2, k3, k4, k5, k6]
    - (width, height)
    """
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
        fx, fy = float(data['fx']), float(data['fy'])
        cx, cy = float(data['cx']), float(data['cy'])
        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=float)
        has_dist = int(data.get('has_dist_coeff', 0)) != 0
        if has_dist:
            k1 = float(data.get('dist_k0', 0.0))
            k2 = float(data.get('dist_k1', 0.0))
            p1 = float(data.get('dist_px', 0.0))
            p2 = float(data.get('dist_py', 0.0))
            k3 = float(data.get('dist_k2', 0.0))
            k4 = float(data.get('dist_k3', 0.0))
            k5 = float(data.get('dist_k4', 0.0))
            k6 = float(data.get('dist_k5', 0.0))
            D = np.array([k1, k2, p1, p2, k3, k4, k5, k6], dtype=float)
        else:
            D = np.zeros(8, dtype=float)
        width = int(data.get('img_width', 1280))
        height = int(data.get('img_height', 720))
        return K, D, (width, height)


def undistort_and_resize(img, K, D, target_width):
    """Undistort a 1280x720 (o formato originale) e poi ridimensiona mantenendo AR.
    Ritorna immagine, K ridimensionata e nuova size (w,h).
    """
    h, w = img.shape[:2]
    # Nuova camera senza distorsione alla risoluzione originale
    K_new, _ = cv2.getOptimalNewCameraMatrix(K.astype(np.float64), D.astype(np.float64), (w, h), 0)
    undist = cv2.undistort(img, K.astype(np.float64), D.astype(np.float64), None, K_new)

    # Ridimensiona a target_width mantenendo AR
    new_w = int(target_width)
    new_h = int(round(target_width * h / w))
    resized = cv2.resize(undist, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Scala K_new
    sx, sy = new_w / w, new_h / h
    K_scaled = K_new.copy()
    K_scaled[0, 0] *= sx
    K_scaled[1, 1] *= sy
    K_scaled[0, 2] *= sx
    K_scaled[1, 2] *= sy
    return resized, K_scaled, (new_w, new_h)


def scale_intrinsics(K, orig_size, new_size):
    if K is None:
        return None
    ow, oh = orig_size
    nw, nh = new_size
    sx, sy = nw / ow, nh / oh
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] *= sx
    K2[1, 2] *= sy
    return K2


# ====
# Utilità pose e allineamento
# ====

def load_pose_csv(csv_path):
    """
    Carica una matrice 4x4 con separatore whitespace (come il tuo 0001.csv).
    Restituisce T (4x4), R (3x3), t (3,).
    """
    M = np.loadtxt(csv_path)
    if M.shape == (4, 4):
        T = M
    elif M.size == 16:
        T = M.reshape(4, 4)
    else:
        raise ValueError(f"Formato pose non atteso in {csv_path}: shape {M.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    detR = np.linalg.det(R)
    if not np.isfinite(detR) or abs(detR - 1.0) > 1e-2:
        print(f"[WARN] det(R)={detR:.4f} per {csv_path} (atteso ~1.0)")
    return T, R, t


def ensure_convention(T, want="T_wc"):
    """
    Uniforma la convenzione di posa:
    - T_wc: world-from-camera (porta punti da camera a world)
    - T_cw: camera-from-world
    """
    T = to_4x4(T)
    if want == "T_wc":
        return T
    elif want == "T_cw":
        return np.linalg.inv(T)
    else:
        raise ValueError("want deve essere 'T_wc' o 'T_cw'")


def to_4x4(pose):
    """Converte pose in formato 4x4 numpy in modo sicuro."""
    if hasattr(pose, 'detach'):
        pose = pose.detach().cpu().numpy()
    pose = np.asarray(pose)
    if pose.shape == (3, 4):
        pose = np.vstack([pose, [0, 0, 0, 1]])
    return pose


def load_gt_pose(gt_file):
    """Carica una matrice 4x4 spazio-separata."""
    matrix = []
    with open(gt_file, 'r') as f:
        for line in f:
            row = [float(x) for x in line.strip().split()]
            if row:
                matrix.append(row)
    M = np.array(matrix, dtype=float)
    if M.shape != (4, 4):
        raise ValueError(f"GT file {gt_file} non è 4x4, shape={M.shape}")
    return M


def camera_center_from_pose(T):
    """Centro camera dal pose world_T_cam (convenzione DUSt3R)."""
    T = to_4x4(T)
    R = T[:3, :3]
    t = T[:3, 3]
    return (-R.T @ t).reshape(1, 3)


def centers_from_poses(poses):
    Cs = [camera_center_from_pose(T) for T in poses]
    return np.vstack(Cs) if Cs else np.zeros((0, 3))


def procrustes_alignment_scale(X, Y):
    """
    Allinea Y su X stimando scala, rotazione e traslazione (Horn-like).
    Ritorna s, R, t tali che Y_all = s R Y + t ~ X.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    muX, muY = X.mean(0), Y.mean(0)
    X0, Y0 = X - muX, Y - muY
    H = Y0.T @ X0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    s = np.sum(S) / np.sum(Y0**2)
    t = muX - s * (R @ muY)
    return s, R, t


def apply_similarity_to_pose(T, s, R0, t0):
    """
    Applica similarità ai centri camera e riconverte a world_T_cam.
    Non altera la rotazione della posa (agiamo solo sul centro/traslazione).
    """
    T = to_4x4(T)
    R = T[:3, :3].copy()
    t = T[:3, 3].copy()
    C = -R.T @ t
    Cp = s * (R0 @ C) + t0
    tp = -R @ Cp
    T2 = np.eye(4)
    T2[:3, :3] = R
    T2[:3, 3] = tp
    return T2


def transform_poses_to_first_camera(poses):
    """Rende tutte le pose relative alla prima immagine (world = cam1)."""
    if poses is None:
        return []
    try:
        n = len(poses)
    except TypeError:
        return []
    if n == 0:
        return []
    T0 = to_4x4(poses[0])
    T0inv = np.linalg.inv(T0)
    out = []
    for T in poses:
        out.append(T0inv @ to_4x4(T))
    return out


# ====
# Scelta immagini e coppie - MIGLIORATA
# ====

def list_images_for_camera(base_input_dir, camera_id):
    input_dir = os.path.join(base_input_dir, camera_id, "image")
    return sorted(glob.glob(os.path.join(input_dir, "*.png")))


def select_synchronized_images(base_input_dir, camera_ids, indices):
    per_cam = []
    all_paths = []
    for cam in camera_ids:
        imgs = list_images_for_camera(base_input_dir, cam)
        if not imgs:
            print(f"[WARN] Nessuna immagine per {cam}")
            per_cam.append([])
            continue
        chosen = [imgs[i] for i in indices if i < len(imgs)]
        print(f"[{cam}] Found {len(imgs)} images, selected {len(chosen)} synchronized frames")
        per_cam.append(chosen)
        all_paths += chosen
    return per_cam, all_paths


def make_enhanced_pairs_indices(per_cam_paths, all_image_paths, strategy='dense'):
    """
    Strategia migliorata per la creazione di coppie:
    - 'dense': Più coppie cross-camera per timestamp
    - 'temporal': Aggiunge coppie temporali consecutive
    - 'hybrid': Combina entrambe
    """
    path_to_idx = {p: i for i, p in enumerate(all_image_paths)}
    pairs = set()
    n_cams = len(per_cam_paths)
    if n_cams == 0:
        return list(pairs)

    n_t = min(len(lst) for lst in per_cam_paths)

    if strategy in ['dense', 'hybrid']:
        # Coppie cross-camera più dense per ogni timestamp
        for t in range(n_t):
            cam_imgs_at_t = []
            for ci in range(n_cams):
                if t < len(per_cam_paths[ci]):
                    img = per_cam_paths[ci][t]
                    cam_imgs_at_t.append((ci, path_to_idx[img]))

            # Tutte le combinazioni tra camere diverse allo stesso timestamp
            for i, (ci, ia) in enumerate(cam_imgs_at_t):
                for j, (cj, ib) in enumerate(cam_imgs_at_t):
                    if i < j:  # Evita duplicati
                        pairs.add(tuple(sorted((ia, ib))))

    if strategy in ['temporal', 'hybrid']:
        # Coppie temporali consecutive per ogni camera
        for ci in range(n_cams):
            for t in range(n_t - 1):
                if t < len(per_cam_paths[ci]) and t + 1 < len(per_cam_paths[ci]):
                    img_a = per_cam_paths[ci][t]
                    img_b = per_cam_paths[ci][t + 1]
                    ia, ib = path_to_idx[img_a], path_to_idx[img_b]
                    pairs.add(tuple(sorted((ia, ib))))

    print(f"Enhanced pairs strategy '{strategy}' created: {len(pairs)} pairs")
    return list(pairs)


def _extract_pair_indices(p):
    try:
        if isinstance(p, dict):
            i, j = p.get('idx1', p.get('i', None)), p.get('idx2', p.get('j', None))
            if i is not None and j is not None:
                return int(i), int(j)
        if isinstance(p, (tuple, list)):
            if len(p) >= 2:
                def _to_int(x):
                    import numpy as _np
                    if isinstance(x, (_np.ndarray,)):
                        x = x.flatten()[0]
                    return int(x)
                return _to_int(p[0]), _to_int(p[1])
        try:
            import numpy as _np
            if isinstance(p, _np.ndarray):
                flat = p.reshape(-1)
                if flat.size >= 2:
                    return int(flat[0]), int(flat[1])
        except Exception:
            pass
        i, j = getattr(p, 'idx1', None), getattr(p, 'idx2', None)
        if i is not None and j is not None:
            return int(i), int(j)
    except Exception:
        return None
    return None


# ====
# Pipeline principale - MIGLIORATA
# ====

def process_all_cameras_static(base_input_dir, base_output_dir, model, device,
                               camera_ids, indices,
                               target_width=512,  # Ridotto per migliore qualità
                               orig_size=(1280, 720),
                               Ks_by_camera=None, Ds_by_camera=None,
                               undistort=True,  # Abilitato
                               limit_pairs=True,
                               pair_strategy='hybrid',  # Nuova strategia
                               optimization_params=None):

    if optimization_params is None:
        optimization_params = {
            'niter': 2000,  # Più iterazioni
            'schedule': 'cosine',  # Scheduler migliore
            'lr': 0.01,  # Learning rate più alto
            'mode': GlobalAlignerMode.PointCloudOptimizer
        }

    per_cam_paths, all_image_paths = select_synchronized_images(base_input_dir, camera_ids, indices)
    if len(all_image_paths) < 2:
        print("Need at least 2 images to run DUSt3R")
        return None

    # Pre-processing delle immagini con undistortion se abilitata
    if undistort and Ks_by_camera and Ds_by_camera:
        print("Pre-processing images with undistortion...")
        processed_paths = []
        temp_dir = os.path.join(base_output_dir, "temp_undistorted")
        os.makedirs(temp_dir, exist_ok=True)

        mapping = {}  # originale -> undistorted
        for i, img_path in enumerate(all_image_paths):
            # Determina la camera dall'indice
            cam_idx = i // len(indices)
            if cam_idx < len(camera_ids):
                cam_id = camera_ids[cam_idx]
                K = Ks_by_camera.get(cam_id)
                D = Ds_by_camera.get(cam_id)

                if K is not None and D is not None:
                    img = cv2.imread(img_path)
                    if img is not None:
                        undist_img, K_new, new_size = undistort_and_resize(img, K, D, target_width)
                        temp_path = os.path.join(temp_dir, f"undist_{i:04d}.png")
                        cv2.imwrite(temp_path, undist_img)
                        processed_paths.append(temp_path)
                        mapping[img_path] = temp_path
                        continue
            processed_paths.append(img_path)
            mapping[img_path] = img_path

        # aggiorna i path globali
        all_image_paths = processed_paths

        # aggiorna anche per_cam_paths
        per_cam_paths = [[mapping[p] for p in cam_list] for cam_list in per_cam_paths]

    # Caricamento immagini con DUSt3R
    print(f"\nLoading {len(all_image_paths)} images at size={target_width} using DUSt3R loader...")
    images = load_images(all_image_paths, size=target_width)

    # Assicurati che ogni immagine abbia la struttura corretta
    processed_images = []
    for i, img_data in enumerate(images):
        if isinstance(img_data, dict):
            if 'img' not in img_data:
                raise ValueError(f"Image {i} missing 'img' field")

            if 'instance' not in img_data:
                img_data['instance'] = torch.tensor([i], dtype=torch.long)
            elif not isinstance(img_data['instance'], torch.Tensor):
                try:
                    if isinstance(img_data['instance'], str):
                        img_data['instance'] = torch.tensor([i], dtype=torch.long)
                    else:
                        img_data['instance'] = torch.tensor([int(img_data['instance'])], dtype=torch.long)
                except (ValueError, TypeError):
                    img_data['instance'] = torch.tensor([i], dtype=torch.long)
            else:
                if img_data['instance'].dim() == 0:
                    img_data['instance'] = img_data['instance'].view(1)
                elif img_data['instance'].dim() > 1:
                    img_data['instance'] = img_data['instance'].reshape(1)

            processed_images.append(img_data)
        else:
            processed_images.append({
                'img': img_data,
                'instance': torch.tensor([i], dtype=torch.long)
            })

    images = processed_images

    # Strategia di pairing migliorata
    pairs_idx = make_enhanced_pairs_indices(per_cam_paths, all_image_paths, strategy=pair_strategy)

    # make_pairs con fallback
    try:
        pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
        print(f"Created {len(pairs)} pairs using complete scene graph")
    except Exception as e:
        print(f"[ERROR] make_pairs() failed: {e}")
        return None

    # Filtra coppie se richiesto
    if limit_pairs and pairs_idx and pairs:
        wanted = set(tuple(sorted(p)) for p in pairs_idx)
        filtered = []
        for p in pairs:
            ij = _extract_pair_indices(p)
            if ij is None:
                continue
            i, j = ij
            key = tuple(sorted((i, j)))
            if key in wanted:
                filtered.append(p)
        if filtered:
            print(f"Filtered pairs: kept {len(filtered)}/{len(pairs)}")
            pairs = filtered

    if not pairs:
        raise RuntimeError("No valid image pairs were created for inference. Check pairing logic and inputs.")

    # Inference con batch size adattivo
    print("Running inference...")
    batch_size = min(4, len(pairs))  # Batch size adattivo
    output = inference(pairs, model, device, batch_size=batch_size)

    # Iniezione intrinseche migliorata
    if Ks_by_camera:
        try:
            focals = []
            cam_order = []
            for cam in camera_ids:
                for _ in indices:
                    cam_order.append(cam)

            for i, cam in enumerate(cam_order):
                ow, oh = orig_size
                nh = int(round(target_width * oh / ow))
                new_size = (target_width, nh)
                K = Ks_by_camera.get(cam)
                K2 = scale_intrinsics(K, orig_size, new_size) if K is not None else None
                if K2 is None:
                    focals.append(None)
                else:
                    fx, fy = float(K2[0, 0]), float(K2[1, 1])
                    # Applica un fattore di confidenza alle focali note
                    focals.append(torch.tensor([fx, fy], dtype=torch.float32))

            if 'im_focals' in output and isinstance(output['im_focals'], (list, tuple)):
                out_f = []
                for i, f in enumerate(focals):
                    if f is None:
                        out_f.append(output['im_focals'][i])
                    else:
                        # Usa le focali note con alta confidenza
                        out_f.append(f.to('cpu'))
                output['im_focals'] = out_f
                print("Injected known focals for", sum(x is not None for x in focals), "images")
        except Exception as e:
            print(f"[WARN] focal injection failed: {e}")

    # Forza l'allineamento globale su CPU se siamo su MPS
    align_device = 'cpu' if device == 'mps' else device
    if align_device == 'cpu' and device == 'mps':
        print("Forcing global alignment on CPU to avoid MPS compatibility issues...")
        for k in ('pw_poses', 'im_depthmaps', 'im_poses', 'im_focals'):
            if k in output and output[k] is not None:
                if isinstance(output[k], (list, tuple)):
                    output[k] = [t.detach().to('cpu') if hasattr(t, 'to') else t for t in output[k]]
                else:
                    if hasattr(output[k], 'to'):
                        output[k] = output[k].detach().to('cpu')

    scene = global_aligner(output, device=align_device, mode=optimization_params['mode'])

    # Ottimizzazione migliorata
    print(f"Computing global alignment with enhanced parameters...")
    print(f"  - Iterations: {optimization_params['niter']}")
    print(f"  - Schedule: {optimization_params['schedule']}")
    print(f"  - Learning rate: {optimization_params['lr']}")

    final_loss = scene.compute_global_alignment(
        init="mst",
        niter=optimization_params['niter'],
        schedule=optimization_params['schedule'],
        lr=optimization_params['lr']
    )
    print(f"Global alignment completed. Final loss: {final_loss}")

    # Estrai risultati
    poses_world = scene.get_im_poses()
    poses_rel = transform_poses_to_first_camera(poses_world)

    # Salvataggio
    out_dir = os.path.join(base_output_dir, "dust3r_results")
    os.makedirs(out_dir, exist_ok=True)

    for i, T in enumerate(poses_world):
        np.savetxt(os.path.join(out_dir, f"estimated_pose_img{i+1}_world.txt"), to_4x4(T), fmt="%.8f")
    for i, T in enumerate(poses_rel):
        np.savetxt(os.path.join(out_dir, f"estimated_pose_img{i+1}_rel_to_first.txt"), to_4x4(T), fmt="%.8f")

    # Cleanup temp files
    if undistort:
        temp_dir = os.path.join(base_output_dir, "temp_undistorted")
        if os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir)

    return {
        "scene": scene,
        "poses_world": poses_world,
        "poses_rel": poses_rel,
        "image_paths": all_image_paths,
        "camera_ids": camera_ids,
        "indices": indices,
        "final_loss": final_loss
    }


# ====
# Confronto con GT
# ====

def compare_with_gt(estimated_per_cam, gt_files, camera_ids, save_dir="."):
    print("\n" + "=" * 60)
    print("CONFRONTO POSE STIMATE vs GROUND TRUTH (relative to first)")
    print("=" * 60)

    gt_poses = []
    for cam in camera_ids:
        path = gt_files.get(cam)
        if not path or not os.path.exists(path):
            print(f"[WARN] GT mancante per {cam}: {path}")
            continue
        gt_poses.append(load_gt_pose(path))

    if len(gt_poses) < 2 or len(estimated_per_cam) < 2:
        print("Pose insufficienti per confronto.")
        return

    T0_gt = gt_poses[0]
    T0inv_gt = np.linalg.inv(T0_gt)
    gt_rel = [T0inv_gt @ G for G in gt_poses]

    C_est = centers_from_poses(estimated_per_cam)
    C_gt = centers_from_poses(gt_rel)
    print(f"Centri stimati: {C_est.shape}, Centri GT: {C_gt.shape}")

    if len(C_est) >= 2 and len(C_gt) >= 2:
        s, R0, t0 = procrustes_alignment_scale(C_gt, C_est)
        print(f"Procrustes on centers: s={s:.6f}\nR0=\n{R0}\nt0={t0}")
        est_aligned = [apply_similarity_to_pose(T, s, R0, t0) for T in estimated_per_cam]
    else:
        print("[WARN] Non abbastanza centri; salto allineamento.")
        est_aligned = estimated_per_cam

    print("\n" + "=" * 40)
    print("ERRORI DOPO ALLINEAMENTO")
    print("=" * 40)

    angs, trans, rots = [], [], []
    for i, (G, E) in enumerate(zip(gt_rel, est_aligned), 1):
        Rg, Re = G[:3, :3], E[:3, :3]
        tg, te = G[:3, 3], E[:3, 3]
        Rdiff = Rg.T @ Re
        # clamp numerico sicuro su [-1, 1]
        val = (np.trace(Rdiff) - 1.0) / 2.0
        val = float(np.clip(val, -1.0, 1.0))
        ang = np.degrees(np.arccos(val))
        rot_err = np.linalg.norm(Rg - Re, 'fro')
        trans_err = np.linalg.norm(tg - te)
        print(f"Cam {i}: Trans={trans_err:.4f}, Rot(F)={rot_err:.4f}, Ang={ang:.1f}°")
        angs.append(ang); rots.append(rot_err); trans.append(trans_err)

    print("\n" + "=" * 40)
    print("STATISTICHE FINALI")
    print("=" * 40)
    print(f"  Translation Error - Mean: {np.mean(trans):.6f}, Max: {np.max(trans):.6f}")
    print(f"  Rotation Error   - Mean: {np.mean(rots):.6f}, Max: {np.max(rots):.6f}")
    print(f"  Angular Error    - Mean: {np.mean(angs):.2f}°, Max: {np.max(angs):.2f}°")

    out_dir = os.path.join(save_dir, "dust3r_results")
    os.makedirs(out_dir, exist_ok=True)
    for i, G in enumerate(gt_rel):
        np.savetxt(os.path.join(out_dir, f"gt_pose_cam{i+1}_rel_to_first.txt"), G, fmt="%.8f")
    for i, E in enumerate(est_aligned):
        np.savetxt(os.path.join(out_dir, f"estimated_pose_cam{i+1}_aligned.txt"), E, fmt="%.8f")


# ====
# main - MIGLIORATO
# ====

def main():
    global device

    base_input_dir = "../METRIC dataset/real_data/DepthD455/charuco/large_workcell"
    base_output_dir = "."
    weights_path = "checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"

    camera_ids = ["camera1", "camera2", "camera3", "camera4"]
    # Prova con più immagini per migliore triangolazione
    indices = [0, 1, 2, 3, 4]  # Aumentato da 3 a 5 immagini

    gt_files = {
        "camera1": os.path.join(base_input_dir, "GT", "gt_cam1.csv"),
        "camera2": os.path.join(base_input_dir, "GT", "gt_cam2.csv"),
        "camera3": os.path.join(base_input_dir, "GT", "gt_cam3.csv"),
        "camera4": os.path.join(base_input_dir, "GT", "gt_cam4.csv"),
    }

    print("Loading DUSt3R model...")
    if device != "mps":
        torch.set_float32_matmul_precision("high")
    if device == "cpu":
        try:
            torch.set_num_threads(min(4, os.cpu_count()))
            print("[DEBUG] Num threads:", torch.get_num_threads())
        except Exception as e:
            print(f"[WARN] Could not set num_threads: {e}")
        print("[DEBUG] Num CPU cores:", os.cpu_count())
    if device == "cpu":
        print("[DEBUG] Num interop threads:", torch.get_num_interop_threads())

    # Caricamento intrinseche
    Ks_by_camera = {c: None for c in camera_ids}
    Ds_by_camera = {c: None for c in camera_ids}
    orig_size = (1280, 720)

    try:
        script_dir = os.path.dirname(__file__)
    except NameError:
        script_dir = os.getcwd()

    yaml_files = [
        os.path.join(base_input_dir, 'camera1', 'intrinsic_pars_file.yaml'),
        os.path.join(base_input_dir, 'camera2', 'intrinsic_pars_file.yaml'),
        os.path.join(base_input_dir, 'camera3', 'intrinsic_pars_file.yaml'),
        os.path.join(base_input_dir, 'camera4', 'intrinsic_pars_file.yaml'),
    ]

    if all(os.path.exists(f) for f in yaml_files):
        try:
            K1, D1, size1 = load_intrinsics_yaml(yaml_files[0])
            K2, D2, size2 = load_intrinsics_yaml(yaml_files[1])
            K3, D3, size3 = load_intrinsics_yaml(yaml_files[2])
            K4, D4, size4 = load_intrinsics_yaml(yaml_files[3])
            Ks_by_camera = {'camera1': K1, 'camera2': K2, 'camera3': K3, 'camera4': K4}
            Ds_by_camera = {'camera1': D1, 'camera2': D2, 'camera3': D3, 'camera4': D4}
            orig_size = size1
            print("[INFO] Intrinseche caricate con successo.")
        except Exception as e:
            print(f"[WARN] Errore nel caricamento intrinseche: {e}")
    else:
        print("[INFO] File YAML intrinseche non trovati, usando solo DUSt3R.")

    model = AsymmetricCroCo3DStereo.from_pretrained(weights_path).to(device)
    model.eval()

    # Parametri di ottimizzazione migliorati
    optimization_params = {
        'niter': 3000,  # Più iterazioni
        'schedule': 'cosine',  # Scheduler cosine
        'lr': 0.01,  # Learning rate più alto
        'mode': GlobalAlignerMode.PointCloudOptimizer
    }

    results = process_all_cameras_static(
        base_input_dir=base_input_dir,
        base_output_dir=base_output_dir,
        model=model,
        device=device,
        camera_ids=camera_ids,
        indices=indices,
        target_width=512,  # Ridotto per migliore qualità
        orig_size=orig_size,
        Ks_by_camera=Ks_by_camera,
        Ds_by_camera=Ds_by_camera,
        undistort=True,  # Abilitato
        limit_pairs=True,
        pair_strategy='hybrid',  # Strategia ibrida
        optimization_params=optimization_params
    )

    if not results:
        print("❌ Errore durante il processing")
        return

    poses_rel = results["poses_rel"]
    N = len(indices)
    estimated_per_cam = []
    for ci in range(len(camera_ids)):
        idx = ci * N
        if idx < len(poses_rel):
            estimated_per_cam.append(to_4x4(poses_rel[idx]))
            print(f"Camera {ci+1}: usando posa dell'immagine {idx+1}")
        else:
            print(f"Camera {ci+1}: non disponibile (idx {idx} >= {len(poses_rel)})")

    compare_with_gt(estimated_per_cam, gt_files, camera_ids, save_dir=base_output_dir)

    print(f"\n✅ Processo completato! Final loss: {results.get('final_loss', 'N/A')}")
    print(f"Risultati salvati in: {os.path.join(base_output_dir, 'dust3r_results')}")

    print("\n🎯 Avvio visualizzazione 3D...")
    try:
        script_path = os.path.join(os.path.dirname(__file__), "visualize_poses_3d.py")
    except NameError:
        script_path = "visualize_poses_3d.py"
    print(f"Avvio visualizzazione: {script_path}")
    try:
        subprocess.run([sys.executable, script_path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Errore durante l'avvio della visualizzazione: {e}")
    except FileNotFoundError:
        print(f"❌ File visualize_poses_3d.py non trovato: {script_path}")


if __name__ == "__main__":
    main()