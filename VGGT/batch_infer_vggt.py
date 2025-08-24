import os
import glob
import sys
import time
import math
import csv
import numpy as np
import torch
import subprocess
from tqdm import tqdm

# ------------------------------------------------------------
# Script: VGGT – Pipeline completa (robusta) con commenti riga per riga
# ------------------------------------------------------------
# Funzioni principali:
#   • Caricamento modello VGGT e inferenza su immagini multi-camera
#   • Estrazione di pose (extrinsic) e intrinseche (intrinsic)
#   • Normalizzazione delle pose rispetto alla prima camera
#   • Confronto con Ground Truth con auto-detect della convenzione
#   • Allineamento globale (rotazione via Kabsch + scala/traslazione)
#   • Salvataggio risultati su disco
#
# Scelte progettuali/robustezza:
#   • Validazioni di shape (3x4 / 4x4) e contenuti numerici (NaN/Inf)
#   • Lettura GT CSV con auto-detection delimiters (spazio o virgola)
#   • Controlli su esistenza dei file e messaggi d’errore espliciti
#   • Gestione dtype automatica e autocast condizionale
#   • N immagini per camera configurabile
#   • Log progressivo con tqdm
# ------------------------------------------------------------

# === Import VGGT (assunti disponibili nell'ambiente di esecuzione) ===
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


# ------------------------------------------------------------
# Utility di I/O e validazione
# ------------------------------------------------------------

def _is_matrix_like(arr, shapes=((4, 4), (3, 4))):
    """Ritorna True se arr ha una delle shape consentite."""
    return isinstance(arr, np.ndarray) and arr.shape in shapes


def _to_4x4(mat):
    """Converte una matrice (3x4 o 4x4) in 4x4 omogenea."""
    if isinstance(mat, torch.Tensor):
        mat = mat.detach().cpu().numpy()
    if mat.shape == (4, 4):
        return mat
    if mat.shape == (3, 4):
        return np.vstack([mat, [0.0, 0.0, 0.0, 1.0]])
    raise ValueError(f"Matrice con shape non supportata: {mat.shape}")


def _check_finite(name, arr):
    """Verifica assenza di NaN/Inf e dà errore descrittivo."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Valori non finiti (NaN/Inf) trovati in {name}")


def load_gt_pose(gt_file):
    """Carica una matrice di posa GT 4x4 da CSV o file a spazi.

    • Supporta sia separatore virgola "," sia spazi/Tab.
    • Restituisce sempre una np.ndarray 4x4.
    """
    if not os.path.exists(gt_file):
        raise FileNotFoundError(f"File GT non trovato: {gt_file}")

    # Proviamo prima con numpy e delimiter=',' (CSV canonico)
    try:
        data = np.loadtxt(gt_file, delimiter=',')
        if data.size == 0:
            raise ValueError("File vuoto")
    except Exception:
        # Fallback: separazione per spazi/tab
        data = np.loadtxt(gt_file)

    data = np.asarray(data, dtype=float)

    # Se il file è 4x4 va bene. Se è 3x4 completiamo la riga omogenea.
    if data.shape == (4, 4):
        mat = data
    elif data.shape == (3, 4):
        mat = np.vstack([data, [0.0, 0.0, 0.0, 1.0]])
    else:
        # Alcuni CSV potrebbero essere salvati come 4 righe ma con colonne extra/virgole finali
        # Proviamo a leggere con csv sniffer e ricostruire.
        with open(gt_file, 'r', newline='') as f:
            sample = f.read(2048)
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample)
            except Exception:
                dialect = csv.excel
            reader = csv.reader(f, dialect)
            rows = []
            for row in reader:
                if not row:
                    continue
                # Pulisce eventuali stringhe vuote
                nums = [float(x) for x in row if str(x).strip() != '']
                if nums:
                    rows.append(nums)
            data2 = np.array(rows, dtype=float)
        if data2.shape == (4, 4):
            mat = data2
        elif data2.shape == (3, 4):
            mat = np.vstack([data2, [0.0, 0.0, 0.0, 1.0]])
        else:
            raise ValueError(f"Forma GT inattesa in {gt_file}: {data.shape} / {data2.shape}")

    _check_finite(f"GT {gt_file}", mat)
    return mat


# ------------------------------------------------------------
# Trasformazioni di pose
# ------------------------------------------------------------

def transform_poses_to_first_camera(poses):
    """Trasforma pose stimate (3x4 Tensor o 4x4 ndarray) rispetto alla prima camera.

    • Input: lista di Tensor 3x4 (cam->world) oppure ndarray 3x4/4x4.
    • Output: lista di ndarray 4x4 relative alla prima posa.
    """
    if not poses:
        return []

    # Converte la prima posa a 4x4 e calcola l'inversa
    first = _to_4x4(poses[0])
    first_inv = np.linalg.inv(first)

    out = []
    for P in poses:
        P4 = _to_4x4(P)
        _check_finite("pose stimata", P4)
        out.append(first_inv @ P4)
    return out


def transform_gt_poses_to_first_camera(gt_poses):
    """Trasforma una lista di pose GT (3x4/4x4) rispetto alla prima camera."""
    if not gt_poses:
        return []
    first = _to_4x4(gt_poses[0])
    first_inv = np.linalg.inv(first)
    return [first_inv @ _to_4x4(G) for G in gt_poses]


# ------------------------------------------------------------
# Kabsch su frame di rotazione + allineamento di similitudine sui centri
# ------------------------------------------------------------

def kabsch_rotation_from_axes(R_est_list, R_gt_list):
    """Stima R0 in SO(3) che mappa i frame stimati sui frame GT.

    • R_est_list/R_gt_list: liste di 3x3.
    • Ritorna: R0 (3x3), con correzione per riflessioni.
    """
    A, B = [], []
    for Re, Rg in zip(R_est_list, R_gt_list):
        A.append(np.asarray(Re, dtype=float))
        B.append(np.asarray(Rg, dtype=float))
    A = np.concatenate(A, axis=1)  # 3x(3N)
    B = np.concatenate(B, axis=1)  # 3x(3N)
    H = A @ B.T
    U, S, Vt = np.linalg.svd(H)
    R0 = Vt.T @ U.T
    if np.linalg.det(R0) < 0:
        Vt[-1, :] *= -1
        R0 = Vt.T @ U.T
    return R0


# ------------------------------------------------------------
# Core: processamento immagini e inferenza VGGT
# ------------------------------------------------------------

def process_all_cameras_together(base_input_dir, base_output_dir, model, device, images_per_camera=1):
    """Processa 4 camere insieme per ottenere pose globali con VGGT.

    Parametri:
      • base_input_dir: directory radice con cartelle cameraX/image
      • base_output_dir: dove salvare vggt_results
      • model: istanza VGGT già in eval() e sul device
      • device: "cuda" o "cpu"
      • images_per_camera: quante immagini usare per ciascuna camera (default: 1)
    """
    if images_per_camera < 1:
        raise ValueError("images_per_camera deve essere >= 1")

    print("\n🔍 Step 1/6: Caricamento percorsi immagini…")
    all_image_paths = []
    camera_ids = ["camera1", "camera2", "camera3", "camera4"]

    # Scansiona ogni camera e raccoglie fino a N immagini PNG
    with tqdm(total=len(camera_ids), desc="Scansione cartelle", unit="camera") as pbar:
        for camera_id in camera_ids:
            input_dir = os.path.join(base_input_dir, camera_id, "image")
            image_paths = sorted(glob.glob(os.path.join(input_dir, "*.png")))
            if not image_paths:
                print(f"[WARN] Nessuna immagine trovata in: {input_dir}")
            else:
                print(f"[{camera_id}] Trovate {len(image_paths)} immagini – uso {min(images_per_camera, len(image_paths))}")
                all_image_paths.extend(image_paths[:images_per_camera])
            pbar.update(1)
            time.sleep(0.05)

    if len(all_image_paths) < 2:
        print("❌ Servono almeno 2 immagini totali per eseguire VGGT")
        return None

    print(f"\n📸 Step 2/6: Caricamento e preprocessing di {len(all_image_paths)} immagini…")
    with tqdm(total=1, desc="Preprocessing immagini", unit="batch") as pbar:
        images = load_and_preprocess_images(all_image_paths).to(device)
        _check_finite("batch immagini", images.detach().cpu().numpy())
        pbar.update(1)

    print("\n⚙️ Step 3/6: Configurazione modello…")
    with tqdm(total=1, desc="Setup dtype", unit="step") as pbar:
        if torch.cuda.is_available():
            # Se compute capability >= 8 usa bfloat16, altrimenti fp16
            major_cc = torch.cuda.get_device_capability()[0]
            dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        else:
            dtype = torch.float32
        print(f"[INFO] Autocast dtype: {dtype}")
        pbar.update(1)

    print("\n🧠 Step 4/6: Inferenza VGGT…")
    with torch.no_grad():
        # autocast su CUDA, no-op su CPU
        if torch.cuda.is_available():
            autocast_ctx = torch.cuda.amp.autocast(dtype=dtype)
        else:
            from contextlib import nullcontext
            autocast_ctx = nullcontext()
        with autocast_ctx:
            with tqdm(total=1, desc="Inferenza modello", unit="batch") as pbar:
                _ = model(images)
                pbar.update(1)

    print("\n🎯 Step 5/6: Estrazione pose dalle predizioni…")
    with tqdm(total=4, desc="Estrazione pose", unit="step") as pbar:
        # VGGT aggregator vuole input [B, …]; se abbiamo [N, …] mettiamo una batch dim
        images_batch = images if len(images.shape) != 4 else images[None]
        pbar.update(1)

        aggregated_tokens_list, ps_idx = model.aggregator(images_batch)
        pbar.update(1)

        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        pbar.update(1)

        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        pbar.update(1)

        # Rimuove batch extra se presente
        if len(extrinsic.shape) == 4:
            extrinsic = extrinsic.squeeze(0)
        if len(intrinsic.shape) == 4:
            intrinsic = intrinsic.squeeze(0)

    print("\n📊 Risultati estratti:")
    print(f"  #Images: {len(all_image_paths)}")
    print(f"  #Poses:  {len(extrinsic)}")
    print(f"  Extrinsic shape: {tuple(extrinsic.shape)}")
    print(f"  Intrinsic shape: {tuple(intrinsic.shape)}")

    print("\n💾 Step 6/6: Salvataggio risultati…")
    output_dir = os.path.join(base_output_dir, "vggt_results")
    os.makedirs(output_dir, exist_ok=True)

    poses = []  # manterremo i Tensor originali per coerenza con compare_poses
    for i, ext_matrix in enumerate(extrinsic):
        pose_path = os.path.join(output_dir, f"estimated_pose_cam{i+1}.txt")
        pose_np = ext_matrix.detach().cpu().numpy()
        _check_finite(f"extrinsic cam{i+1}", pose_np)
        np.savetxt(pose_path, pose_np, fmt='%.8f')
        poses.append(ext_matrix)

    # Salva pose relative alla prima camera (comode per debug/visualizzazioni)
    poses_rel_first = transform_poses_to_first_camera(poses)
    for i, P in enumerate(poses_rel_first):
        rel_path = os.path.join(output_dir, f"estimated_pose_cam{i+1}_relative_to_first.txt")
        np.savetxt(rel_path, P, fmt='%.8f')

    # Salva duplicato "original" (utile se in altri script si attende questo suffisso)
    for i, ext_matrix in enumerate(extrinsic):
        orig_path = os.path.join(output_dir, f"estimated_pose_cam{i+1}_original.txt")
        np.savetxt(orig_path, ext_matrix.detach().cpu().numpy(), fmt='%.8f')

    # Salva le intrinseche
    for i, int_matrix in enumerate(intrinsic):
        intr_path = os.path.join(output_dir, f"intrinsic_cam{i+1}.txt")
        np.savetxt(intr_path, int_matrix.detach().cpu().numpy(), fmt='%.8f')

    return {
        'poses_original': poses,                    # lista di Tensor 3x4
        'poses_relative_to_first': poses_rel_first, # lista di ndarray 4x4
        'intrinsics': intrinsic,                    # Tensor Nx3x3
        'image_paths': all_image_paths,             # lista di path usati
        'camera_ids': ["camera1", "camera2", "camera3", "camera4"][:len(poses)]
    }


# ------------------------------------------------------------
# Confronto con GT + allineamento
# ------------------------------------------------------------

def compare_poses(estimated_poses_original, gt_files, camera_ids):
    """Confronta pose stimate con GT, auto-detect convenzione, allinea e riporta errori.

    Pipeline:
      1) Carica GT e porta in frame relativo alla prima camera
      2) Crea due ipotesi per le stime: (A) già cam->world, (B) world->cam (invertite)
      3) Sceglie ipotesi con min mean angular error
      4) Calcola errori diretti
      5) Stima R0 con Kabsch sulle rotazioni, poi scala/traslazione sui centri
      6) Applica allineamento e calcola errori finali, salva su disco
    """
    print("\n" + "="*60)
    print("🔄 CONFRONTO POSE STIMATE vs GROUND TRUTH (VGGT) [AUTO-DETECT CONVENZIONE]")
    print("="*60)

    # --- 1) Carica GT e porta a relativo-alla-prima ---
    print("\n📂 Caricamento pose ground truth…")
    gt_poses = []
    for cam in camera_ids:
        gt_path = gt_files.get(cam)
        if not gt_path or not os.path.exists(gt_path):
            print(f"[WARN] GT mancante per {cam}: {gt_path}")
            continue
        G = load_gt_pose(gt_path)
        gt_poses.append(_to_4x4(G))

    if len(gt_poses) < 2 or len(estimated_poses_original) < 2:
        print("❌ Servono almeno 2 pose (GT e stime) per il confronto")
        return

    first_gt_inv = np.linalg.inv(gt_poses[0])
    gt_rel = [first_gt_inv @ G for G in gt_poses]

    # Helper per 4x4
    def to4(M):
        return _to_4x4(M)

    # --- 2) Due ipotesi sulle stime ---
    # A) stime già cam->world
    est_cw_A = [to4(M) for M in estimated_poses_original]
    first_A_inv = np.linalg.inv(est_cw_A[0]) if est_cw_A else np.eye(4)
    est_rel_A = [first_A_inv @ P for P in est_cw_A] if est_cw_A else []

    # B) stime world->cam => invertiamo (R^T, -R^T t)
    est_cw_B = []
    for M in estimated_poses_original:
        M4 = to4(M)
        R, t = M4[:3, :3], M4[:3, 3]
        Minv = np.eye(4)
        Minv[:3, :3] = R.T
        Minv[:3, 3] = -R.T @ t
        est_cw_B.append(Minv)
    first_B_inv = np.linalg.inv(est_cw_B[0]) if est_cw_B else np.eye(4)
    est_rel_B = [first_B_inv @ P for P in est_cw_B] if est_cw_B else []

    # --- 3) Scegli ipotesi con min errore angolare medio ---
    def mean_ang_err(est_rel):
        common = min(len(est_rel), len(gt_rel))
        if common == 0:
            return float('inf')
        errs = []
        for i in range(common):
            Rg = gt_rel[i][:3, :3]
            Re = est_rel[i][:3, :3]
            Rdiff = Rg.T @ Re
            tr = np.clip(np.trace(Rdiff), -1.0, 3.0)
            ang = np.degrees(np.arccos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
            errs.append(ang)
        return float(np.mean(errs))

    mae_A = mean_ang_err(est_rel_A)
    mae_B = mean_ang_err(est_rel_B)
    use_B = mae_B < mae_A

    print("\n[Auto-Detect] Errore angolare medio:")
    print(f"  Ipotesi A (stime cam->world): {mae_A:.2f}°")
    print(f"  Ipotesi B (stime world->cam -> invertite): {mae_B:.2f}°")
    print("=> Scelgo:", "Ipotesi B (world->cam)" if use_B else "Ipotesi A (cam->world)")

    est_rel = est_rel_B if use_B else est_rel_A

    print(f"[DEBUG] #GT relative: {len(gt_rel)} | #Stime relative (scelte): {len(est_rel)}")

    # --- 4) Errori diretti ---
    print("\n" + "="*40)
    print("ERRORI DIRETTI (stesso riferimento) [convenzione scelta]")
    print("="*40)
    T_errs, Rf_errs = [], []

    common = min(len(est_rel), len(gt_rel))
    if common == 0:
        print("❌ Nessuna coppia GT/Stimata in comune (common=0)")
        return

    for i in range(common):
        G = gt_rel[i]
        E = est_rel[i]
        t_err = np.linalg.norm(G[:3, 3] - E[:3, 3])
        r_fro = np.linalg.norm(G[:3, :3] - E[:3, :3], ord='fro')
        Rdiff = G[:3, :3].T @ E[:3, :3]
        tr = np.clip(np.trace(Rdiff), -1.0, 3.0)
        ang_err = np.degrees(np.arccos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
        print(f"\n--- Camera {i+1} ---")
        print(f"Translation Error: {t_err:.6f}")
        print(f"Rotation Error (Frobenius): {r_fro:.6f}")
        print(f"Angular Error: {ang_err:.2f}°")
        T_errs.append(t_err)
        Rf_errs.append(r_fro)

    print("\n" + "="*40)
    print("STATISTICHE FINALI (DIRETTE)")
    print("="*40)
    print(f"Translation Error - Mean: {np.mean(T_errs):.6f}, Std: {np.std(T_errs):.6f}")
    print(f"Rotation Error   - Mean: {np.mean(Rf_errs):.6f}, Std: {np.std(Rf_errs):.6f}")
    print(f"Max Translation Error: {np.max(T_errs):.6f}")
    print(f"Max Rotation Error:   {np.max(Rf_errs):.6f}")

    # --- 5) Allineamento globale ---
    print("\n" + "="*40)
    print("ALLINEAMENTO GLOBALE: ROTAZIONI (Kabsch) + SCALA/TRASLAZIONE SUI CENTRI")
    print("="*40)

    R_est = [E[:3, :3].copy() for E in est_rel[:common]]
    R_gt  = [G[:3, :3].copy() for G in gt_rel[:common]]

    # Centri di camera in cam->world: C = t
    C_est = np.stack([E[:3, 3].copy() for E in est_rel[:common]], axis=0)
    C_gt  = np.stack([G[:3, 3].copy() for G in gt_rel[:common]], axis=0)

    R0 = kabsch_rotation_from_axes(R_est, R_gt)
    print("R0 stimata (rotazione globale):\n", R0)

    def solve_similarity_after_rotation(P, Q, R0):
        # Ruota P, poi stima scala e traslazione con least squares chiuso
        P_rot = (R0 @ P.T).T
        mu_P, mu_Q = P_rot.mean(axis=0), Q.mean(axis=0)
        P0, Q0 = P_rot - mu_P, Q - mu_Q
        denom = float(np.sum(P0**2))
        s = 1.0 if denom < 1e-12 else float(np.sum(P0 * Q0) / denom)
        t0 = mu_Q - s * mu_P
        return s, t0

    s, t0 = solve_similarity_after_rotation(C_est, C_gt, R0)
    print(f"s (scala): {s:.6f}")
    print(f"t0 (traslazione): {t0}")

    def apply_alignment(poses_rel, use_right_mult=False):
        aligned = []
        for P in poses_rel:
            R = P[:3, :3].copy()
            t = P[:3, 3].copy()
            R_al = (R @ R0.T) if use_right_mult else (R0 @ R)
            C_al = s * (R0 @ t) + t0
            Pal = np.eye(4)
            Pal[:3, :3] = R_al
            Pal[:3, 3] = C_al
            aligned.append(Pal)
        return aligned

    aligned_left  = apply_alignment(est_rel, use_right_mult=False)
    aligned_right = apply_alignment(est_rel, use_right_mult=True)

    def mean_angular_error(aligned):
        errs = []
        for i in range(common):
            Rg = gt_rel[i][:3, :3]
            Ra = aligned[i][:3, :3]
            Rdiff = Rg.T @ Ra
            tr = np.clip(np.trace(Rdiff), -1.0, 3.0)
            errs.append(np.degrees(np.arccos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))))
        return float(np.mean(errs))

    mae_left  = mean_angular_error(aligned_left)
    mae_right = mean_angular_error(aligned_right)
    use_right = mae_right < mae_left
    print(f"Mean angular error (left-mult  R'=R0 R):  {mae_left:.2f}°")
    print(f"Mean angular error (right-mult R'=R R0^T): {mae_right:.2f}°")
    print("=> Scelgo convenzione di applicazione R0:", "RIGHT" if use_right else "LEFT")

    est_aligned = aligned_right if use_right else aligned_left

    # --- 6) Salva pose allineate e calcola errori finali ---
    out_dir = os.path.join(".", "vggt_results")
    os.makedirs(out_dir, exist_ok=True)
    for i, P in enumerate(est_aligned):
        out_path = os.path.join(out_dir, f"estimated_pose_cam{i+1}_aligned.txt")
        np.savetxt(out_path, P, fmt='%.8f')

    print("\n" + "="*40)
    print("ERRORI DOPO ALLINEAMENTO (rot+scale+trans)")
    print("="*40)
    T_al, Rf_al = [], []
    common2 = min(len(est_aligned), len(gt_rel))
    if common2 == 0:
        print("❌ Nessuna coppia GT/Stimata allineata (common2=0)")
    else:
        for i in range(common2):
            G = gt_rel[i]
            A = est_aligned[i]
            t_err = np.linalg.norm(G[:3, 3] - A[:3, 3])
            r_fro = np.linalg.norm(G[:3, :3] - A[:3, :3], ord='fro')
            Rdiff = G[:3, :3].T @ A[:3, :3]
            tr = np.clip(np.trace(Rdiff), -1.0, 3.0)
            ang_err = np.degrees(np.arccos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
            print(f"\n--- Camera {i+1} (aligned) ---")
            print(f"Translation Error: {t_err:.6f}")
            print(f"Rotation Error Fro: {r_fro:.6f}")
            print(f"Angular Error: {ang_err:.2f}°")
            T_al.append(t_err)
            Rf_al.append(r_fro)

    print("\n" + "="*40)
    print("STATISTICHE FINALI (ALIGNED)")
    print("="*40)
    if T_al and Rf_al:
        print(f"Translation Error - Mean: {np.mean(T_al):.6f}, Std: {np.std(T_al):.6f}")
        print(f"Rotation Error   - Mean: {np.mean(Rf_al):.6f}, Std: {np.std(Rf_al):.6f}")
        print(f"Max Translation Error: {np.max(T_al):.6f}")
        print(f"Max Rotation Error:   {np.max(Rf_al):.6f}")
    else:
        print("Translation Error - Mean: N/A, Std: N/A")
        print("Rotation Error   - Mean: N/A, Std: N/A")


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------

def main():
    """Entry point: set thread, carica modello, processa, confronta e lancia visualizzazione."""
    # Impostazioni thread (qui e non a livello di modulo)
    num_cores = max(1, os.cpu_count() or 1)
    torch.set_num_threads(num_cores)
    torch.set_num_interop_threads(num_cores)
    print(f"Set PyTorch threads to {num_cores}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    # Percorsi base (adatta alla tua struttura di dataset)
    base_input_dir = os.path.join("..", "METRIC dataset", "real_data", "DepthD455", "charuco", "large_workcell")
    base_output_dir = "."

    # Mappa dei file GT per camera
    gt_files = {
        "camera1": os.path.join(base_input_dir, "GT", "gt_cam1.csv"),
        "camera2": os.path.join(base_input_dir, "GT", "gt_cam2.csv"),
        "camera3": os.path.join(base_input_dir, "GT", "gt_cam3.csv"),
        "camera4": os.path.join(base_input_dir, "GT", "gt_cam4.csv"),
    }

    print("\n🤖 Caricamento modello VGGT…")
    print("[DEBUG] Num threads:", torch.get_num_threads())
    print("[DEBUG] Num CPU cores:", os.cpu_count())
    print("[DEBUG] Num interop threads:", torch.get_num_interop_threads())

    # Caricamento pesi pre-addestrati
    with tqdm(total=1, desc="Caricamento modello", unit="model") as pbar:
        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
        model.eval()
        pbar.update(1)

    # Esegui inferenza e salvataggio
    results = process_all_cameras_together(
        base_input_dir=base_input_dir,
        base_output_dir=base_output_dir,
        model=model,
        device=device,
        images_per_camera=1,  # cambia qui per usare più frame per camera
    )

    if results:
        compare_poses(results['poses_original'], gt_files, results['camera_ids'])

        print("\n✅ Processo completato!")
        print(f"📁 Risultati salvati in: {os.path.join(base_output_dir, 'vggt_results')}")

        # Avvio script di visualizzazione opzionale (se presente nello stesso folder)
        print("\n🎯 Avvio visualizzazione 3D…")
        script_path = os.path.join(os.path.dirname(__file__), "visualize_poses_3d_vggt.py")
        print(f"Avvio visualizzazione: {script_path}")
        try:
            subprocess.run([sys.executable, script_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Errore durante l'avvio della visualizzazione: {e}")
        except FileNotFoundError:
            print(f"❌ File visualize_poses_3d_vggt.py non trovato: {script_path}")
    else:
        print("❌ Errore durante il processing (nessun risultato)")


if __name__ == "__main__":
    main()
