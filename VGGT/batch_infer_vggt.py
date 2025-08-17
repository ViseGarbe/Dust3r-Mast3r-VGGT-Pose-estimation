import os
import glob
import numpy as np
import torch
import subprocess
import sys
from tqdm import tqdm
import time

# Import VGGT specifici
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def load_gt_pose(gt_file):
    """Carica una matrice di posa 4x4 da un file CSV (spazi separatori)."""
    matrix = []
    with open(gt_file, 'r') as f:
        for line in f:
            row = [float(x) for x in line.strip().split()]
            matrix.append(row)
    return np.array(matrix)


def transform_poses_to_first_camera(poses):
    """
    Trasforma tutte le pose stimate per esprimerle rispetto alla prima camera.
    Le pose in input sono Tensor 3x4 [R|t] (cam->world), quindi le convertiamo in 4x4.
    """
    if len(poses) == 0:
        return poses

    first_camera_pose = poses[0].detach().cpu().numpy()
    first_camera_pose_4x4 = np.vstack([first_camera_pose, [0, 0, 0, 1]])
    first_camera_inv = np.linalg.inv(first_camera_pose_4x4)

    transformed_poses = []
    for pose in poses:
        pose_np = pose.detach().cpu().numpy()
        pose_4x4 = np.vstack([pose_np, [0, 0, 0, 1]])
        transformed_pose = first_camera_inv @ pose_4x4
        transformed_poses.append(transformed_pose)

    return transformed_poses


def transform_gt_poses_to_first_camera(gt_poses):
    """
    Trasforma le pose GT per esprimerle rispetto alla prima camera.
    Accetta 4x4 o 3x4 (in tal caso converte a 4x4).
    """
    if len(gt_poses) == 0:
        return gt_poses

    first_gt_pose = gt_poses[0]
    if first_gt_pose.shape == (3, 4):
        first_gt_pose = np.vstack([first_gt_pose, [0, 0, 0, 1]])
    first_gt_inv = np.linalg.inv(first_gt_pose)

    transformed_gt_poses = []
    for gt_pose in gt_poses:
        if gt_pose.shape == (3, 4):
            gt_pose = np.vstack([gt_pose, [0, 0, 0, 1]])
        transformed_gt_pose = first_gt_inv @ gt_pose
        transformed_gt_poses.append(transformed_gt_pose)

    return transformed_gt_poses


def kabsch_rotation_from_axes(R_est_list, R_gt_list):
    """
    Trova la rotazione globale R0 in SO(3) che mappa gli assi stimati sugli assi GT.
    Le R devono essere nella STESSA convenzione (qui consideriamo cam->world).
    """
    A, B = [], []
    for R_est, R_gt in zip(R_est_list, R_gt_list):
        A.append(R_est)  # 3x3
        B.append(R_gt)   # 3x3
    A = np.concatenate(A, axis=1)  # 3x(3N)
    B = np.concatenate(B, axis=1)  # 3x(3N)
    H = A @ B.T
    U, S, Vt = np.linalg.svd(H)
    R0 = Vt.T @ U.T
    if np.linalg.det(R0) < 0:
        Vt[-1, :] *= -1
        R0 = Vt.T @ U.T
    return R0


def process_all_cameras_together(base_input_dir, base_output_dir, model, device):
    """Processa tutte le 4 camere insieme per ottenere le pose globali con VGGT"""

    print("\n🔍 Step 1/6: Caricamento percorsi immagini...")
    all_image_paths = []
    camera_ids = ["camera1", "camera2", "camera3", "camera4"]
    N = 1  # Numero di immagini per camera

    with tqdm(total=len(camera_ids), desc="Scansione cartelle", unit="camera") as pbar:
        for camera_id in camera_ids:
            input_dir = os.path.join(base_input_dir, camera_id, "image")
            image_paths = sorted(glob.glob(os.path.join(input_dir, "*.png")))

            if not image_paths:
                print(f"No images found in {input_dir}")
                pbar.update(1)
                continue

            print(f"[{camera_id}] Found {len(image_paths)} images")
            all_image_paths.extend(image_paths[:N])
            print(f"[{camera_id}] Added {min(N, len(image_paths))} images")
            pbar.update(1)
            time.sleep(0.1)

    if len(all_image_paths) < 2:
        print("Need at least 2 images to run VGGT")
        return None

    print(f"\n📸 Step 2/6: Caricamento e preprocessing {len(all_image_paths)} immagini...")
    with tqdm(total=1, desc="Preprocessing immagini", unit="batch") as pbar:
        images = load_and_preprocess_images(all_image_paths).to(device)
        pbar.update(1)

    print(f"\n⚙️ Step 3/6: Configurazione modello...")
    with tqdm(total=1, desc="Setup dtype", unit="step") as pbar:
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        else:
            dtype = torch.float32
        pbar.update(1)

    print(f"\n🧠 Step 4/6: Inferenza VGGT...")
    with torch.no_grad():
        if torch.cuda.is_available():
            autocast_ctx = torch.cuda.amp.autocast(dtype=dtype)
        else:
            from contextlib import nullcontext
            autocast_ctx = nullcontext()

        with autocast_ctx:
            with tqdm(total=1, desc="Inferenza modello", unit="batch") as pbar:
                _ = model(images)
                pbar.update(1)

    print(f"\n🎯 Step 5/6: Estrazione pose dalle predizioni...")
    with tqdm(total=4, desc="Estrazione pose", unit="step") as pbar:
        if len(images.shape) == 4:
            images_batch = images[None]
        else:
            images_batch = images
        pbar.update(1)

        aggregated_tokens_list, ps_idx = model.aggregator(images_batch)
        pbar.update(1)

        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        pbar.update(1)

        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        pbar.update(1)

        if len(extrinsic.shape) == 4:
            extrinsic = extrinsic.squeeze(0)
        if len(intrinsic.shape) == 4:
            intrinsic = intrinsic.squeeze(0)

    print(f"\n📊 Risultati estratti:")
    print(f"  Number of images: {len(all_image_paths)}")
    print(f"  Number of poses: {len(extrinsic)}")
    print(f"  Extrinsic shape: {extrinsic.shape}")
    print(f"  Intrinsic shape: {intrinsic.shape}")

    print(f"\n💾 Step 6/6: Salvataggio risultati...")
    output_dir = os.path.join(base_output_dir, "vggt_results")
    os.makedirs(output_dir, exist_ok=True)

    poses = []
    for i, ext_matrix in enumerate(extrinsic):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}.txt")
        pose_matrix = ext_matrix.detach().cpu().numpy()
        np.savetxt(pose_file, pose_matrix, fmt='%.8f')
        poses.append(ext_matrix)

    # Trasforma le pose rispetto alla prima camera
    poses_relative_to_first = transform_poses_to_first_camera(poses)
    for i, pose in enumerate(poses_relative_to_first):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}_relative_to_first.txt")
        np.savetxt(pose_file, pose, fmt='%.8f')

    # Salva anche “original”
    for i, ext_matrix in enumerate(extrinsic):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}_original.txt")
        pose_matrix = ext_matrix.detach().cpu().numpy()
        np.savetxt(pose_file, pose_matrix, fmt='%.8f')

    for i, int_matrix in enumerate(intrinsic):
        intrinsic_file = os.path.join(output_dir, f"intrinsic_cam{i+1}.txt")
        intrinsic_matrix = int_matrix.detach().cpu().numpy()
        np.savetxt(intrinsic_file, intrinsic_matrix, fmt='%.8f')

    return {
        'poses_original': poses,
        'poses_relative_to_first': poses_relative_to_first,
        'intrinsics': intrinsic,
        'image_paths': all_image_paths,
        'camera_ids': camera_ids[:len(poses)]
    }


def compare_poses(estimated_poses_original, gt_files, camera_ids):
    """
    Confronta le pose stimate con le GT, auto-detectando la convenzione delle stime:
    - Ipotesi A: stime cam->world
    - Ipotesi B: stime world->cam (si invertono per ottenere cam->world)
    Poi allinea con Kabsch+similarità e valuta gli errori.
    """
    print("\n" + "="*60)
    print("🔄 CONFRONTO POSE STIMATE vs GROUND TRUTH (VGGT) [AUTO-DETECT CONVENZIONE]")
    print("="*60)

    # 1) Carica GT e porta a 'relative-to-first' (assunte cam->world)
    print("\n📂 Caricamento pose ground truth...")
    gt_poses = []
    for camera_id in camera_ids:
        gt_file = gt_files.get(camera_id)
        if not gt_file or not os.path.exists(gt_file):
            continue
        gt_pose = load_gt_pose(gt_file)
        if gt_pose.shape == (3, 4):
            gt_pose = np.vstack([gt_pose, [0, 0, 0, 1]])
        gt_poses.append(gt_pose)

    if len(gt_poses) < 2 or len(estimated_poses_original) < 2:
        print("Servono almeno 2 pose (GT e stime) per il confronto")
        return

    def to_4x4(M):
        if isinstance(M, torch.Tensor):
            M = M.detach().cpu().numpy()
        if M.shape == (3, 4):
            M = np.vstack([M, [0, 0, 0, 1]])
        return M

    gt_poses = [to_4x4(M) for M in gt_poses]
    first_gt_inv = np.linalg.inv(gt_poses[0])
    gt_poses_relative = [first_gt_inv @ G for G in gt_poses]

    # 2) Stime: due ipotesi
    # A) stime già cam->world
    est_cw_A = [to_4x4(M) for M in estimated_poses_original]
    if len(est_cw_A) > 0:
        first_A_inv = np.linalg.inv(est_cw_A[0])
        est_rel_A = [first_A_inv @ P for P in est_cw_A]
    else:
        est_rel_A = []

    # B) stime world->cam: invertiamo per ottenere cam->world
    est_cw_B = []
    for M in estimated_poses_original:
        M4 = to_4x4(M)
        R = M4[:3, :3]; t = M4[:3, 3]
        M_inv = np.eye(4)
        M_inv[:3, :3] = R.T
        M_inv[:3, 3]  = -R.T @ t
        est_cw_B.append(M_inv)
    if len(est_cw_B) > 0:
        first_B_inv = np.linalg.inv(est_cw_B[0])
        est_rel_B = [first_B_inv @ P for P in est_cw_B]
    else:
        est_rel_B = []

    # 3) Scelta ipotesi con errore angolare medio minore
    def mean_ang_err(est_rel):
        common = min(len(est_rel), len(gt_poses_relative))
        if common == 0:
            return 1e9
        errs = []
        for i in range(common):
            Rg = gt_poses_relative[i][:3, :3]
            Re = est_rel[i][:3, :3]
            Rdiff = Rg.T @ Re
            tr = np.clip(np.trace(Rdiff), -1, 3)
            ang = np.degrees(np.arccos((tr - 1) / 2))
            errs.append(ang)
        return float(np.mean(errs))

    mae_A = mean_ang_err(est_rel_A)
    mae_B = mean_ang_err(est_rel_B)
    use_B = mae_B < mae_A

    print("\n[Auto-Detect] Errore angolare medio:")
    print(f"  Ipotesi A (stime cam->world): {mae_A:.2f}°")
    print(f"  Ipotesi B (stime world->cam -> invertite): {mae_B:.2f}°")
    print("=> Scelgo:", "Ipotesi B (world->cam)" if use_B else "Ipotesi A (cam->world)")

    est_cw = est_cw_B if use_B else est_cw_A
    est_rel = est_rel_B if use_B else est_rel_A

    # DEBUG conteggi
    print(f"[DEBUG] #GT relative: {len(gt_poses_relative)}  |  #Stime relative (convenzione scelta): {len(est_rel)}")

    # 4) Errori diretti con la convenzione scelta
    print(f"\n" + "="*40)
    print("ERRORI DIRETTI (stesso sistema di riferimento) [convenzione scelta]")
    print("="*40)
    translation_errors = []
    rotation_errors = []

    common = min(len(est_rel), len(gt_poses_relative))
    if common == 0:
        print("❌ Nessuna coppia GT/Stimata in comune (common=0). Controlla caricamento file o numero pose.")
        return

    for i in range(common):
        gt_pose = gt_poses_relative[i]
        est_pose = est_rel[i]
        translation_error = np.linalg.norm(gt_pose[:3, 3] - est_pose[:3, 3])
        rotation_error = np.linalg.norm(gt_pose[:3, :3] - est_pose[:3, :3], 'fro')
        Rdiff = gt_pose[:3, :3].T @ est_pose[:3, :3]
        tr = np.clip(np.trace(Rdiff), -1, 3)
        angle_error = np.degrees(np.arccos((tr - 1) / 2))
        print(f"\n--- Camera {i+1} ---")
        print(f"Translation Error: {translation_error:.6f}")
        print(f"Rotation Error (Frobenius): {rotation_error:.6f}")
        print(f"Angular Error: {angle_error:.2f} degrees")
        translation_errors.append(translation_error)
        rotation_errors.append(rotation_error)

    print(f"\n" + "="*40)
    print("STATISTICHE FINALI (DIRETTE)")
    print("="*40)
    print(f"Translation Error - Mean: {np.mean(translation_errors):.6f}, Std: {np.std(translation_errors):.6f}")
    print(f"Rotation Error - Mean: {np.mean(rotation_errors):.6f}, Std: {np.std(rotation_errors):.6f}")
    print(f"Max Translation Error: {np.max(translation_errors):.6f}")
    print(f"Max Rotation Error: {np.max(rotation_errors):.6f}")

    # 5) Allineamento globale: rotazioni (Kabsch) + similarità sui centri
    print(f"\n" + "="*40)
    print("ALLINEAMENTO GLOBALE: ROTAZIONI (Kabsch) + SCALA/TRASLAZIONE SUI CENTRI")
    print("="*40)

    common = min(len(est_rel), len(gt_poses_relative))
    if common == 0:
        print("❌ Impossibile allineare: common=0.")
        return

    R_est_list = [est_rel[i][:3, :3].copy() for i in range(common)]
    R_gt_list  = [gt_poses_relative[i][:3, :3].copy() for i in range(common)]

    # Centri in cam->world: C = t (usiamo est_rel, che è già cam->world)
    C_est = np.stack([est_rel[i][:3, 3].copy() for i in range(common)], axis=0)
    C_gt  = np.stack([gt_poses_relative[i][:3, 3].copy() for i in range(common)], axis=0)

    R0 = kabsch_rotation_from_axes(R_est_list, R_gt_list)
    print("R0 stimata (rotazione globale):")
    print(R0)

    def solve_similarity_after_rotation(P, Q, R0):
        P_rot = (R0 @ P.T).T
        mu_P, mu_Q = P_rot.mean(axis=0), Q.mean(axis=0)
        P0, Q0 = P_rot - mu_P, Q - mu_Q
        denom = np.sum(np.sum(P0**2, axis=1))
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
            P_al = np.eye(4)
            P_al[:3, :3] = R_al
            P_al[:3, 3]  = C_al
            aligned.append(P_al)
        return aligned

    aligned_left  = apply_alignment(est_rel, use_right_mult=False)
    aligned_right = apply_alignment(est_rel, use_right_mult=True)

    def mean_angular_error(aligned):
        errs = []
        for i in range(common):
            Rg = gt_poses_relative[i][:3, :3]
            Ra = aligned[i][:3, :3]
            Rdiff = Rg.T @ Ra
            tr = np.clip(np.trace(Rdiff), -1, 3)
            ang = np.degrees(np.arccos((tr - 1) / 2))
            errs.append(ang)
        return np.mean(errs)

    mae_left  = mean_angular_error(aligned_left)
    mae_right = mean_angular_error(aligned_right)
    use_right = mae_right < mae_left
    print(f"Mean angular error (left-mult R'=R0 R):  {mae_left:.2f}°")
    print(f"Mean angular error (right-mult R'=R R0^T): {mae_right:.2f}°")
    print("=> Scelgo convenzione di applicazione R0:", "RIGHT" if use_right else "LEFT")

    estimated_poses_aligned = aligned_right if use_right else aligned_left

    # 6) Salva su disco le pose allineate
    output_dir = os.path.join(".", "vggt_results")
    os.makedirs(output_dir, exist_ok=True)
    for i, P in enumerate(estimated_poses_aligned):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}_aligned.txt")
        np.savetxt(pose_file, P, fmt='%.8f')

    # 7) Errori dopo allineamento
    print(f"\n" + "="*40)
    print("ERRORI DOPO ALLINEAMENTO (rot+scale+trans)")
    print("="*40)

    translation_errors_al = []
    rotation_errors_al = []

    common2 = min(len(estimated_poses_aligned), len(gt_poses_relative))
    if common2 == 0:
        print("❌ Nessuna coppia GT/Stimata allineata (common2=0).")
    else:
        for i in range(common2):
            gt_pose = gt_poses_relative[i]
            est_pose_al = estimated_poses_aligned[i]

            translation_error = np.linalg.norm(gt_pose[:3, 3] - est_pose_al[:3, 3])
            translation_errors_al.append(translation_error)

            rotation_error = np.linalg.norm(gt_pose[:3, :3] - est_pose_al[:3, :3], 'fro')
            rotation_errors_al.append(rotation_error)

            R_diff = gt_pose[:3, :3].T @ est_pose_al[:3, :3]
            tr = np.clip(np.trace(R_diff), -1, 3)
            angle_error = np.degrees(np.arccos((tr - 1) / 2))

            print(f"\n--- Camera {i+1} ---")
            print(f"Translation Error (aligned): {translation_error:.6f}")
            print(f"Rotation Error Fro (aligned): {rotation_error:.6f}")
            print(f"Angular Error (aligned): {angle_error:.2f} degrees")

    print(f"\n" + "="*40)
    print("STATISTICHE FINALI (ALIGNED)")
    print("="*40)
    if translation_errors_al and rotation_errors_al:
        print(f"Translation Error - Mean: {np.mean(translation_errors_al):.6f}, Std: {np.std(translation_errors_al):.6f}")
        print(f"Rotation Error - Mean: {np.mean(rotation_errors_al):.6f}, Std: {np.std(rotation_errors_al):.6f}")
        print(f"Max Translation Error: {np.max(translation_errors_al):.6f}")
        print(f"Max Rotation Error: {np.max(rotation_errors_al):.6f}")
    else:
        print("Translation Error - Mean: N/A, Std: N/A")
        print("Rotation Error - Mean: N/A, Std: N/A")


def main():
    # Setup thread (qui, non a livello di modulo, per evitare stampe se importato)
    num_cores = os.cpu_count()
    torch.set_num_threads(num_cores)
    torch.set_num_interop_threads(num_cores)
    print(f"Set PyTorch threads to {num_cores}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    base_input_dir = "../METRIC dataset/real_data/DepthD455/charuco/large_workcell"
    base_output_dir = "."

    gt_files = {
        "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
        "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv",
        "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
        "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
    }

    print("\n🤖 Caricamento modello VGGT...")
    print("[DEBUG] Num threads:", torch.get_num_threads())
    print("[DEBUG] Num CPU cores:", os.cpu_count())
    print("[DEBUG] Num interop threads:", torch.get_num_interop_threads())

    with tqdm(total=1, desc="Caricamento modello", unit="model") as pbar:
        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
        model.eval()
        pbar.update(1)

    results = process_all_cameras_together(base_input_dir, base_output_dir, model, device)

    if results:
        compare_poses(results['poses_original'], gt_files, results['camera_ids'])

        print(f"\n✅ Processo completato!")
        print(f"📁 Risultati salvati in: {os.path.join(base_output_dir, 'vggt_results')}")

        print("\n🎯 Avvio visualizzazione 3D...")
        script_path = os.path.join(os.path.dirname(__file__), "visualize_poses_3d_vggt.py")
        print(f"Avvio visualizzazione: {script_path}")

        try:
            subprocess.run([sys.executable, script_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Errore durante l'avvio della visualizzazione: {e}")
        except FileNotFoundError:
            print(f"❌ File visualize_poses_3d_vggt.py non trovato: {script_path}")
    else:
        print("❌ Errore durante il processing")


if __name__ == "__main__":
    main()