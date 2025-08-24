import os
import glob
import numpy as np
import torch
import subprocess
import sys
from tqdm import tqdm  # <--- aggiunto qui

# Imposta i thread per ottimizzare le performance su Apple Silicon
num_cores = os.cpu_count()
torch.set_num_threads(num_cores)
torch.set_num_interop_threads(num_cores)
print(f"Set PyTorch threads to {num_cores}")

# Import Mast3r specifici
from mast3r.model import AsymmetricMASt3R
from mast3r.fast_nn import fast_reciprocal_NNs

# Import da dust3r (Mast3r usa dust3r come base)
import mast3r.utils.path_to_dust3r
from dust3r.inference import inference
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

def load_gt_pose(gt_file):
    """Carica una matrice di posa 4x4 da un file CSV"""
    matrix = []
    with open(gt_file, 'r') as f:
        for line in f:
            row = [float(x) for x in line.strip().split()]
            matrix.append(row)
    return np.array(matrix)

def umeyama_alignment(X, Y):
    """
    Trova la migliore trasformazione similare (scala, rotazione, traslazione)
    che allinea Y su X.
    X, Y: [N, 3] numpy array
    Ritorna: s, R, t
    """
    mu_X = X.mean(axis=0)
    mu_Y = Y.mean(axis=0)
    X0 = X - mu_X
    Y0 = Y - mu_Y
    var_Y = (Y0 ** 2).sum() / Y0.shape[0]
    U, D, Vt = np.linalg.svd(np.dot(X0.T, Y0) / Y0.shape[0])
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = np.dot(U, np.dot(S, Vt))
    scale = np.trace(np.dot(np.diag(D), S)) / var_Y
    t = mu_X - scale * np.dot(R, mu_Y)
    return scale, R, t

def angular_error_deg(R_gt, R_est):
    """
    Calcola l'errore angolare (in gradi) tra due matrici di rotazione 3x3.
    """
    R_diff = R_gt.T @ R_est
    trace = np.trace(R_diff)
    cos_theta = (trace - 1) / 2
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta_rad = np.arccos(cos_theta)
    theta_deg = np.degrees(theta_rad)
    return theta_deg

def process_all_cameras_together(base_input_dir, base_output_dir, model, device):
    """Processa tutte le 4 camere insieme per ottenere le pose globali con Mast3r"""

    # Carica le immagini da tutte e 4 le camere
    all_image_paths = []
    camera_ids = ["camera1", "camera2", "camera3", "camera4"]
    N = 1  # Numero di immagini per camera

    for camera_id in camera_ids:
        input_dir = os.path.join(base_input_dir, camera_id, "image")
        image_paths = sorted(glob.glob(os.path.join(input_dir, "*.png")))

        if not image_paths:
            print(f"No images found in {input_dir}")
            continue

        print(f"[{camera_id}] Found {len(image_paths)} images")
        all_image_paths.extend(image_paths[:N])
        print(f"[{camera_id}] Added {min(N, len(image_paths))} images")

    if len(all_image_paths) < 2:
        print("Need at least 2 images to run Mast3r")
        return None

    print(f"\nLoading {len(all_image_paths)} images...")
    # Mast3r usa size=512 come default
    images = load_images(all_image_paths, size=512)

    # Crea le coppie di immagini
    print("Creating image pairs...")
    pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
    print(f"Created {len(pairs)} pairs")

    # Esegui l'inferenza con Mast3r - CORREZIONE QUI
    print("Running Mast3r inference")
    output = inference(pairs, model, device, batch_size=1, verbose=True)

    # Usa il global aligner per ottenere le pose
    print("Running global alignment...")
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)

    # Parametri per l'allineamento globale
    niter = 300
    schedule = 'cosine'
    lr = 0.01

    loss = scene.compute_global_alignment(init="mst", niter=niter, schedule=schedule, lr=lr)
    print(f"Global alignment completed. Final loss: {loss}")

    # Estrai i risultati
    imgs = scene.imgs
    focals = scene.get_focals()
    poses = scene.get_im_poses()  # Queste sono le pose stimate!
    pts3d = scene.get_pts3d()
    confidence_masks = scene.get_masks()

    print(f"\nExtracted results:")
    print(f"  Number of images: {len(imgs)}")
    print(f"  Number of poses: {len(poses)}")
    print(f"  Focals shape: {[f.shape if hasattr(f, 'shape') else f for f in focals]}")

    # Salva i risultati
    output_dir = os.path.join(base_output_dir, "mast3r_results")
    os.makedirs(output_dir, exist_ok=True)

    # Salva le pose stimate
    for i, pose in enumerate(poses):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}.txt")
        np.savetxt(pose_file, pose.detach().cpu().numpy(), fmt='%.8f')
        print(f"Saved estimated pose {i+1} to {pose_file}")

    return {
        'scene': scene,
        'poses': poses,
        'image_paths': all_image_paths,
        'camera_ids': camera_ids[:len(poses)]
    }

def compare_poses(estimated_poses, gt_files, camera_ids):
    """Confronta le pose stimate con quelle di ground truth usando allineamento Umeyama"""

    print("\n" + "="*60)
    print("CONFRONTO POSE STIMATE vs GROUND TRUTH (MAST3R)")
    print("="*60)

    # Carica tutte le pose GT e stimate (prime 4)
    gt_poses = []
    est_poses = []
    for i, camera_id in enumerate(camera_ids):
        if i >= len(estimated_poses):
            continue
        gt_file = gt_files.get(camera_id)
        if not gt_file or not os.path.exists(gt_file):
            continue
        gt_pose = load_gt_pose(gt_file)
        est_pose = estimated_poses[i].detach().cpu().numpy()
        gt_poses.append(gt_pose)
        est_poses.append(est_pose)

    if len(gt_poses) < 2 or len(est_poses) < 2:
        print("Servono almeno 2 pose per l'allineamento")
        return

    # Estrai le posizioni (centri delle camere)
    gt_positions = np.array([pose[:3, 3] for pose in gt_poses])
    est_positions = np.array([pose[:3, 3] for pose in est_poses])

    print(f"\nPosizioni GT originali:")
    for i, pos in enumerate(gt_positions):
        print(f"  Camera {i+1}: {pos}")
    
    print(f"\nPosizioni stimate originali:")
    for i, pos in enumerate(est_positions):
        print(f"  Camera {i+1}: {pos}")

    # Applica l'allineamento Umeyama
    print(f"\nCalcolo allineamento Umeyama...")
    scale, R, t = umeyama_alignment(gt_positions, est_positions)
    
    print(f"Fattore di scala: {scale:.6f}")
    print(f"Traslazione: {t}")
    print(f"Matrice di rotazione:")
    print(R)

    # Applica la trasformazione alle posizioni stimate
    est_positions_aligned = scale * (R @ est_positions.T).T + t

    print(f"\nPosizioni stimate allineate:")
    for i, pos in enumerate(est_positions_aligned):
        print(f"  Camera {i+1}: {pos}")

    # Applica la trasformazione anche alle pose complete (per salvare i risultati)
    est_poses_aligned = []
    for i, est_pose in enumerate(est_poses):
        aligned_pose = est_pose.copy()
        # Applica la rotazione di allineamento anche alla rotazione stimata
        aligned_pose[:3, :3] = R @ est_pose[:3, :3]
        aligned_pose[:3, 3] = est_positions_aligned[i]
        # La rotazione rimane quella originale (per ora)
        est_poses_aligned.append(aligned_pose)

    # Salva le pose allineate
    output_dir = os.path.join(".", "mast3r_results")
    for i, aligned_pose in enumerate(est_poses_aligned):
        aligned_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}_aligned.txt")
        np.savetxt(aligned_file, aligned_pose, fmt='%.8f')
        print(f"Saved aligned pose {i+1} to {aligned_file}")

    # Confronta le pose allineate
    print(f"\n" + "="*40)
    print("ERRORI DOPO ALLINEAMENTO")
    print("="*40)
    
    angular_errors = []

    for i, camera_id in enumerate(camera_ids):
        if i >= len(est_poses_aligned):
            continue

        gt_pose = gt_poses[i]
        est_pose_aligned = est_poses_aligned[i]

        print(f"\n--- {camera_id.upper()} ---")
        print("Ground Truth Pose:")
        print(gt_pose)
        print("\nEstimated Pose (aligned):")
        print(est_pose_aligned)

        # Errore di traslazione
        translation_error = np.linalg.norm(gt_pose[:3, 3] - est_pose_aligned[:3, 3])
        print(f"\nTranslation Error: {translation_error:.6f}")

        # Errore di rotazione (Frobenius norm)
        rotation_error = np.linalg.norm(gt_pose[:3, :3] - est_pose_aligned[:3, :3], 'fro')
        print(f"Rotation Error (Frobenius): {rotation_error:.6f}")
        
        # Errore angolare
        ang_error = angular_error_deg(gt_pose[:3, :3], est_pose_aligned[:3, :3])
        print(f"Angular Error: {ang_error:.2f} degrees")
        angular_errors.append(ang_error)

    # Statistiche generali
    translation_errors = [np.linalg.norm(gt_poses[i][:3, 3] - est_poses_aligned[i][:3, 3]) 
                          for i in range(len(gt_poses))]
    rotation_errors = [np.linalg.norm(gt_poses[i][:3, :3] - est_poses_aligned[i][:3, :3], 'fro') 
                       for i in range(len(gt_poses))]

    print(f"\n" + "="*40)
    print("STATISTICHE FINALI")
    print("="*40)
    print(f"Translation Error - Mean: {np.mean(translation_errors):.6f}, Std: {np.std(translation_errors):.6f}")
    print(f"Rotation Error - Mean: {np.mean(rotation_errors):.6f}, Std: {np.std(rotation_errors):.6f}")
    print(f"Angular Error - Mean: {np.mean(angular_errors):.2f}, Std: {np.std(angular_errors):.2f}")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    base_input_dir = "../METRIC dataset/real_data/DepthD455/charuco/large_workcell"
    base_output_dir = "."
    
    # Usa il modello Mast3r pre-addestrato
    model_name = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
    # Oppure usa un checkpoint locale:
    # weights_path = "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"

    # File di ground truth
    gt_files = {
        "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
        "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv", 
        "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
        "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
    }

    print("Loading Mast3r model...")
    print("[DEBUG] Num threads:", torch.get_num_threads())
    print("[DEBUG] Num CPU cores:", os.cpu_count())
    print("[DEBUG] Num interop threads:", torch.get_num_interop_threads())
    
    # Carica il modello Mast3r
    model = AsymmetricMASt3R.from_pretrained(model_name).to(device)
    # Se usi un checkpoint locale:
    # model = AsymmetricMASt3R.from_pretrained(weights_path).to(device)
    model.eval()

    # Processa tutte le camere insieme
    results = process_all_cameras_together(base_input_dir, base_output_dir, model, device)

    if results:
        # Confronta con ground truth
        compare_poses(results['poses'], gt_files, results['camera_ids'])

        print(f"\n✅ Processo completato!")
        print(f"Risultati salvati in: {os.path.join(base_output_dir, 'mast3r_results')}")
        
        # Avvia automaticamente la visualizzazione
        print("\n🎯 Avvio visualizzazione 3D...")
        script_path = os.path.join(os.path.dirname(__file__), "visualize_poses_3d_mast3r.py")
        print(f"Avvio visualizzazione: {script_path}")
        
        try:
            subprocess.run([sys.executable, script_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Errore durante l'avvio della visualizzazione: {e}")
        except FileNotFoundError:
            print(f"❌ File visualize_poses_3d_mast3r.py non trovato: {script_path}")
        
    else:
        print("❌ Errore durante il processing")

if __name__ == "__main__":
    main()