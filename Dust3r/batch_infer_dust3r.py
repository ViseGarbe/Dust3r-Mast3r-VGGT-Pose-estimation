import os
import glob
import numpy as np
import torch
import subprocess
import sys

# Imposta i thread per ottimizzare le performance su Apple Silicon
num_cores = os.cpu_count()
torch.set_num_threads(num_cores)
torch.set_num_interop_threads(num_cores)
print(f"Set PyTorch threads to {num_cores}")

from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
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

def transform_poses_to_first_camera(poses):
    """Trasforma tutte le pose per esprimerle rispetto alla prima camera"""
    if len(poses) == 0:
        return poses
  
    # Prendi la posa della prima camera
    first_camera_pose = poses[0].detach().cpu().numpy()
  
    # Inverti la matrice della prima camera
    first_camera_inv = np.linalg.inv(first_camera_pose)
  
    # Applica la trasformazione a tutte le pose
    transformed_poses = []
    for pose in poses:
        pose_np = pose.detach().cpu().numpy()
        # Moltiplica: T_rel = T_first_inv * T_world
        transformed_pose = first_camera_inv @ pose_np
        transformed_poses.append(transformed_pose)
  
    return transformed_poses

def transform_gt_poses_to_first_camera(gt_poses):
    """Trasforma le pose GT per esprimerle rispetto alla prima camera"""
    if len(gt_poses) == 0:
        return gt_poses
  
    # Prendi la posa GT della prima camera
    first_gt_pose = gt_poses[0]
  
    # Inverti la matrice della prima camera GT
    first_gt_inv = np.linalg.inv(first_gt_pose)
  
    # Applica la trasformazione a tutte le pose GT
    transformed_gt_poses = []
    for gt_pose in gt_poses:
        # Moltiplica: T_rel = T_first_inv * T_world
        transformed_gt_pose = first_gt_inv @ gt_pose
        transformed_gt_poses.append(transformed_gt_pose)
  
    return transformed_gt_poses

def process_all_cameras_together(base_input_dir, base_output_dir, model, device):
    """Processa tutte le 4 camere insieme per ottenere le pose globali"""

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
        print("Need at least 2 images to run DUSt3R")
        return None

    print(f"\nLoading {len(all_image_paths)} images...")
    images = load_images(all_image_paths, size=512)

    # Crea le coppie di immagini
    print("Creating image pairs...")
    pairs = make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
    print(f"Created {len(pairs)} pairs")

    # Esegui l'inferenza
    print("Running inference...")
    output = inference(pairs, model, device, batch_size=1)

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
    poses = scene.get_im_poses()  # Queste sono le pose stimate rispetto al world frame!

    # Trasforma le pose per esprimerle rispetto alla prima camera
    print("\nTrasformando le pose per esprimerle rispetto alla prima camera...")
    poses_relative_to_first = transform_poses_to_first_camera(poses)
  
    print("Pose originali (rispetto al world):")
    for i, pose in enumerate(poses[:4]):  # Mostra solo le prime 4
        pos = pose.detach().cpu().numpy()[:3, 3]
        print(f"  Camera {i+1}: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
  
    print("Pose trasformate (rispetto alla prima camera):")
    for i, pose in enumerate(poses_relative_to_first[:4]):  # Mostra solo le prime 4
        pos = pose[:3, 3]
        print(f"  Camera {i+1}: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")

    pts3d = scene.get_pts3d()
    confidence_masks = scene.get_masks()

    print(f"\nExtracted results:")
    print(f"  Number of images: {len(imgs)}")
    print(f"  Number of poses: {len(poses)}")
    print(f"  Focals shape: {[f.shape if hasattr(f, 'shape') else f for f in focals]}")

    # Salva i risultati
    output_dir = os.path.join(base_output_dir, "dust3r_results")
    os.makedirs(output_dir, exist_ok=True)

    # Salva le pose trasformate (rispetto alla prima camera)
    for i, pose in enumerate(poses_relative_to_first):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}_relative_to_first.txt")
        np.savetxt(pose_file, pose, fmt='%.8f')
        print(f"Saved transformed pose {i+1} to {pose_file}")

    # Salva anche le pose originali per confronto (opzionale)
    for i, pose in enumerate(poses):
        pose_file = os.path.join(output_dir, f"estimated_pose_cam{i+1}_original.txt")
        np.savetxt(pose_file, pose.detach().cpu().numpy(), fmt='%.8f')

    return {
        'scene': scene,
        'poses_original': poses,
        'poses_relative_to_first': poses_relative_to_first,
        'image_paths': all_image_paths,
        'camera_ids': camera_ids[:len(poses)]
    }

def compare_poses(estimated_poses_relative, gt_files, camera_ids):
    """Confronta le pose stimate (già espresse rispetto alla prima camera) con quelle di ground truth"""

    print("\n" + "="*60)
    print("CONFRONTO POSE STIMATE vs GROUND TRUTH")
    print("(Entrambe espresse rispetto alla prima camera)")
    print("="*60)

    # Carica tutte le pose GT
    gt_poses = []
    for i, camera_id in enumerate(camera_ids):
        if i >= len(estimated_poses_relative):
            continue
        gt_file = gt_files.get(camera_id)
        if not gt_file or not os.path.exists(gt_file):
            continue
        gt_pose = load_gt_pose(gt_file)
        gt_poses.append(gt_pose)

    if len(gt_poses) < 2:
        print("Servono almeno 2 pose GT per il confronto")
        return

    # TRASFORMA LE POSE GT PER ESPRIMERLE RISPETTO ALLA PRIMA CAMERA
    print("Trasformando le pose GT per esprimerle rispetto alla prima camera...")
    gt_poses_relative = transform_gt_poses_to_first_camera(gt_poses)
  
    print("Pose GT originali (rispetto al world del robot):")
    for i, pose in enumerate(gt_poses):
        pos = pose[:3, 3]
        print(f"  Camera {i+1}: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
  
    print("Pose GT trasformate (rispetto alla prima camera):")
    for i, pose in enumerate(gt_poses_relative):
        pos = pose[:3, 3]
        print(f"  Camera {i+1}: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")

    # Salva le pose GT trasformate
    output_dir = os.path.join(".", "dust3r_results")
    for i, gt_pose_relative in enumerate(gt_poses_relative):
        gt_file = os.path.join(output_dir, f"gt_pose_cam{i+1}_relative_to_first.txt")
        np.savetxt(gt_file, gt_pose_relative, fmt='%.8f')
        print(f"Saved GT relative pose {i+1} to {gt_file}")

    # CONFRONTO DIRETTO (senza allineamento Umeyama)
    print(f"\n" + "="*40)
    print("ERRORI DIRETTI (stesso sistema di riferimento)")
    print("="*40)

    translation_errors = []
    rotation_errors = []

    for i, camera_id in enumerate(camera_ids):
        if i >= len(estimated_poses_relative) or i >= len(gt_poses_relative):
            continue

        gt_pose = gt_poses_relative[i]
        est_pose = estimated_poses_relative[i]

        print(f"\n--- {camera_id.upper()} ---")
        print("Ground Truth Pose (relative to first camera):")
        print(gt_pose)
        print("\nEstimated Pose (relative to first camera):")
        print(est_pose)

        # Errore di traslazione
        translation_error = np.linalg.norm(gt_pose[:3, 3] - est_pose[:3, 3])/100
        print(f"\nTranslation Error: {translation_error:.6f}")
        translation_errors.append(translation_error)

        # Errore di rotazione (Frobenius norm)
        rotation_error = np.linalg.norm(gt_pose[:3, :3] - est_pose[:3, :3], 'fro')
        print(f"Rotation Error (Frobenius): {rotation_error:.6f}")
        rotation_errors.append(rotation_error)

        # Errore angolare (opzionale)
        # Calcola l'errore angolare tra le matrici di rotazione
        R_diff = gt_pose[:3, :3].T @ est_pose[:3, :3]
        trace_R = np.trace(R_diff)
        # Clamp per evitare errori numerici
        trace_R = np.clip(trace_R, -1, 3)
        angle_error = np.arccos((trace_R - 1) / 2) * 180 / np.pi
        print(f"Angular Error: {angle_error:.2f} degrees")

    # Statistiche generali
    print(f"\n" + "="*40)
    print("STATISTICHE FINALI")
    print("="*40)
    print(f"Translation Error - Mean: {np.mean(translation_errors):.6f}, Std: {np.std(translation_errors):.6f}")
    print(f"Rotation Error - Mean: {np.mean(rotation_errors):.6f}, Std: {np.std(rotation_errors):.6f}")
    print(f"Max Translation Error: {np.max(translation_errors):.6f}")
    print(f"Max Rotation Error: {np.max(rotation_errors):.6f}")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    base_input_dir = "../METRIC dataset/real_data/DepthD455/charuco/large_workcell"
    base_output_dir = "."
    weights_path = "checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"

    # File di ground truth
    gt_files = {
        "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
        "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv", 
        "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
        "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
    }

    print("Loading DUSt3R model...")
    print("[DEBUG] Num threads:", torch.get_num_threads())
    print("[DEBUG] Num CPU cores:", os.cpu_count())
    print("[DEBUG] Num interop threads:", torch.get_num_interop_threads())
    model = AsymmetricCroCo3DStereo.from_pretrained(weights_path).to(device)
    model.eval()

    # Processa tutte le camere insieme
    results = process_all_cameras_together(base_input_dir, base_output_dir, model, device)

    if results:
        # Confronta con ground truth
        compare_poses(results['poses_relative_to_first'], gt_files, results['camera_ids'])

        print(f"\n✅ Processo completato!")
        print(f"Risultati salvati in: {os.path.join(base_output_dir, 'dust3r_results')}")
      
        # Avvia automaticamente la visualizzazione
        print("\n🎯 Avvio visualizzazione 3D...")
        script_path = os.path.join(os.path.dirname(__file__), "visualize_poses_3d_dust3r.py")
        print(f"Avvio visualizzazione: {script_path}")
        
        try:
            subprocess.run([sys.executable, script_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Errore durante l'avvio della visualizzazione: {e}")
        except FileNotFoundError:
            print(f"❌ File visualize_poses_3d_dust3r.py non trovato: {script_path}")
          
    else:
        print("❌ Errore durante il processing")

if __name__ == "__main__":
    main()