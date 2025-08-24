# Script di verifica che carica e analizza le pose ground truth per un sistema multi-camera. 
# Questo script verifica che i dati ground truth siano caricati correttamente e li prepara per il confronto con le stime di VGGT, 
# normalizzando tutto rispetto alla prima camera come riferimento comune.
# 
# Workflow dello script:
#   1. Caricamento: Legge i file GT per 4 camere dal dataset METRIC
#   2. Verifica: Stampa forma, traslazione e matrice di rotazione per ogni camera
#   3. Trasformazione: Converte tutte le pose nel sistema di riferimento della prima camera
#   4. Output: Mostra le pose trasformate con traslazioni e rotazioni relative

import numpy as np
import os

# ------------------------------------------------------------
# Scopo del file
# ------------------------------------------------------------
# Questo script carica le matrici di posa di Ground Truth (GT)
# per più camere (presumibilmente 4x4 SE(3): rotazione 3x3 + traslazione 3x1),
# le stampa in modo leggibile e, in seguito, trasforma tutte le pose
# per esprimerle nel sistema di riferimento della prima camera.
#
# Flusso:
#   1) load_gt_pose: carica una singola matrice di posa da file CSV.
#   2) Per ogni camera -> carica e stampa forma, traslazione e rotazione.
#   3) transform_gt_poses_to_first_camera: porta tutte le pose nel frame
#      della prima camera (composizione con l'inversa della prima posa).
#   4) Stampa i risultati trasformati.
#
# NOTE:
# - Si assume che ogni file contenga una singola matrice 4x4.
# - Se il file contenesse più righe/pose, np.loadtxt restituirebbe
#   una matrice 2D che non rappresenta più un'unica posa 4x4.
# - La libreria "os" è importata ma non utilizzata in questo script.
# ------------------------------------------------------------


def load_gt_pose(gt_file):
    """Carica una matrice di posa da un file CSV.

    Parametri
    ---------
    gt_file : str
        Percorso al file CSV da cui leggere la matrice.

    Ritorna
    -------
    np.ndarray
        Matrice (idealmente 4x4) che rappresenta la posa della camera
        in coordinate omogenee (R|t).

    Eccezioni
    ---------
    Propaga eccezioni di I/O o di parsing se il file non è leggibile
    o non nel formato atteso.
    """
    return np.loadtxt(gt_file)


def transform_gt_poses_to_first_camera(gt_poses):
    """Trasforma un elenco di pose GT per esprimerle rispetto alla prima camera.

    Idea
    ----
    Date pose T_i (mondo->camera_i o camera_i->mondo a seconda della convenzione),
    applichiamo l'inversa della prima posa T_1 per ottenere pose relative:

        T_i_rel = inv(T_1) @ T_i

    Questo esprime ogni camera i nel frame della camera 1.

    Parametri
    ---------
    gt_poses : list[np.ndarray]
        Elenco di matrici di posa (idealmente ciascuna 4x4).

    Ritorna
    -------
    list[np.ndarray]
        Stesso elenco di pose, ma espresse rispetto al sistema di
        riferimento della prima camera.
    """
    # Se la lista è vuota, non c'è nulla da trasformare.
    if len(gt_poses) == 0:
        return gt_poses

    # Prima posa (di riferimento). Ci si aspetta sia una matrice quadrata invertibile (4x4).
    first_gt_pose = gt_poses[0]

    # Inversa della prima posa: servirà per portare tutte le pose nel frame della prima camera.
    first_gt_inv = np.linalg.inv(first_gt_pose)

    transformed_gt_poses = []
    for gt_pose in gt_poses:
        # Composizione: T_rel = inv(T_1) @ T_i
        transformed_gt_pose = first_gt_inv @ gt_pose
        transformed_gt_poses.append(transformed_gt_pose)

    return transformed_gt_poses


# ------------------------------------------------------------
# Percorsi dei file di Ground Truth per ciascuna camera.
# Sostituire con i percorsi corretti nel proprio ambiente.
# ------------------------------------------------------------

gt_files = {
    "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
    "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv",
    "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
    "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
}

print("=== TESTING GROUND TRUTH LOADING (VGGT) ===\n")

# Contenitore per le pose caricate (ordine: camera1, camera2, ...)
# Ogni elemento è atteso essere una matrice 4x4 (np.ndarray di shape (4,4)).

gt_poses = []
for camera_id, gt_file in gt_files.items():
    try:
        # Caricamento della posa dal file CSV
        gt_pose = load_gt_pose(gt_file)

        # Accumulo nell'elenco per successive trasformazioni
        gt_poses.append(gt_pose)

        # Stampa informazioni diagnostiche
        print(f"{camera_id}:")
        print(f"  Shape: {gt_pose.shape}")

        # Estrae la parte di traslazione (colonna 3, righe 0..2) e la stampa formattata.
        # Nota: si assume che gt_pose sia almeno 3x4 e che gt_pose[0:3, 3] esista.
        print(
            f"  Translation: [{gt_pose[0,3]:.4f}, {gt_pose[1,3]:.4f}, {gt_pose[2,3]:.4f}]"
        )

        # Stampa la matrice di rotazione 3x3 (le prime 3 righe e 3 colonne)
        print(f"  Rotation matrix (3x3):")
        for i in range(3):
            print(f"    [{gt_pose[i,0]:.4f}, {gt_pose[i,1]:.4f}, {gt_pose[i,2]:.4f}]")
        print()

    except Exception as e:
        # Gestione errori di caricamento/parsing: si continua con le altre camere
        print(f"Error loading {gt_file}: {e}")
        print()

print("✅ Ground truth loading test completato!")

# ------------------------------------------------------------
# Trasformazione: esprime tutte le pose rispetto al frame della prima camera
# T_i_rel = inv(T_1) @ T_i
# ------------------------------------------------------------

gt_poses_relative = transform_gt_poses_to_first_camera(gt_poses)

print("\n=== POSE GROUND TRUTH TRASFORMATE RISPETTO ALLA PRIMA CAMERA ===\n")
for i, pose in enumerate(gt_poses_relative):
    # Vettore di traslazione della posa relativa
    pos = pose[:3, 3]

    # Stampa traslazione (x, y, z) rispetto alla prima camera
    print(
        f"Camera {i+1} (relativa alla prima): Translation: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]"
    )

    # Stampa la corrispondente matrice di rotazione 3x3
    print("Rotation matrix:")
    for j in range(3):
        print(f"  [{pose[j,0]:.4f}, {pose[j,1]:.4f}, {pose[j,2]:.4f}]")
    print()

print("✅ Ground truth transformation test completato!")