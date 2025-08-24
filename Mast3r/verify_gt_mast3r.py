import numpy as np
import os

def load_gt_pose(gt_file):
    """Carica una matrice di posa 4x4 da un file CSV"""
    matrix = []
    with open(gt_file, 'r') as f:
        for line in f:
            row = [float(x) for x in line.strip().split()]
            matrix.append(row)
    return np.array(matrix)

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

if __name__ == "__main__":
    gt_files = {
        "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
        "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv",
        "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
        "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
    }

    print("=== TESTING GROUND TRUTH LOADING AND TRANSFORMATION ===\n")

    gt_poses = []
    for camera_id, gt_file in gt_files.items():
        try:
            gt_pose = load_gt_pose(gt_file)
            gt_poses.append(gt_pose)
            print(f"{camera_id}:")
            print(f"  Shape: {gt_pose.shape}")
            print(f"  Translation: [{gt_pose[0,3]:.4f}, {gt_pose[1,3]:.4f}, {gt_pose[2,3]:.4f}]")
            print(f"  Rotation matrix (3x3):")
            for i in range(3):
                print(f"    [{gt_pose[i,0]:.4f}, {gt_pose[i,1]:.4f}, {gt_pose[i,2]:.4f}]")
            print()
        except Exception as e:
            print(f"Error loading {gt_file}: {e}")
            print()

    # Trasforma le pose GT rispetto alla prima camera
    gt_poses_relative = transform_gt_poses_to_first_camera(gt_poses)

    print("=== POSE GROUND TRUTH TRASFORMATE RISPETTO ALLA PRIMA CAMERA ===\n")
    for i, pose in enumerate(gt_poses_relative):
        pos = pose[:3, 3]
        print(f"Camera {i+1} (relativa alla prima): Translation: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
        print(f"Rotation matrix:")
        for j in range(3):
            print(f"  [{pose[j,0]:.4f}, {pose[j,1]:.4f}, {pose[j,2]:.4f}]")
        print()

    print("✅ Ground truth loading and transformation test completato!")