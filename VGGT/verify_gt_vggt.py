import numpy as np
import os

def load_gt_pose(gt_file):
    return np.loadtxt(gt_file)

def transform_gt_poses_to_first_camera(gt_poses):
    """Trasforma le pose GT per esprimerle rispetto alla prima camera"""
    if len(gt_poses) == 0:
        return gt_poses
    
    first_gt_pose = gt_poses[0]
    first_gt_inv = np.linalg.inv(first_gt_pose)
    
    transformed_gt_poses = []
    for gt_pose in gt_poses:
        transformed_gt_pose = first_gt_inv @ gt_pose
        transformed_gt_poses.append(transformed_gt_pose)
    
    return transformed_gt_poses

# File GT
gt_files = {
    "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
    "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv",
    "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
    "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
}

print("=== TESTING GROUND TRUTH LOADING (VGGT) ===\n")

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

print("✅ Ground truth loading test completato!")

# Trasforma le pose GT rispetto alla prima camera
gt_poses_relative = transform_gt_poses_to_first_camera(gt_poses)

print("\n=== POSE GROUND TRUTH TRASFORMATE RISPETTO ALLA PRIMA CAMERA ===\n")
for i, pose in enumerate(gt_poses_relative):
    pos = pose[:3, 3]
    print(f"Camera {i+1} (relativa alla prima): Translation: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
    print(f"Rotation matrix:")
    for j in range(3):
        print(f"  [{pose[j,0]:.4f}, {pose[j,1]:.4f}, {pose[j,2]:.4f}]")
    print()

print("✅ Ground truth transformation test completato!")