# Testiamo il caricamento delle ground truth
import numpy as np
import os

def load_gt_pose(gt_file):
    return np.loadtxt(gt_file)

# Test con i file GT che hai fornito
gt_files = {
    "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
    "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv",
    "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
    "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
}

print("=== TESTING GROUND TRUTH LOADING ===\n")

for camera_id, gt_file in gt_files.items():
    try:
        gt_pose = load_gt_pose(gt_file)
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