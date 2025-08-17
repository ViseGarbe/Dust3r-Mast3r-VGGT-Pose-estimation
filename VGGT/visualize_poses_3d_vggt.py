import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import glob

def load_gt_pose(gt_file):
    """Carica una matrice di posa 4x4 da un file CSV"""
    matrix = []
    with open(gt_file, 'r') as f:
        for line in f:
            row = [float(x) for x in line.strip().split()]
            matrix.append(row)
    return np.array(matrix)

def load_estimated_pose(pose_file):
    """Carica una matrice di posa stimata da un file txt"""
    return np.loadtxt(pose_file)

def plot_pose_as_axes(ax, pose_matrix, scale=0.5, label="", color_x='r', color_y='g', color_z='b', alpha=1.0, marker='o'):
    """
    Visualizza una posa come sistema di assi 3D
    """
    position = pose_matrix[:3, 3]
    rotation = pose_matrix[:3, :3]
    x_axis = rotation[:, 0] * scale
    y_axis = rotation[:, 1] * scale
    z_axis = rotation[:, 2] * scale

    ax.quiver(position[0], position[1], position[2], 
              x_axis[0], x_axis[1], x_axis[2], 
              color=color_x, alpha=alpha, arrow_length_ratio=0.1)
    ax.quiver(position[0], position[1], position[2], 
              y_axis[0], y_axis[1], y_axis[2], 
              color=color_y, alpha=alpha, arrow_length_ratio=0.1)
    ax.quiver(position[0], position[1], position[2], 
              z_axis[0], z_axis[1], z_axis[2], 
              color=color_z, alpha=alpha, arrow_length_ratio=0.1)
    ax.scatter(position[0], position[1], position[2], 
               c=color_x, s=50, alpha=alpha, marker=marker)
    if label:
        ax.text(position[0], position[1], position[2] + 0.1, label, fontsize=8)

def visualize_poses_comparison():
    """Visualizza il confronto tra pose GT, stimate e allineate con VGGT"""

    gt_files = {
        "camera1": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam1.csv",
        "camera2": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam2.csv", 
        "camera3": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam3.csv",
        "camera4": "../METRIC dataset/real_data/DepthD455/charuco/large_workcell/GT/gt_cam4.csv"
    }
    estimated_dir = "./vggt_results"

    gt_poses = []
    estimated_poses = []
    aligned_poses = []
    camera_labels = []

    print("Caricamento pose VGGT...")

    # Carica GT
    for i, (camera_id, gt_file) in enumerate(gt_files.items()):
        if os.path.exists(gt_file):
            gt_pose = load_gt_pose(gt_file)
            gt_poses.append(gt_pose)
            camera_labels.append(f"GT_{camera_id}")
            print(f"Caricata GT {camera_id}: posizione {gt_pose[:3, 3]}")
        else:
            print(f"File GT non trovato: {gt_file}")

    # Carica stimate (prime 4)
    estimated_files = sorted(glob.glob(os.path.join(estimated_dir, "estimated_pose_cam[1-4].txt")))
    for i, est_file in enumerate(estimated_files):
        est_pose = load_estimated_pose(est_file)
        estimated_poses.append(est_pose)
        cam_num = os.path.basename(est_file).replace("estimated_pose_cam", "").replace(".txt", "")
        print(f"Caricata stima cam{cam_num}: posizione {est_pose[:3, 3]}")

    # Carica allineate (prime 4)
    aligned_files = sorted(glob.glob(os.path.join(estimated_dir, "estimated_pose_cam*_aligned.txt")))
    for i, al_file in enumerate(aligned_files):
        al_pose = load_estimated_pose(al_file)
        aligned_poses.append(al_pose)
        cam_num = os.path.basename(al_file).replace("estimated_pose_cam", "").replace("_aligned.txt", "")
        print(f"Caricata stima cam{cam_num}_aligned: posizione {al_pose[:3, 3]}")

    print(f"\nCaricate {len(gt_poses)} pose GT, {len(estimated_poses)} stimate, {len(aligned_poses)} allineate")

    fig = plt.figure(figsize=(22, 6))
    colors = ['red', 'green', 'blue', 'orange']

    # Plot 1: GT
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.set_title('Ground Truth Poses', fontsize=14, fontweight='bold')
    for i, (gt_pose, camera_id) in enumerate(zip(gt_poses, gt_files.keys())):
        color = colors[i % len(colors)]
        plot_pose_as_axes(ax1, gt_pose, scale=0.3, label=f"GT_{camera_id}", 
                         color_x=color, color_y=color, color_z=color, alpha=0.8, marker='o')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.grid(True)

    # Plot 2: Stimate e Allineate
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.set_title('VGGT Estimated & Aligned Poses (First 4)', fontsize=14, fontweight='bold')
    for i in range(min(4, len(estimated_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(ax2, estimated_poses[i], scale=0.3, label=f"Est_cam{i+1}", 
                         color_x=color, color_y=color, color_z=color, alpha=0.5, marker='^')
    for i in range(min(4, len(aligned_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(ax2, aligned_poses[i], scale=0.3, label=f"Al_cam{i+1}", 
                         color_x=color, color_y=color, color_z=color, alpha=0.9, marker='s')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.grid(True)

    # Plot 3: Overlay
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.set_title('GT vs VGGT Estimated vs Aligned (Overlay)', fontsize=14, fontweight='bold')
    for i, (gt_pose, camera_id) in enumerate(zip(gt_poses, gt_files.keys())):
        color = colors[i % len(colors)]
        plot_pose_as_axes(ax3, gt_pose, scale=0.3, label=f"GT_{i+1}", 
                         color_x=color, color_y=color, color_z=color, alpha=1.0, marker='o')
    for i in range(min(4, len(estimated_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(ax3, estimated_poses[i], scale=0.2, label=f"Est_{i+1}", 
                         color_x=color, color_y=color, color_z=color, alpha=0.4, marker='^')
    for i in range(min(4, len(aligned_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(ax3, aligned_poses[i], scale=0.2, label=f"Al_{i+1}", 
                         color_x=color, color_y=color, color_z=color, alpha=0.8, marker='s')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.grid(True)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='black', marker='o', lw=0, label='Ground Truth', markersize=8),
        Line2D([0], [0], color='black', marker='^', lw=0, label='VGGT Estimated', markersize=8, alpha=0.4),
        Line2D([0], [0], color='black', marker='s', lw=0, label='VGGT Aligned', markersize=8, alpha=0.8),
        Line2D([0], [0], color='red', lw=2, label='Camera 1'),
        Line2D([0], [0], color='green', lw=2, label='Camera 2'),
        Line2D([0], [0], color='blue', lw=2, label='Camera 3'),
        Line2D([0], [0], color='orange', lw=2, label='Camera 4')
    ]
    ax3.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig('poses_comparison_3d_vggt.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n" + "="*60)
    print("STATISTICHE POSE VGGT")
    print("="*60)

    if gt_poses:
        gt_positions = np.array([pose[:3, 3] for pose in gt_poses])
        print(f"Ground Truth:")
        print(f"  Posizioni min: {gt_positions.min(axis=0)}")
        print(f"  Posizioni max: {gt_positions.max(axis=0)}")
        print(f"  Centro scena GT: {gt_positions.mean(axis=0)}")

    if estimated_poses:
        est_positions = np.array([pose[:3, 3] for pose in estimated_poses[:4]])
        print(f"\nVGGT Estimated (prime 4):")
        print(f"  Posizioni min: {est_positions.min(axis=0)}")
        print(f"  Posizioni max: {est_positions.max(axis=0)}")
        print(f"  Centro scena Est: {est_positions.mean(axis=0)}")

    if aligned_poses:
        al_positions = np.array([pose[:3, 3] for pose in aligned_poses[:4]])
        print(f"\nVGGT Aligned (prime 4):")
        print(f"  Posizioni min: {al_positions.min(axis=0)}")
        print(f"  Posizioni max: {al_positions.max(axis=0)}")
        print(f"  Centro scena Aligned: {al_positions.mean(axis=0)}")

    print(f"\n✅ Visualizzazione VGGT salvata come 'vggt_poses_comparison_3d.png'")

def visualize_all_estimated_poses():
    """Visualizza tutte le 20 pose stimate da VGGT"""

    estimated_dir = "./vggt_results"
    estimated_files = sorted(glob.glob(os.path.join(estimated_dir, "estimated_pose_cam*.txt")))

    if not estimated_files:
        print("Nessuna posa stimata VGGT trovata!")
        return

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f'Tutte le {len(estimated_files)} Pose Stimate da VGGT', fontsize=14, fontweight='bold')

    camera_colors = ['red', 'green', 'blue', 'orange', 'purple']

    for i, est_file in enumerate(estimated_files):
        est_pose = load_estimated_pose(est_file)
        camera_idx = i // 5
        color = camera_colors[camera_idx % len(camera_colors)]
        plot_pose_as_axes(ax, est_pose, scale=0.1, label=f"{i+1}", 
                         color_x=color, color_y=color, color_z=color, alpha=0.7, marker='^')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.grid(True)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='red', lw=2, label='Camera 1 (pose 1-5)'),
        Line2D([0], [0], color='green', lw=2, label='Camera 2 (pose 6-10)'),
        Line2D([0], [0], color='blue', lw=2, label='Camera 3 (pose 11-15)'),
        Line2D([0], [0], color='orange', lw=2, label='Camera 4 (pose 16-20)')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.savefig('vggt_all_estimated_poses_3d.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\n✅ Visualizzazione di tutte le pose VGGT salvata come 'vggt_all_estimated_poses_3d.png'")

def visualize_intrinsics_comparison():
    """Visualizza le matrici intrinseche stimate da VGGT"""
    
    estimated_dir = "./vggt_results"
    intrinsic_files = sorted(glob.glob(os.path.join(estimated_dir, "intrinsic_cam*.txt")))
    
    if not intrinsic_files:
        print("Nessuna matrice intrinseca VGGT trovata!")
        return
    
    print("\n" + "="*60)
    print("MATRICI INTRINSECHE STIMATE DA VGGT")
    print("="*60)
    
    for i, int_file in enumerate(intrinsic_files):
        intrinsic = load_estimated_pose(int_file)
        cam_num = os.path.basename(int_file).replace("intrinsic_cam", "").replace(".txt", "")
        
        print(f"\nCamera {cam_num}:")
        print(f"  Matrice intrinseca:")
        print(f"    {intrinsic}")
        print(f"  Focal length (fx, fy): ({intrinsic[0,0]:.2f}, {intrinsic[1,1]:.2f})")
        print(f"  Principal point (cx, cy): ({intrinsic[0,2]:.2f}, {intrinsic[1,2]:.2f})")

if __name__ == "__main__":
    print("=== VISUALIZZAZIONE POSE 3D VGGT ===\n")

    print("1. Confronto GT vs VGGT Stimate vs Allineate (prime 4 camere)...")
    visualize_poses_comparison()

    print("\n2. Tutte le pose stimate da VGGT...")
    visualize_all_estimated_poses()
    
    print("\n3. Analisi matrici intrinseche VGGT...")
    visualize_intrinsics_comparison()

    print("\n🎯 Analisi VGGT completata!")
    print("Controlla i file PNG generati per vedere le visualizzazioni.")