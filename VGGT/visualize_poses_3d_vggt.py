import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # (Facoltativo nelle versioni recenti di Matplotlib: 'projection="3d"' lo importa implicitamente)
import os
import glob

# =====================================================================
# SCOPO DEL FILE
# ---------------------------------------------------------------------
# Questo script:
#   1) Carica le pose Ground Truth (GT) di 4 camere da file CSV.
#   2) Carica le pose stimate da VGGT (sia grezze sia allineate) da file .txt.
#   3) Visualizza tre grafici 3D:
#        - Solo GT
#        - Stimate & Allineate (prime 4)
#        - Overlay GT vs Stimate vs Allineate
#   4) Calcola statistiche semplici (min, max, centro) sulle posizioni.
#   5) Visualizza tutte le 20 pose stimate (se presenti) raggruppandole per camera.
#   6) Stampa le matrici intrinseche stimate per ciascuna camera (se presenti).
#
# NOTE IMPORTANTI / ASSUNZIONI:
# - Le pose sono matrici 4x4 in coordinate omogenee: [R|t; 0 0 0 1].
# - load_gt_pose() legge un file chiamato "CSV" ma effettua lo split per spazi.
#   Se i file GT sono separati da virgole, serve usare np.loadtxt(gt_file, delimiter=',')
#   oppure sostituire la logica del parsing (vedi commento dentro la funzione).
# - Le funzioni di visualizzazione non impostano aspect ratio "equal" sui 3 assi:
#   in Matplotlib 3D questo può distorcere le distanze. Vedi suggerimenti a fondo file.
# - C'è una piccola incongruenza nel nome del file salvato in visualize_poses_comparison():
#   plt.savefig('poses_comparison_3d_vggt.png') vs print("vggt_poses_comparison_3d.png").
#   È solo un messaggio; il file generato si chiama 'poses_comparison_3d_vggt.png'.
# =====================================================================


def load_gt_pose(gt_file):
    """Carica una matrice di posa 4x4 da un file CSV.

    Parametri
    ---------
    gt_file : str
        Percorso del file che contiene la matrice di posa 4x4.

    Ritorna
    -------
    np.ndarray
        Matrice 4x4 (float) se il parsing va a buon fine.

    Note
    ----
    - La funzione effettua uno split per spazi (" ") su ciascuna riga.
      Se il file è realmente un CSV con virgole, questa logica fallirà.
      In tal caso, valutare l'uso di:
          return np.loadtxt(gt_file, delimiter=',')
      oppure sostituire il parsing manuale con csv.reader.
    - Non viene effettuata validazione della shape (4x4): vedi suggerimenti.
    """
    matrix = []
    with open(gt_file, 'r') as f:
        for line in f:
            row = [float(x) for x in line.strip().split()]  # split per whitespace
            matrix.append(row)
    return np.array(matrix)


def load_estimated_pose(pose_file):
    """Carica una matrice di posa o intrinseca da file .txt usando np.loadtxt.

    Parametri
    ---------
    pose_file : str
        Percorso al file .txt (pose 4x4 o intrinseca 3x3).

    Ritorna
    -------
    np.ndarray
        Matrice letta dal file (shape dipende dal contenuto).

    Note
    ----
    - np.loadtxt gestisce formati whitespace-separated.
    - Non viene validata la shape: vedi suggerimenti per robustezza.
    """
    return np.loadtxt(pose_file)


def plot_pose_as_axes(
    ax,
    pose_matrix,
    scale=0.5,
    label="",
    color_x='r',
    color_y='g',
    color_z='b',
    alpha=1.0,
    marker='o'
):
    """Visualizza una posa come terna di assi 3D (x, y, z) + punto posizione.

    Parametri
    ---------
    ax : matplotlib.axes._subplots.Axes3DSubplot
        Assi 3D su cui disegnare.
    pose_matrix : np.ndarray
        Matrice 4x4 (R|t) in coordinate omogenee.
    scale : float
        Fattore di scala per la lunghezza degli assi disegnati.
    label : str
        Etichetta testuale da posizionare vicino al punto.
    color_x, color_y, color_z : str
        Colori per gli assi x, y, z (accettano codici Matplotlib).
    alpha : float
        Opacità degli elementi (0..1).
    marker : str
        Marker usato per il punto posizione.

    Effetto
    -------
    - Disegna tre frecce (quiver) che rappresentano le colonne della matrice di rotazione
      (cioè gli assi della camera nello spazio) e un punto alla posizione t.
    - Stampa anche una label, se fornita.

    Assunzioni
    ----------
    - pose_matrix è almeno 3x4 e contiene una rotazione valida in [:3, :3].
    """
    position = pose_matrix[:3, 3]
    rotation = pose_matrix[:3, :3]

    # Assi della terna locale estratti come colonne della rotazione (convenzione standard)
    x_axis = rotation[:, 0] * scale
    y_axis = rotation[:, 1] * scale
    z_axis = rotation[:, 2] * scale

    # Frecce per ciascun asse
    ax.quiver(position[0], position[1], position[2],
              x_axis[0], x_axis[1], x_axis[2],
              color=color_x, alpha=alpha, arrow_length_ratio=0.1)
    ax.quiver(position[0], position[1], position[2],
              y_axis[0], y_axis[1], y_axis[2],
              color=color_y, alpha=alpha, arrow_length_ratio=0.1)
    ax.quiver(position[0], position[1], position[2],
              z_axis[0], z_axis[1], z_axis[2],
              color=color_z, alpha=alpha, arrow_length_ratio=0.1)

    # Punto in corrispondenza della posizione
    ax.scatter(position[0], position[1], position[2], c=color_x, s=50, alpha=alpha, marker=marker)

    # Etichetta (leggermente spostata lungo z per leggibilità)
    if label:
        ax.text(position[0], position[1], position[2] + 0.1, label, fontsize=8)


def visualize_poses_comparison():
    """Visualizza il confronto tra pose GT, stimate e allineate con VGGT (prime 4 camere).

    Flusso
    ------
    1) Carica le 4 pose GT se disponibili.
    2) Carica le stime VGGT per le camere 1..4 (pattern glob con [1-4]).
    3) Carica le stime VGGT allineate (pattern *_aligned.txt) per le camere 1..4.
    4) Crea 3 subplot 3D: GT, Stimate&Allineate, Overlay completo.
    5) Salva la figura e mostra a schermo.
    6) Stampa statistiche su posizioni (min, max, centro).

    Note
    ----
    - La lista 'camera_labels' viene popolata ma nel seguito non è utilizzata.
    - Il pattern 'estimated_pose_cam[1-4].txt' include solo file a una cifra 1..4
      (es.: cam1, cam2, cam3, cam4). Non includerà cam10.
    - Il nome file stampato alla fine differisce da quello passato a savefig.
    """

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
    camera_labels = []  # (non usata dopo il popolamento)

    print("Caricamento pose VGGT...")

    # -----------------------------
    # 1) Caricamento GT
    # -----------------------------
    for i, (camera_id, gt_file) in enumerate(gt_files.items()):
        if os.path.exists(gt_file):
            gt_pose = load_gt_pose(gt_file)
            gt_poses.append(gt_pose)
            camera_labels.append(f"GT_{camera_id}")
            print(f"Caricata GT {camera_id}: posizione {gt_pose[:3, 3]}")
        else:
            print(f"File GT non trovato: {gt_file}")

    # -----------------------------
    # 2) Caricamento stime (prime 4)
    # -----------------------------
    estimated_files = sorted(glob.glob(os.path.join(estimated_dir, "estimated_pose_cam[1-4].txt")))
    for i, est_file in enumerate(estimated_files):
        est_pose = load_estimated_pose(est_file)
        estimated_poses.append(est_pose)
        cam_num = os.path.basename(est_file).replace("estimated_pose_cam", "").replace(".txt", "")
        print(f"Caricata stima cam{cam_num}: posizione {est_pose[:3, 3]}")

    # -----------------------------
    # 3) Caricamento stime allineate (prime 4)
    # -----------------------------
    aligned_files = sorted(glob.glob(os.path.join(estimated_dir, "estimated_pose_cam*_aligned.txt")))
    for i, al_file in enumerate(aligned_files):
        al_pose = load_estimated_pose(al_file)
        aligned_poses.append(al_pose)
        cam_num = os.path.basename(al_file).replace("estimated_pose_cam", "").replace("_aligned.txt", "")
        print(f"Caricata stima cam{cam_num}_aligned: posizione {al_pose[:3, 3]}")

    print(f"\nCaricate {len(gt_poses)} pose GT, {len(estimated_poses)} stimate, {len(aligned_poses)} allineate")

    # -----------------------------
    # 4) Visualizzazione
    # -----------------------------
    fig = plt.figure(figsize=(22, 6))
    colors = ['red', 'green', 'blue', 'orange']  # colori mappati su 4 camere

    # Plot 1: solo GT
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.set_title('Ground Truth Poses', fontsize=14, fontweight='bold')
    for i, (gt_pose, camera_id) in enumerate(zip(gt_poses, gt_files.keys())):
        color = colors[i % len(colors)]
        plot_pose_as_axes(
            ax1, gt_pose, scale=0.3, label=f"GT_{camera_id}",
            color_x=color, color_y=color, color_z=color, alpha=0.8, marker='o'
        )
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.grid(True)

    # Plot 2: stimate & allineate
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.set_title('VGGT Estimated & Aligned Poses (First 4)', fontsize=14, fontweight='bold')
    for i in range(min(4, len(estimated_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(
            ax2, estimated_poses[i], scale=0.3, label=f"Est_cam{i+1}",
            color_x=color, color_y=color, color_z=color, alpha=0.5, marker='^'
        )
    for i in range(min(4, len(aligned_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(
            ax2, aligned_poses[i], scale=0.3, label=f"Al_cam{i+1}",
            color_x=color, color_y=color, color_z=color, alpha=0.9, marker='s'
        )
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.grid(True)

    # Plot 3: overlay GT vs stimate vs allineate
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.set_title('GT vs VGGT Estimated vs Aligned (Overlay)', fontsize=14, fontweight='bold')
    for i, (gt_pose, camera_id) in enumerate(zip(gt_poses, gt_files.keys())):
        color = colors[i % len(colors)]
        plot_pose_as_axes(
            ax3, gt_pose, scale=0.3, label=f"GT_{i+1}",
            color_x=color, color_y=color, color_z=color, alpha=1.0, marker='o'
        )
    for i in range(min(4, len(estimated_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(
            ax3, estimated_poses[i], scale=0.2, label=f"Est_{i+1}",
            color_x=color, color_y=color, color_z=color, alpha=0.4, marker='^'
        )
    for i in range(min(4, len(aligned_poses))):
        color = colors[i % len(colors)]
        plot_pose_as_axes(
            ax3, aligned_poses[i], scale=0.2, label=f"Al_{i+1}",
            color_x=color, color_y=color, color_z=color, alpha=0.8, marker='s'
        )
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.grid(True)

    # Legenda personalizzata: icone per categorie e colori per camera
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

    # Layout e salvataggio figura (vedi nota su nome file nel print a fine funzione)
    plt.tight_layout()
    plt.savefig('poses_comparison_3d_vggt.png', dpi=300, bbox_inches='tight')
    plt.show()

    # -----------------------------
    # 5) Statistiche su posizioni
    # -----------------------------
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
        # Solo prime 4 stime per coerenza con la visualizzazione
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

    # Nota: qui si stampa un nome file diverso da quello effettivamente usato in savefig
    print(f"\n✅ Visualizzazione VGGT salvata come 'vggt_poses_comparison_3d.png'")


def visualize_all_estimated_poses():
    """Visualizza tutte le pose stimate da VGGT trovate nella cartella.

    Dettagli
    --------
    - Cerca file 'estimated_pose_cam*.txt' (tutte le camere/pose disponibili).
    - Raggruppa per gruppi di 5 pose (ipotesi: 5 pose per ciascuna delle 4 camere = 20 pose).
    - Colora per gruppo/camera e aggiunge legenda corrispondente.

    Note
    ----
    - Se il numero di file non è multiplo di 5, il mapping colore->camera potrebbe
      non riflettere perfettamente i gruppi attesi; è una convenzione pratica.
    """

    estimated_dir = "./vggt_results"
    estimated_files = sorted(glob.glob(os.path.join(estimated_dir, "estimated_pose_cam*.txt")))

    if not estimated_files:
        print("Nessuna posa stimata VGGT trovata!")
        return

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f'Tutte le {len(estimated_files)} Pose Stimate da VGGT', fontsize=14, fontweight='bold')

    camera_colors = ['red', 'green', 'blue', 'orange', 'purple']  # palette semplice

    for i, est_file in enumerate(estimated_files):
        est_pose = load_estimated_pose(est_file)
        camera_idx = i // 5  # 5 pose per camera (assunzione)
        color = camera_colors[camera_idx % len(camera_colors)]
        plot_pose_as_axes(
            ax, est_pose, scale=0.1, label=f"{i+1}",
            color_x=color, color_y=color, color_z=color, alpha=0.7, marker='^'
        )

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.grid(True)

    # Legenda gruppo/camera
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
    """Stampa a console le matrici intrinseche stimate da VGGT per ogni camera.

    Flusso
    ------
    - Cerca file 'intrinsic_cam*.txt' nella cartella delle stime.
    - Per ciascuno, stampa la matrice e i parametri principali (fx, fy, cx, cy).

    Note
    ----
    - Si assume una matrice intrinseca 3x3 nel formato standard:
        [[fx,  0, cx],
         [ 0, fy, cy],
         [ 0,  0,  1]]
    - Non viene verificata la shape (3x3): vedi suggerimenti per robustezza.
    """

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
        # Estrazione parametri principali: assumiamo 3x3 e valori presenti
        print(f"  Focal length (fx, fy): ({intrinsic[0,0]:.2f}, {intrinsic[1,1]:.2f})")
        print(f"  Principal point (cx, cy): ({intrinsic[0,2]:.2f}, {intrinsic[1,2]:.2f})")


if __name__ == "__main__":
    # Entry point: sequenza di analisi e visualizzazione
    print("=== VISUALIZZAZIONE POSE 3D VGGT ===\n")

    print("1. Confronto GT vs VGGT Stimate vs Allineate (prime 4 camere)...")
    visualize_poses_comparison()

    print("\n2. Tutte le pose stimate da VGGT...")
    visualize_all_estimated_poses()

    print("\n3. Analisi matrici intrinseche VGGT...")
    visualize_intrinsics_comparison()

    print("\n🎯 Analisi VGGT completata!")
    print("Controlla i file PNG generati per vedere le visualizzazioni.")
    
    
# =====================================================================
# SUGGERIMENTI DI ROBUSTEZZA / MIGLIORIE 
# ---------------------------------------------------------------------
# 1) Validazione shape:
#    - Dopo ciascun caricamento, verificare che la pose sia 4x4 (o intrinseca 3x3)
#      e lanciare un errore chiaro in caso contrario.
#
# 2) Parser GT coerente con CSV:
#    - Se i file GT sono CSV con virgola, sostituire load_gt_pose con np.loadtxt(gt_file, delimiter=',').
#
# 3) Aspect ratio "equal" per 3D:
#    - Per una percezione metrica corretta, impostare l'aspect uguale:
#        def set_axes_equal(ax):
#            x_limits = ax.get_xlim3d(); y_limits = ax.get_ylim3d(); z_limits = ax.get_zlim3d()
#            x_range = abs(x_limits[1]-x_limits[0])
#            y_range = abs(y_limits[1]-y_limits[0])
#            z_range = abs(z_limits[1]-z_limits[0])
#            max_range = max([x_range, y_range, z_range])
#            x_middle = np.mean(x_limits); y_middle = np.mean(y_limits); z_middle = np.mean(z_limits)
#            ax.set_xlim3d([x_middle - max_range/2, x_middle + max_range/2])
#            ax.set_ylim3d([y_middle - max_range/2, y_middle + max_range/2])
#            ax.set_zlim3d([z_middle - max_range/2, z_middle + max_range/2])
#      oppure, con Matplotlib ≥ 3.3: ax.set_box_aspect((1, 1, 1)).
#
# 4) Consistenza nomi file salvati:
#    - Allineare il messaggio stampato con il nome reale del file (o viceversa).
#
# 5) Pulizia memoria/figure:
#    - Dopo plt.show(), eventualmente usare plt.close(fig) per evitare accumulo di figure in script lunghi.
#
# 6) Gestione errori di I/O:
#    - Controllare l'esistenza di 'estimated_dir' e dare un messaggio se la cartella non esiste.
#
# 7) Legenda più leggibile:
#    - Posizionarla fuori dal grafico o con bbox_to_anchor e framealpha per non coprire i dati.
#
# 8) Allineamento pose/ordinamento file:
#    - Assicurarsi che l'ordinamento dei file rifletta l'ordine logico (per es. tramite pattern e zero-padding).
# =====================================================================