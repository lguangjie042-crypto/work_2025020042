#!/usr/bin/env python3
# 汇总任务1对照表（回填任务3有效点数和最终选择）和任务3筛选对照表
import os, csv, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t1 = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'task1', 'candidates_table.csv'))))
before = json.load(open(os.path.join(ROOT, 'results', 'task3', 'parallax_before', 'triangulation_summary.json')))
after = json.load(open(os.path.join(ROOT, 'results', 'task3', 'parallax_after', 'triangulation_summary.json')))
SELECTED = 'A-C'
for r in t1:
    r['valid_3d_points'] = before[r['pair']]['valid_points']
    r['valid_3d_points_parallax_2deg'] = after[r['pair']]['valid_points']
    r['final_choice'] = 'selected' if r['pair'] == SELECTED else 'not selected'
with open(os.path.join(ROOT, 'results', 'task1', 'candidates_table_filled.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(t1[0].keys())); w.writeheader(); w.writerows(t1)
for r in t1:
    print(r)

rows = []
for name in ['A-B', 'A-D', 'A-C']:
    b, a = before[name], after[name]
    rows.append({
        'pair': name, 'frame_2': b['frame_2'], 'matches': b['matches'],
        'essential_inliers': b['after_essential_ransac'], 'pose_inliers': b['after_recoverpose'],
        'homogeneous_denominator_ok': b['after_homogeneous_denominator'], 'finite': b['after_finite'],
        'positive_depth_both': b['after_positive_depth_both'],
        'parallax_ge_1deg_and_reproj_ok': b['valid_points'],
        'parallax_ge_2deg_and_reproj_ok': a['valid_points'],
        'retention_2deg_over_1deg': round(a['valid_points'] / b['valid_points'], 4),
        'parallax_median_pose_inliers_deg': round(b['parallax_deg_finite_pose_inliers']['median'], 4),
        'reproj1_median_px': round(b['reproj_err1_px_positive_depth']['median'], 4),
        'reproj2_median_px': round(b['reproj_err2_px_positive_depth']['median'], 4),
        'grid_kept_1deg': b['grid_cells_on_A_kept'], 'grid_kept_2deg': a['grid_cells_on_A_kept'],
        'rejected_essential': b['status_counts'].get('essential_ransac_outlier', 0),
        'rejected_cheirality': b['status_counts'].get('recoverpose_cheirality_rejected', 0),
        'rejected_parallax_1deg': b['status_counts'].get('parallax_below_1.00deg', 0),
        'rejected_parallax_2deg': a['status_counts'].get('parallax_below_2.00deg', 0),
    })
with open(os.path.join(ROOT, 'results', 'task3', 'filtering_comparison.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
