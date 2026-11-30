# data/

Written by the ROS nodes (the container sees this folder as /workspaces/CV_lab/data):

| File | Written by | Contents |
| --- | --- | --- |
| `trials.csv` | pick_manager | one row per pick; fill in `success` (1/0), `grasp_error_mm`, `notes` |
| `perception_log.csv` | target_logger | A and B estimates vs ground truth, one row per frame |
| `ibvs_goal_A.npz`, `ibvs_goal_B.npz` | pick_manager (teach) | taught IBVS goals |

Analyse with `python3 scripts/analyze_trials.py data/trials.csv` and
`python3 scripts/analyze_perception.py data/perception_log.csv`.
