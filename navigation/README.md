# Thymio navigation

The repository root contains only `main.py`, the report and this `navigation` folder
(apart from Git metadata). All runtime assets live here:

```text
Repo/
  main.py
  mobile_robotics_report.ipynb
  navigation/
    camera.py, map.py, path_planning.py, ekf.py
    movement.py, thymio_codes.py, robot_connection.py, visualization.py
    config.json, thymios.json, requirements.txt, README.md
    calibrations/       # Motor NPZ/CSV files and camera NPZ files
    data/               # Recorded image and saved cardboard colours
    tests/              # Offline checks
    outputs/            # Generated plans and mission logs
```

Nine Python modules, one mission configuration (`navigation/config.json`). They do not import
the old `runner` package or execute notebook cells. Importing a module never opens
a camera, connects robots, moves motors or opens a plot.

| Module | Purpose |
| --- | --- |
| `camera.py` | Undistortion, ArUco detection, fitted table plane, height correction, map coordinates and capture thread |
| `map.py` | Saturation segmentation, marker replacement, square fitting and accessible sea |
| `path_planning.py` | Sparse visibility graph, boarding ports, A* and complete mission/recovery routes |
| `ekf.py` | Wheel calibration, timestamped EKF, carried localization and kidnapping detection |
| `movement.py` | Waypoint control, Exercise 3 ANN avoidance and recovery replanning |
| `thymio_codes.py` | Integer robot program and conversion of docking parameters |
| `robot_connection.py` | Registry lookup, TDM, telemetry, startup handshake and confirmed shutdown |
| `visualization.py` | Optional notebook plots, colour picker and live overlays |
| `main.py` | Initialization and explicit mission decisions/transitions |

## Run

From the repository root:

```sh
python main.py
python main.py --camera thymio --sample
python main.py --camera amaury --plan-only
```

`--sample` opens a cardboard colour picker: click a patch, then press Enter.
Esc cancels. Samples are saved separately for each camera in `navigation/data`.

The currently working notebook overrides the automatic saturation threshold with
**0.15**. That value is preserved in the new configuration. To use the sampled
colour automatically, set `segmentation.saturation_threshold` to `null`. The
automatic threshold is `sample_saturation * saturation_ratio + saturation_offset`,
clipped to 0–1. Hue and brightness do not enter segmentation.

To run only vision and planning on the recorded image, without opening a camera
or connecting to robots:

```sh
python main.py --camera amaury --image navigation/data/webcam_amaury.png --no-window
```

This saves `navigation/outputs/planned_route.png`. `--image` always disables
robot execution. Without `--image` or `--plan-only`, the mission starts automatically
once both robots and their camera poses are ready. With the live window focused:

- **Space or S** stops both robots and keeps the interface open. A robot's centre
  button does the same.
- **R** stops both robots, waits for STOP confirmation, then detects the map again
  and starts a new mission. First stop, rearrange the robots/boxes, then press R.
  Camera geometry, segmentation, routes, EKFs and remembered obstacles are reset.
  The camera and robot connections stay open; robot programs are not uploaded again.
  If detection/planning fails, robots remain stopped; fix the scene and press R again.
- **Q, Esc**, closing the live window or **Ctrl+C** stops and exits.

The interface also remains open after a completed mission, so R can start another.
`--no-window` leaves Ctrl+C and the robot buttons available and exits on completion
or a robot stop.

Install the dependencies with:

```sh
python -m pip install -r navigation/requirements.txt
```

The Windows camera backend is DirectShow.

## Configuration and units

The runner reads **`navigation/config.json`** and **`navigation/thymios.json`**.
All motor/camera calibrations and image/colour samples are included under `navigation`.
Relative data paths resolve from `Repo`, independently of the working directory.
No files from the old project or its archive are needed. Use `--config PATH` to select a different configuration.

The defaults select the `thymio` camera (index 2), passenger `699` and ferry
`TP451`. Robot names resolve to UUIDs in the shared
registry; a role's motor calibration follows its selected robot name.

- Positions, lengths and linear speeds: **cm**, **cm/s**.
- Headings and angular speeds: **degrees**, **degrees/s**; positive is anticlockwise.
- Pose and EKF state: `[x_cm, y_cm, heading_deg]`.
- Pose covariance: diagonal units `cm², cm², deg²`; off-diagonal terms use matching units.
- Origin: bottom left of the cropped map, X right, Y up, matching the notebook.
- Image corners, masks and planning graph nodes retain explicit **pixel** coordinates.
- Motor targets and raw proximity readings are integers in their original units.

Trigonometric functions convert degrees locally. Existing motor coefficients are
converted from mm/s to cm/s when loaded; calibration files are unchanged. The robot's
integer docking program still interpolates integer millimetres. `docking_parameters`
performs the conversion at this hardware boundary so the rest of the code uses cm.

Important settings:

- `markers`: role → ID, measured black-square size, height above the table and underlying terrain.
- `robots`: name, forward marker offset and heading correction. A positive forward
  offset means the marker is ahead of the robot's wheel-axis centre.
- `planning`: one **8.2 cm radius** for both robots, **0.5 cm margin** and **12 cm approach**.
- `docking`: the notebook's **1.9 cm** rear distance and measured sensor table.
- `avoidance`: ferry-only ANN weights, thresholds, clearance and temporary obstacle lifetime.
- `kidnapping`: jump thresholds and stabilization requirements.

Speed and trigger tuning is in `navigation/config.json`:

| Setting | Value | Meaning |
| --- | --- | --- |
| `control.speed_cm_s` | 9 | Normal travel speed |
| `control.turn_rate_deg_s` | 50 | Maximum ordinary turn rate |
| `control.transfer_speed_cm_s` | 3 | Boarding and unboarding speed |
| `avoidance.ann_bias_cm_s` | 3 | ANN forward speed with clear sensors |
| `avoidance.ann_limit_cm_s` | 5 | Maximum absolute ANN wheel speed |
| `avoidance.ann_gain_cm_s` | 0.012 | Scale of the sensor response |
| `avoidance.ann_turn_bias_cm_s` | 1.8 | Frontal tie-breaking turn strength |
| `avoidance.trigger_raw` | 1800 | Higher means an obstacle must be closer before avoidance starts |
| `docking.timeout_s` | 10 | After this approach time, stop and count as docked |

Docking motor targets are unchanged by these speed increases. The robot enforces
the docking timeout locally, even if the laptop or camera is delayed.

Mission sequence:

```text
CONNECTING → RENDEZVOUS → DOCK_PICKUP → BOARDING → TRANSPORT
           → DOCK_DROPOFF → UNBOARDING → FINAL_WALK → DONE
```

Boarding, transport and unboarding start automatically. During transport the
passenger marker estimates the ferry through the measured rigid offset. Kidnapping
recovery is enabled only during rendezvous and transport. During transport both
robots must be relocated together; during rendezvous the passenger must remain on
its pickup island. After stable relocalization, recovery reconsiders boarding ports
and routes in the same way as after obstacle avoidance.

Avoidance uses proximity sensors only while manoeuvring. A* runs again after the
body-clearance movement, using the current EKF estimate even when markers are hidden.
At that point, boarding ports are reconsidered as well. During rendezvous, the
planner compares pickup/drop-off pairs and minimizes the remaining passenger walk,
ferry approach, crossing and final walk. Both robots receive updated paths and
final headings together; a passenger already waiting at the old port moves again
if another pickup port is selected. During transport, only the drop-off port,
crossing and final walk are reconsidered, keeping the passenger aboard.
The planner reuses the same sea graph, adjusted for remembered obstacles once per
comparison. Both robots pause during planning; if no complete route is available,
they hold position and retry. The selected port can remain unchanged if it is still
the best option. Costs measure distance, without a turn or travel-time penalty.

If camera-based kidnapping stabilization is pending when markers disappear, it is
released after the configured camera frame gap and odometry continues.
If the recovery start is inside the clearance margin, a short escape connector
reaches accessible sea without crossing the fitted cardboard. The remaining route
keeps the normal clearance. No regular sea grid is added. A start inside actual
fitted land, a blocked goal or a disconnected route still produces a retry warning.

Command gaps, stale telemetry and uncertain localization print warnings without
stopping. There is no robot-side command watchdog. During a delivery interruption,
the robot retains its last command. Explicit STOP remains latched. Shutdown retries
STOP while keeping TDM connected and reports success only after fresh zero-target
telemetry from both robots. If no route is available after relocalization, both
robots hold while port selection is retried. Invalid geometry, cancelled docking
and execution errors can still interrupt the mission. A docking
approach that reaches its 10-second limit counts as successful, rather than an error.

The live CSV is `navigation/outputs/mission_log.csv`, with raw/filtered poses,
uncertainty, applied targets, communication diagnostics and replan counts.
By default, `navigation/outputs/mission_video.mp4` records the same overlaid view
at 10 FPS (MPEG-4), including pauses and R restarts. The displayed `Log time`
corresponds to `time_s` in the CSV. Processing gaps hold the previous view to keep
playback aligned with elapsed time. Map size changes are letterboxed without
stretching. Recording also works with `--no-window`; plan-only runs do not record.
Set `runtime.record_video` to `false` to disable recording, or change
`runtime.video_fps` to adjust the rate. These settings load when Python starts.
The video is finalized when the program exits; like the CSV, its fixed filename
is overwritten by the next process run. A recording failure prints a warning and
disables recording while the mission continues.
The live view shades accessible sea in transparent green, using the same mask
calculation as recovery A*. Obstacle footprints include robot radius and margin;
their excluded areas lose the green tint until obstacle memory expires. Paths,
markers and uncertainty remain drawn above the tint, also in the recording.
Remembered proximity obstacles appear as yellow circles in the live view until
their configured lifetime expires. These are approximate footprints used for A*,
not camera-detected object outlines.

## Notebook examples

In `mobile_robotics_report.ipynb`, import processing/plotting functions from
`navigation` and configuration from `main`. The modules form a namespace package;
no `__init__.py` is needed. Importing these modules does not start the mission.

Run the stages independently:

```python
import cv2
import matplotlib.pyplot as plt
from main import load_config, PROJECT_DIR
from navigation.camera import CameraCalibration, MapGeometry, detect_markers
from navigation.map import segment_land, build_terrain
from navigation.path_planning import build_graph, plan_mission
from navigation.visualization import show_image, plot_segmentation, plot_boxes, plot_graph

config = load_config(camera="amaury")
profile = config["camera"]["profiles"]["amaury"]
calibration = CameraCalibration(PROJECT_DIR / profile["calibration"])
image = calibration.undistort(cv2.imread(str(PROJECT_DIR / "navigation/data/webcam_amaury.png")))
markers = detect_markers(image, config["aruco_dictionary"])
geometry = MapGeometry.from_markers(
    markers, calibration.new_matrix, (image.shape[1], image.shape[0]), config
)
observations = geometry.observe(image, config["aruco_dictionary"])
top = observations["image"]

segmentation = segment_land(top, markers, geometry, config["segmentation"])
show_image(segmentation["saturation"], "Saturation")
plot_segmentation(top, segmentation)
plt.show()
```

```python
terrain = build_terrain(segmentation, geometry.pixels_per_cm, config["map"], config["planning"])
plot_boxes(top, terrain.boxes)
starts = {role: geometry.world_to_pixel(pose[:2]) for role, pose in observations["poses"].items()}
network = build_graph(terrain, starts, config["planning"])
pizza_id = config["markers"]["pizzeria"]["id"]
pizza = geometry.marker_points(markers[pizza_id], pizza_id).mean(axis=0)
plan = plan_mission(network, pizza)
plot_graph(top, network, plan)
plt.show()
```

EKF and controller examples need no robot connection:

```python
import numpy as np
from navigation.ekf import PoseEKF, WheelModel
from navigation.movement import PathFollower
from navigation.visualization import plot_estimates

model = WheelModel.load(PROJECT_DIR / "navigation/calibrations/699_motor_calibration.npz")
filter = PoseEKF(model.wheelbase_cm, state=[0, 0, 90], noise=config["ekf"])
filter.predict(model.speed("left", 100), model.speed("right", 100), dt=0.1)
filter.update(np.array([0.0, 0.35, 89.0]), np.diag([0.8**2, 0.8**2, 4.0**2]))
print(filter.x)  # cm, cm, degrees

follower = PathFollower([[0, 0], [20, 0]], config["control"], heading_deg=90)
targets = follower.command(filter.x, model)  # Computes targets; does not send them.
print(targets)
```

Plotting functions return figures/axes and do not call `plt.show()`. Use
`plot_height_correction` to compare marker XY with/without height compensation,
and `plot_estimates` with N×3 pose arrays and optional N×3×3 covariance arrays.

## Verification

From `Repo`:

```sh
python -m unittest discover -s navigation/tests
```

Checks exercise the included recorded image, configured asset paths, cm/degree
prediction, independent plotting, all mission transitions, obstacle-driven port
reselection for both mission phases, kidnapping recovery and
confirmed shutdown with fake telemetry. They do not connect to hardware or depend
on the old project tests.
