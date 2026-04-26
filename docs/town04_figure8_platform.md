# CARLA Town04 Figure-8 Autonomous Driving Platform

This project provides a runnable first scenario for algorithm testing in CARLA:

- Map: `Town04`
- Area: densest junction region (used as figure-8 road zone)
- Vehicles: ego + dynamic traffic flow
- Ego behavior: autonomous cruising, car-following, lane-changing, overtaking

## 1. Prerequisites

1. CARLA is installed locally (tested with 0.9.x family).
2. Python 3.x version matches CARLA PythonAPI build.
3. You can start a CARLA server process.
4. `carla` is importable in your Python env:
- Option A: install as library (recommended)
```powershell
python -m pip install carla
```
- Option B: set `CARLA_ROOT` and use CARLA bundled PythonAPI path.

Set environment variable (recommended):

```powershell
$env:CARLA_ROOT = "D:\CARLA_0.9.15"
```

`CARLA_ROOT` should contain `PythonAPI/carla/dist/carla-*.egg`.

## 2. Start CARLA Server

In another terminal:

```powershell
cd $env:CARLA_ROOT\WindowsNoEditor
.\CarlaUE4.exe
```

Optional headless mode:

```powershell
.\CarlaUE4.exe -RenderOffScreen
```

## 3. Run Scenario

Optional environment check first:

```powershell
python .\scripts\check_carla_env.py
# or (if using CARLA_ROOT mode)
python .\scripts\check_carla_env.py --carla-root D:\CARLA_0.9.15
```

From this repo root (replace `python` with your CARLA-compatible Python 3 executable if needed):

```powershell
python .\scripts\town04_figure8_autodrive.py --town Town04 --traffic-count 50 --duration 300
```

Or module mode:

```powershell
python -m scripts.town04_figure8_autodrive --town Town04 --traffic-count 50 --duration 300
```

With explicit CARLA path:

```powershell
python .\scripts\town04_figure8_autodrive.py --carla-root D:\CARLA_0.9.15 --traffic-count 50 --duration 300
```

Useful options:

- `--ego-behavior aggressive|normal|cautious` (default `aggressive`)
- `--ego-target-speed 85`
- `--radius 240`
- `--no-rendering` (faster simulation)
- `--no-spectator-follow`

## 4. Expected Behavior

During runtime, console logs report behavior events such as:

- cruising
- following a lead vehicle
- lane changes
- overtake completed

If `BehaviorAgent` is available in your CARLA PythonAPI, ego uses it.
If not, script automatically falls back to Traffic Manager ego mode.

## 5. Files

- `scripts/carla_bootstrap.py`: CARLA PythonAPI path discovery and import bootstrap.
- `scripts/town04_figure8_autodrive.py`: scenario loader, traffic generation, ego autonomous behavior, logging, cleanup.

## 6. Common Issues

1. `ImportError: No module named carla`
- Fix: set `CARLA_ROOT` or pass `--carla-root`.
- Ensure CARLA egg matches your Python version.

2. Ego fails to spawn
- Reduce `--traffic-count`.
- Increase `--radius`.

3. Behavior feels too conservative
- Use `--ego-behavior aggressive`.
- Increase `--ego-target-speed`.
