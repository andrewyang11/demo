# CARLA Town04 Figure-8 Autonomous Driving Platform

This project provides a deterministic lane-change benchmark for algorithm testing in CARLA:

- Map: `Town04`
- Area: densest junction region (used as figure-8 road zone)
- Vehicles: ego + dynamic traffic flow
- Ego behavior: autonomous cruising, car-following, lane-changing, overtaking
- Algorithms:
  - `carla`: CARLA BehaviorAgent / Traffic Manager baseline.
  - `standard_mobil`: HFSM + IDM + static MOBIL.
  - `dynamic_mobil`: HFSM + IDM + dynamic MOBIL, matching the thesis target method.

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
python .\scripts\town04_figure8_autodrive.py --town Town04 --algorithm dynamic_mobil --traffic-count 60 --duration 300
```

Or module mode:

```powershell
python -m scripts.town04_figure8_autodrive --town Town04 --algorithm dynamic_mobil --traffic-count 60 --duration 300
```

With explicit CARLA path:

```powershell
python .\scripts\town04_figure8_autodrive.py --carla-root D:\CARLA_0.9.15 --algorithm dynamic_mobil --traffic-count 60 --duration 300
```

Useful options:

- `--ego-behavior aggressive|normal|cautious` (default `aggressive`)
- `--algorithm carla|standard_mobil|dynamic_mobil` (default `dynamic_mobil`)
- `--ego-target-speed 85`
- `--radius 240`
- `--record-dir outputs/runs`
- `--run-id dynamic_mobil_seed7`
- `--no-rendering` (faster simulation)
- `--no-spectator-follow`
- Stable defaults live in `scripts/config.py`; CLI options override them for a single run.

## 4. Algorithm Design

The target algorithm follows the thesis logic:

- HFSM states: `CRUISE`, `FOLLOW`, `PREPARE_LC`, `EXECUTE_LC`.
- IDM longitudinal control:
  - `a_max = 1.8 m/s^2`
  - `b_comfort = 2.2 m/s^2`
  - `T = 1.4 s`
  - `s0 = 2.0 m`
- MOBIL safety criterion:
  - the target-lane lag vehicle must not be forced below `-3.0 m/s^2`.
- Static MOBIL baseline:
  - `p = 0.35`
  - `Delta a_th = 0.35 m/s^2`
- Dynamic MOBIL:
  - local density `rho = min(N_local / 12, 1)`, with a `45 m` detection radius.
  - blocked time accumulates while the ego is pressure-following a slower lead vehicle.
  - target-lane approach speed is `max(0, v_lag - v_ego)`.
  - `p(t) = clip(0.35 + 0.12*rho - 0.02*max(0, t_block - 10), 0.05, 0.80)`.
  - `Delta a_th(t) = clip(0.35 + 0.20*rho + 0.08*Delta v_approach - 0.025*max(0, t_block - 10), 0.20, 1.50)`.
- Comfort and anti-thrashing improvements:
  - same-lane sensing accepts both exact map-lane matches and a local lane-corridor match so lead vehicles at road-id boundaries are not missed.
  - a proximity guard brakes for close actors in the ego corridor even when they are not mapped to the same lane.
  - throttle/brake commands use asymmetric actuator rate limiting and milder open-loop gains to keep IDM acceleration commands from turning into large CARLA acceleration spikes.
  - lane-change cooldown is `7.5 s`, letting dynamic MOBIL exploit blocked-time impatience without rapid return changes.
  - steering rate limiting reduces lane-center overshoot after a lane change.

The dynamic version is intentionally evaluated in high-density traffic (`60` vehicles) with a slow blocker ahead of ego. This creates the thesis' key comparison: static MOBIL tends to wait too long under dense traffic, while dynamic MOBIL first rejects unsafe high-approach gaps and then uses blocked-time impatience to take the safe opening once it appears.

## 5. Batch Experiments

Run the three comparison groups on identical seeds:

```powershell
python .\scripts\run_experiment_batch.py --preset paper
```

Summarize and optionally plot the thesis metrics:

```powershell
python .\scripts\summarize_runs.py --record-dir outputs/runs --out-dir outputs/analysis --plots
python .\scripts\validate_run_outputs.py --record-dir outputs/runs
```

Outputs:

- `*_trace.csv`: 20 Hz ego state, HFSM state, dynamic parameters, MOBIL gain.
- `*_events.csv`: prepare/start/complete/actual lane-change events.
- `*_summary.json`: speed keeping ratio, invalid lane-change rate, max jerk, lag max deceleration.
- `outputs/analysis/aggregate_metrics.md`: paper-ready comparison table.
- `bar_effectiveness_efficiency.png`, `box_ego_max_jerk.png`, `violin_lag_max_decel.png`: plots matching the thesis sections.

Recommended workflow:

1. Start the CARLA server and run `check_carla_env.py`.
2. Run a short smoke test:
```powershell
python .\scripts\run_experiment_batch.py --preset smoke
```
3. If the smoke test produces `outputs/runs/*_summary.json`, run the paper profile:
```powershell
python .\scripts\run_experiment_batch.py --preset paper
```
4. Generate tables and figures:
```powershell
python .\scripts\summarize_runs.py --plots
```
5. Validate completeness:
```powershell
python .\scripts\validate_run_outputs.py
```

For a visual single-case replay matching the thesis' golden case:

```powershell
python .\scripts\run_experiment_batch.py --preset golden_case --algorithms carla,standard_mobil,dynamic_mobil
```

## 6. Expected Behavior

During runtime, console logs report behavior events such as:

- cruising
- following a lead vehicle
- lane changes
- overtake completed

If `BehaviorAgent` is available in your CARLA PythonAPI, ego uses it.
If not, script automatically falls back to Traffic Manager ego mode.

## 7. Files

- `scripts/carla_bootstrap.py`: CARLA PythonAPI path discovery and import bootstrap.
- `scripts/town04_figure8_autodrive.py`: scenario loader, traffic generation, ego autonomous behavior, logging, cleanup.
- `scripts/dynamic_mobil.py`: HFSM, IDM, static/dynamic MOBIL, and run metrics recorder.
- `scripts/run_experiment_batch.py`: deterministic A/B batch runner.
- `scripts/summarize_runs.py`: aggregate tables and plots.
- `scripts/validate_run_outputs.py`: output sanity checker.

## 8. Common Issues

1. `ImportError: No module named carla`
- Fix: set `CARLA_ROOT` or pass `--carla-root`.
- Ensure CARLA egg matches your Python version.

2. Ego fails to spawn
- Reduce `--traffic-count`.
- Increase `--radius`.

3. Behavior feels too conservative
- Use `--ego-behavior aggressive`.
- Increase `--ego-target-speed`.
