"""Quick environment checker for CARLA connectivity and PythonAPI."""

from __future__ import annotations

import argparse

try:
    from carla_bootstrap import import_carla
except ImportError:
    # Support `python -m scripts.check_carla_env`
    from scripts.carla_bootstrap import import_carla


def parse_args():
    parser = argparse.ArgumentParser(description="Check CARLA PythonAPI and server connectivity")
    parser.add_argument("--carla-root", default=None, help="CARLA install root path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=10.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    carla = import_carla(args.carla_root)

    print(f"[ok] CARLA module: {carla.__file__}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    world_map = world.get_map()

    print(f"[ok] Connected to CARLA server at {args.host}:{args.port}")
    print(f"[ok] Current map: {world_map.name}")
    print(f"[ok] Spawn points: {len(world_map.get_spawn_points())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
