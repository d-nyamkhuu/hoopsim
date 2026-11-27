"""CLI runner for motion quality metrics over engine batches.
python tools/motion_metrics.py [n_seeds] [pace]
python tools/motion_metrics.py --showcases 0 2 15
python tools/motion_metrics.py --tactics 15
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.metrics import (  # noqa: F401
    TACTIC_SECONDS, contact_skate, continuity, metrics,
    officiating_sweep, showcase_metrics, showcase_sweep,
    slide_stats, stiffness, tactical_metrics, tactical_sweep,
)

if __name__ == "__main__":
    if sys.argv[1:2] in (["--showcases"], ["--tactics"], ["--officiating"]):
        sweep = {"--tactics": tactical_sweep, "--showcases": showcase_sweep, "--officiating": officiating_sweep}[sys.argv[1]]
        print(json.dumps(sweep([int(a) for a in sys.argv[2:]] or [15]), default=float, indent=2))
        sys.exit(0)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    pace = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
    print(metrics(n, pace))
