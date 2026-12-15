from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROC, SUPP = DATA / "processed", DATA / "supplement-data"
CACHE, MODELS, REPORTS = ROOT / "cache", ROOT / "models", ROOT / "reports"

PREPROC_VERSION = "v3"              # Ensures cache invalidation in case preprocessing changes

# JOIN RULES
JOINABLE = ["26ByBiosemi", "29ByBP", "29ByANT"]
TPS = {"29ByANT": 40}                       # Fixed trials per session count
KEEP_LAST = {"26ByBiosemi": 16}             # Stray early event precedes the real block
MAX_EVENT_INDEX = {"29ByANT": 40}           # Keep event_index < 40 (drops t=0 row and trailing marker)

OUT_MAX = 10                        # Model output scale: 0..OUT_MAX
RATING_SCALE = {t: (0.0, 10.0) for t in JOINABLE}
