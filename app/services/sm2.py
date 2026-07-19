"""SM-2 spaced repetition algorithm for learning progress tracking.

Implements the standard SuperMemo SM-2 algorithm with the following parameters:

- Quality (q): 0–5 scale rating of recall quality
  - 0–2: forgotten / incorrect (reset repetitions, interval → 1 day)
  - 3–5: correct recall with varying ease
- Easiness Factor (EF): starts at 2.5, adjusted based on quality
- Interval: grows multiplicatively based on EF

Reference: https://www.supermemo.com/en/archives1990-2015/english/ol/sm2
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# SM-2 default easiness factor
DEFAULT_EASE_FACTOR = 2.5

# Minimum easiness factor (prevents EF from dropping too low)
MIN_EASE_FACTOR = 1.3

# Quality → interval mapping for first review (repetitions = 0 → 1)
# After first successful review: 1 day
# After second: 6 days
FIRST_INTERVALS = {1: 1, 2: 6}

# Quality threshold: below this is considered "forgotten"
FORGOTTEN_THRESHOLD = 3

# Status constants
STATUS_NEW = "new"
STATUS_LEARNING = "learning"
STATUS_REVIEWING = "reviewing"
STATUS_MASTERED = "mastered"

# Mastered threshold: items with interval >= 90 days are considered mastered
MASTERED_INTERVAL_DAYS = 90


# ---------------------------------------------------------------------------
# SM-2 Algorithm
# ---------------------------------------------------------------------------


def sm2_step(
    quality: int,
    repetitions: int,
    ease_factor: float,
    interval_days: int,
) -> dict:
    """Compute the next SM-2 state from a single review.

    Args:
        quality: Recall quality, 0–5.
            - 0: complete blackout
            - 1: incorrect, but correct answer remembered upon seeing it
            - 2: incorrect, but correct answer seemed easy to recall
            - 3: correct with serious difficulty
            - 4: correct after hesitation
            - 5: perfect response
        repetitions: Current number of consecutive correct reviews.
        ease_factor: Current easiness factor (≥ 1.3).
        interval_days: Current interval between reviews in days.

    Returns:
        A dict with keys ``repetitions``, ``ease_factor``, ``interval_days``,
        ``next_review`` (datetime), and ``status``.
    """
    quality = max(0, min(5, quality))

    if quality < FORGOTTEN_THRESHOLD:
        # Forgotten — reset
        new_repetitions = 0
        new_interval = 1
        new_ef = max(MIN_EASE_FACTOR, ease_factor - 0.2)
        new_status = STATUS_LEARNING
    else:
        # Correct recall
        new_repetitions = repetitions + 1

        # Compute new easiness factor
        new_ef = ease_factor + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
        new_ef = max(MIN_EASE_FACTOR, new_ef)

        # Compute new interval
        if new_repetitions == 1:
            new_interval = 1
        elif new_repetitions == 2:
            new_interval = 6
        else:
            new_interval = round(interval_days * new_ef)

        # Cap at 365 days
        new_interval = min(new_interval, 365)

        # Determine status
        if new_interval >= MASTERED_INTERVAL_DAYS:
            new_status = STATUS_MASTERED
        elif new_repetitions >= 3:
            new_status = STATUS_REVIEWING
        else:
            new_status = STATUS_LEARNING

    next_review = datetime.now(timezone.utc) + timedelta(days=new_interval)

    return {
        "repetitions": new_repetitions,
        "ease_factor": round(new_ef, 4),
        "interval_days": new_interval,
        "next_review": next_review,
        "status": new_status,
    }


def compute_due_date(
    interval_days: int,
    from_date: datetime | None = None,
) -> datetime:
    """Compute the next review date from an interval.

    Args:
        interval_days: Number of days until next review.
        from_date: Base date (defaults to now UTC).

    Returns:
        A timezone-aware UTC datetime.
    """
    base = from_date or datetime.now(timezone.utc)
    return base + timedelta(days=interval_days)
