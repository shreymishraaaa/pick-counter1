"""Expected-versus-actual arithmetic. Totals always come from the database."""
from sqlalchemy import func, select

from database.models import CountingEvent, CountingSession, Delivery, ManualCorrection


def compute(expected: int, operation: str, loaded: int, unloaded: int, completed: bool, pending: int = 0) -> dict:
    # One-way deliveries: progress is net movement in the delivery's own direction,
    # so a bag carried back is subtracted. Both directions: every crossing is work
    # done, so loaded and unloaded bags are added together.
    net = loaded - unloaded if operation == "loading" else unloaded - loaded
    done = max(loaded + unloaded if operation == "bidirectional" else net, 0)
    gap = expected - done
    if not completed:
        status = "in_progress"
    elif gap > 0:
        status = "shortage"
    elif gap < 0:
        status = "excess"
    else:
        status = "matched"
    return {"expected": expected, "loaded": loaded, "unloaded": unloaded, "net": net, "moved": done, "remaining": max(gap, 0),
            # A shortage is only a fact once the operator closes the delivery.
            "missing": max(gap, 0) if completed else None, "extra": max(-gap, 0),
            "completion": round(100 * done / expected, 1) if expected else 0.0,
            "pending": pending, "status": status}


def delivery_totals(db, d: Delivery) -> dict:
    n = {(a, b): c for a, b, c in db.execute(
        select(CountingEvent.direction, CountingEvent.status, func.count())
        .join(CountingSession, CountingSession.id == CountingEvent.session_id)
        .where(CountingSession.delivery_id == d.id).group_by(CountingEvent.direction, CountingEvent.status))}
    fix = dict(db.execute(select(ManualCorrection.direction, func.sum(ManualCorrection.delta))
                          .where(ManualCorrection.delivery_id == d.id).group_by(ManualCorrection.direction)).all())
    get = lambda k: int(n.get((k, "confirmed"), 0) + (fix.get(k) or 0))
    return compute(d.expected, d.operation, get("loading"), get("unloading"), d.status == "completed",
                   sum(c for (_, s), c in n.items() if s == "pending"))
