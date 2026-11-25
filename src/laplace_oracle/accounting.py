"""Aggregate provider-reported usage for sessions tagged by this study."""

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import tinker

from .panels import HOME, save


def usage() -> dict:
    now = datetime.now(timezone.utc)
    # Start of this experiment from the private qualification artifact.
    stamp = (HOME / "provider" / "preflight.json").stat().st_mtime
    start = datetime.fromtimestamp(stamp, timezone.utc).replace(
        minute=0, second=0, microsecond=0
    )
    end = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    report = tinker.AdminClient().get_billing_usage(start, end).result()
    ids = {
        key
        for key, value in report.sessions.items()
        if (value.user_metadata or {}).get("experiment") == "laplace-oracle-v1"
    }
    groups = defaultdict(
        lambda: dict(
            events=0,
            tokens=0,
            reported_estimated_usd=0.0,
            events_without_estimate=0,
            models=set(),
        )
    )
    for event in report.data:
        if event.session_id not in ids:
            continue
        kind = event.event_info.type
        g = groups[kind]
        g["events"] += 1
        g["tokens"] += getattr(event.event_info, "token_count", 0)
        if event.estimated_cost_usd is None:
            g["events_without_estimate"] += 1
        else:
            g["reported_estimated_usd"] += event.estimated_cost_usd
        if event.base_model:
            g["models"].add(event.base_model)
    for g in groups.values():
        g["models"] = sorted(g["models"])
    data = dict(
        query_at=now.isoformat(),
        beginning=start.isoformat(),
        cost_data_through=report.cost_data_through.isoformat()
        if report.cost_data_through
        else None,
        scoped_sessions=len(ids),
        usage=dict(groups),
        scope="tagged sessions, provider estimates; billing records may lag",
    )
    save(HOME / "provider" / f"usage-{now.strftime('%Y%m%dT%H%M%S')}.json", data)
    return data


if __name__ == "__main__":
    print(json.dumps(usage(), indent=2))
