"""What changed in the catalog: the providers and the models they offer.

:func:`diff` compares the catalog with the snapshot taken last time and gives
one :class:`CatalogChange` for each provider or model that came, went or was
renamed. :func:`summarize` nets the changes of a period per provider, so a
model that vanished and came back within it is not mentioned.

A provider going offline is not a change: it keeps its models, and the
``provider_offline`` alert covers it.

Periods are days or weeks (from Monday) in the server's time zone (``TZ``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import TypedDict

PROVIDER_ADDED = "provider_added"
PROVIDER_REMOVED = "provider_removed"
PROVIDER_RENAMED = "provider_renamed"
MODEL_ADDED = "model_added"
MODEL_REMOVED = "model_removed"

DAILY = "daily"
WEEKLY = "weekly"
OFF = "none"
VIEWS = (DAILY, WEEKLY)
FREQUENCIES = (OFF, DAILY, WEEKLY)


class SnapshotProvider(TypedDict):
    name: str
    models: list[str]


# A provider's identity (its id and when it was created) -> what it offers.
type Snapshot = dict[str, SnapshotProvider]


@dataclass(frozen=True)
class CatalogChange:
    kind: str
    provider: str
    model: str | None = None
    previous_name: str | None = None


def _in_order(renames: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The (old, new) *renames* seen at once, ordered so that each new name is
    free by its turn; names that were swapped go through a stand-in."""
    left, out = list(renames), []
    while left:
        taken = {old for old, _ in left}
        step = next((r for r in left if r[1] not in taken), None)
        if step is None:
            old, new = left.pop(0)
            stand_in = f"{old} -> {new}"
            out.append((old, stand_in))
            left.append((stand_in, new))
        else:
            left.remove(step)
            out.append(step)
    return out


def diff(old: Snapshot, new: Snapshot) -> list[CatalogChange]:
    """The changes from *old* to *new*: removals first, so a provider that was
    deleted and added again under its name nets out in a summary, then
    renames, so that every later change goes by the new names."""
    out: list[CatalogChange] = []
    for key, p in old.items():
        if key not in new:
            out += [
                CatalogChange(MODEL_REMOVED, p["name"], m) for m in sorted(p["models"])
            ]
            out.append(CatalogChange(PROVIDER_REMOVED, p["name"]))
    renames = [
        (old[key]["name"], p["name"])
        for key, p in new.items()
        if key in old and old[key]["name"] != p["name"]
    ]
    out += [
        CatalogChange(PROVIDER_RENAMED, name, previous_name=before)
        for before, name in _in_order(renames)
    ]
    for key, p in new.items():
        name = p["name"]
        if key not in old:
            out.append(CatalogChange(PROVIDER_ADDED, name))
        had = set(old[key]["models"]) if key in old else set()
        has = set(p["models"])
        out += [CatalogChange(MODEL_REMOVED, name, m) for m in sorted(had - has)]
        out += [CatalogChange(MODEL_ADDED, name, m) for m in sorted(has - had)]
    return out


@dataclass
class ProviderSummary:
    """One provider's net change over a period."""

    name: str
    # "added", "removed", or "" for a provider there before and after.
    status: str = ""
    previous_name: str | None = None
    # Model -> True (added) or False (removed).
    _models: dict[str, bool] = field(default_factory=dict)

    @property
    def models_added(self) -> list[str]:
        return sorted(m for m, added in self._models.items() if added)

    @property
    def models_removed(self) -> list[str]:
        return sorted(m for m, added in self._models.items() if not added)

    @property
    def changed(self) -> bool:
        return bool(self.status or self.previous_name or self._models)

    def model(self, name: str, added: bool) -> None:
        if self._models.get(name, added) != added:
            del self._models[name]  # back to how it was
        else:
            self._models[name] = added


def summarize(changes: Iterable[CatalogChange]) -> list[ProviderSummary]:
    """The net change per provider, sorted by name; *changes* oldest first."""
    by_name: dict[str, ProviderSummary] = {}
    # Providers whose name another one has since taken.
    displaced: list[ProviderSummary] = []
    for c in changes:
        if c.kind == PROVIDER_RENAMED and c.previous_name:
            p = by_name.pop(c.previous_name, None) or ProviderSummary(c.previous_name)
            original = p.previous_name or c.previous_name
            p.name = c.provider
            if p.status != "added":
                p.previous_name = original if original != c.provider else None
            if c.provider in by_name:
                displaced.append(by_name[c.provider])
            by_name[c.provider] = p
            continue
        p = by_name.setdefault(c.provider, ProviderSummary(c.provider))
        if c.kind == PROVIDER_ADDED:
            p.status = "" if p.status == "removed" else "added"
        elif c.kind == PROVIDER_REMOVED:
            if p.status == "added":
                del by_name[c.provider]  # came and went within the period
            else:
                p.status = "removed"
        elif c.model is not None:
            p.model(c.model, c.kind == MODEL_ADDED)
    return sorted(
        (p for p in (*by_name.values(), *displaced) if p.changed),
        key=lambda p: p.name.lower(),
    )


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def headline(summary: list[ProviderSummary]) -> str:
    """``1 provider added, 3 models removed``; "no changes" when empty."""
    counts = [
        (sum(p.status == "added" for p in summary), "provider", "added"),
        (sum(p.status == "removed" for p in summary), "provider", "removed"),
        (sum(bool(p.previous_name) for p in summary), "provider", "renamed"),
        (sum(len(p.models_added) for p in summary), "model", "added"),
        (sum(len(p.models_removed) for p in summary), "model", "removed"),
    ]
    parts = [f"{_count(n, noun)} {verb}" for n, noun, verb in counts if n]
    return ", ".join(parts) or "no changes"


# --- periods ---


def midnight(day: date) -> datetime:
    """When *day* starts in the server's time zone."""
    return datetime.combine(day, time()).astimezone(UTC)


def period_start(view: str, day: date) -> date:
    """The first day of the day or week that *day* is in."""
    return day - timedelta(days=day.weekday()) if view == WEEKLY else day


def period_end(view: str, start: date) -> date:
    """The day after the last one of the period starting on *start*."""
    return start + timedelta(days=7 if view == WEEKLY else 1)


def local_day(when: datetime) -> date:
    return when.astimezone().date()


def day_label(day: date) -> str:
    return f"{day:%A}, {day.day} {day:%B %Y}"


def range_label(start: date, end: date) -> str:
    """The days from *start* up to, not including, *end*."""
    last = end - timedelta(days=1)
    if last <= start:
        return day_label(start)
    return f"{start.day} {start:%B %Y} to {last.day} {last:%B %Y}"
