"""Document tracking on a built checklist: mark items provided, list what's missing, carry
progress over when the claim type changes, and export as Markdown or JSON.

Functions return new Checklist objects rather than mutating, so the dialogue layer can compare
before and after.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from claimcheck.domain.formatting import fmt_date
from claimcheck.domain.models import Checklist, ChecklistItem


@dataclass
class MarkResult:
    checklist: Checklist
    marked: list[str] = field(default_factory=list)  # newly marked as provided
    already: list[str] = field(default_factory=list)  # were already provided
    not_needed: list[str] = field(default_factory=list)  # not on this checklist


@dataclass
class ChecklistDiff:
    added: list[ChecklistItem] = field(default_factory=list)
    removed: list[ChecklistItem] = field(default_factory=list)
    carried_over: list[str] = field(default_factory=list)  # provided items still needed

    @property
    def changed(self) -> bool:
        return bool(self.added or self.removed)


def mark_provided(checklist: Checklist, doc_ids: list[str]) -> MarkResult:
    result = MarkResult(checklist=checklist)
    items = [i.model_copy() for i in checklist.items]
    by_id = {i.doc_id: i for i in items}
    for doc_id in dict.fromkeys(doc_ids):  # de-duplicate, keep order
        item = by_id.get(doc_id)
        if item is None:
            result.not_needed.append(doc_id)
        elif item.provided:
            result.already.append(doc_id)
        else:
            item.provided = True
            result.marked.append(doc_id)
    result.checklist = checklist.model_copy(update={"items": items})
    return result


def missing(checklist: Checklist) -> list[ChecklistItem]:
    """Required items (documents and blocking actions) not yet provided. Optional and
    final-stage items never count as missing."""
    return [i for i in checklist.items if i.stage == "required" and not i.provided]


def provided(checklist: Checklist) -> list[ChecklistItem]:
    return [i for i in checklist.items if i.provided]


def is_complete(checklist: Checklist) -> bool:
    return not missing(checklist)


def carry_over(old: Checklist | None, new: Checklist) -> tuple[Checklist, ChecklistDiff]:
    """After a correction rebuilds the checklist, keep the user's progress on items that are
    still needed and report what was added and removed (UC2: accident -> theft)."""
    if old is None:
        return new, ChecklistDiff()
    old_ids = {i.doc_id for i in old.items}
    new_ids = {i.doc_id for i in new.items}
    had = [i.doc_id for i in old.items if i.provided and i.doc_id in new_ids]
    merged = mark_provided(new, had).checklist
    diff = ChecklistDiff(
        added=[i for i in new.items if i.doc_id not in old_ids],
        removed=[i for i in old.items if i.doc_id not in new_ids],
        carried_over=had,
    )
    return merged, diff


def export(checklist: Checklist, fmt: str = "markdown") -> str:
    if fmt == "json":
        return json.dumps(checklist.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if fmt != "markdown":
        raise ValueError(f"unknown export format {fmt!r}; use 'markdown' or 'json'")

    lines = [f"## {checklist.title}", ""]
    for dl in checklist.deadlines:
        lines.append(f"**{dl.label} {fmt_date(dl.due)}** ({dl.clause})")
    if checklist.deadlines:
        lines.append("")
    sections = [
        ("required", "Required"),
        ("optional", "Only if it applies to you"),
        ("final", "Needed later, at final settlement"),
    ]
    for stage, heading in sections:
        items = [i for i in checklist.items if i.stage == stage]
        if not items:
            continue
        lines.append(f"### {heading}")
        for i in items:
            box = "x" if i.provided else " "
            prefix = "Action: " if i.kind == "action" else ""
            lines.append(f"- [{box}] {prefix}{i.label} ({i.clause})")
        lines.append("")
    if checklist.flags:
        lines.append("### Notes")
        lines += [f"- {f.message}" + (f" ({f.clause})" if f.clause else "") for f in checklist.flags]
        lines.append("")
    n = len(missing(checklist))
    lines.append(f"_{n} required item{'s' if n != 1 else ''} still missing._")
    lines.append("")
    lines.append("_Group 23 Assurance is fictional; this checklist is from synthetic rules._")
    return "\n".join(lines)
