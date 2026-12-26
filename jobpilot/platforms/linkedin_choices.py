"""LinkedIn's unlabelled radio groups and tick lists.

In the 2026 Easy Apply dialog an option's text sits next to its input, not in a <label>, and the
question sits above the group. Reading only labels, every choice reads "on" and is skipped.
"""

from __future__ import annotations

import re
from typing import Any

from jobpilot.forms import ManualRequiredError

# Marks every option's clickable wrapper with data-jp-choice and reports the groups.
_GROUPS_JS = r"""d => {
  const clean = e => (e.innerText || '').replace(/\s+/g, ' ').trim();
  const all = [...d.querySelectorAll('input[type=radio], input[type=checkbox]')]
    .filter(i => !/\.(pdf|docx?)$/i.test(i.getAttribute('aria-label') || ''));
  const count = e => all.filter(i => e.contains(i)).length;
  const wrapper = i => {
    for (let e = i; e && e !== d; e = e.parentElement) {
      if (count(e) > 1) return null;
      if (clean(e)) return e;
    }
    return null;
  };
  const together = i => {
    if (i.type === 'radio' && i.name) return all.filter(o => o.type === 'radio' && o.name === i.name);
    for (let e = i.parentElement; e && e !== d; e = e.parentElement) {
      if (count(e) > 1) {
        const near = all.filter(o => e.contains(o) && o.type === i.type);
        return near.some(o => seen.has(o)) ? [i] : near;  // a lone box next to a list stays lone
      }
    }
    return [i];
  };
  const seen = new Set(), groups = [];
  for (const first of all) {
    if (seen.has(first)) continue;
    const members = together(first);
    members.forEach(m => seen.add(m));
    if (members.length < 2) continue;
    if (members.some(m => [...(m.labels || [])].some(l => clean(l)))) continue;  // labelled: read elsewhere
    const wraps = members.map(wrapper);
    if (wraps.some(w => !w)) continue;
    const texts = wraps.map(clean);
    let box = first.parentElement;
    while (box && box !== d && !members.every(m => box.contains(m))) box = box.parentElement;
    const fold = s => s.replace(/\s+/g, ' ').replace(/[*\s]+$/, '').trim().toLowerCase();
    const options = texts.map(fold);
    const aria = first.getAttribute('aria-label') || '';
    const shared = aria && members.every(m => m.getAttribute('aria-label') === aria) && !options.includes(fold(aria));
    let question = '';
    for (; box && box !== d && !question; box = box.parentElement) {
      if (count(box) > members.length) break;
      const lines = (box.innerText || '').split('\n').map(s => s.trim()).filter(Boolean);
      const at = lines.findIndex(l => options.includes(fold(l)));
      question = (at < 0 ? lines : lines.slice(0, at)).filter(l => !/^required$/i.test(l)).pop() || '';
    }
    const starred = /\*\s*$/.test(question);
    if (shared) question = aria;
    if (!question) continue;
    const g = groups.length;
    wraps.forEach((w, n) => {
      w.setAttribute('data-jp-choice', g + '-' + n);
      // The element that shows the text is what gets clicked (CSS may change how it reads).
      const text = [...w.querySelectorAll('*')].find(e => !e.children.length && clean(e)) || w;
      text.setAttribute('data-jp-click', g + '-' + n);
    });
    groups.push({
      kind: first.type,
      question,
      required: starred || /\*\s*$/.test(question) || members.some(m => m.required || m.getAttribute('aria-required') === 'true'),
      checked: members.some(m => m.checked),
      ticked: members.map(m => m.checked),
      options: texts,
    });
  }
  return groups;
}"""

_SKILL_QUESTION = re.compile(r"skill|strength|technolog|tech stack|\btools?\b|framework|language|proficien|familiar|hands.?on", re.I)
# A claim of length, level or lack is never answered from a bare skill name.
_NEEDS_THE_USER = re.compile(
    r"\bnot\b|n't\b|\bnever\b|unfamiliar|\black|\byears?\b|\d\s*\+|professional|production|commercial|certifi|expert|advanced", re.I
)
_NOT_A_LIST = re.compile(r"agree|consent|terms|polic|certify|declare|acknowledge|authori[sz]", re.I)


def pick_from_tick_list(question: str, options: list[str], form_answerer: Any) -> list[str]:
    """Options to tick: the saved answer, else (for a skills question) exact profile skills only."""
    saved = form_answerer._lookup_custom_question(question)
    if saved:
        wanted = {part.strip().lower() for part in re.split(r"[;,\n]", saved) if part.strip()}
        return [o for o in options if o.lower() in wanted]
    if not _SKILL_QUESTION.search(question) or _NEEDS_THE_USER.search(question):
        return []
    skills = {str(s).strip().lower() for s in (form_answerer.profile.get("skills") or []) if str(s).strip()}
    return [
        o for o in options
        if o.lower() in skills or all(part.strip().lower() in skills for part in o.split("/"))
    ]


def fill_choice_groups(modal: Any, job: dict[str, Any], form_answerer: Any) -> list[str]:
    """Answer every unanswered radio group and tick list in the dialog. Returns the questions answered."""
    groups = modal.evaluate(_GROUPS_JS)
    if not isinstance(groups, list):
        return []
    filled: list[str] = []
    for g, group in enumerate(groups):
        options = group["options"]
        question = group["question"].rstrip("* ").strip()
        if group["checked"]:
            continue
        if group["kind"] == "radio":
            answer = form_answerer.answer_question(question, options=options, job_context=job)
            picks = [n for n, o in enumerate(options) if o.strip().lower() == str(answer).strip().lower()][:1]
            if not picks:
                raise ManualRequiredError(question, f"Could not match radio option {answer!r}")
        else:
            if any(_NOT_A_LIST.search(o) or len(o) > 80 for o in options):
                continue  # consent boxes: the single-checkbox rule decides each one
            chosen = pick_from_tick_list(question, options, form_answerer)
            picks = [n for n, o in enumerate(options) if o in chosen]
            if not picks:
                saved = form_answerer._lookup_custom_question(question)
                if group["required"] and (saved or _SKILL_QUESTION.search(question)):
                    raise ManualRequiredError(question, "No option in this list is backed by your profile")
                continue
        for n in picks:
            modal.evaluate(_GROUPS_JS)  # a click can redraw the group and drop the markers
            # The input often has no box of its own: click the text, as a person would.
            try:
                modal.locator(f'[data-jp-click="{g}-{n}"]').first.click()
            except Exception as exc:
                raise ManualRequiredError(question, f"Could not click {options[n]!r}: {str(exc)[:120]}") from exc
            after = modal.evaluate(_GROUPS_JS)
            if not (g < len(after) and after[g]["ticked"][n]):
                raise ManualRequiredError(question, f"Could not select {options[n]!r}")
        filled.append(question)
    return filled
