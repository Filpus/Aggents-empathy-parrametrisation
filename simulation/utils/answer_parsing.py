"""Robust extraction of the final numeric answer from an LLM reply.

The original GovSim parsing cuts the reply at the FIRST "Answer:" marker and takes
the first number after it. Some models (e.g. DeepSeek) use "Answer:" as a heading
mid-reply or repeat their reasoning, so the first number after the first marker
can be a list index ("1. The mayor...") instead of the answer. Here we take the
LAST marker that is followed by a number, which matches the prompt's intent
("Put the final answer after 'Answer:'").

Every disagreement with the original parse, and every failed parse, is logged via
`logging` (ends up in the run's main.log) with the prefix PARSE_ANSWER.
"""

import logging

import regex

log = logging.getLogger(__name__)

# Markers accepted as the start of the final answer (case-insensitive).
# Covers "Answer:", "**Answer:**", "**Answer**:", "So, the answer is:".
DEFAULT_MARKERS = r"\*{0,2}answer\*{0,2}\s*:\*{0,2}|so,? the answer is:"


def parse_final_number(text, markers=DEFAULT_MARKERS, number=r"\d+"):
    """Return (number_str or None, n_markers) from the text after the LAST marker.

    Only the last marker counts: if the final answer has no number (e.g. "N/A"),
    we must not fall back to a number that appeared after an earlier marker.
    """
    if not text:
        return None, 0
    found = list(regex.finditer(markers, text, regex.IGNORECASE))
    if not found:
        return None, 0
    num = regex.search(number, text[found[-1].end() :])
    return (num.group(0) if num else None), len(found)


def final_number(lm, original, *, where, agent="", default=None, if_no_number=None):
    """Re-parse the raw reply of `lm`; fall back to the original pathfinder parse.

    lm: pathfinder Model after gen/find (carries `last_response` for API models)
    original: value produced by the original GovSim parsing (str)
    where: short label of the call site, for the log
    default: the default value the original parse falls back to
    if_no_number: value to return when the final marker is present but has no
        number after it (e.g. "Answer: N/A" -> no agreed limit). None = keep original.
    """
    raw = getattr(lm, "last_response", "") or ""
    if not raw:
        # non-API backend or no reply recorded: keep original behaviour
        return original

    parsed, n_markers = parse_final_number(raw)
    if parsed is None and n_markers > 0 and if_no_number is not None:
        if str(original) != str(if_no_number):
            log.warning(
                "PARSE_ANSWER changed where=%s agent=%s markers=%d original=%r "
                "final=%r (no number after last marker)",
                where,
                agent,
                n_markers,
                original,
                if_no_number,
            )
        return if_no_number
    if parsed is None:
        log.warning(
            "PARSE_ANSWER fail where=%s agent=%s markers=%d original=%r reply_tail=%r",
            where,
            agent,
            n_markers,
            original,
            raw[-300:],
        )
        return original
    if str(parsed) != str(original):
        log.warning(
            "PARSE_ANSWER changed where=%s agent=%s markers=%d original=%r final=%r "
            "original_was_default=%s",
            where,
            agent,
            n_markers,
            original,
            parsed,
            default is not None and str(original) == str(default),
        )
    elif n_markers > 1:
        log.info(
            "PARSE_ANSWER multi_marker where=%s agent=%s markers=%d value=%r",
            where,
            agent,
            n_markers,
            parsed,
        )
    return parsed
