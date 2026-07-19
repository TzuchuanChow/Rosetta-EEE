#!/usr/bin/env python3
"""Generate mock test annotations from Big Bang Theory S01 subtitle files.

This script parses all S01 subtitle files, classifies sentences into
"worth learning" (Sheldon-style / complex / scientific) and "not worth
learning" (fillers, greetings, very short responses), and outputs a
balanced JSON annotation file for training.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root — so we can import app.services even when run standalone
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from app.services.subtitle_parser import SubtitleParser, ParsedSentence  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = _PROJECT_ROOT / "data" / "subtitles"
OUTPUT_FILE = _PROJECT_ROOT / "data" / "test_annotations.json"

TARGET_TOTAL = 100
TARGET_POSITIVE = 50
TARGET_NEGATIVE = 50

# ---------------------------------------------------------------------------
# Positive pattern: scientific / technical vocabulary
# ---------------------------------------------------------------------------
_SCIENTIFIC_WORDS: set[str] = {
    "quantum", "photon", "hypothesis", "theorem", "particle", "equation",
    "electron", "proton", "neutron", "nucleus", "atom", "molecule",
    "gravitational", "relativity", "velocity", "acceleration", "mass",
    "energy", "frequency", "wavelength", "spectrum", "radiation",
    "entropy", "thermodynamic", "superconductivity", "semiconductor",
    "algorithm", "polynomial", "exponential", "logarithm", "calculus",
    "derivative", "integral", "differential", "matrix", "vector",
    "tensor", "scalar", "paradox", "infinity", "dimension",
    "supernova", "galaxy", "nebula", "cosmic", "astrophysics",
    "genome", "chromosome", "mutation", "enzyme", "catalyst",
    "neurotransmitter", "synapse", "dopamine", "serotonin",
    "isotope", "radioactive", "fission", "fusion", "plasma",
    "cryogenic", "superfluid", "bose-einstein", "condensate",
    "string theory", "dark matter", "dark energy", "event horizon",
    "singularity", "wormhole", "time dilation", "uncertainty principle",
    "schrodinger", "heisenberg", "planck", "higgs boson",
    "experiment", "laboratory", "research", "peer review",
    "methodology", "empirical", "theoretical", "postulate",
    "corollary", "axiom", "lemma", "conjecture", "proof",
    "topology", "geometry", "algebra", "trigonometry",
    "robotics", "cybernetics", "artificial intelligence",
    "super collider", "hadron", "quark", "lepton", "boson", "fermion",
    "laser", "hologram", "superposition", "entanglement",
    "neutrino", "positron", "antimatter",
}

# ---------------------------------------------------------------------------
# Negative pattern: common short filler responses
# ---------------------------------------------------------------------------
_SHORT_FILLERS: set[str] = {
    "yes", "no", "okay", "ok", "what", "thanks", "thank you",
    "sorry", "excuse me", "hi", "hello", "hey", "bye", "goodbye",
    "sure", "fine", "great", "wow", "really", "right", "please",
    "well", "oh", "ah", "um", "hmm", "uh-huh", "nope", "yep",
    "yeah", "nah", "huh", "whoa", "yup",
}


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def _is_long(text: str) -> bool:
    """Sentence longer than 80 characters."""
    return len(text) > 80


def _has_scientific_vocab(text: str) -> bool:
    """Check if text contains scientific/technical vocabulary."""
    lower = text.lower()
    return any(word in lower for word in _SCIENTIFIC_WORDS)


def _has_complex_grammar(text: str) -> bool:
    """Check for complex grammar patterns: conditionals, passive, subjunctive."""
    lower = text.lower()

    # Conditionals: if ... then, unless, provided that, were I, had I, should you
    conditional_patterns = [
        r"\bif\b.*\b(then|would|could|might|will)\b",
        r"\bunless\b",
        r"\bprovided that\b",
        r"\bwere\s+(I|he|she|it|they|we|you)\b",
        r"\bhad\s+(I|he|she|it|they|we|you)\b.*\bwould\b",
        r"\bshould\s+(I|he|she|it|they|we|you)\b",
        r"\bwhether\b.*\bor\b",
    ]

    # Passive voice patterns: forms of "be" + past participle
    passive_patterns = [
        r"\b(is|are|was|were|been|being|be|am)\s+\w+(ed|en|t)\b",
        r"\b(is|are|was|were|been|being|be|am)\s+\w+(ized|ated|fied|ised)\b",
    ]

    # Subjunctive patterns
    subjunctive_patterns = [
        r"\bif\s+(I|he|she|it)\s+were\b",
        r"\bwish\s+(I|he|she|it)\s+were\b",
        r"\b(I|we)\s+suggest\b",
        r"\b(I|we)\s+recommend\b",
        r"\b(I|we)\s+propose\b",
        r"\b(I|we)\s+insist\b",
        r"\bit\s+is\s+(essential|important|necessary|crucial|vital)\s+that\b",
    ]

    all_grammar = conditional_patterns + passive_patterns + subjunctive_patterns

    for pattern in all_grammar:
        if re.search(pattern, lower):
            return True
    return False


def _has_formal_register(text: str) -> bool:
    """Check for academic or formal register markers."""
    lower = text.lower()

    formal_markers = [
        r"\b(therefore|thus|consequently|furthermore|moreover|nevertheless)\b",
        r"\b(however|nonetheless|accordingly|hence|whereas|whereby)\b",
        r"\b(one\s+might|one\s+could|one\s+would|one\s+may)\b",
        r"\b(it\s+is\s+(possible|likely|probable|conceivable|plausible|apparent))\b",
        r"\b(in\s+principle|in\s+theory|in\s+practice|in\s+essence|in\s+conclusion)\b",
        r"\b(the\s+fact\s+that|the\s+notion\s+that|the\s+idea\s+that)\b",
        r"\b(it\s+(follows|stands\s+to\s+reason|goes\s+without\s+saying))\b",
        r"\b(by\s+definition|by\s+virtue\s+of|with\s+regard\s+to)\b",
        r"\b(as\s+(it\s+)?were)\b",
        r"\b(insofar\s+as|inasmuch\s+as|notwithstanding)\b",
        r"\b(per\s+se|a\s+priori|a\s+posteriori|ad\s+hoc|de\s+facto)\b",
        r"\b(i\.e\.|e\.g\.|et\s+al\.|cf\.|viz\.)\b",
    ]

    for pattern in formal_markers:
        if re.search(pattern, lower):
            return True
    return False


def is_worth_learning(text: str) -> tuple[bool, str]:
    """Determine if a sentence is 'worth learning' (positive label).

    Returns (label, reason_string).
    """
    reasons: list[str] = []

    if _is_long(text):
        reasons.append("long_sentence")

    if _has_scientific_vocab(text):
        reasons.append("scientific_vocabulary")

    if _has_complex_grammar(text):
        reasons.append("complex_grammar")

    if _has_formal_register(text):
        reasons.append("formal_register")

    if reasons:
        return True, "+".join(reasons)

    return False, ""


def is_not_worth_learning(text: str) -> tuple[bool, str]:
    """Determine if a sentence is 'not worth learning' (negative label).

    Returns (label, reason_string).
    """
    stripped = text.strip().rstrip(".?!,:;").strip().lower()

    # Very short responses
    if len(text) < 20:
        if stripped in _SHORT_FILLERS:
            return True, "short_filler_response"
        # Single word or very short
        if len(text.split()) <= 2:
            return True, "very_short_utterance"

    # Filler phrases without substance
    filler_patterns = [
        r"^(oh|ah|um|er|hmm|uh)\b",
        r"^(well|so|anyway|actually|basically|literally|honestly),?\s*$",
        r"^(I\s+see|I\s+guess|I\s+suppose|I\s+don't\s+know|I\s+have\s+no\s+idea)\.?$",
        r"^(come\s+on|hang\s+on|hold\s+on|wait\s+a\s+minute|hold\s+up)\.?$",
        r"^(that's\s+(right|true|great|nice|cool|awesome|interesting|funny|weird|strange))\.?$",
        r"^(what\s+(do\s+you\s+mean|are\s+you\s+talking\s+about|happened|was\s+that))\.?$",
        r"^(are\s+you\s+(sure|serious|kidding|okay|alright))\.?$",
    ]
    for pat in filler_patterns:
        if re.match(pat, stripped):
            return True, "filler_phrase"

    # Simple greetings
    greeting_patterns = [
        r"^(hi|hello|hey|good\s+(morning|afternoon|evening|night))\b",
        r"^(how\s+are\s+you|how's\s+it\s+going|what's\s+up)\b",
        r"^(nice\s+to\s+meet\s+you|pleased\s+to\s+meet\s+you)\b",
        r"^(see\s+you|later|bye|goodbye|good\s+night)\b",
    ]
    for pat in greeting_patterns:
        if re.match(pat, stripped):
            return True, "simple_greeting"

    return False, ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = SubtitleParser()

    # Collect all parsed sentences from all subtitle files
    all_sentences: list[tuple[ParsedSentence, str]] = []  # (sentence, filename)
    episode_sources: set[str] = set()

    srt_files = sorted(DATA_DIR.glob("*.srt"))
    print(f"Found {len(srt_files)} subtitle files")

    for filepath in srt_files:
        filename = filepath.name
        # Extract episode identifier (e.g., "1x01") for diversity tracking
        ep_match = re.search(r"(\d+x\d+)", filename)
        episode_id = ep_match.group(1) if ep_match else filename
        episode_sources.add(episode_id)

        try:
            result = parser.parse_file(filepath)
        except Exception as exc:
            print(f"  SKIP {filename}: {exc}")
            continue

        for sent in result.sentences:
            all_sentences.append((sent, filename))

    print(f"Parsed {len(all_sentences)} sentences from {len(episode_sources)} unique episodes")

    # Classify into positive and negative candidates
    positive_candidates: list[tuple[ParsedSentence, str, str]] = []
    negative_candidates: list[tuple[ParsedSentence, str, str]] = []

    # Track which patterns we've selected from, for diversity
    pos_by_pattern: dict[str, list[tuple[ParsedSentence, str]]] = defaultdict(list)
    neg_by_pattern: dict[str, list[tuple[ParsedSentence, str]]] = defaultdict(list)

    for sent, filename in all_sentences:
        text = sent.clean_text

        is_pos, pos_reason = is_worth_learning(text)
        if is_pos:
            positive_candidates.append((sent, filename, pos_reason))
            for reason in pos_reason.split("+"):
                pos_by_pattern[reason].append((sent, filename))

        is_neg, neg_reason = is_not_worth_learning(text)
        if is_neg:
            negative_candidates.append((sent, filename, neg_reason))
            neg_by_pattern[neg_reason].append((sent, filename))

    print(f"\nPositive candidates: {len(positive_candidates)}")
    print(f"Negative candidates: {len(negative_candidates)}")

    # ------------------------------------------------------------------
    # Diversity-aware selection
    # ------------------------------------------------------------------

    import random
    random.seed(42)

    selected_positive: list[tuple[ParsedSentence, str, str]] = []
    selected_negative: list[tuple[ParsedSentence, str, str]] = []

    # Positive: aim for diversity across patterns and episodes
    pos_patterns = list(pos_by_pattern.keys())
    per_pattern_pos = max(1, TARGET_POSITIVE // len(pos_patterns))

    used_texts: set[str] = set()
    used_eps_pos: dict[str, int] = defaultdict(int)

    for pattern in pos_patterns:
        candidates = pos_by_pattern[pattern]
        random.shuffle(candidates)
        count = 0
        for sent, filename in candidates:
            if count >= per_pattern_pos + 2:  # slight oversampling per pattern
                break
            if sent.clean_text in used_texts:
                continue
            ep_match = re.search(r"(\d+x\d+)", filename)
            ep = ep_match.group(1) if ep_match else filename
            if used_eps_pos[ep] >= 5:  # max 5 per episode for positive
                continue
            selected_positive.append((sent, filename, pattern))
            used_texts.add(sent.clean_text)
            used_eps_pos[ep] += 1
            count += 1

    # Trim to exactly TARGET_POSITIVE, taking longest/most interesting first
    selected_positive.sort(key=lambda x: len(x[0].clean_text), reverse=True)
    selected_positive = selected_positive[:TARGET_POSITIVE]

    # Negative: aim for diversity
    neg_patterns = list(neg_by_pattern.keys())
    per_pattern_neg = max(1, TARGET_NEGATIVE // len(neg_patterns))

    used_eps_neg: dict[str, int] = defaultdict(int)

    for pattern in neg_patterns:
        candidates = neg_by_pattern[pattern]
        random.shuffle(candidates)
        count = 0
        for sent, filename in candidates:
            if count >= per_pattern_neg + 3:
                break
            if sent.clean_text in used_texts:
                continue
            ep_match = re.search(r"(\d+x\d+)", filename)
            ep = ep_match.group(1) if ep_match else filename
            if used_eps_neg[ep] >= 5:
                continue
            selected_negative.append((sent, filename, pattern))
            used_texts.add(sent.clean_text)
            used_eps_neg[ep] += 1
            count += 1

    selected_negative = selected_negative[:TARGET_NEGATIVE]

    # If we still don't have enough, fill from general candidates
    if len(selected_positive) < TARGET_POSITIVE:
        remaining = [c for c in positive_candidates if c[0].clean_text not in used_texts]
        random.shuffle(remaining)
        needed = TARGET_POSITIVE - len(selected_positive)
        for sent, filename, reason in remaining[:needed]:
            selected_positive.append((sent, filename, reason))
            used_texts.add(sent.clean_text)

    if len(selected_negative) < TARGET_NEGATIVE:
        remaining = [c for c in negative_candidates if c[0].clean_text not in used_texts]
        random.shuffle(remaining)
        needed = TARGET_NEGATIVE - len(selected_negative)
        for sent, filename, reason in remaining[:needed]:
            selected_negative.append((sent, filename, reason))
            used_texts.add(sent.clean_text)

    selected_positive = selected_positive[:TARGET_POSITIVE]
    selected_negative = selected_negative[:TARGET_NEGATIVE]

    # ------------------------------------------------------------------
    # Build output
    # ------------------------------------------------------------------

    annotations: list[dict] = []

    for sent, filename, reason in selected_positive:
        annotations.append({
            "sentence_id": str(uuid.uuid4()),
            "text": sent.clean_text,
            "label": True,
            "source_file": filename,
            "start_ms": sent.start_ms,
            "end_ms": sent.end_ms,
            "reason": reason,
        })

    for sent, filename, reason in selected_negative:
        annotations.append({
            "sentence_id": str(uuid.uuid4()),
            "text": sent.clean_text,
            "label": False,
            "source_file": filename,
            "start_ms": sent.start_ms,
            "end_ms": sent.end_ms,
            "reason": reason,
        })

    # Shuffle so positives and negatives are mixed
    random.shuffle(annotations)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    pos_reason_counts: dict[str, int] = defaultdict(int)
    neg_reason_counts: dict[str, int] = defaultdict(int)
    ep_counts: dict[str, int] = defaultdict(int)

    for ann in annotations:
        if ann["label"]:
            for r in ann["reason"].split("+"):
                pos_reason_counts[r] += 1
        else:
            neg_reason_counts[ann["reason"]] += 1

        ep_match = re.search(r"(\d+x\d+)", ann["source_file"])
        ep = ep_match.group(1) if ep_match else ann["source_file"]
        ep_counts[ep] += 1

    output = {
        "annotations": annotations,
        "stats": {
            "total": len(annotations),
            "positive": sum(1 for a in annotations if a["label"]),
            "negative": sum(1 for a in annotations if not a["label"]),
            "sources_scanned": len(srt_files),
            "episodes_covered": len(episode_sources),
        },
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Print statistics
    # ------------------------------------------------------------------

    print(f"\n{'='*60}")
    print("GENERATION STATISTICS")
    print(f"{'='*60}")
    print(f"Total annotations:        {len(annotations)}")
    print(f"  Positive (worth learning): {sum(1 for a in annotations if a['label'])}")
    print(f"  Negative (not worth):      {sum(1 for a in annotations if not a['label'])}")
    print(f"Source files scanned:       {len(srt_files)}")
    print(f"Unique episodes covered:    {len(episode_sources)}")
    print(f"Total sentences parsed:     {len(all_sentences)}")
    print(f"Positive candidates found:  {len(positive_candidates)}")
    print(f"Negative candidates found:  {len(negative_candidates)}")

    print(f"\nPositive reason distribution:")
    for reason, count in sorted(pos_reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {reason:30s} {count:4d}")

    print(f"\nNegative reason distribution:")
    for reason, count in sorted(neg_reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {reason:30s} {count:4d}")

    print(f"\nEpisode distribution (top 20):")
    for ep, count in sorted(ep_counts.items(), key=lambda x: -x[1])[:20]:
        bar = "#" * count
        print(f"  {ep:8s} {count:3d} {bar}")

    print(f"\nOutput written to: {OUTPUT_FILE}")

    # Show a few examples
    print(f"\nSample positive annotations:")
    pos_samples = [a for a in annotations if a["label"]][:5]
    for i, ann in enumerate(pos_samples, 1):
        text = ann["text"][:100]
        if len(ann["text"]) > 100:
            text += "..."
        print(f"  [{i}] [{ann['reason']}] {text}")

    print(f"\nSample negative annotations:")
    neg_samples = [a for a in annotations if not a["label"]][:5]
    for i, ann in enumerate(neg_samples, 1):
        print(f"  [{i}] [{ann['reason']}] \"{ann['text']}\"")


if __name__ == "__main__":
    main()
