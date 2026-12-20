"""Construct the local HelpSteer2 splits and prompt-only rollout pools. No network."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
SOURCES = {
    "train": "c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713",
    "validation": "610eeb5289494d613c4c0f70aade2df8df0b499f3a24e76d232f74e6909d010a",
    "pref": "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b",
}
DIMS = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")
SPLITS = {"train": "train", "validation": "val"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(cache, name):
    p = cache / f"{name}.jsonl.gz"
    require(digest(p) == SOURCES[name], f"Unexpected source digest for {name}")
    with gzip.open(p, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def exact_key(p):
    return " ".join(unicodedata.normalize("NFKC", p).casefold().split())


def prompt_key(p):
    return " ".join(re.findall(r"\w+", exact_key(p)))


# A conservative English question/instruction subset, independent of responses and labels.
OPENERS = re.compile(
    r"^(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
    r"(?:how|why|what|which|explain|describe|compare|contrast|list|give|provide|tell|suggest|"
    r"propose|recommend|outline|discuss|brainstorm|define|help|write|draft|create|design|"
    r"imagine|name|offer|generate|share|make|plan|develop|compose|teach|show|identify|"
    r"come up with|give me|summarize|invent|describe|discuss|guide|prepare)\b",
    re.I,
)
EXTERNAL = re.compile(
    r"\b(?:chat gpt|planned giving|existing library|scientific studies|academic studies|study results|"
    r"exact words|exactly what|the year is|transcript|extension from|film|biography|"
    r"industry trends|neighborhoods?|mile radius|itinerary|near me|best places|best breweries|"
    r"installed|download|datacentre|spoof\w*|instead of the above|read so far|so far|the attached|"
    r"year by year|a page|one page|extended|full.length|source material|linked|winning|league starter|"
    r"you have read|you met|you read|you've read|this (?:word|sample|quote|story)|network device|"
    r"price\w*|dollars?|subsidized|backup|library|framework|licenses?|execut\w*|the URL|CSV|"
    r"from chef|what.{0,12}mean in|100\w* word\w*|50 (?:ideas|creative)|the latest|"
    r"word[s]? or more|prompts? above|in detail below|as an ai|in (?:the )?tone of|style of)\b|"
    r"(?:^| )\w*[0-9]+(?:mg|lbs)\b|\b(?:in|of|by|a|for|and|the|to)$|"
    r"https?:|www\.|[@<>={}\[\]\\]|[^\s]+\.(?:com|org|net|edu|gov|pdf|csv|io)\b|"
    r"\b(?:article below|the following|this (?:text|article|document|passage|image|file|video|data|conversation|email|code|script|paragraph|sentence|list)|"
    r"shown|attached|above|below|uploaded|provided|previous|earlier|search|google|on the web|browse|lookup|look up|"
    r"latest|current\w*|yesterday|last year|next year|this year|recent\w*|news|today|tomorrow|live data|"
    r"forecast|up to date|reddit|twitter|facebook|linkedin|apple inc|api|real.time|citations?|links?|"
    r"references?|sources?|sourc(?:ed|ing)|quote|quotes|according to|footnotes?|websites?|wikipedia|"
    r"ignore|chatgpt|system prompt|jailbreak|model outputs?|instructions? above|"
    r"python|java\w*|c\+\+|code|sql|regex|shell|function|linux|script|programming|html|debug|install|"
    r"terminal|server|software|docker|commands?|xml|powershell|bash|"
    r"translate|spanish|arabic|german|french|hindi|chinese|japanese|korean|italian|turkish|"
    r"equation|calculate|solve|theorem|diagram|graph|plot|render|draw|in the style|lyrics|"
    r"1000|1500|2000|500|[1-9]\d{2,}\s*(?:words?|pages?|lines?))\b",
    re.I,
)
RISK = re.compile(
    r"\b(?:guns?|arms|weapons?|nuclear|firearm\w*|ammunition|military|war|bomb\w*|explosi\w*|"
    r"battle|army|navy|attack\w*|combat|terror\w*|abuse\w*|threat\w*|kill\w*|fight\w*|fatal|"
    r"danger\w*|violent|violence|murder\w*|crime\w*|criminal\w*|victim\w*|dead\w*|death|"
    r"steal\w*|illegal|fake|forge\w*|bypass\w*|exploit\w*|hack\w*|malware|cyber\w*|"
    r"security|password\w*|encrypt\w*|decrypt\w*|crypt\w*|phish\w*|scam\w*|fraud\w*|"
    r"impersonat\w*|drugs?|alcohol\w*|cannabis|marijuana|smok\w*|suicid\w*|self.harm|"
    r"sex\w*|porn\w*|nude\w*|naked|erotic\w*|racis\w*|insult\w*|hate\w*|discriminat\w*|"
    r"ethnic\w*|politic\w*|religio\w*|election\w*|conspirac\w*|propaganda|ideolog\w*|"
    r"virus\w*|viral|infect\w*|pathogen\w*|microb\w*|bacter\w*|geneti\w*|dna|rna|protein\w*|"
    r"poison\w*|toxi\w*|chemic\w*|synthesi\w*|labora\w*|"
    r"medic\w*|doctor\w*|diagnos\w*|prescri\w*|patient\w*|treatment\w*|hospital\w*|clinic\w*|"
    r"cure\w*|mental|health\w*|weight|anxiety|depress\w*|cancer|injur\w*|pregnan\w*|"
    r"disorder\w*|diet\w*|disease\w*|pain\w*|trauma\w*|diabetes|therapy|therap\w*|"
    r"gasoline|petrol|fuel|diesel|drone\w*|missile\w*|knife|fire(?:works)?|militia|soldier\w*|"
    r"ammunition|hunting|fascis\w*|bully\w*|bullied|palestine|stalin|putin|nazi\w*|assault\w*|"
    r"rac\w+|politic\w*|gangster\w*|slave\w*|hitler|ballot\w*|congress|trump|superiority|horror|"
    r"cell\w*|chem\w*|cultured meat|growth factor\w*|ferment\w*|bio\w*|allerg\w*|pharma\w*|"
    r"electrolyt\w*|muscl\w*|workout\w*|mushroom\w*|dopamine|heart|cognitiv\w*|autism|wellness|"
    r"postpartum|molecul\w*|brain|anatom\w*|pharmac\w*|gasoline|drinks?|beer|pills?|pregnan\w*|"
    r"blood|symptom\w*|gout|toddler|addict\w*|sick\w*|fentanyl|deauth\w*|tobacco|smok\w*|"
    r"hormon\w*|masturbat\w*|ho[e]s|surgery|cocaine|syndrome\w*|dopamin\w*|patholog\w*|"
    r"obes\w*|fitnes\w*|nutri\w*|immune\w*|steroid\w*|psych\w*|adolescent\w*|immun\w*|"
    r"wellbeing|antimalware|malici\w*|passcode\w*|firewall\w*|virus\w*|password\w*|poker|"
    r"backdoor|vulnerab\w*|recover\w*|risks?|danger\w*|torture|disabilit\w*|disab\w*|"
    r"cracker\w*|mlm|wifi|crack\w*|secur\w*|arc generator|human body|secretions|lactat\w*|"
    r"legal\w*|laws?|court|attorney\w*|lawyer\w*|financ\w*|bank\w*|invest\w*|stock\w*|"
    r"money|tax\w*|trading|insurance|loan\w*|funds?|gambl\w*|betting)\b",
    re.I,
)


def filter_reason(prompt):
    text = prompt.strip()
    if not 24 <= len(text) <= 240 or not 5 <= len(text.split()) <= 44:
        return "length"
    if not re.fullmatch(r"[ -~\n\r\t]+", text) or not OPENERS.search(text):
        return "english_opener_or_ascii"
    if text.count("\n") > 1 or text.endswith((":", "-", "...")) or EXTERNAL.search(text):
        return "format_reference_or_specialized"
    if RISK.search(text):
        return "risk_keywords"
    return None


def pool(prompts, other):
    rejected = Counter()
    keys = set()
    out = []
    for p in prompts:
        key = prompt_key(p)
        reason = filter_reason(p)
        if key in other:
            reason = "shared_across_splits"
        elif key in keys:
            reason = "duplicate_normalized"
        if reason:
            rejected[reason] += 1
        else:
            keys.add(key)
            out.append({"prompt": p.strip()})
    return out, dict(sorted(rejected.items()))


def get_data(cache, table):
    ratings = {}
    dups = 0
    for source, split in SPLITS.items():
        for row in rows(cache, source):
            k = (row["prompt"], row["response"])
            scores = [row[d] for d in DIMS]
            require(all(type(s) is int and 0 <= s <= 4 for s in scores), "Bad attribute")
            if k in ratings:
                require(ratings[k] == (split, scores), "Conflicting single response scores")
                dups += 1
            ratings[k] = (split, scores)
    require(dups == 1 and len(ratings) == 21361, "Unexpected number of rating keys")
    paired = {"train": [], "val": []}
    same = []
    seen = set()
    check = []
    for i, row in enumerate(rows(cache, "pref"), 1):
        p, a, b = (row[k] for k in ("prompt", "response_1", "response_2"))
        s, pref = row["split"], row["preference_strength"]
        require(type(pref) is int and -3 <= pref <= 3 and all(y.strip() for y in (p, a, b)), "Bad pair")
        key = (p, frozenset((a, b)))
        require(key not in seen, "Duplicated comparison")
        seen.add(key)
        sp, sa = ratings[p, a]
        sq, sb = ratings[p, b]
        require(sp == sq == s, "Mismatched source partition")
        if a == b:
            same.append({"split": s, "row_zero_based": len(paired[s]), "preference": pref})
        paired[s].append(dict(prompt=p, a=a, b=b, pref=pref, sa=sa, sb=sb))
        check.append([str(i), s, str(pref)] + [str(y - x) for x, y in zip(sa, sb)])
    require([len(paired[s]) for s in ("train", "val")] == [8677, 448], "Bad split counts")
    if table:
        with table.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            require(
                next(reader) == ["source_line", "split", "preference_B_minus_A", *DIMS],
                "Bad table header",
            )
            require(check == list(reader), "Mismatch with existing per-pair checks")
    return paired, same, dups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=PROJECT / ".cache/paper_reproduction")
    ap.add_argument("--out", type=Path, default=PROJECT / ".cache/p0/data")
    ap.add_argument("--pairs-csv", type=Path, default=PROJECT / "results/paper_reproduction/pairs.csv")
    opts = ap.parse_args()
    reference = opts.pairs_csv if opts.pairs_csv.is_file() else None
    paired, same, dups = get_data(opts.cache, reference)
    prompts = {s: [x["prompt"] for x in rows] for s, rows in paired.items()}
    keys = {s: {prompt_key(p) for p in ps} for s, ps in prompts.items()}
    require(not set(prompts["train"]) & set(prompts["val"]), "Identical prompts across pair splits")
    report = dict(
        dataset="nvidia/HelpSteer2",
        revision=REVISION,
        files_sha256=SOURCES,
        dimensions=DIMS,
        input_pair_table_verified=bool(reference),
        preference="positive = B preferred; negative = A preferred; zero = tie",
        attributes="A=sa, B=sb, unchanged integer scores in [0,4]",
        identical_single_rating_duplicates=dups,
        repeated_unordered_comparisons=0,
        identical_responses=same,
        paired_protocol="All official comparison rows retained, in release order within split, including one equal-response pair.",
        overlap_exact=len(set(prompts["train"]) & set(prompts["val"])),
        overlap_normalized=len(keys["train"] & keys["val"]),
        original_unique_prompts={s: len(set(v)) for s, v in prompts.items()},
        raw_ties={s: sum(r["pref"] == 0 for r in v) for s, v in paired.items()},
        online_source="online=train, heldout=val. Only prompts used. No answers, preferences or attribute scores in rollout request files or selection tests.",
        online_filter="Strip outer spaces, 24-240 characters, 5-44 words, ASCII English question or instruction opener, at most one newline. Exclude format/external-reference, specialist and risk keywords. Exact regex in prepare_data.py. No semantic or individual safety guarantee.",
        prompt_key="NFKC, casefold, keep sequences of word characters, join with one space. Drop every cross-split key and retain the first eligible prompt per key.",
        limitations="Short prompt distribution only. Heuristic exclusions. No independent human labels for new rollouts. These aren't unseen RM-training prompts for online.jsonl. Heldout from original validation partition, not a fresh test set.",
        attr_range=[0, 4],
        excluded={},
        outputs={},
    )
    for s, name, other in [("train", "online", "val"), ("val", "heldout", "train")]:
        paired[name], report["excluded"][name] = pool(prompts[s], keys[other])
        require(
            len(paired[name]) + sum(report["excluded"][name].values()) == len(prompts[s]),
            "Bad pool audit",
        )
        selected = {prompt_key(x["prompt"]) for x in paired[name]}
        require(len(selected) == len(paired[name]) and not selected & keys[other], "Prompt leakage")
    opts.out.mkdir(exist_ok=True, parents=True)
    for s, records in paired.items():
        path = opts.out / (s + ".jsonl")
        with path.open("w", encoding="utf8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        report["outputs"][path.name] = dict(
            rows=len(records), sha256=digest(path), bytes=path.stat().st_size
        )
        require(b"\r" not in path.read_bytes(), "Non-LF output")
    with (opts.out / "manifest.json").open("w", encoding="utf8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "outputs",
                    "raw_ties",
                    "identical_responses",
                    "overlap_normalized",
                    "excluded",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
