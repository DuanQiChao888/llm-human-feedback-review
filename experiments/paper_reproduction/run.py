"""Reconstruct HelpSteer2-Preference Figure 1 and compare five paired rating differences."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results/paper_reproduction"
REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
HOST = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/" + REVISION
SOURCES = {
    "train": ("train.jsonl.gz", "c0d7e91d738d42e8a08070db26c4c09a9c7631308e1f0fd380ff43d130c9f713"),
    "validation": ("validation.jsonl.gz", "610eeb5289494d613c4c0f70aade2df8df0b499f3a24e76d232f74e6909d010a"),
    "pref": ("preference/preference.jsonl.gz", "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b"),
}
DIMS = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")

def source(name, cache):
    relative, wanted = SOURCES[name]
    path = cache / (name + ".jsonl.gz")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
        cache.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=cache, delete=False) as output:
            temporary = Path(output.name)
        try:
            with urlopen(HOST+"/"+relative,timeout=90) as stream:
                temporary.write_bytes(stream.read())
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != wanted:
                raise ValueError("Unexpected bytes for "+relative)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for row in stream:
            yield json.loads(row)

def save(path, rows):
    with path.open("w",encoding="utf-8",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def sign(x):
    return (x>0)-(x<0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/".cache/paper_reproduction")
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    ratings={}
    duplicates=0
    for split in ("train","validation"):
        for row in source(split,args.cache):
            record=(split,tuple(row[d] for d in DIMS))
            identifier=(row["prompt"],row["response"])
            if identifier in ratings:
                duplicates+=1
                if ratings[identifier]!=record:
                    raise ValueError("Conflicting duplicate single-response rating")
            ratings[identifier]=record
    pairs=[]
    for line,row in enumerate(source("pref",args.cache),1):
        split=row["split"]
        a=ratings[(row["prompt"],row["response_1"])]
        b=ratings[(row["prompt"],row["response_2"])]
        if a[0]!=b[0] or a[0]!={"train":"train","val":"validation"}[split]:
            raise ValueError("A matched comparison crossed an official split")
        delta={key:sb-sa for key,sa,sb in zip(DIMS,a[1],b[1])}
        pairs.append({"source_line":line,"split":split,"preference_B_minus_A":row["preference_strength"],**delta})
    n=len(pairs)
    counts=Counter((r["helpfulness"],r["preference_B_minus_A"]) for r in pairs)
    with (Path(__file__).with_name("figure1_published.csv")).open(encoding="utf8") as fh:
        original={(int(x["delta_helpfulness"]),int(x["preference"])):float(x["paper_percent"]) for x in csv.DictReader(fh)}
    cells=[]
    for h in range(4,-5,-1):
        for s in range(-3,4):
            freq=100*counts[h,s]/n
            cells.append({"delta_helpfulness":h,"preference":s,"pairs":counts[h,s],"raw_percent":round(freq,6),
                          "paper_percent":original[h,s],"matches_1dp":round(freq,1)==original[h,s]})
    attributes=[]
    for split in ("all","train","val"):
        group=[r for r in pairs if split=="all" or r["split"]==split]
        y=[r["preference_B_minus_A"] for r in group]
        for attr in DIMS:
            x=[r[attr] for r in group]
            correct=sum(sign(a)==sign(b) for a,b in zip(x,y))
            non_ties=[(a,b) for a,b in zip(x,y) if a and b]
            attributes.append({"split":split,"attribute":attr,"n":len(y),"pearson":round(statistics.correlation(x,y),8),
                               "matched_direction_or_tie":correct,"direction_3way":round(correct/len(y),8),
                               "both_non_tied":len(non_ties),"agreement_both_non_tied":round(sum(sign(a)==sign(b) for a,b in non_ties)/len(non_ties),8)})
    equal=sum(r["helpfulness"]==0 for r in pairs)
    prefer=sum(r["helpfulness"]==0 and r["preference_B_minus_A"]!=0 for r in pairs)
    summary={"fixed_revision":REVISION,"pairs":n,"split_counts":dict(Counter(r["split"] for r in pairs)),
             "unique_prompt_response_keys":len(ratings),"identical_duplicate_records":duplicates,
             "pearson_published":0.9024,"pearson_recomputed":attributes[0]["pearson"],"heatmap_rounded_matches":sum(r["matches_1dp"] for r in cells),"heatmap_cells":len(cells),
             "equal_rating_pairs":equal,"equal_rating_non_tied_preference":prefer,"recomputed_percent":round(100*prefer/equal,6),
             "paper_reported_percent":45.5,"from_rounded_figure_percent":round(100*(1-14.6/26.8),6)}
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("pairs",pairs),("heatmap",cells),("attributes",attributes)):
        save(args.out/(name+".csv"),rows)
    (args.out/"summary.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
    print(json.dumps(summary))
if __name__=="__main__":
    main()

