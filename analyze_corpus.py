"""Analyze the local PestCLEF corpus and provide reusable scoring/submission helpers.

Usage: python analyze_corpus.py [--annotations data/PestCLEF-2026_dev.json]
"""
from __future__ import annotations
import argparse, csv, json, re, statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = ("train", "dev", "test")


def norm(s: str) -> str:
    """Conservative case/spacing/punctuation normalization for entity strings."""
    return re.sub(r"[\W_]+", "", str(s).casefold(), flags=re.UNICODE)


def entity_match_norm(s: str) -> str:
    """Official entity comparison: case-insensitive and whitespace-insensitive only."""
    return "".join(str(s).casefold().split())


def pred_norm(s: str) -> str:
    return re.sub(r"[\s_]+", "", str(s).casefold())


def edges(doc: dict) -> set[tuple[str, str, str]]:
    out = set()
    for e in doc.get("knowledge_graph", []):
        # The gold stores aliases as lists; individual aliases are valid edge strings.
        for s in e.get("subject", []):
            for o in e.get("object", []):
                out.add((str(s), str(e["predicate"]), str(o)))
    return out




def load_docs(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list): return obj
    for key in ("documents", "data", "annotations"):
        if isinstance(obj, dict) and isinstance(obj.get(key), list): return obj[key]
    raise ValueError("Unsupported annotation JSON container")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=Path, default=DATA / "PestCLEF-2026_dev.json")
    ap.add_argument("--submission", type=Path, help="Optional JSON mapping doc_id to predicted edge arrays; emit competition CSV")
    ap.add_argument("--output", type=Path, default=ROOT / "corpus_report.md")
    args = ap.parse_args()
    files = {s: {p.stem: p for p in (DATA/s).glob("*.txt")} for s in SPLITS}
    lines = ["# PestCLEF corpus report", "", "## Inventory", ""]
    for s in SPLITS:
        lens=[]
        for p in files[s].values():
            try: lens.append(len(p.read_text(encoding="utf-8")))
            except UnicodeError: lens.append(len(p.read_text(encoding="utf-8-sig")))
        lines.append(f"- {s}: {len(files[s])} text files; median length {statistics.median(lens) if lens else 0:.0f} chars")
    for a,b in (("train","dev"),("train","test"),("dev","test")):
        lines.append(f"- ID overlap {a}/{b}: {len(files[a].keys() & files[b].keys())}")
    if not args.annotations.exists():
        lines += ["", f"No annotations found at `{args.annotations}`."]
    else:
        docs=load_docs(args.annotations)
        pred_counts=Counter(); node_counts=Counter(); edge_counts=Counter(); degree=[]
        empty=0; missing_text=[]; offset_bad=[]; layout_bad=[]; alias_n=Counter()
        doc_sets={}; tba_types=Counter(); tba_rel_types=Counter(); text_entity_match=Counter(); pair_types=defaultdict(Counter)
        for d in docs:
            did=str(d["doc_id"]); kg=d.get("knowledge_graph",[]); degree.append(len(kg)); empty += not bool(kg)
            if did not in files["dev"]: missing_text.append(did)
            else:
                txt=files["dev"][did].read_text(encoding="utf-8")
                maxoff=max((int(x["offsets"][1]) for x in d.get("layout",[]) if x.get("offsets")),default=0)
                if maxoff > len(txt): layout_bad.append(did)
                for ent in d.get("text_bound_annotations",{}).get("entities",[]):
                    tba_types[ent.get("type","?")]+=1
                    for start,end in ent.get("offsets",[]):
                        if start < 0 or end < start or end > len(txt):
                            offset_bad.append((did,ent.get("id"),start,end))
            for rel in d.get("text_bound_annotations",{}).get("relations",[]): tba_rel_types[rel.get("type","?")]+=1
            for e in kg:
                r=e["predicate"]; pred_counts[r]+=1
                ss=e.get("subject",[]); oo=e.get("object",[]); alias_n[len(ss)]+=1; alias_n[-len(oo)] += 1
                edge_counts[(r, tuple(sorted(norm(x) for x in ss)), tuple(sorted(norm(x) for x in oo)))]+=1
                for x in ss+oo: node_counts[norm(x)]+=1
            doc_sets[did]=edges(d)
        lines += ["", "## Dev graph statistics", "", f"- Documents: {len(docs)}; missing text: {missing_text}", f"- Empty graphs: {empty}/{len(docs)} ({empty/len(docs):.1%})", f"- Edges: {sum(degree)}; per-document median {statistics.median(degree):.1f}; min {min(degree)}; max {max(degree)}", f"- Layout offsets beyond text length: {layout_bad}", f"- Invalid text-bound spans: {len(offset_bad)}"]
        lines += ["", "### Predicates", "", "| Predicate | edges | documents |", "|---|---:|---:|"]
        for r,n in pred_counts.most_common(): lines.append(f"| {r} | {n} | {sum(any(e.get('predicate')==r for e in d.get('knowledge_graph',[])) for d in docs)} |")
        lines += ["", "### Text-bound entity types", "", "| Type | mentions |", "|---|---:|"]
        for typ,n in tba_types.most_common(): lines.append(f"| {typ} | {n} |")
        lines += ["", f"Text-bound relation annotation types: {dict(tba_rel_types)}", "", "### Most frequent normalized node strings", "", "| Node | count |", "|---|---:|"]
        for node,n in node_counts.most_common(20): lines.append(f"| {node} | {n} |")
        common=sum(1 for d in docs for e in d.get("knowledge_graph",[]) if len(e.get("subject",[]))>1 or len(e.get("object",[]))>1)
        lines += ["", f"Edges with multiple subject/object forms: {common}/{sum(degree)}", "", "### Schema types", "", "The KG edges do not carry explicit node types. The relation domain/range constraints below are recovered from the text-bound relation argument roles and linked entity types.", ""]
        # Repeated exact normalized edges across different docs as a rough reuse signal.
        signatures=Counter(tuple(sorted((r,norm(s),norm(o)) for s,r,o in es)) for es in doc_sets.values() if es)
        lines.append(f"Nonempty documents sharing identical normalized edge sets: {sum(n for n in signatures.values() if n>1)} docs across {sum(1 for n in signatures.values() if n>1)} repeated signatures.")
        train_path=DATA / "PestCLEF-2026_train.json"
        if train_path.exists():
            train_docs=load_docs(train_path)
            train_pred=Counter(e["predicate"] for d in train_docs for e in d.get("knowledge_graph",[]))
            train_edges=sum(len(d.get("knowledge_graph",[])) for d in train_docs)
            train_empty=sum(not d.get("knowledge_graph",[]) for d in train_docs)
            lines += ["", "## Train graph statistics", "", f"- Documents: {len(train_docs)}; edges: {train_edges}; empty graphs: {train_empty}", "- Predicate counts: " + ", ".join(f"{k}={v}" for k,v in train_pred.most_common())]
        else:
            lines.append("Train graph annotations are not present.")
        # Recover observed relation domain/range from TBA role arguments.
        schema=defaultdict(lambda:[set(),set()])
        role_pairs={"Affects":("Disease","Plant"),"Causes":("Pest","Disease"),"Dispersed_by":("Nuisance","Dissemination_pathway"),"Found_on":("Organism","Habitat"),"Located_in":("Object","Location"),"Occurs_on":("Object","Date"),"Transmits":("Vector","Nuisance")}
        for split_name in ("train","dev"):
            ann=DATA/f"PestCLEF-2026_{split_name}.json"
            if not ann.exists(): continue
            for d in load_docs(ann):
                types={e["id"]:e["type"] for e in d.get("text_bound_annotations",{}).get("entities",[])}
                for r in d.get("text_bound_annotations",{}).get("relations",[]):
                    roles=role_pairs.get(r.get("type"))
                    if not roles: continue
                    args_map=r.get("args",{})
                    st=types.get(args_map.get(roles[0]),"?"); ot=types.get(args_map.get(roles[1]),"?")
                    schema[r["type"]][0].add(st);schema[r["type"]][1].add(ot)
        lines += ["", "### Relation type constraints from text-bound annotations", "", "| Relation | Subject types | Object types |", "|---|---|---|"]
        for rel,(subs,objs) in sorted(schema.items()): lines.append(f"| {rel} | {', '.join(sorted(subs))} | {', '.join(sorted(objs))} |")
    args.output.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Wrote {args.output}")
    if args.submission:
        pred=json.loads(args.submission.read_text(encoding="utf-8")); out=ROOT/"submission.csv"
        with out.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["doc_id","knowledge_graph"]); w.writeheader()
            for did in files["test"]:
                graph=pred.get(did,[])
                w.writerow({"doc_id":did,"knowledge_graph":json.dumps(graph,ensure_ascii=False,separators=(",",":"))})
        print(f"Wrote {out} ({len(files['test'])} test docs)")

if __name__ == "__main__": main()

