"""Lexical edge memorization baseline for PestCLEF.

Transfers training KG edges when aliases for both endpoints co-occur in a local
text window. The window size and rare Occurs_on support cutoff were selected on dev.
"""
from __future__ import annotations
import argparse, csv, json, re
from collections import defaultdict, Counter
from pathlib import Path
from analyze_corpus import DATA, ROOT, load_docs, norm, pred_norm, entity_match_norm


def groups(docs):
    # Merge aliases for the same normalized endpoint pair and predicate.
    merged=defaultdict(lambda: [set(),set()])
    for d in docs:
        for e in d.get("knowledge_graph",[]):
            key=(pred_norm(e["predicate"]), tuple(sorted(entity_match_norm(x) for x in e["subject"])), tuple(sorted(entity_match_norm(x) for x in e["object"])))
            merged[key][0].update(map(str,e["subject"]))
            merged[key][1].update(map(str,e["object"]))
    return [(k, sorted(v[0],key=lambda x:(-len(norm(x)),x)), sorted(v[1],key=lambda x:(-len(norm(x)),x))) for k,v in merged.items()]


def predict(text, lexicon, predicate_labels, support=None, window=600, occurs_min_support=3):
    nt=norm(text)
    step=max(1,window//2)
    chunks=[nt[i:i+window] for i in range(0,len(nt),step)] or [nt]
    out=[]
    for key, subjects, objects in lexicon:
        predicate=key[0]
        if predicate=="occurson" and support is not None and support[key] < occurs_min_support:
            continue
        sm=[x for x in subjects if norm(x) and norm(x) in nt]
        om=[x for x in objects if norm(x) and norm(x) in nt]
        if sm and om and any(any(norm(s) in c for s in sm) and any(norm(o) in c for o in om) for c in chunks):
            # Longest observed form is generally the least ambiguous label.
            out.append({"subject":sm[0],"predicate":predicate_labels[predicate],"object":om[0]})
    return out


def score(pred, gold_docs):
    """Official-style macro edge F1 with alias matching and reference-edge deduplication."""
    scores=[]; totals=[0,0,0]; by_rel=defaultdict(lambda:[0,0,0])
    for d in gold_docs:
        pred_edges=list(pred.get(str(d['doc_id']),[]))
        gold_edges=[(set(entity_match_norm(x) for x in e['subject']),pred_norm(e['predicate']),set(entity_match_norm(x) for x in e['object'])) for e in d.get('knowledge_graph',[])]
        norm_pred=[(entity_match_norm(e['subject']),pred_norm(e['predicate']),entity_match_norm(e['object'])) for e in pred_edges]
        adjacency=[]
        for ps,pp,po in norm_pred:
            adjacency.append([i for i,(ss,gp,oo) in enumerate(gold_edges) if pp==gp and ps in ss and po in oo])
        # Maximum one-to-one association; any extra prediction matching an already
        # represented reference edge is removed by the official deduplication step.
        gold_to_pred={}
        def augment(j,seen):
            for i in adjacency[j]:
                if i in seen: continue
                seen.add(i)
                if i not in gold_to_pred or augment(gold_to_pred[i],seen):
                    gold_to_pred[i]=j;return True
            return False
        for j in range(len(norm_pred)): augment(j,set())
        matched_pred=set(gold_to_pred.values()); tp=len(gold_to_pred)
        # Nonmatching predictions stay as false positives; duplicate matches are collapsed.
        fp=sum(1 for j,choices in enumerate(adjacency) if not choices)
        np=tp+fp; ng=len(gold_edges)
        f=1.0 if ng==0 and np==0 else (0.0 if ng==0 or np==0 else 2*tp/(np+ng))
        scores.append(f); totals[0]+=tp;totals[1]+=np;totals[2]+=ng
        for i,(_,p,_) in enumerate(gold_edges):
            by_rel[p][2]+=1
            if i in gold_to_pred: by_rel[p][0]+=1
        for j,(_,p,_) in enumerate(norm_pred):
            if j in matched_pred or not adjacency[j]: by_rel[p][1]+=1
    micro=2*totals[0]/(totals[1]+totals[2]) if totals[1]+totals[2] else 1
    return sum(scores)/len(scores),micro,by_rel


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train',type=Path,default=DATA/'PestCLEF-2026_train.json')
    ap.add_argument('--dev',type=Path,default=DATA/'PestCLEF-2026_dev.json')
    ap.add_argument('--test',action='store_true',help='Predict test and write baseline_submission.csv')
    ap.add_argument('--window',type=int,default=600,help='Normalized-character co-occurrence window; default selected on dev')
    ap.add_argument('--occurs-min-support',type=int,default=3,help='Minimum distinct train-document support for Occurs_on')
    ap.add_argument('--output',type=Path,help='Prediction JSON path (defaults to baseline_predictions_<split>.json)')
    args=ap.parse_args()
    train=load_docs(args.train); lex=groups(train)
    predicate_labels={}
    support=Counter()
    for d in train:
        seen=set()
        for e in d.get("knowledge_graph",[]):
            predicate_labels.setdefault(pred_norm(e["predicate"]),e["predicate"])
            seen.add((pred_norm(e["predicate"]),tuple(sorted(entity_match_norm(x) for x in e["subject"])),tuple(sorted(entity_match_norm(x) for x in e["object"]))))
        support.update(seen)
    split='test' if args.test else 'dev'
    output=args.output or (ROOT/f'baseline_predictions_{split}.json')
    docs=load_docs(DATA/f'PestCLEF-2026_{split}.json')
    pred={}
    for d in docs:
        path=DATA/split/f"{d['doc_id']}.txt"
        txt=path.read_text(encoding='utf-8')
        pred[str(d['doc_id'])]=predict(txt,lex,predicate_labels,support,args.window,args.occurs_min_support)
    output.write_text(json.dumps(pred,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"lexicon edges: {len(lex)}; {split} documents: {len(docs)}; predicted edges: {sum(map(len,pred.values()))}; window={args.window}; Occurs_on support>={args.occurs_min_support}")
    if split=='dev':
        macro,micro,by_rel=score(pred,docs)
        print(f"official-rule macro-F1={macro:.4f}; micro-F1={micro:.4f}")
        print('per-predicate recall:')
        for p,(tp,np,ng) in sorted(by_rel.items()): print(f"  {p}: {tp}/{ng} = {tp/ng if ng else 0:.3f} (pred={np})")
    else:
        out=ROOT/'baseline_submission.csv'
        with out.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['doc_id','knowledge_graph']);w.writeheader()
            for d in docs: w.writerow({'doc_id':d['doc_id'],'knowledge_graph':json.dumps(pred[str(d['doc_id'])],ensure_ascii=False,separators=(',',':'))})
        print(f"wrote {out} with {len(docs)} document rows")

if __name__=='__main__': main()

