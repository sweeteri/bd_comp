"""TF-IDF nearest-document retrieval with lexical KG candidate edges."""
from __future__ import annotations
import argparse, csv, json, math, re
from collections import Counter, defaultdict
from pathlib import Path
from analyze_corpus import DATA, ROOT, load_docs, norm, pred_norm, entity_match_norm
from baseline import groups, score

TOKEN=re.compile(r"[a-z0-9]+", re.I)

def tokens(text): return TOKEN.findall(text.casefold())

def tfidf_vectors(texts):
    docs=[tokens(t) for t in texts]
    df=Counter(w for d in docs for w in set(d)); n=len(docs)
    out=[]
    for doc in docs:
        counts=Counter(doc)
        out.append({w:(1+math.log(c))*(math.log((n+1)/(df[w]+1))+1) for w,c in counts.items()})
    return out

def cosine(a,b):
    den=math.sqrt(sum(x*x for x in a.values())*sum(x*x for x in b.values()))
    return sum(v*b.get(k,0.0) for k,v in a.items())/den if den else 0.0

def predict(train_docs,target_docs,train_texts,target_texts,top_k=1,window=600):
    lex=groups(train_docs)
    labels={}; edge_sources=defaultdict(set)
    for i,d in enumerate(train_docs):
        for e in d.get("knowledge_graph",[]):
            key=(pred_norm(e["predicate"]),tuple(sorted(entity_match_norm(x) for x in e["subject"])),tuple(sorted(entity_match_norm(x) for x in e["object"])))
            labels.setdefault(key[0],e["predicate"]); edge_sources[key].add(i)
    vectors=tfidf_vectors(train_texts+target_texts); tv=vectors[:len(train_docs)]; qv=vectors[len(train_docs):]
    output={}
    step=max(1,window//2)
    for qi,(doc,text,q) in enumerate(zip(target_docs,target_texts,qv)):
        sims=[cosine(q,v) for v in tv]
        nearest=set(sorted(range(len(train_docs)),key=lambda j:sims[j],reverse=True)[:max(1,top_k)])
        nt=norm(text); chunks=[nt[i:i+window] for i in range(0,len(nt),step)] or [nt]
        edges=[]
        for key,subjects,objects in lex:
            if not edge_sources[key].intersection(nearest): continue
            ss=[x for x in subjects if norm(x) and norm(x) in nt]
            oo=[x for x in objects if norm(x) and norm(x) in nt]
            if ss and oo and any(any(norm(s) in c for s in ss) and any(norm(o) in c for o in oo) for c in chunks):
                edges.append({"subject":ss[0],"predicate":labels[key[0]],"object":oo[0]})
        output[str(doc["doc_id"])]=edges
    return output

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['dev','test'],default='dev')
    ap.add_argument('--top-k',type=int,default=3,help='Number of nearest train documents supplying candidate edges; selected by 5-fold CV')
    ap.add_argument('--window',type=int,default=600)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    train=load_docs(DATA/'PestCLEF-2026_train.json'); target=load_docs(DATA/f'PestCLEF-2026_{args.split}.json')
    train_texts=[(DATA/'train'/f"{d['doc_id']}.txt").read_text(encoding='utf-8') for d in train]
    target_texts=[(DATA/args.split/f"{d['doc_id']}.txt").read_text(encoding='utf-8') for d in target]
    pred=predict(train,target,train_texts,target_texts,args.top_k,args.window)
    output=args.output or ROOT/f'retrieval_predictions_{args.split}.json'
    output.write_text(json.dumps(pred,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"TF-IDF nearest-document edges: k={args.top_k}; window={args.window}; docs={len(target)}; predicted={sum(map(len,pred.values()))}; saved={output}")
    if args.split=='dev':
        macro,micro,by=score(pred,target);print(f"official-rule macro-F1={macro:.4f}; micro-F1={micro:.4f}")
        for r,(tp,np,ng) in sorted(by.items()):print(f"  {r}: recall={tp/ng if ng else 0:.3f}; predicted={np}; gold={ng}")
    else:
        with (ROOT/'submission.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['doc_id','knowledge_graph']);w.writeheader()
            for d in target:w.writerow({'doc_id':d['doc_id'],'knowledge_graph':json.dumps(pred[str(d['doc_id'])],ensure_ascii=False,separators=(',',':'))})
        print(f"Wrote submission.csv ({len(target)} rows)")
if __name__=='__main__':main()
