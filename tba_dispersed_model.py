"""Experimental Dispersed_by pair-context model trained from TBA relation spans."""
from __future__ import annotations
import json, math, re, random
from collections import Counter, defaultdict
from pathlib import Path
from analyze_corpus import DATA, ROOT, load_docs, norm
from baseline import score

TOK=re.compile(r"[a-z0-9]+",re.I)

def span(ent):
    offs=ent.get('offsets',[])
    if not offs:return None
    return min(int(x[0]) for x in offs),max(int(x[1]) for x in offs)

def pair_features(text, a, b):
    sa,ea=a;sb,eb=b
    left,right=(a,b) if sa<=sb else (b,a)
    lo=max(0,left[0]-80);hi=min(len(text),right[1]+80)
    context=text[lo:hi].casefold()
    feats=Counter()
    words=TOK.findall(context)
    for w in words:feats['w:'+w]+=1
    for x,y in zip(words,words[1:]):feats['b:'+x+'_'+y]+=1
    between=text[min(ea,eb):max(sa,sb)].casefold() if ea<=sb else text[min(eb,sa):max(sb,ea)].casefold()
    bw=TOK.findall(between)
    for w in bw:feats['between:'+w]+=1
    if sa<=sb:feats['order:subject_before_object']=1
    else:feats['order:object_before_subject']=1
    dist=abs((sa+ea)//2-(sb+eb)//2)
    feats['distance:'+('0_100' if dist<100 else '100_300' if dist<300 else '300_600' if dist<600 else '600_plus')]=1
    return feats

class MultinomialNB:
    def fit(self, xs, ys):
        self.n=Counter(ys);self.fc={0:Counter(),1:Counter()};self.tot=Counter()
        for x,y in zip(xs,ys):
            for f,v in x.items():self.fc[y][f]+=v;self.tot[y]+=v
        self.vocab=set(self.fc[0])|set(self.fc[1]);self.alpha=0.5
    def score(self,x):
        out={}
        for y in (0,1):
            z=math.log((self.n[y]+1)/(sum(self.n.values())+2))
            den=self.tot[y]+self.alpha*max(1,len(self.vocab))
            for f,v in x.items():z+=v*math.log((self.fc[y][f]+self.alpha)/den)
            out[y]=z
        return out[1]-out[0]

def train_model(docs, seed=13):
    xs=[];ys=[]; rng=random.Random(seed)
    for d in docs:
        t=(DATA/'train'/f"{d['doc_id']}.txt").read_text(encoding='utf-8')
        ann=d.get('text_bound_annotations',{}); ents={e['id']:e for e in ann.get('entities',[])}
        positives=[]
        for r in ann.get('relations',[]):
            if r.get('type')!='Dispersed_by':continue
            args=r.get('args',{});s=ents.get(args.get('Nuisance'));o=ents.get(args.get('Dissemination_pathway'))
            if not s or not o or not span(s) or not span(o):continue
            positives.append((s,o));xs.append(pair_features(t,span(s),span(o)));ys.append(1)
        posids={(s['id'],o['id']) for s,o in positives}
        nuis=[e for e in ents.values() if e.get('type') in ('Pest','Disease') and span(e)]
        paths=[e for e in ents.values() if e.get('type')=='Dissemination_pathway' and span(e)]
        neg=[]
        for s in nuis:
            for o in paths:
                if (s['id'],o['id']) in posids:continue
                a=span(s);b=span(o)
                if abs((a[0]+a[1])//2-(b[0]+b[1])//2)<=700:neg.append((s,o))
        rng.shuffle(neg); neg=neg[:max(4,4*len(positives))]
        for s,o in neg:xs.append(pair_features(t,span(s),span(o)));ys.append(0)
    model=MultinomialNB();model.fit(xs,ys)
    return model,Counter(ys)

def make_aliases(train):
    # Type assignments from observed KG relation domains/ranges, supported by TBA schema.
    roles={'Affects':({'Disease'},{'Plant'}),'Causes':({'Pest'},{'Disease'}),'Dispersed_by':({'Pest','Disease'},{'Dissemination_pathway'}),'Found_on':({'Pest','Vector'},{'Plant','Dissemination_pathway'}),'Located_in':({'Pest','Plant','Dissemination_pathway','Disease','Vector'},{'Location'}),'Occurs_on':({'Pest','Plant','Dissemination_pathway','Disease','Vector'},{'Date'}),'Transmits':({'Vector'},{'Pest','Disease'})}
    subjects=defaultdict(set);objects=defaultdict(set); display={}
    for d in train:
        for e in d.get('knowledge_graph',[]):
            st,ot=roles[e['predicate']]
            for x in e['subject']:
                k=norm(x)
                if len(k)>=4:subjects[k].update(st);display.setdefault(k,x)
            for x in e['object']:
                k=norm(x)
                if len(k)>=4:objects[k].update(ot);display.setdefault(k,x)
    return subjects,objects,display

def normalized_with_offsets(text):
    chars=[];starts=[];ends=[]
    for i,ch in enumerate(text):
        for c in ch.casefold():
            if c.isalnum():chars.append(c);starts.append(i);ends.append(i+1)
    return ''.join(chars),starts,ends

def find_mentions(text, aliases, display):
    nt,starts,ends=normalized_with_offsets(text); out=[]
    for alias in aliases:
        pos=0
        while True:
            i=nt.find(alias,pos)
            if i<0:break
            j=i+len(alias)
            out.append((alias,starts[i],ends[j-1],display[alias]))
            pos=i+1
    return out

def predict_dispersed(train, targets, model, threshold):
    sub, obj, display=make_aliases(train); out={}
    for d in targets:
        t=(DATA/'dev'/f"{d['doc_id']}.txt").read_text(encoding='utf-8') if str(d['doc_id']) in {str(x['doc_id']) for x in targets} else ''
        # Caller may pass test target; resolve split by matching the path.
        if not t:
            for split in ('dev','test'):
                p=DATA/split/f"{d['doc_id']}.txt"
                if p.exists():t=p.read_text(encoding='utf-8');break
        sm=find_mentions(t,sub,display);om=find_mentions(t,obj,display);chunks=[]
        # score any matching alias pair in same 700-character window
        results=[]
        for s,ss,se,sform in sm:
            for o,os,oe,oform in om:
                if s==o:continue
                if abs((ss+se)//2-(os+oe)//2)>700:continue
                fs=pair_features(t,(ss,se),(os,oe));val=model.score(fs)
                if val>=threshold:results.append((val,{'subject':sform,'predicate':'Dispersed_by','object':oform}))
        # Deduplicate canonical normalized edges, retain highest-scored mention pair.
        chosen={}
        for val,e in results:
            k=(norm(e['subject']),norm(e['object']))
            if k not in chosen or chosen[k][0]<val:chosen[k]=(val,e)
        out[str(d['doc_id'])]=[x[1] for x in chosen.values()]
    return out

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],default='dev');ap.add_argument('--threshold',type=float,default=0.0);args=ap.parse_args()
    train=load_docs(DATA/'PestCLEF-2026_train.json');targets=load_docs(DATA/f'PestCLEF-2026_{args.split}.json')
    model,counts=train_model(train);pred=predict_dispersed(train,targets,model,args.threshold)
    Path(ROOT/f'tba_dispersed_{args.split}.json').write_text(json.dumps(pred,ensure_ascii=False,indent=2),encoding='utf-8')
    print('training examples',dict(counts),'predicted',sum(map(len,pred.values())))
    if args.split=='dev':
        gold=load_docs(DATA/'PestCLEF-2026_dev.json')
        # Evaluate only this relation by replacing other model edges with empty graphs.
        m,mi,by=score(pred,gold);print('macroF1 with D_by-only output',m,'microF1',mi,'D_by',by.get('dispersedby'))
        base=json.loads((ROOT/'retrieval_predictions_dev.json').read_text(encoding='utf-8'))
        merged={k:[e for e in base.get(k,[]) if e['predicate']!='Dispersed_by']+pred.get(k,[]) for k in base}
        print('merged retrieval',score(merged,gold)[:2])
if __name__=='__main__':main()
