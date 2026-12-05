"""Inference for the V3 notebook's exact export contract."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
from itertools import combinations
import os, json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
import joblib
from sklearn.preprocessing import normalize
from flask import Flask, request, jsonify, send_from_directory
class HTTPException(Exception):
    def __init__(self,status,detail): self.status=status; self.detail=detail

ROOT=Path(os.environ.get('SCENTY_RESULTS',Path(__file__).resolve().parent/'v3_results'))
app=Flask(__name__)
@app.errorhandler(HTTPException)
def api_error(e): return jsonify(detail=e.detail),e.status
@app.errorhandler(Exception)
def other_error(e):
    from werkzeug.exceptions import HTTPException as FlaskError
    return jsonify(detail=str(e)), e.code if isinstance(e,FlaskError) else 500
@app.get('/')
def home(): return send_from_directory(app.root_path,'index.html')
@app.get('/background.jpeg')
def background(): return send_from_directory(app.root_path,'background.jpeg')
def clean(s): return ' '.join(str(s).casefold().split())
@lru_cache(maxsize=1)
def data():
    try:
        perfumes=json.loads((ROOT/'perfumes.json').read_text(encoding='utf-8'))
        for p in perfumes: p['id']=str(p['id'])
        ids=[p['id'] for p in perfumes]; index={v:i for i,v in enumerate(ids)}
        if len(index)!=len(ids): raise ValueError('Duplicate perfume IDs')
        S=np.load(ROOT/'similarity.npy',mmap_mode='r',allow_pickle=False)
        if S.shape!=(len(ids),len(ids)): raise ValueError('Similarity matrix does not match perfume catalogue')
        edges=pd.read_csv(ROOT/'recommendation_edges.csv',dtype={'source':str,'target':str})
        G=nx.Graph(); G.add_nodes_from(ids)
        for e in edges.itertuples(index=False):
            if e.source not in index or e.target not in index: raise ValueError('Unknown edge endpoint')
            if not np.isfinite(e.weight) or e.weight<0: raise ValueError('Invalid edge weight')
            if e.source!=e.target and e.weight>0: G.add_edge(e.source,e.target,weight=float(e.weight))
        return perfumes,index,S,G
    except Exception as exc: raise HTTPException(503,f'Cannot load V3 exports: {exc}. Place matching files in v3_results/.') from exc
@lru_cache(maxsize=1)
def bundle():
    try:
        # Only load a trusted, locally generated joblib file; pickle can execute code.
        b=joblib.load(ROOT/'trained_models.joblib')
        for key in ('models','classes','note_encoder','tfidf','material_lookup','material_columns'): b[key]
        return b
    except Exception as exc: raise HTTPException(503,f'Classifier export unavailable or incompatible: {exc}') from exc
@app.get('/api/catalog')
def catalog():
    p,_,_,_=data(); c=Counter(str(x['community']) for x in p)
    try: notes=sorted(map(str,bundle()['note_encoder'].classes_)); ready=True
    except HTTPException: notes=sorted({t for x in p for t in x['notes']}); ready=False
    return dict(perfumes=p,notes=notes,communities=[dict(id=k,count=v) for k,v in c.most_common()],classifier_ready=ready)
@app.get('/api/recommend')
def recommend():
    id=request.args.get('id',''); graph_weight=float(request.args.get('graph_weight',.4)); top_k=int(request.args.get('top_k',10))
    if not 0<=graph_weight<=1 or not 1<=top_k<=50: raise HTTPException(422,'Invalid controls')
    p,index,S,G=data()
    if id not in index: raise HTTPException(404,'Perfume not found')
    i=index[id]; pr=nx.pagerank(G,alpha=.85,personalization={id:1.},weight='weight',max_iter=500)
    walk=np.array([pr[x['id']] for x in p]); walk[i]=0; walk/=max(walk.max(),1e-12)
    score=(1-graph_weight)*S[i]+graph_weight*walk; score[i]=-1
    order=[j for j in np.argsort(-score) if j!=i and score[j]>0][:top_k]
    return [dict(p[j],score=float(score[j]),similarity=float(S[i,j]),pagerank=float(walk[j]),shared_notes=sorted(set(p[i]['notes'])&set(p[j]['notes']))) for j in order]
@app.get('/api/graph')
def graph():
    mode=request.args.get('mode','neighborhood'); id=request.args.get('id',''); limit=max(2,min(120,int(request.args.get('limit',60))))
    p,index,_,G=data()
    if mode=='community': candidates=[x['id'] for x in p if str(x['community'])==id]; candidates.sort(key=lambda x:(-G.degree(x),x))
    elif mode=='neighborhood':
        if id not in index: raise HTTPException(404,'Perfume not found')
        first=sorted(G[id],key=lambda x:-G[id][x]['weight']); candidates=[id]+first
        seen=set(candidates)
        for v in first:
            for u in sorted(G[v],key=lambda x:-G[v][x]['weight']):
                if u not in seen: candidates.append(u); seen.add(u)
    else: raise HTTPException(422,'Use community or neighborhood')
    if not candidates: raise HTTPException(404,'Community not found')
    nodes=candidates[:limit]; sub=G.subgraph(nodes)
    pos=nx.spring_layout(sub,seed=42,weight='weight')
    return dict(nodes=[dict(p[index[x]],x=float(pos[x][0]),y=float(pos[x][1]),neighbors=[dict(p[index[u]],weight=G[x][u]['weight']) for u in sorted(G[x],key=lambda u:-G[x][u]['weight'])[:10]]) for x in nodes],edges=[dict(source=a,target=b,weight=d['weight']) for a,b,d in sub.edges(data=True)],truncated=len(candidates)>limit)
@lru_cache(maxsize=1)
def rich_bundle():
    return joblib.load(ROOT/'rich_models.joblib')

@app.post('/api/predict-family')
def predict():
    entered_notes=request.get_json().get("notes",[])
    if not isinstance(entered_notes,list) or len(entered_notes)>500: raise HTTPException(422,"Invalid notes")
    b=bundle(); enc=b['note_encoder']; known=set(enc.classes_)
    # The notebook filters unknown notes for raw/TF-IDF, but uses material mappings
    # for the full original note set. For interactive unknown input, discard it entirely.
    entered=sorted({clean(t) for t in entered_notes if clean(t)})
    notes=[t for t in entered if t in known]; ignored=sorted(set(entered)-known)
    if not notes: raise HTTPException(422,'Select at least one recognized fragrance note')
    raw=enc.transform([notes]).astype(float)
    counts=Counter(b['material_lookup'][t] for t in notes if t in b['material_lookup'])
    cols=b['material_columns']; M=normalize(sp.csr_matrix([[counts[c] for c in cols]],dtype=float)) if len(cols) else sp.csr_matrix((1,0))
    X=sp.hstack([raw,b['tfidf'].transform(raw),M],format='csr')
    classes=np.asarray(b['classes'])
    # Highest validation NMI among standalone inductive models.
    model=b['models']['CatBoost depth=4']
    prob=np.zeros(len(classes)); prob[np.asarray(model.classes_,dtype=int)]=model.predict_proba(X,task_type='CPU')[0]
    method='V3 CatBoost depth=4 (inductive)'
    order=np.argsort(-prob)
    return dict(family=str(classes[order[0]]),probabilities=[dict(family=str(classes[i]),probability=float(prob[i])) for i in order],ignored_notes=ignored,method=method)
@app.get('/api/metrics')
def metrics():
    try:
        if (ROOT/'heldout_metrics.csv').exists():
            frame=pd.read_csv(ROOT/'heldout_metrics.csv'); stage='held-out test'
        else:
            parts=[]
            for filename,category in [('supervised_validation.csv','inductive'),('clustering_validation.csv','clustering'),('semi_validation.csv','transductive')]:
                if (ROOT/filename).exists():
                    f=pd.read_csv(ROOT/filename)
                    if 'model' not in f: f['model']='Diffusion '+f['metric'].astype(str)+' k='+f['k'].astype(str)+' alpha='+f['alpha'].astype(str)
                    f['category']=category; parts.append(f)
            if not parts: raise ValueError('No metrics exported yet')
            frame=pd.concat(parts,ignore_index=True); stage='validation only — training incomplete'
        frame['stage']=stage
        return json.loads(frame.to_json(orient='records'))
    except Exception as exc: raise HTTPException(503,f'Metrics export unavailable: {exc}') from exc

if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000)
