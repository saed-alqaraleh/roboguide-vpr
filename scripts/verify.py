"""Independent offline replay from archived ranks, split identities and timing samples."""
import csv, json, hashlib, math
from pathlib import Path
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):
    with (ROOT/p).open(newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads((ROOT/p).read_text())
def check(x,msg):
    if not x:raise ValueError(msg)
def close(a,b):check(np.isclose(float(a),float(b),rtol=0,atol=1e-9),f'{a} != {b}')
def hashes():
    entries={}
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1);check(p not in entries,'duplicate manifest entry');entries[p]=h
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and not set(p.relative_to(ROOT).parts)&{'.git','.venv','__pycache__','outputs','data'} and p.name!='SHA256SUMS'}
    check(actual==set(entries),'file inventory mismatch')
    for p,h in entries.items():check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p)
    print('Integrity:',len(entries),'files')
def replay():
    refs={}; positives={}; mappings={}
    for d,key,nq,nr in [('indoor','identity',33,236),('nordland','id',1622,1622)]:
        q=read(f'manifests/{d}/queries_manifest.csv');r=read(f'manifests/{d}/references_manifest.csv')
        refs[d]=[x[key] for x in r]
        check(len(set(refs[d]))==len(r)==nr and len({x[key] for x in q})==len(q)==nq,'duplicate identity/count')
        check(not {x['sha256'] for x in q}&{x['sha256'] for x in r},'cross-partition hash')
        if d=='indoor':
            t=read('manifests/indoor/router_train_manifest.csv');v=read('manifests/indoor/router_validation_manifest.csv')
            check(len(t)==214 and len(v)==22 and not {x[key] for x in t}&{x[key] for x in v} and {x[key] for x in t+v}==set(refs[d]),'train/validation split')
            positives[d]={x[key]:{y[key] for y in r if x['room']==y['room']} for x in q}
            for seed in (17,29,43):
                a=js(f'results/indoor/seed_{seed}/training_and_mapping.json')
                check(a['reference_identities']==refs[d],'reference order')
                mappings[d,seed]=a['expert_mapping']
                v=js(f'results/indoor/seed_{seed}/validation_selected_breadth.json')
                check(min(int(k) for k,c in v['coverage_by_k'].items() if c>=v['coverage_target'])==v['selected_k']==1,'validation selection')
        else:
            positives[d]={x['winter_query_id']:set(map(str,json.loads(x['valid_summer_reference_ids']))) for x in read(f'manifests/{d}/ground_truth.csv')}
            mappings[d,17]=js('manifests/nordland/clusters.json')
        check(set(positives[d])=={x[key] for x in q},'query ground truth')
    for (d,s),m in mappings.items():check(sorted(i for c in m for i in c)==list(range(len(refs[d]))),'partition')
    groups=defaultdict(list); keys=set(); idx={}
    for x in read('results/statistics/paired_predictions.csv'):
        d,s,k=x['domain'],int(x['seed']),int(x['k']);q=x['query_id']; key=(d,s,k,q)
        check(key not in keys,'duplicate query configuration');keys.add(key);idx[key]=x
        pos=positives[d][q];check(pos==set(json.loads(x['positive_reference_ids'])),'positive IDs')
        route=json.loads(x['selected_clusters']);check(len(set(route))==len(route)==k,'routing breadth')
        accessible={refs[d][i] for c in route for i in mappings[d,s][c]}
        c=json.loads(x['candidate_ids']);check(len(c)==len(set(c))==int(x['candidate_count']) and set(c)<=accessible,'candidate containment')
        check(bool(pos&accessible)==bool(int(x['routing_positive'])) and bool(pos&set(c))==bool(int(x['candidate_positive'])),'coverage')
        for ranker in ['image','descriptor']:
            ranks=json.loads(x[ranker+'_ranked_ids']);check(len(ranks)==len(c) and set(ranks)==set(c),'fixed candidate ranking')
            for cutoff in (1,3):check(int(bool(pos&set(ranks[:cutoff])))==int(x[f'{ranker}_r{cutoff}']),'recall')
            stage='routing' if not pos&accessible else 'candidate_selection' if not pos&set(c) else 'ranking' if not pos&set(ranks[:3]) else 'success'
            check(stage==x[ranker+'_failure'],'stage decomposition')
        x['reachable_fraction']=len(accessible)/len(refs[d]);groups[d,s,k].append(x)
    check(len(keys)==3838,'record total')
    expected={(d,s,k) for d,seeds,ks in [('indoor',(17,29,43),(1,2,3,5,7,11)),('nordland',(17,),(1,7))] for s in seeds for k in ks}
    check(set(groups)==expected,'unexpected query-configuration groups')
    for (d,s,k),rows in groups.items():
        check({z['query_id'] for z in rows}==set(positives[d]),'incomplete query coverage')
        check(sorted(int(z['query_index']) for z in rows)==list(range(len(rows))),'query indices')
    for d,s in mappings:
        ks=sorted(k for dd,ss,k in groups if (dd,ss)==(d,s))
        for q in positives[d]:
            routes=[set(json.loads(idx[d,s,k,q]['selected_clusters'])) for k in ks]
            check(all(a<=b for a,b in zip(routes,routes[1:])),'nested routing')
    summary=read('results/statistics/paired_summary.csv')
    for x in summary:
        g=groups[x['domain'],int(x['seed']),int(x['k'])];m=x['metric'];a=np.array([int(z['image_'+m]) for z in g]);b=np.array([int(z['descriptor_'+m]) for z in g]);check(len(g)==int(x['n']),'group size')
        for field,val in [('image_correct',a.sum()),('descriptor_correct',b.sum()),('image_recall',a.mean()),('descriptor_recall',b.mean()),('gain',sum(b>a)),('loss',sum(a>b)),('net',(b-a).sum()),('routing_coverage',np.mean([int(z['routing_positive']) for z in g])),('candidate_coverage',np.mean([int(z['candidate_positive']) for z in g]))]:close(val,x[field])
    aggregate_fields={'recall_at_1':'image_r1','recall_at_3':'image_r3','routing_coverage':'routing_positive','candidate_coverage':'candidate_positive','mean_reachable_reference_fraction':'reachable_fraction','mean_returned_candidate_count':'candidate_count'}
    for x in read('results/indoor/aggregate_routing_sweep.csv'):
        k=int(x['k'])
        for field,column in aggregate_fields.items():
            v=[np.mean([float(z[column]) for z in groups['indoor',s,k]]) for s in (17,29,43)]
            close(np.mean(v),x[field+'_mean']);close(np.std(v,ddof=1),x[field+'_seed_std'])
    for x in read('results/seasonal/configuration_results.csv'):
        g=groups['nordland',int(x['seed']),int(x['k'])]
        for name,column in list(aggregate_fields.items())[:4]:close(np.mean([int(z[column]) for z in g]),x[name])
    for seed in (17,29,43):
        controls=js(f'results/indoor/seed_{seed}/matched_controls.json')
        g=sorted(groups['indoor',seed,1],key=lambda z:int(z['query_index']))
        for name,c in controls.items():
            check(c['query_count']==len(g),'control count')
            for cutoff in (1,3):
                values=c[f'query_correct_at_{cutoff}']
                if name!='router_only':
                    ranks=c['ranked_reference_indices']
                    check(all(sorted(r)==list(range(len(refs['indoor']))) for r in ranks),'exhaustive candidate ranking')
                    actual=[int(bool(positives['indoor'][z['query_id']]&{refs['indoor'][i] for i in rank[:cutoff]})) for z,rank in zip(g,ranks,strict=True)]
                    check(actual==values,'flat control correctness')
                close(sum(values),c[f'correct_at_{cutoff}']);close(np.mean(values),c[f'recall_at_{cutoff}'])
    print('Aggregate operating points, nested routing and indoor control metrics verified')
    for x in read('results/statistics/indoor_leave_one_room_out.csv'):
        g=[z for s in (17,29,43) for z in groups['indoor',s,int(x['k'])] if z['room']!=x['omitted_room']];m=x['metric'];close(np.mean([int(z['descriptor_'+m])-int(z['image_'+m]) for z in g]),x['delta'])
    rng=np.random.default_rng(20261216)
    for x in read('results/statistics/paired_bootstrap.csv'):
        d,k,m=x['domain'],int(x['k']),x['metric'];g=[z for (dd,s,kk),rows in groups.items() if dd==d and kk==k for z in rows]
        delta=lambda z:int(z['descriptor_'+m])-int(z['image_'+m])
        if d=='indoor':
            a=np.array([np.mean([delta(z) for z in g if z['room']==r]) for r in sorted({z['room'] for z in g})]);b=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(1)
        else:
            a=np.array([delta(z) for z in sorted(g,key=lambda z:int(z['query_index']))]);n=len(a);L=int(x['block']);starts=rng.integers(0,n-L+1,size=(10000,math.ceil(n/L)));i=(starts[:,:,None]+np.arange(L)).reshape(10000,-1)[:,:n];b=a[i].mean(1)
        close(a.mean(),x['estimate']);close(np.quantile(b,.025),x['low']);close(np.quantile(b,.975),x['high'])
    print('3838 fixed-candidate rows; split, coverage, recall, decomposition, validation selection, 28 bootstrap intervals and 132 omitted-room rows verified')
    cpu=read('results/cpu/cpu_per_query.csv');check(len(cpu)==594,'CPU count')
    check(len({(z['repeat'],z['k'],z['query_id']) for z in cpu})==594,'duplicate CPU observation')
    for x in cpu:
        check(all(x[f]=='True' for f in ('same_route_as_original','same_candidates_as_original','same_ranking_as_original')),'archived CPU agreement flag')
        y=idx['indoor',17,int(x['k']),x['query_id']]
        check(json.loads(x['cpu_selected_clusters'])==json.loads(y['selected_clusters']),'CPU route')
        for f,g in [('cpu_candidate_indices','candidate_ids'),('cpu_ranked_reference_indices','image_ranked_ids')]:check([refs['indoor'][i] for i in json.loads(x[f])]==json.loads(y[g]),'CPU rank/candidate agreement')
    for x in read('results/cpu/cpu_summary.csv'):
        g=[z for z in cpu if z['k']==x['k']];check(len(g)==99,'CPU group')
        for f in ('preprocessing_ms','routing_ms','expert_inference_ms','indexing_ms','ranking_ms','end_to_end_ms'):
            a=[float(z[f]) for z in g];close(np.median(a),x[f+'_median']);close(np.quantile(a,.95),x[f+'_p95'])
    print('594 CPU rows, candidate and rank agreement and component quantiles verified')
    for x in read('results/gpu/recovered_gpu_timing.csv'):
        d='seasonal' if x['domain'] in ('seasonal','nordland') else 'indoor';a=[v for f in sorted((ROOT/'results/gpu').glob(('learned_' if x['source']=='learned_ranking_A100' else '')+d+'_block_*.json')) for v in (json.loads(f.read_text())[x['k']][x['ranker']] if x['source']=='learned_ranking_A100' else json.loads(f.read_text())[x['k']])];check(len(a)==int(x['n']),'GPU sample count');close(np.median(a),x['median_ms']);close(np.quantile(a,.95),x['p95_ms'])
    print('Original and learned-ranking A100 timing quantiles verified')
    base=defaultdict(list)
    for x in read('results/baselines/patchnetvlad_per_query.csv'):
        p=positives['nordland'][x['query_id']];check(p==set(json.loads(x['ground_truth_ids'])),'baseline GT');r=json.loads(x['ranked_reference_ids']);check(set(r)<=set(refs['nordland']),'unknown baseline ref')
        for k in (1,3,5,10,20,50,100):check(int(x[f'r{k}'])==int(bool(set(r[:k])&p)),'baseline recall')
        base[x['method']].append(x)
    for x in read('results/baselines/patchnetvlad_summary.csv'):
        g=base[x['method']];check(len(g)==1622 and len({z['query_id'] for z in g})==1622,'baseline query count')
        for k in (1,3,5,10,20,50,100):close(np.mean([int(z[f'r{k}']) for z in g]),x[f'recall_at_{k}'])
    print('NetVLAD/PatchNetVLAD ranks and recall verified')
    for x in read('results/baselines/region_vlad_verified.csv'):
        g=[z for z in read('results/baselines/region_vlad_per_query.csv') if z['archive']==x['archive']];check(len(g)==1622,'Region-VLAD count');a=np.array([int(z['retrieved'] in positives['nordland'][z['query_id']]) for z in g]);check(all(i==int(z['correct']) for i,z in zip(a,g)),'Region-VLAD recall');close(a.mean(),x['recall_at_1'])
        scores=np.array([float(z['score']) for z in g]);order=np.argsort(-scores,kind='stable');sorted_scores=scores[order];ends=np.r_[np.flatnonzero(np.diff(sorted_scores)),len(g)-1];tp=np.cumsum(a[order])[ends];precision=tp/(ends+1);recall=tp/a.sum();close(np.trapezoid(np.r_[1.,precision],np.r_[0.,recall]),x['pr_auc_legacy'])
    print('Region-VLAD top-one identities, recall and legacy PR-AUC verified')
    return groups
if __name__=='__main__':
    hashes();replay();print('PASS')
