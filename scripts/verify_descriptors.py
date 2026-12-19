"""Optional score-level verification with explicitly authorized original cache directories."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/ranking'))
from ranking_core import rank_candidates
def main():
    ap=argparse.ArgumentParser();ap.add_argument('archive_root',type=Path,help='Extracted original learned-ranking results');a=ap.parse_args()
    with (ROOT/'results/statistics/paired_predictions.csv').open(newline='') as f:
        records={(r['domain'],int(r['seed']),int(r['k']),int(r['query_index'])):r for r in csv.DictReader(f)}
    count=shards=0;maxerr=0
    for d,s in [('indoor',17),('indoor',29),('indoor',43),('seasonal',17)]:
        folder=a.archive_root/d/(f'seed_{s}' if d=='indoor' else '')
        domain='nordland' if d=='seasonal' else d
        with (ROOT/'manifests'/domain/'references_manifest.csv').open(newline='') as f:
            refs=[r['id' if domain=='nordland' else 'identity'] for r in csv.DictReader(f)]
        features=[]
        for kind,n in [('query_features',33 if d=='indoor' else 1622),('reference_features',236 if d=='indoor' else 1622)]:
            chunks=[];start=0
            for f in sorted((folder/kind).glob('*.npy')):
                x=np.load(f,allow_pickle=False);m=json.loads(f.with_suffix('.json').read_text());sig=m['signature']
                assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha256']
                assert sig['start']==start and x.shape==(sig['stop']-start,512) and x.dtype==np.float32 and np.isfinite(x).all()
                chunks.append(x);start=sig['stop'];shards+=1
            assert start==n;features.append(np.concatenate(chunks))
        q,r=features;seen=set()
        for f in sorted((folder/'prediction_shards').glob('*.json')):
            payload=json.loads(f.read_text());j=payload['result']
            assert hashlib.sha256(json.dumps(j,sort_keys=True,allow_nan=False).encode()).hexdigest()==payload['result_sha256']
            for k,rows in j['raw_rows'].items():
                for x,y in zip(rows,j['descriptor_rows'][k],strict=True):
                    i=x['query_index'];assert (k,i) not in seen;seen.add((k,i))
                    z=rank_candidates(x['candidate_reference_indices'],q[i],r)
                    assert z['ranked_reference_indices']==y['ranked_reference_indices']
                    released=records[domain,s,int(k),i]
                    assert [refs[j] for j in x['candidate_reference_indices']]==json.loads(released['candidate_ids'])
                    assert [refs[j] for j in z['ranked_reference_indices']]==json.loads(released['descriptor_ranked_ids'])
                    e=np.max(np.abs(np.array(z['candidate_cosine_scores'])-np.array(y['candidate_cosine_scores'])))
                    assert e<1e-12;maxerr=max(maxerr,e);count+=1
        assert len(seen)==len(q)*(6 if d=='indoor' else 2)
    assert count==3838
    print(f'PASS: {count} rankings, {shards} feature shards, maximum absolute cosine score difference {maxerr:.3g}')
if __name__=='__main__':main()
