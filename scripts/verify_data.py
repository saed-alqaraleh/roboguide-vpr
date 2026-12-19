"""Validate authorized image bytes without decoding or copying the images."""
import argparse,hashlib
from pathlib import Path
from verify import read,check
p=argparse.ArgumentParser();p.add_argument('domain',choices=['indoor','nordland']);p.add_argument('--references',type=Path,required=True);p.add_argument('--queries',type=Path,required=True);a=p.parse_args()
n=0
for k,folder in [('references',a.references),('queries',a.queries)]:
    for row in read(f'manifests/{a.domain}/{k}_manifest.csv'):
        f=folder/row['name'];check(f.is_file(),f'Missing {row["name"]}');check(hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256'],f'Hash mismatch {row["name"]}');n+=1
print('Verified',n,'authorized image files')
