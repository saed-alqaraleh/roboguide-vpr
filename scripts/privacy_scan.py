"""Conservative static scan; manual provenance/permissions review remains required."""
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
patterns=[r'/(?:content|home|Users|workspace)/',r'MyDrive',r'GPU-[0-9a-f]{8}-',r'-----BEGIN .*PRIVATE KEY-----',r'ghp_[A-Za-z0-9]{20,}',r'AKIA[A-Z0-9]{16}',r'sk-[A-Za-z0-9]{20,}',r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}']
# Avoid scanning the rule definitions themselves.
for f in ROOT.rglob('*'):
    if not f.is_file() or f==Path(__file__).resolve() or set(f.relative_to(ROOT).parts)&{'.git','outputs','__pycache__','.venv','data'}:continue
    if f.suffix in ('.pdf','.png'):continue
    txt=f.read_text(encoding='utf-8')
    if any(re.search(p,txt,re.I) for p in patterns):raise SystemExit(f'Privacy pattern found: {f.relative_to(ROOT)}')
print('PASS: text path/credential-pattern scan; review binary figure metadata separately')
