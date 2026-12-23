"""Install only against the known PokeBench source revisions. Run from project root."""
from pathlib import Path
import hashlib,json,shutil
root=Path(__file__).resolve().parent
payload=root/'action_mapping_hotfix'
manifest=json.loads((payload/'manifest.json').read_text())
backup=root/'archive'/'action_mapping_pre_1_0_1'
def digest(p): return hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest()
for name,m in manifest.items():
    dest=root/'environments'/name
    if digest(payload/name)!=m['patched_normalized_sha256']:
        raise RuntimeError(f'Patch checksum mismatch: {name}')
    if digest(dest) not in (m['original_normalized_sha256'],m['patched_normalized_sha256']):
        raise RuntimeError(f'Unexpected source version: {dest}. No changes made.')
backup.mkdir(parents=True,exist_ok=True)
for name,m in manifest.items():
    dest=root/'environments'/name
    if digest(dest)==m['patched_normalized_sha256']: continue
    original=backup/name
    if original.exists() and digest(original)!=m['original_normalized_sha256']:
        raise RuntimeError(f'Unexpected backup: {original}')
    if not original.exists(): shutil.copy2(dest,original)
    shutil.copyfile(payload/name,dest)
    assert digest(dest)==m['patched_normalized_sha256']
print('PASS: action mapping 1.0.1 installed; originals in',backup)
