import hashlib,json,pathlib,sys
import torch
i,v=map(pathlib.Path,sys.argv[1:])
before=i/'policy.pt'
policy=torch.load(before,weights_only=True,map_location='cpu')
with before.open('rb') as f:
    ref=hashlib.file_digest(f,'sha256').hexdigest()
assert ref=='96f9cbf87be6eeafe283589c4968bea037a7381acc521b554da42936b2a161e7'
assert policy['policy']['schema']=='unified-economy-1'
policy['policy'].update(schema='unified-economy-2', scope_parent_sha256=ref)
out=v/'policy.pt'
if out.exists():
    raise FileExistsError(out)
temp=v/'policy.partial'
torch.save(policy,temp)
temp.replace(out)
metadata=json.loads((i/'fit.json').read_bytes())
with out.open('rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
metadata.update(schema='unified-economy-2',sha256=digest,scope_parent_sha256=ref)
(v/'fit.json').write_text(json.dumps(metadata,indent=2)+'\n')
