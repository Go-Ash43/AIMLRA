"""Verify the complete bundled payload against its release manifest; never modify payload files."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'MANIFEST.sha256.json').read_text())
missing=[]; changed=[]
for name,expected in manifest['files'].items():
 path=root/name
 if not path.is_file(): missing.append(name)
 elif hashlib.sha256(path.read_bytes()).hexdigest()!=expected: changed.append(name)
# Additional source files are also an integrity failure. New outputs/caches are allowed outside source.
extra=[]
for directory in ('v1','extensions'):
 for path in (root/directory).rglob('*'):
  if path.is_file() and path.relative_to(root).as_posix() not in manifest['files']:
   extra.append(path.relative_to(root).as_posix())
report=dict(checked_files=len(manifest['files']),missing=missing,changed=changed,extra_source_files=extra,
            passed=not (missing or changed or extra))
print(json.dumps(report,indent=2))
sys.exit(0 if report['passed'] else 1)
