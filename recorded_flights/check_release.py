"""Check the published bytes and table structure before rerunning analysis."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
table_count = files = 0
for row in (root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    expected, name = row.split('  ', 1)
    p = (root / name).resolve()
    p.relative_to(root)
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError('Checksum failure in '+name)
    files += 1
    if p.suffix == '.csv':
        with p.open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            records = list(reader)
            if not records or any(len(r) != len(header) for r in records):
                raise ValueError('Table shape failure in '+name)
            table_count += 1
if files == 0 or table_count == 0:
    raise ValueError('Empty release')
print(f'Checked {files} files including {table_count} tables.')
