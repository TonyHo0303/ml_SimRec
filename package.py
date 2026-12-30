"""Build a portable submission with source, report and aggregate run records."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'SimRec_课程作业_扩展版.zip'


def build():
    with ZipFile(DEST, 'w', ZIP_DEFLATED) as bundle:
        paths = [ROOT / 'README.md', ROOT / 'requirements.txt', ROOT / 'ReChorus' / 'LICENSE']
        for pattern in ('*.py','*.sh','tests/*.py','exploration/*.py','exploration/*.json','exploration/*.md','experiments/benchmark/*.json','ReChorus/src/**/*.py','report/*'):
            paths.extend(ROOT.glob(pattern))
        for f in sorted(paths):
            if f.is_file():
                bundle.write(f, 'SimRec/' + f.relative_to(ROOT).as_posix())
        for f in sorted((ROOT / 'experiments/main').glob('*/*/*.json*')):
            rel = f.relative_to(ROOT / 'experiments/main')
            target = 'SimRec/records/' + rel.as_posix()
            if f.suffix == '.jsonl':
                bundle.write(f, target)
            else:
                data = json.loads(f.read_text())
                data['device'] = {k: data['device'][k] for k in ('device','python','torch','numpy','pandas','cuda')}
                for key in ('model_path','teacher_path','path','log_file'):
                    data['config'].pop(key, None)
                bundle.writestr(target, json.dumps(data, indent=2, ensure_ascii=False) + '\n')
        for group in ['ideas','ideas/sampled','full']:
            base = ROOT/'experiments'/group
            for f in sorted(base.glob('*/*/*.json*')):
                target = 'SimRec/records/'+group+'/'+f.relative_to(base).as_posix()
                if f.suffix == '.jsonl':
                    bundle.write(f, target)
                else:
                    record = json.loads(f.read_text())
                    if isinstance(record.get('device'),dict):
                        record['device'] = {k:record['device'][k] for k in ('device','python','torch','numpy','pandas','cuda')}
                    record.pop('checked_users',None)
                    bundle.writestr(target,json.dumps(record,indent=2,ensure_ascii=False)+'\n')
        bundle.write(ROOT/'experiments/ideas/selection.json','SimRec/records/ideas/selection.json')
        for filename in ['preflight.log','replay.log']:
            lines = (ROOT / 'experiments' / filename).read_text().splitlines()
            selected = [s for s in lines if 'max absolute error' in s or 'rank agreement' in s
                        or s.startswith(('CPU preflight', 'test_', 'Ran 5 tests', 'OK', 'PREFLIGHT_COMPLETE'))]
            bundle.writestr('SimRec/records/' + filename, '\n'.join(s.split(' ...')[0] for s in selected)+'\n')
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        assert len([p for p in archive.namelist() if p.endswith('.jsonl')]) == 36
        assert all('/home/' not in archive.read(p).decode() for p in archive.namelist()
                   if p.startswith('SimRec/records/'))
        print('Verified', len(archive.namelist()), 'files in', DEST)


if __name__ == '__main__':
    build()
