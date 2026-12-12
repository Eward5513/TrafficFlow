"""Atomic, size-bounded review exports. Raw model artifacts remain external."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .contracts import file_digest, require, write


TARGET=90_000_000
LIMIT=100_000_000


KEYS={
    'gradient_pairwise_by_group':'model group first second objectives',
    'gradient_pairwise':'model first second objectives','gradient_summary':'model key',
    'gradient_conflict_summary':'model split group relation objectives',
    'gate_effect_detail':'model window donor family target role layer state',
    'gate_effect_summary':'model split target_period donor_period family target role layer state',
    'gate_interventions':'model key','gate_summary':'model key path head',
    'model_comparison_summary':'model split role state','full_metrics':'model split seed role state',
    'native_metric_reconciliation':'model split seed metric','native_metric_reconciliation_summary':'model split metric',
    'physical_metrics':'model split seed date period layer role state',
    'physical_worst_cases':'candidate reference split seed period layer role state metric',
    'paired_comparisons':'candidate reference split role state','rank_effect_summary':'candidate reference split role state',
    'negative_transition_metrics':'candidate reference split seed date period layer role state',
    'training_status':'model','training_metrics':'model epoch','checkpoint_comparison':'model role',
    'spectra_summary':'model key tensor','efficiency':'model batch','attention_paired':'candidate reference key head',
}


def encoded_row(row):
    buffer=io.StringIO(newline='')
    csv.writer(buffer).writerow(row)
    return buffer.getvalue().encode('utf8')


def records(path):
    with path.open(encoding='utf8',newline='') as stream:
        yield from csv.reader(stream)


def part(path,count=None):
    return dict(name=path.name,bytes=path.stat().st_size,sha256=file_digest(path),rows=count)


def export_csv(source,dest):
    csv.field_size_limit(LIMIT)
    stream=records(source)
    header=next(stream)
    prefix=encoded_row(header)
    digest=hashlib.sha256()
    count=0
    parts=[]
    output=None
    columns=KEYS.get(source.stem,'').split()
    positions=[header.index(name) for name in columns]
    db=sqlite3.connect('')
    if positions:
        db.execute('create table keys (digest blob primary key) without rowid')
    sharded=source.stat().st_size>TARGET
    try:
        for row in stream:
            require(len(row)==len(header),'ragged table: '+source.name)
            data=encoded_row(row)
            if positions:
                db.execute('insert into keys values (?)',(hashlib.sha256(encoded_row([row[pos] for pos in positions])).digest(),))
            require(len(prefix)+len(data)<=TARGET,'oversized CSV record: '+source.name)
            if output is None or output.tell()+len(data)>TARGET:
                if output:
                    output.close()
                    parts.append(part(path,local))
                name=f'{source.stem}.part{len(parts)+1:04d}.csv' if sharded or parts else source.name
                path=dest/name
                output=path.open('xb')
                output.write(prefix)
                local=0
            digest.update(data)
            output.write(data)
            count+=1
            local+=1
    finally:
        db.close()
        if output:
            output.close()
    if not count:
        path=dest/source.name
        path.write_bytes(prefix)
        local=0
    parts.append(part(path,local))
    check=hashlib.sha256()
    for item in parts:
        rows=records(dest/item['name'])
        require(next(rows)==header,'export header mismatch')
        seen=0
        for row in rows:
            check.update(encoded_row(row))
            seen+=1
        require(seen==item['rows'],'export count mismatch')
    require(check.digest()==digest.digest(),'export changed normalized CSV records')
    return dict(schema=header,primary_key=columns or ['source row ordinal'],parts=parts,rows=count,record_sha256=digest.hexdigest(),
                reconstruction='concatenate CSV records in part order, skipping repeated headers')


def json_parts(source,dest):
    body=json.loads(source.read_bytes())
    def walk(value,path):
        encoded=json.dumps(value,ensure_ascii=False,separators=(',',':')).encode('utf8')
        if len(encoded)<TARGET//2:
            yield dict(path=path,value=value)
        elif isinstance(value,(list,dict)):
            yield dict(path=path,container='list' if isinstance(value,list) else 'dict')
            for key,child in (enumerate(value) if isinstance(value,list) else value.items()):
                yield from walk(child,[*path,key])
        else:
            for offset in range(0,len(encoded),TARGET//4):
                yield dict(path=path,offset=offset,base64_json=base64.b64encode(encoded[offset:offset+TARGET//4]).decode())
    parts=[]
    output=None
    try:
        for record in walk(body,[]):
            data=json.dumps(record,ensure_ascii=False,separators=(',',':')).encode()+b'\n'
            require(len(data)<=TARGET,'JSON record path exceeds part size')
            if output is None or output.tell()+len(data)>TARGET:
                if output:
                    output.close()
                    parts.append(part(path,count))
                path=dest/f'{source.stem}.part{len(parts)+1:04d}.jsonl'
                output=path.open('xb')
                count=0
            output.write(data)
            count+=1
    finally:
        if output:
            output.close()
    parts.append(part(path,count))
    from itertools import zip_longest
    def restored():
        for item in parts:
            with (dest/item['name']).open('rb') as stream:
                yield from map(json.loads,stream)
    require(all(before==after for before,after in zip_longest(walk(body,[]),restored())), 'JSON record stream mismatch')
    return dict(parts=parts,rows=sum(item['rows'] for item in parts),primary_key='JSON path and offset',
                reconstruction='instantiate containers then assign values by typed path; concatenate decoded base64_json chunks by offset and parse JSON')


def export(source,revision):
    revision.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=revision.parent) as tmp:
        dest=Path(tmp)/'revision'
        dest.mkdir()
        index={}
        for path in sorted(source.iterdir()):
            entry=dict(source_bytes=path.stat().st_size,source_sha256=file_digest(path),schema_version=1)
            if path.suffix not in ('.csv','.md','.json','.png'):
                index[path.name]=dict(entry,status='external_raw',uri=str(path))
                continue
            if path.suffix=='.csv':
                entry.update(export_csv(path,dest))
            elif path.stat().st_size<=TARGET:
                shutil.copyfile(path,dest/path.name)
                entry.update(parts=[part(dest/path.name)],reconstruction='byte identical')
                require(entry['parts'][0]['sha256']==entry['source_sha256'],'copy mismatch')
            elif path.suffix=='.json':
                entry.update(json_parts(path,dest))
            else:
                parts=[]
                digest=hashlib.sha256()
                with path.open('rb') as stream:
                    while data:=stream.read(TARGET):
                        output=dest/f'{path.name}.part{len(parts)+1:04d}'
                        output.write_bytes(data)
                        digest.update(output.read_bytes())
                        parts.append(part(output))
                require(digest.hexdigest()==entry['source_sha256'],'binary reconstruction mismatch')
                entry.update(parts=parts,reconstruction='concatenate bytes in order')
            index[path.name]=dict(entry,status='exported_sharded' if len(entry['parts'])>1 else 'exported')
        manifest=dest/'report_export_manifest.json'
        write(manifest,dict(version=1,logical_files=index,target_bytes=TARGET,limit_exclusive=LIMIT))
        if manifest.stat().st_size>TARGET:
            original=Path(tmp)/manifest.name
            manifest.rename(original)
            write(manifest,json_parts(original,dest))
        require(all(path.stat().st_size<LIMIT for path in dest.iterdir()),'review file exceeds decimal 100 MB')
        verify_export(dest)
        os.rename(dest,revision)


def load_index(directory):
    index=json.loads((directory/'report_export_manifest.json').read_bytes())
    if 'logical_files' in index:
        return index
    root=None
    for item in index['parts']:
        path=directory/item['name']
        require(path.stat().st_size==item['bytes'] and file_digest(path)==item['sha256'],'index shard checksum')
        with path.open('rb') as stream:
            for record in map(json.loads,stream):
                keys=record['path']
                value=record.get('value',[] if record.get('container')=='list' else {})
                if not keys:
                    root=value
                    continue
                parent=root
                for key in keys[:-1]:
                    parent=parent[key]
                if isinstance(parent,list):
                    require(keys[-1]==len(parent),'index array order')
                    parent.append(value)
                else:
                    parent[keys[-1]]=value
    return root


def verify_export(directory):
    csv.field_size_limit(LIMIT)
    index=load_index(directory)
    for name,entry in index['logical_files'].items():
        if entry['status']=='external_raw':
            continue
        digest=hashlib.sha256()
        total=0
        for item in entry['parts']:
            require(Path(item['name']).name==item['name'],'invalid part name')
            path=directory/item['name']
            require(path.stat().st_size==item['bytes']<LIMIT and file_digest(path)==item['sha256'],'bad review part: '+name)
            if name.endswith('.csv'):
                rows=records(path)
                require(next(rows)==entry['schema'],'bad part header')
                count=0
                for row in rows:
                    digest.update(encoded_row(row))
                    count+=1
                require(count==item['rows'],'part row count')
                total+=count
        if name.endswith('.csv'):
            require(total==entry['rows'] and digest.hexdigest()==entry['record_sha256'],'logical table changed')
    require(all(path.is_file() and path.stat().st_size<LIMIT for path in directory.iterdir()),'oversized review artifact')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Verify an already exported LR72 report revision')
    parser.add_argument('revision',type=Path)
    verify_export(parser.parse_args().revision)
