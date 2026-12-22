"""Seal LR72 results and their external dependencies. Older split exports remain readable."""
import csv
import hashlib
import io
import json
from pathlib import Path

import data_root as dr
import experiment_archive as ar
from experiment_delivery import handoff
from .contracts import PACKAGE, file_digest, require, write

LIMIT=100_000_000  # Historical part format only.


def job_run(job):
    return Path(job["result_rel"]) if job.get("result_rel") else Path(job["directory"]).relative_to(dr.output_root())


def seal_shards(index,audit,manifest):
    campaign=manifest["campaign_id"]
    jobs={job["task_id"]:job for job in manifest["jobs"]}
    receipts={}
    for key,task in audit["tasks"].items():
        root=Path(task["output"])
        if not (root/"receipt.json").is_file():
            continue
        identifier=task["identity"]
        model=task.get("job",{}).get("task_id")
        identity=dict(campaign=campaign,key=key,stage=task["stage"],identity=identifier)
        if model in jobs and task["stage"]!="derived":
            run=job_run(jobs[model])
            identity["run"]=str(run)
            parent=dr.training_candidates(run)[1].parents[1]
            target=dr.audit_generation_dir(parent,PACKAGE,campaign,ar.identifier(identity))
        else:
            target=ar.RESULTS/"audits"/PACKAGE/campaign/"products"/"shared"/ar.identifier(identity)
        ref=ar.archive(root,target,identity)
        require(file_digest(ar.verify(ref)/"receipt.json")==file_digest(root/"receipt.json"),key)
        receipts[str(root)]=ref
    for row in index.values():
        if "uri" in row:
            row["archive"]=receipts[row["uri"]]
            row["uri"]=row["archive"]["path"]


def export(source,report,manifest,audit,status):
    runs=[job_run(job) for job in manifest["jobs"]
          if audit["models"].get(job["task_id"],{}).get("status")=="COMPLETE"]
    write(source/"report_export_manifest.json",dict(version=2,files=ar.snapshot(source)))
    item=handoff(source,report,batch=manifest["campaign_id"],generation=source.name,runs=runs,
                 scope=f"LR72 {status}，已验收运行 {len(runs)}/76",reports=["REPORT.md"])
    verify_export(ar.verify(item["archive"]))
    return item


def encoded_row(row):
    buffer=io.StringIO(newline='')
    csv.writer(buffer).writerow(row)
    return buffer.getvalue().encode('utf8')


def records(path):
    with path.open(encoding='utf8',newline='') as stream:
        yield from csv.reader(stream)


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
    manifest=ar.read(directory/"report_export_manifest.json")
    if manifest.get("version")==2:
        listing=ar.snapshot(directory)
        del listing["report_export_manifest.json"]
        require(listing==manifest["files"],"revision file inventory mismatch")
        for row in ar.read(directory/"artifact_index.json")["shards"].values():
            if "uri" in row:
                require(row["uri"]==row["archive"]["path"],"wrong shard")
                ar.verify(row["archive"])
        return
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
