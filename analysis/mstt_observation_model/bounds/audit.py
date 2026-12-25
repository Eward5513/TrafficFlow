"""Each completed product has its own immutable CPU2 generation and acceptance receipt."""
from pathlib import Path
import shutil
import time

import experiment_archive as ar
import experiment_delivery as delivery
from MSTT.timee_bounds import BATCH, MODULE, OPS, OUT, REL, REPORT, RUN, read, write, require, sha
from .replay import replay
from .statistics import analyze
from .report import report


def execute(stage,batch,folder,parents):
    publication = parents["publish"]["body"]
    runs = [str(REL)]+[v["path"] for v in batch["controls"].values()]
    sources = {k:r["body"]["item"]["archive"] for k,r in parents.items() if "item" in r["body"]}
    receipts = {k:OUT/r["path"] for k,r in sources.items()}
    job = read(folder/"request.json")
    generation = stage+"_"+folder.name
    target = ar.RESULTS/"audits"/MODULE/BATCH/"products/report/all"/generation
    root = OUT/target
    resume = OPS/(stage+"_ready.json")
    binding = dict(parents=job["parents"], audit=job["source"]["audit"])
    if resume.exists() and read(resume)["binding"] == binding:
        saved = read(resume)
        generation,root = saved["generation"],Path(saved["root"])
        require(ar.identifier(ar.snapshot(root)) == saved["digest"],"generation changed before delivery")
    else:
        root.mkdir(parents=True,exist_ok=False)
        provenance = dict(batch=BATCH,run=RUN,roles=publication["winners"],controls=batch["controls"],
                          input_data=batch["data"],source=job["source"],upstream=sources,
                          training=parents["train"]["request"],historic=batch["old"],start=time.time())
        write(root/"inputs.json",provenance)
        if stage=="replay":
            qc=replay(root,batch,publication)
        elif stage=="analysis":
            qc=analyze(root,batch,receipts["replay"])
        else:
            qc=report(root,batch,parents,receipts)
        write(root/"QC.json",qc)
        shutil.copyfile(folder/"worker.log",root/"processing.log")
        write(root/"manifest.json",dict(generation=generation,binding=binding,files=ar.snapshot(root),end=time.time()))
        write(resume,dict(root=root,generation=generation,binding=binding,digest=ar.identifier(ar.snapshot(root))))
    scope = {"replay":"45 块原生对账、同头投影与验证校准封存",
             "analysis":"验证 7,789,240 点与测试 9,736,550 点，配对、分层、物理与校准核验",
             "report":"单频单种子，45 块。训练与前序代次的回执见正文"}[stage]
    item=delivery.deliver(root,REPORT,batch=BATCH,generation=generation,runs=runs,commit=False,
                          scope=scope,module=MODULE,reports=["REPORT.md"] if stage=="report" else [])
    require(delivery.accepted(item) and ar.verify(item["archive"]) == root,stage)
    return dict(item=item,manifest_sha=sha(root/"manifest.json"),qc_sha=sha(root/"QC.json"))
