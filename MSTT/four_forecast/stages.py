"""State transitions. Only the two designated upstream validation passes may use the assembly queue."""
import time

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from MSTT import run_timee_forecast as native, trainer
from MSTT.data import base_h1 as h1, four_h1 as paired
from MSTT.reconstruction import bundle, panels, protocol as rp, scheduler, workflow
from MSTT.reconstruction.protocol import immutable, check_fields
from MSTT.train import mstt_locations, resolve_output_root
from reimplementation.common.utils.checkpoint import load_checkpoint
from . import cache
from .plan import work, marker, event, configuration, KEY


class Assembly(workflow.Controller):
    """Reuse the original pre-opening barrier. No native role training, finish or test jobs."""
    def __init__(self, plan, queue):
        self.plan = plan["upstream"]
        self.batch = plan["batch"]
        self.root = rp.control(self.batch)
        self.cases = list(self.plan["cases"].values())
        self.queue = queue
        self.stage = "prepare"

    def gpu(self, stage):
        if stage == "train":
            require(not list(workflow.jobs(self.plan,stage)), "new reconstruction jobs prohibited")
            return
        require(stage in ("base","replay"), stage)
        super().gpu(stage)

    def prepare_opening(self):
        plan = self.plan
        path = rp.product(plan,"test")/"opening.json"
        if not path.exists():
            require(not (self.root/"exposed.json").exists(), "lost upstream opening")
            self.before_test()
        else:
            bundle.verify_opening(plan)
            for receipt in read(path)["receipts"].values():
                ar.verify(receipt)
        immutable(self.root/"exposed.json",read(path))
        require(bundle.verify_opening(plan)==sha(path),path)
        from MSTT.reconstruction.delivery import freeze
        freeze(plan,"test")  # opening only, no observation or test panel
        self.progress("deployment", "16 个历史角色、4 套 four 已通过封存与验证回放，上游仅发布开放记录")


def selected(job):
    return native.temp(job)/"forecast_selection.json"


def missing(folder):
    ready = folder/"ready.json"
    return not ready.is_file() or any(not (folder/(name+suffix)).is_file()
                                     for name in read(ready)["days"] for suffix in (".npz", ".json"))


def downstream(plan, job):
    root = native.temp(job)
    if marker(plan,job,"audit").exists():
        return None
    if marker(plan,job,"published").exists():
        return "audit"
    if rt.official_result(job["result_rel"]).exists():
        return "publish"
    version = paired.root(plan["version"],job["dataset_id"])
    if missing(version/"train"):
        return "cache"
    if not marker(plan,job,"learning").exists() or missing(version/"validation"):
        return "learning"
    if not selected(job).exists():
        return "train"
    if not (root/"paired_opening.json").exists():
        return "open"
    if missing(version/"test") or not (root/"paired_trace.json").exists():
        return "test"
    if not (root/"paired_test.json").exists():
        return "release"
    return native.phase(plan,job)


def train(plan, job, *, cfg=None):
    if cfg is None:
        cfg = configuration(plan,job)
    require(native.phase(plan,job) == "train", "cannot resume after selection")
    places = mstt_locations(cfg,paired.TASK,KEY,resolve_output_root(cfg))
    directory = native.temp(job)
    require(places["temp_run"] == directory and not places["official_run"].exists()
            and str(places["result_rel"]) == job["result_rel"], job["frequency"])
    delivery.remember_run(job["result_rel"])
    rt.begin_task(job["run_id"])
    immutable(directory/"forecast_owner.json",dict(plan=identifier(plan),job=job))
    cfg["output_root"] = cfg["official_output_root"] = str(places["official_base"].relative_to(dr.output_root()))
    trainer.train_task(cfg,task=paired.TASK,rate=KEY,output_root=places["write_base"])
    require(selected(job).is_file(),directory)


def replay(plan,job, *, cfg=None):
    from MSTT.reconstruction.checkpoints import recovery_record
    folder = native.temp(job)
    saved = read(folder/"resolved_config.json")
    rows = read(folder/"training_history.json")
    lock = read(selected(job))
    if cfg is None:
        cfg = configuration(plan,job)
    check_fields(saved, {k:cfg[k] for k in ("forecast_data","run_id","result_rel","batch_id","forecast_supervision")},
                 folder)
    paired.verify_selection(folder,saved,lock,opened=False)
    require(recovery_record(folder,saved,rows) == lock["recovery"], folder)
    places = mstt_locations(cfg,paired.TASK,KEY,resolve_output_root(cfg))
    run = trainer.TaskRun(cfg,task=paired.TASK,rate=KEY,output_root=places["write_base"],splits=("validation",))
    require(run.run_dir == folder,folder)
    model = run.build_model().eval().requires_grad_(False)
    proof = {}
    for role, name, field in (("inflow","best_checkpoint.pt","selection_value"),
                              ("by_loss","best_by_loss_checkpoint.pt","val_objective_loss")):
        checkpoint = load_checkpoint(folder/name,map_location="cpu")
        h1.check_checkpoint(checkpoint,run.config)
        trainer.assert_model_checkpoint_matches(checkpoint,run.model_config.to_dict())
        model.load_state_dict(checkpoint["model_state_dict"],strict=True)
        winner = min(rows,key=lambda x:(x[field],x["epoch"]))
        require(checkpoint["epoch"] == winner["epoch"] == lock[name]["epoch"], name)
        metrics, packed = run.evaluate(model,"validation")
        trainer._check_winner_panel(packed,winner,role,run.config)
        proof[role] = dict(weights=lock[name],seeds=trainer.validation_seed_report(packed))
        del packed
    replay_sha = immutable(folder/"paired_replay.json",proof)
    immutable(folder/"paired_opening.json",dict(run_id=job["run_id"], passed=True,
              selection=sha(selected(job)), replay=replay_sha, time=time.time(), code=idx.head()))
    cache.opening(job)


def run_stage(plan,item):
    stage, f = item["stage"], item["frequency"]
    job = plan["jobs"][f]
    if stage in ("base","replay"):
        up, dep = plan["upstream"], item["dependency"]
        scheduler.check_dependency(up, dep)
        require(not scheduler._done(up,dep) and dep["case"] == job["case"] and dep["stage"] == stage, stage)
        case = up["cases"][job["case"]]
        panels.generate(up,case,stage,"cuda:0")
        panels.verify_panel(up,case,stage)
        immutable(rp.control(plan["batch"])/"done"/(dep["name"]+".json"),scheduler._completion(up,dep))
        return
    require(downstream(plan,job)==stage, "stage dependency changed")
    if stage == "cache":
        cache.generate(plan,job,"train")
    elif stage == "learning":
        cache.learning(plan,job)
    elif stage == "train":
        train(plan,job)
    elif stage == "open":
        replay(plan,job)
    elif stage == "test":
        cache.opening(job)
        if not (native.temp(job)/"paired_trace.json").exists():
            cache.trace(plan,job)
        cache.generate(plan,job,"test")
    elif stage == "release":
        immutable(native.temp(job)/"paired_test.json",cache.accept(plan,job,"test"))
    elif stage in ("finish","finish_cpu"):
        cache.opening(job)
        rt.begin_task(job["run_id"])
        trainer.finalize_run(native.temp(job),device="cuda:0" if stage=="finish" else "cpu")
        require(native.phase(plan,job)=="publish",f)
    elif stage == "publish":
        receipt = native.publish(plan,job,logs=work(plan["batch"])/"logs")
        event(plan,"published",job,receipt,"100 轮训练、选轮、验证回放、终评和 CPU2 逐文件验收通过")
        immutable(marker(plan,job,"published"),receipt)
    elif stage == "audit":
        from .audit import single
        receipt = single(plan,job)
        event(plan,"audit",job,receipt,"五采样验证与测试逐点复算、同窗配对和首批追踪通过")
        immutable(marker(plan,job,"audit"),receipt)
    else:
        raise ValueError(stage)
