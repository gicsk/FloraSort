import threading
import time

from florasort.errors import BadInput, Cancelled, PbiError
from florasort.jobs import JobManager


def wait_all(*jobs, timeout=10):
    for j in jobs:
        assert j.wait(timeout), f"{j} did not finish"


def test_done_result_and_to_dict():
    jm = JobManager()

    def fn(job):
        job.stage("scan", "扫描照片", total=3)
        for i in range(3):
            job.check()
            job.progress(inc=1, message=f"#{i}")
        job.stage("group", "分组", total=1)
        job.progress(1)
        job.warn("两张照片没有 EXIF 时间")
        job.tell("LLM 复核了 2 / 2 组")
        return {"groups": 2}

    job = jm.submit("batch", fn, title="识别 2021-8-30", meta={"batch_id": "b1"})
    assert job.id == "j1" and job.lane == "compute"
    wait_all(job)
    d = job.to_dict()
    assert d["state"] == "done" and d["result"] == {"groups": 2} and d["error"] is None
    assert d["stage"] == "group"
    assert d["stages"] == [{"key": "scan", "label": "扫描照片", "done": 3, "total": 3},
                           {"key": "group", "label": "分组", "done": 1, "total": 1}]
    assert d["message"] == "#2" and d["warnings"] == ["两张照片没有 EXIF 时间"] and d["summary"] == ["LLM 复核了 2 / 2 组"]
    assert d["meta"] == {"batch_id": "b1"} and d["title"] == "识别 2021-8-30"
    assert d["created"] and d["started"] and d["finished"]
    assert set(d) == {"id", "kind", "title", "lane", "state", "stage", "stages", "message", "eta_s",
                      "warnings", "notice", "summary", "result", "error", "meta", "created", "started", "finished"}


def test_plan_declares_stages():
    jm = JobManager()
    gate = threading.Event()

    def fn(job):
        job.plan([("scan", "扫描照片"), ("identify", "识别")])
        job.stage("scan", "扫描照片", total=2)
        gate.wait(5)

    job = jm.submit("batch", fn)
    time.sleep(0.2)
    stages = job.to_dict()["stages"]
    assert [s["key"] for s in stages] == ["scan", "identify"]
    assert stages[1]["total"] is None
    gate.set()
    wait_all(job)


def test_compute_lane_is_serial_and_net_lane_parallel():
    jm = JobManager()
    lock = threading.Lock()
    running = {"compute": 0, "net": 0}
    peak = {"compute": 0, "net": 0}

    def make(lane):
        def fn(job):
            with lock:
                running[lane] += 1
                peak[lane] = max(peak[lane], running[lane])
            time.sleep(0.15)
            with lock:
                running[lane] -= 1
        return fn

    jobs = [jm.submit("batch", make("compute"), lane="compute") for _ in range(3)]
    jobs += [jm.submit("checklist_taxonclean", make("net"), lane="net") for _ in range(4)]
    wait_all(*jobs)
    assert peak["compute"] == 1
    assert peak["net"] == 2
    assert all(j.state == "done" for j in jobs)


def test_fifo_order_within_lane():
    jm = JobManager()
    order = []
    jobs = [jm.submit("batch", (lambda i: lambda job: order.append(i))(i)) for i in range(5)]
    wait_all(*jobs)
    assert order == [0, 1, 2, 3, 4]


def test_cancel_running_job():
    jm = JobManager()
    started = threading.Event()

    def fn(job):
        started.set()
        while True:
            job.check()
            time.sleep(0.01)

    job = jm.submit("batch", fn)
    assert started.wait(5)
    assert job.state == "running"
    assert jm.cancel(job.id) is True
    assert job.cancel_requested
    wait_all(job)
    assert job.state == "cancelled" and job.result is None and job.error is None
    assert jm.cancel(job.id) is False   # already finished


def test_cancel_queued_job_never_runs():
    jm = JobManager()
    gate = threading.Event()
    ran = []
    first = jm.submit("batch", lambda job: gate.wait(5))
    second = jm.submit("batch", lambda job: ran.append(1))
    time.sleep(0.05)
    assert second.state == "queued"
    assert jm.cancel(second.id)
    assert second.state == "cancelled" and second.wait(0)
    gate.set()
    wait_all(first)
    time.sleep(0.1)
    assert ran == []
    assert first.state == "done"


def test_error_mapping():
    jm = JobManager()

    def pbi(job):
        raise BadInput("文件夹不存在", detail="D:\\x")

    def boom(job):
        raise RuntimeError("kaput")

    def coded_cancel(job):
        raise PbiError("stop", code="CANCELLED")

    def raise_cancelled(job):
        raise Cancelled()

    j1, j2, j3, j4 = (jm.submit("batch", f) for f in (pbi, boom, coded_cancel, raise_cancelled))
    wait_all(j1, j2, j3, j4)
    assert j1.state == "error"
    assert j1.error == {"code": "BAD_INPUT", "message": "文件夹不存在", "detail": "D:\\x"}
    assert j2.state == "error" and j2.error["code"] == "INTERNAL" and "kaput" in j2.error["detail"]
    assert j3.state == "cancelled" and j4.state == "cancelled"


def test_eta_from_current_stage_rate():
    jm = JobManager()
    gate = threading.Event()
    ready = threading.Event()

    def fn(job):
        job.stage("identify", "识别", total=100)
        time.sleep(0.2)
        job.progress(10)
        ready.set()
        gate.wait(5)

    job = jm.submit("batch", fn)
    assert ready.wait(5)
    eta = job.to_dict()["eta_s"]
    # 10 items in ~0.2 s -> ~1.8 s for the remaining 90
    assert eta is not None and 1 <= eta <= 5
    gate.set()
    wait_all(job)
    assert job.to_dict()["eta_s"] is None


def test_eta_none_without_total_or_progress():
    jm = JobManager()
    gate = threading.Event()

    def fn(job):
        job.stage("botclip", "Bot.CLIP 补查")
        gate.wait(5)

    job = jm.submit("batch", fn)
    time.sleep(0.1)
    assert job.to_dict()["eta_s"] is None
    gate.set()
    wait_all(job)


def test_progress_without_stage_creates_one():
    jm = JobManager()
    job = jm.submit("runtime_test", lambda job: job.progress(1, total=2, message="hi"), title="测试")
    wait_all(job)
    d = job.to_dict()
    assert d["stages"] == [{"key": "main", "label": "测试", "done": 1, "total": 2}]


def test_find_active_list_and_counts():
    jm = JobManager()
    gate = threading.Event()
    a = jm.submit("batch", lambda job: gate.wait(5), meta={"batch_id": "b1"})
    b = jm.submit("batch", lambda job: gate.wait(5), meta={"batch_id": "b2"})
    c = jm.submit("model_install", lambda job: gate.wait(5), lane="download", meta={"model_id": "bioclip-2"})
    time.sleep(0.05)
    assert jm.find_active("batch", batch_id="b2") is b
    assert jm.find_active("batch", batch_id="zz") is None
    assert jm.find_active(model_id="bioclip-2") is c
    assert jm.active_count() == 3
    assert [j.id for j in jm.list()] == [c.id, b.id, a.id]   # newest first
    gate.set()
    wait_all(a, b, c)
    assert jm.active_count() == 0
    assert jm.list(active_only=True) == []
    assert jm.find_active("batch", batch_id="b1") is None
    assert jm.get("j2") is b and jm.get("nope") is None


def test_list_is_limited_to_50():
    jm = JobManager()
    jobs = [jm.submit("batch", lambda job: None) for _ in range(60)]
    wait_all(*jobs)
    listed = jm.list()
    assert len(listed) == 50 and listed[0] is jobs[-1]


def test_cancel_all():
    jm = JobManager()

    def spin(job):
        while True:
            job.check()
            time.sleep(0.01)

    jobs = [jm.submit("batch", spin) for _ in range(3)] + [jm.submit("x", spin, lane="net")]
    time.sleep(0.1)
    jm.cancel_all()
    wait_all(*jobs)
    assert all(j.state == "cancelled" for j in jobs)


def test_unknown_lane_runs_serially():
    jm = JobManager()
    job = jm.submit("x", lambda job: {"ok": 1}, lane="weird")
    wait_all(job)
    assert job.result == {"ok": 1}


def test_custom_lanes():
    jm = JobManager({"compute": 2})
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def fn(job):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.1)
        with lock:
            state["now"] -= 1

    jobs = [jm.submit("batch", fn) for _ in range(4)]
    wait_all(*jobs)
    assert state["peak"] == 2


def test_warning_cap():
    jm = JobManager()

    def fn(job):
        for i in range(500):
            job.warn(f"w{i}")

    job = jm.submit("batch", fn)
    wait_all(job)
    assert len(job.warnings) == 200
