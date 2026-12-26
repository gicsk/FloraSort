"""florasort-cli command line (SPEC 5.6). Jobs run synchronously; progress goes to stderr, results to stdout.

    florasort-cli serve [--home DIR] [--port 0] [--headless] [--open]
    florasort-cli selftest [--json PATH]
    florasort-cli identify FOLDER [--checklist ID|FILE] [--project k-china|all|none] [--no-bioclip] [--layer ID]
                 [--baidu on|off] [--botclip off|fallback|uncertain|all] [--llm off|uncertain|all] [--refresh]
                 [--retry plantnet,baidu,botclip,llm]
    florasort-cli apply BATCH_ID [--apply|--undo]
    florasort-cli checklist import FILE [--name N]
    florasort-cli checklist inat (--lat LAT --lng LNG | --folder DIR) [--radius KM] [--min-count N] [--name N]
    florasort-cli library set ROOT... [--exclude NAME...] | scan | embed
    florasort-cli layer build NAME | import FILE | export ID DEST
    florasort-cli models list | install ID | activate ID | remove ID
    florasort-cli runtime status | install [--variant cpu|cu128] | use-python EXE | test
    florasort-cli import-legacy DIR
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import webbrowser
from pathlib import Path

from . import __version__, logs
from .errors import PbiError
from .paths import why_read_only

log = logging.getLogger(__name__)

COMMANDS = ("serve", "selftest", "identify", "apply", "checklist", "library", "layer", "models",
            "runtime", "import-legacy")

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_CANCELLED = 0, 1, 2, 130


# -- helpers ---------------------------------------------------------------------------------------
def _setup_streams() -> None:
    for s in (sys.stdout, sys.stderr):
        if s is not None and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _out(obj) -> None:
    if isinstance(obj, str):
        print(obj, flush=True)
    else:
        print(json.dumps(obj, ensure_ascii=False, indent=1, default=str), flush=True)


def _context(args, mode: str = "headless"):
    """Logging first (so component problems land in app.log, not on the console), then the context."""
    from .app import build_context
    from .paths import Paths
    from .secrets import SecretStore
    home, debug = getattr(args, "home", None), getattr(args, "debug", False)
    paths = Paths.resolve(home)
    secrets = SecretStore(paths.secrets_file)
    logs.setup(paths, secrets, debug=debug)
    ctx = build_context(home, mode=mode, paths=paths, secrets=secrets, debug=debug)
    if ctx.unavailable:
        log.warning("running without: %s", ", ".join(sorted(ctx.unavailable)))
    return ctx


def _close(ctx) -> None:
    from .app import shutdown
    shutdown(ctx)
    logs.shutdown()


def wait_job(ctx, job, poll: float = 0.5) -> int:
    """Print progress until the job finishes; Ctrl+C cancels it. Returns an exit code."""
    last = None
    try:
        while not job.wait(poll):
            d = job.to_dict()
            st = next((s for s in d["stages"] if s["key"] == d["stage"]), None)
            line = None
            if st:
                total = f"/{st['total']}" if st["total"] else ""
                eta = f"，约剩 {d['eta_s']} 秒" if d["eta_s"] else ""
                line = f"[{st['label']}] {st['done']}{total}{eta}  {d['message']}".rstrip()
            if line and line != last:
                _err(line)
                last = line
    except KeyboardInterrupt:
        _err("正在取消…")
        ctx.jobs.cancel(job.id)
        job.wait(60)
    d = job.to_dict()
    for line in d["summary"]:
        _err(line)
    for w in d["warnings"]:
        _err(f"警告：{w}")
    if d["state"] == "done":
        if d["result"] is not None:
            _out(d["result"])
        return EXIT_OK
    if d["state"] == "cancelled":
        _err("任务已取消")
        return EXIT_CANCELLED
    err = d.get("error") or {}
    _err(f"失败：{err.get('message', '未知错误')}（{err.get('code', 'INTERNAL')}）")
    return EXIT_ERROR


def _run_sync(ctx, kind: str, fn, *, lane="compute", title="", meta=None) -> int:
    return wait_job(ctx, ctx.jobs.submit(kind, fn, lane=lane, title=title, meta=meta))


# -- serve -----------------------------------------------------------------------------------------
def cmd_serve(args) -> int:
    from .app import start_server
    ctx = _context(args, mode="headless")
    try:
        start_server(ctx, port=args.port)
        info = {"url": ctx.base_url, "port": ctx.port, "token": ctx.token, "auth_url": ctx.auth_url,
                "pid": os.getpid(), "data_dir": str(ctx.paths.root)}
        print(json.dumps(info, ensure_ascii=True), flush=True)
        _err(f"FloraSort 服务已启动：{ctx.auth_url}")
        _err("按 Ctrl+C 停止" + ("" if args.headless else "（stdin 关闭时也会停止）"))
        if args.open:
            webbrowser.open(ctx.auth_url)
        if not args.headless and sys.stdin is not None:
            threading.Thread(target=_watch_stdin, args=(ctx,), name="pbi-stdin", daemon=True).start()
        while not ctx.stop_event.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        _close(ctx)
    return EXIT_OK


def _watch_stdin(ctx) -> None:
    stream = getattr(sys.stdin, "buffer", sys.stdin)
    try:
        while stream.read(4096):
            pass
    except (OSError, ValueError):
        pass
    log.info("stdin closed, stopping")
    ctx.stop_event.set()


# -- selftest --------------------------------------------------------------------------------------
def cmd_selftest(args) -> int:
    from . import selftest
    return selftest.run(args.json)


# -- identify / apply ------------------------------------------------------------------------------
def cmd_identify(args) -> int:
    from .pipeline import BatchOptions
    ctx = _context(args)
    try:
        folder = os.path.abspath(args.folder.strip('"'))
        if not os.path.isdir(folder):
            _err(f"文件夹不存在：{folder}")
            return EXIT_USAGE
        checklist = args.checklist
        if checklist and os.path.isfile(checklist):
            report = ctx.checklists.import_bytes(Path(checklist).read_bytes(), os.path.basename(checklist))
            checklist = report["id"]
            _err(f"已导入名录 {report.get('name', checklist)}（{report.get('species', '?')} 种）")
        given = {k: v for k, v in (("checklist_id", checklist), ("project", args.project), ("layer_id", args.layer),
                                   ("botclip_mode", args.botclip), ("llm_mode", args.llm)) if v is not None}
        if args.no_bioclip:
            given["use_bioclip"] = False
        if args.baidu:
            given["use_baidu"] = args.baidu == "on"
            if given["use_baidu"] and not (ctx.baidu and ctx.baidu.configured()):
                _err("警告：还没有设置百度的 API Key 和 Secret Key，本次不用百度")
        if args.refresh or any(given.get(k) not in (None, False, "none", "off") for k in ("project", "layer_id", "use_baidu", "botclip_mode", "llm_mode")):
            given["group_only"] = False         # what is named here is to be asked, also when the batch only groups
        old = ctx.batches.find_by_folder(folder)
        stored = (ctx.batches.summary(old).get("settings") or {}) if old else {}
        if not stored:      # a new batch: what is not on the command line is off, whatever the app's defaults
            given = {"checklist_id": None, "project": "k-china", "use_bioclip": True, "layer_id": None,
                     "use_baidu": False, "botclip_mode": "off", **given}
        opts = BatchOptions.from_dict({**given, "refresh": args.refresh, "retry": args.retry or ""},
                                      settings=stored, config=ctx.config)
        if why := why_read_only(folder):
            _err(f"警告：这个文件夹不能写入（{why}）。可以识别，但确认后照片移不进物种文件夹")
        batch_id, job = ctx.runner.start(folder, opts)
        _err(f"批次 {batch_id}")
        return wait_job(ctx, job)
    finally:
        _close(ctx)


def cmd_apply(args) -> int:
    from . import mover
    ctx = _context(args)
    try:
        bid = args.batch_id
        batch_dir = ctx.batches.dir(bid)
        groups = {str(g["id"]): g for g in ctx.batches.load_results(bid)["groups"]}
        decisions = ctx.batches.load_decisions(bid)
        pattern = ctx.config.get("filing.folder_pattern")
        if args.undo:
            done = sorted((gid for gid, d in decisions.items() if d.get("applied")), key=int)
            failed = 0
            for gid in done:
                try:
                    lost = mover.undo_group(batch_dir, gid).get("raw_lost")
                    _out(f"#{gid} 已移回" + (f"；RAW 不在物种文件夹里了，没有移回：{'、'.join(lost)}" if lost else ""))
                except PbiError as exc:         # the other groups are not kept waiting
                    failed += 1
                    _err(f"#{gid}：{exc.message}")
            _out(f"共移回 {len(done) - failed} 组")
            return EXIT_ERROR if failed else EXIT_OK
        todo = []
        for gid, d in sorted(decisions.items(), key=lambda kv: int(kv[0])):
            if d.get("applied") or not d.get("choice") or d["choice"] == "skip":
                continue
            try:
                steps = mover.plan(groups[gid], d, ctx.names, pattern)
            except (ValueError, KeyError, PbiError) as exc:
                _err(f"#{gid}：{exc}，跳过")
                continue
            todo.append(gid)
            for src, folder in steps:
                if os.path.normcase(os.path.normpath(folder)) == os.path.normcase(os.path.dirname(os.path.normpath(src))):
                    _out(f"#{gid}  {os.path.basename(src)}  已在物种文件夹里，不移动")
                else:
                    _out(f"#{gid}  {os.path.basename(src)}  ->  {folder}")
        _out(f"\n待移动 {len(todo)} 组")
        if not args.apply or not todo:
            if todo:
                _out("这只是预览；加 --apply 才会真正移动")
            return EXIT_OK
        for gid in todo:
            d = mover.apply_group(batch_dir, gid, resolver=ctx.names, pattern=pattern)
            stay = len(d.get("in_place") or [])
            raw = f"和 {len(d['raw'])} 个同名 RAW" if d.get("raw") else ""
            _out(f"#{gid}：已移动 {len(d.get('moved', []))} 张{raw}" + (f"，{stay} 张本来就在物种文件夹里" if stay else ""))
        return EXIT_OK
    finally:
        _close(ctx)


# -- checklist / library / layer -------------------------------------------------------------------
def _prefetch_checklist(ctx, cid: str) -> None:
    """GBIF for every name of a freshly imported checklist (progress on stderr; Ctrl+C skips it)."""
    store = ctx.checklists
    if not store.gbif_missing(cid):
        return
    stats: dict = {}

    def run(job):
        stats.update(store.prefetch(cid, job))

    code = _run_sync(ctx, "checklist_prefetch", run, lane="net", title="预取 GBIF 异名关系")
    if code == EXIT_OK:
        _err(f"GBIF：查了 {stats.get('queried', 0)} 个名字")
    else:
        _err("名录已导入；GBIF 没查完的名字会在开始识别时接着查")


def cmd_checklist(args) -> int:
    from .checklists import check_point, photo_center
    ctx = _context(args)
    try:
        store = ctx.checklists
        if args.action == "import":
            path = Path(args.file)
            report = store.import_bytes(path.read_bytes(), path.name, args.name)
            _out(report)
            _prefetch_checklist(ctx, report["id"])
            return EXIT_OK
        lat, lng, radius = args.lat, args.lng, args.radius
        if args.folder:
            c = photo_center(args.folder)
            lat, lng, radius = c["lat"], c["lng"], radius or c["radius_km"]
            _err(f"{c['with_gps']}/{c['read']} 张照片有 GPS；中心 {lat}, {lng}，九成照片在 {c['spread_km']} km 内")
        elif lat is None or lng is None:
            _err("请给出 --lat 和 --lng，或用 --folder 从照片读取")
            return EXIT_USAGE
        lat, lng, radius, min_count = check_point(lat, lng, radius or 20, args.min_count)
        inat = getattr(store.resolver, "inat", None) if store.resolver else None
        report: dict = {}

        def run(job):
            report.update(store.import_inat(inat, lat, lng, radius, name=args.name, job=job, min_count=min_count))
            return report

        code = _run_sync(ctx, "checklist_inat", run, lane="net", title="从 iNaturalist 生成名录")
        if code == EXIT_OK and report.get("id"):
            _prefetch_checklist(ctx, report["id"])
        return code
    finally:
        _close(ctx)


def cmd_library(args) -> int:
    ctx = _context(args)
    try:
        if args.action == "set":
            cur = ctx.library.config()
            exclude = args.exclude if args.exclude is not None else cur.get("exclude", ["未鉴定"])
            _out(ctx.library.set_config([os.path.abspath(r) for r in args.roots], exclude, args.archive_root))
            return EXIT_OK
        if args.action == "scan":
            return _run_sync(ctx, "library_scan", ctx.library.scan, title="扫描参考图库")

        # the same work as the GUI: skips photos that are gone or only in the cloud (OneDrive)
        return _run_sync(ctx, "library_embed", lambda job: ctx.library.embed(ctx.engine, job),
                         title="计算参考图库特征")
    finally:
        _close(ctx)


def cmd_layer(args) -> int:
    ctx = _context(args)
    try:
        if args.action == "build":
            from .pipeline import build_layer
            return _run_sync(ctx, "layer_build", lambda job: build_layer(
                ctx, ctx.engine, args.name, job, alpha=args.alpha, threshold=args.threshold, weight=args.weight),
                title=f"生成学习层 {args.name}")
        if args.action == "import":
            path = Path(args.file)
            _out(ctx.layers.import_bytes(path.read_bytes(), path.name))
            return EXIT_OK
        _out({"path": ctx.layers.export_to(args.id, args.dest)})
        return EXIT_OK
    finally:
        _close(ctx)


# -- models / runtime / legacy ---------------------------------------------------------------------
def cmd_models(args) -> int:
    ctx = _context(args)
    try:
        if args.action == "list":
            _out(ctx.models.list())
            return EXIT_OK
        if args.action == "install":
            return _run_sync(ctx, "model_install", lambda job: ctx.models.install(args.id, job, keep_raw=args.keep_raw),
                             lane="download", title=f"安装模型 {args.id}", meta={"model_id": args.id})
        if args.action == "activate":
            ctx.models.activate(args.id)
        else:
            ctx.models.remove(args.id)
        _out({"ok": True})
        return EXIT_OK
    finally:
        _close(ctx)


def cmd_runtime(args) -> int:
    ctx = _context(args)
    try:
        if args.action == "status":
            _out(ctx.runtime.status())
            return EXIT_OK
        if args.action == "install":
            return _run_sync(ctx, "runtime_install", lambda job: ctx.runtime.install(args.variant, job),
                             lane="download", title="安装 BioCLIP 运行环境")
        if args.action == "use-python":
            _out(ctx.runtime.use_python(args.exe))
            return EXIT_OK

        # the same test as the GUI: works without a model too (then only the worker hello)
        return _run_sync(ctx, "runtime_test", lambda job: ctx.engine.runtime_test(job), title="测试 BioCLIP")
    finally:
        _close(ctx)


def cmd_import_legacy(args) -> int:
    from .legacy import import_legacy
    ctx = _context(args)
    try:
        return _run_sync(ctx, "legacy_import", lambda job: import_legacy(args.dir, ctx, job), title="迁移旧数据")
    finally:
        _close(ctx)


# -- parser ----------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", help="数据目录（默认 %%LOCALAPPDATA%%\\FloraSort；有改名前的 %%LOCALAPPDATA%%\\PlantBatchID 时继续用它；也可用环境变量 PBI_HOME）")
    common.add_argument("--debug", action="store_true", help="输出调试日志")

    ap = argparse.ArgumentParser(prog="florasort-cli", description="FloraSort 命令行：批量植物鉴定")
    ap.add_argument("--version", action="version", version=f"FloraSort {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("serve", parents=[common], help="只启动本地服务（不开窗口）")
    p.add_argument("--port", type=int, default=0, help="端口，0 表示随机")
    p.add_argument("--headless", action="store_true", help="不监听 stdin：只能用 Ctrl+C 或 POST /api/quit 停止")
    p.add_argument("--open", action="store_true", help="同时用默认浏览器打开界面")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("selftest", help="自检（打包后验收用）")
    p.add_argument("--json", help="把结果写入这个 JSON 文件")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("identify", parents=[common], help="识别一个照片文件夹（新建或继续批次）",
                       description="识别一个照片文件夹。已有批次时，没写的选项沿用这个批次自己的设置。")
    p.add_argument("folder")
    p.add_argument("--checklist", help="名录 ID，或要导入的名录文件")
    p.add_argument("--project", help="Pl@ntNet 范围：k-china（默认）/ all / none")
    p.add_argument("--no-bioclip", action="store_true")
    p.add_argument("--layer", help="学习层 ID")
    p.add_argument("--baidu", choices=("on", "off"), help="百度植物识别（新批次默认 off；要先在设置里填好两个 key）")
    p.add_argument("--botclip", choices=("off", "fallback", "uncertain", "all"),
                   help="fallback：只查 Pl@ntNet 和百度都没有结果的中、低置信组；uncertain：中、低置信组；all：全部组")
    p.add_argument("--llm", choices=("off", "uncertain", "all"),
                   help="LLM 复核（实验性，默认用设置里的档位）：uncertain 只复核中、低置信组")
    p.add_argument("--refresh", action="store_true", help="重新识别所有未移动的组")
    p.add_argument("--retry", help="补跑待补的来源，如 plantnet,baidu,botclip,llm")
    p.set_defaults(func=cmd_identify)

    p = sub.add_parser("apply", parents=[common], help="按审核结果移动照片（默认只显示计划）")
    p.add_argument("batch_id")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true", help="真正移动")
    g.add_argument("--undo", action="store_true", help="把已移动的组全部移回")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("checklist", help="名录")
    s = p.add_subparsers(dest="action", required=True)
    q = s.add_parser("import", parents=[common], help="导入 txt/csv/xlsx 名录")
    q.add_argument("file")
    q.add_argument("--name")
    q = s.add_parser("inat", parents=[common], help="按坐标从 iNaturalist 观察记录生成名录（需要联网）")
    q.add_argument("--lat", type=float, help="纬度（南纬为负）")
    q.add_argument("--lng", type=float, help="经度（西经为负）")
    q.add_argument("--folder", help="改为从这个文件夹里照片的 GPS 取中心")
    q.add_argument("--radius", type=float, help="半径 km（默认 20；用 --folder 时按照片分布估算）")
    q.add_argument("--min-count", type=int, default=1, help="至少被观察到几次（默认 1）")
    q.add_argument("--name")
    p.set_defaults(func=cmd_checklist)

    p = sub.add_parser("library", help="参考图库")
    s = p.add_subparsers(dest="action", required=True)
    q = s.add_parser("set", parents=[common], help="设置根目录")
    q.add_argument("roots", nargs="+")
    q.add_argument("--exclude", nargs="*", help="要排除的文件夹名（默认保持现有设置）")
    q.add_argument("--archive-root", help="归档根目录（默认第一个根目录）")
    s.add_parser("scan", parents=[common], help="扫描")
    s.add_parser("embed", parents=[common], help="用当前模型计算特征")
    p.set_defaults(func=cmd_library)

    p = sub.add_parser("layer", help="学习层")
    s = p.add_subparsers(dest="action", required=True)
    q = s.add_parser("build", parents=[common], help="从参考图库生成")
    q.add_argument("name")
    q.add_argument("--alpha", type=float, default=1.0)
    q.add_argument("--threshold", type=float, default=0.98)
    q.add_argument("--weight", type=float, default=1.5)       # fusion.LEARN_WEIGHT (not imported: numpy)
    q = s.add_parser("import", parents=[common], help="导入 .pbilayer.npz")
    q.add_argument("file")
    q = s.add_parser("export", parents=[common], help="导出到文件夹")
    q.add_argument("id")
    q.add_argument("dest")
    p.set_defaults(func=cmd_layer)

    p = sub.add_parser("models", help="本地 BioCLIP 模型")
    s = p.add_subparsers(dest="action", required=True)
    s.add_parser("list", parents=[common])
    q = s.add_parser("install", parents=[common])
    q.add_argument("id")
    q.add_argument("--keep-raw", action="store_true", help="保留原始 ToL 文件")
    for name in ("activate", "remove"):
        q = s.add_parser(name, parents=[common])
        q.add_argument("id")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("runtime", help="BioCLIP 运行环境")
    s = p.add_subparsers(dest="action", required=True)
    s.add_parser("status", parents=[common])
    q = s.add_parser("install", parents=[common])
    q.add_argument("--variant", choices=("auto", "cpu", "cu128"), default="auto")
    q = s.add_parser("use-python", parents=[common])
    q.add_argument("exe")
    s.add_parser("test", parents=[common])
    p.set_defaults(func=cmd_runtime)

    p = sub.add_parser("import-legacy", parents=[common], help="迁移旧 plant-id 的数据")
    p.add_argument("dir")
    p.set_defaults(func=cmd_import_legacy)
    return ap


def main(argv: list[str]) -> int:
    _setup_streams()
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return EXIT_USAGE if argv else EXIT_OK
    try:
        return int(args.func(args) or 0)
    except ImportError as exc:
        _err(f"这个命令所需的模块暂不可用：{exc}")
        return EXIT_USAGE
    except PbiError as exc:
        _err(f"失败：{exc.message}（{exc.code}）" + (f"\n{exc.detail}" if exc.detail and getattr(args, "debug", False) else ""))
        return EXIT_USAGE if exc.status == 503 else EXIT_ERROR
    except KeyboardInterrupt:
        return EXIT_CANCELLED


def console_main() -> None:
    sys.exit(main(sys.argv[1:]))
