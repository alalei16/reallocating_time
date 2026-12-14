import os, sys

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import argparse, hashlib, json, time, platform, traceback, multiprocessing
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

HERE = Path(__file__).resolve().parent


def run_one(index, folder, workers, resume):
    import settings as c, output as out
    import numpy as np, scipy, matplotlib
    from checks import preflight, validate

    import Fig1 as mechanism
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out.OUT = folder
    start = time.monotonic()
    cfg = dict(
        version=c.VERSION,
        experiment=index,
        figure=index+1, script=f"Fig{index+1}.py",
        base=asdict(c.BASE[index]) if index else mechanism.DESIGN,
        mode=os.environ["SIS_MODE"],
        python=sys.version,
        os=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        options={k: v for k, v in vars(c).items() if k.isupper() and k != "BASE"},
        source={p.name: out.digest(p) for p in sorted(HERE.glob("*.py"))},
    )
    cfg = json.loads(json.dumps(cfg, allow_nan=False))
    ident = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cfg["hash"] = ident
    config = folder / "config.json"
    status = folder / "status.json"
    if config.exists():
        if not resume or json.loads(config.read_text(encoding="utf8")) != json.loads(
            json.dumps(cfg)
        ):
            raise ValueError(
                "Configuration, code or environment mismatch. Start a new run."
            )
        if status.exists():
            prev = json.loads(status.read_text(encoding="utf8"))
            if (
                prev["state"] == "PASS"
                and prev["hash"] == ident
                and prev.get("files")
                and all(
                    (folder / k).is_file() and out.digest(folder / k) == v
                    for k, v in prev["files"].items()
                )
            ):
                out.log("Resume: configuration and file hashes match, skipping")
                return
    else:
        if any(f.name != "summary.json" for f in folder.iterdir()):
            raise ValueError("Missing configuration in nonempty directory")
        out.write_json(config, cfg)
        (folder / "parameters.txt").write_text(
            "\n".join(f"{k} = {v}" for k, v in cfg.items()), encoding="utf8"
        )
    state = dict(
        state="UNDETERMINED",
        hash=ident,
        run_id=folder.name,
        success=0,
        failed=0,
        undetermined=1,
    )
    out.write_json(status, state)
    try:
        out.log(
            f"Fig{index+1} mode={cfg['mode']} workers={workers} tasks=1 ETA=pending "
            + str(
                {
                    k: cfg[k]
                    for k in ("version", "python", "numpy", "scipy", "matplotlib")
                }
            )
        )
        state["font"] = out.configure() if index else mechanism.FONT
        if index:
            state["precision_error"] = preflight(index)
        np.seterr(invalid="raise", over="raise", divide="raise", under="ignore")
        if index == 0:
            from dataclasses import replace
            from model import shares, g
            if mechanism.FIGURE_NAME != f"Fig{c.FIGURE_IDS[0][0]}":
                raise ValueError("Inconsistent schematic number")
            count = 0
            for share in c.SHARES:
                for q in (0., 0.75, 1.):
                    par = replace(c.BASE[1], a0=share, q=q)
                    for i in (0., par.ic, .6, 1.):
                        d = (share-par.amin)*i**par.h/(par.ic**par.h+i**par.h)
                        x,y = shares(i,par)
                        b1,b2 = par.k1*par.b1,par.k2*par.b2
                        expected = [share-d,1-share+q*d,1.,(1-i)*(b1*x+b2*y)]
                        actual = [x,y,x+y+(1-q)*d,g(i,par)]
                        if not np.allclose(actual,expected,rtol=0,atol=1e-12):
                            raise ArithmeticError("Fig1 and model.py disagree")
                        count += 1
            state["checks"] = mechanism.render(folder, state["font"], c.DPI, c.TRANSPARENT)
            state["checks"]["budget_and_rate_cases"] = count
        elif index in (5, 6):
            from networks import run

            run(index)
        else:
            if index == 7:
                from matched import compare_mean_field
                compare_mean_field()
            elif index in (10, 12):
                import pairs
                (pairs.e07 if index == 12 else pairs.e10)()
            else:
                import scalar
                getattr(scalar, f"e{index:02}")()
        if index:
            state["checks"] = validate(index, folder)
        for num in c.FIGURE_IDS[index]:
            for ext in ("png", "pdf", "eps"):
                if (folder/f"Fig{num}.{ext}").stat().st_size < 1000:
                    raise OSError(f"Fig{num}.{ext} incomplete")
        files = {
            p.name: out.digest(p)
            for p in folder.iterdir() if p.name.startswith(("E","Fig"))
            if p.is_file() and p.suffix != ".part"
        }
        state.update(state="PASS", success=1, undetermined=0, files=files)
        (folder / "events.npz").unlink(missing_ok=True)
    except Exception:
        state.update(
            state="FAIL", failed=1, undetermined=0, error=traceback.format_exc()
        )
        out.log(state["error"])
        raise
    finally:
        out.plt.close("all")
        state["elapsed_s"] = time.monotonic() - start
        out.write_json(status, state)
        out.log(
            f"{state['state']} elapsed={state['elapsed_s']:.2f}s ETA=0s checks={state.get('checks')}"
        )


def update_figures(tasks, target, report, cfg):
    import output as out
    from Fig1 import publish

    pending = {}
    for idx, folder in tasks.items():
        status = json.loads((folder/"status.json").read_text(encoding="utf8"))
        if status["state"] != "PASS":
            raise RuntimeError("Incomplete experiment")
        for number in cfg.FIGURE_IDS[idx]:
            for ext in ("pdf","eps","png"):
                name = f"Fig{number}.{ext}"
                path = folder / name
                if out.digest(path) != status["files"][name]:
                    raise ValueError(f"File mismatch: {path}")
                pending[name] = path
    publish(pending, target, report)
    print(f"Verified full images: {len(pending)} -> {target}", flush=True)


def main(only=None):
    if not __debug__:
        raise RuntimeError("Run without -O, validation requires assertions")
    parser = argparse.ArgumentParser(description='批量或单图复算 / Run independent figure experiments with audited checkpoints.')
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--out", type=Path, default=HERE / "result")
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--fig-dir", type=Path, default=HERE.parent / "Fig",
                        help="Full-mode LaTeX image directory")
    parser.add_argument("--no-sync", action="store_true", help="Keep images in run folders only")
    args = parser.parse_args()
    os.environ["SIS_MODE"] = args.mode
    import settings as c

    ids = [only] if only is not None else [11, 6, 5, 10, 1, 2, 3, 4, 7, 8, 9, 12, 0]
    count = (
        args.workers
        if args.workers is not None
        else (c.MAX_WORKERS if c.ENABLE_PARALLEL else 1)
    )
    if count < 1:
        parser.error("workers must be positive")
    workers = min(count, len(ids), os.cpu_count() or 1)
    stamp = args.resume or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    datetime.strptime(stamp, "%Y%m%d_%H%M%S_%f")
    root = args.out.resolve()
    def script_name(index):
        return f"Fig{c.FIGURE_IDS[index][0]}"
    tasks = {i: root / script_name(i) / stamp for i in ids}
    if args.resume and not any(p.exists() for p in tasks.values()):
        parser.error("run_id not found")
    import output as out

    if args.resume:
        for i, folder in tasks.items():
            config = folder / "config.json"
            if config.exists():
                previous = json.loads(config.read_text(encoding="utf8"))
                recorded = previous.pop("hash")
                signature = hashlib.sha256(
                    json.dumps(previous, sort_keys=True).encode()
                ).hexdigest()
                if (
                    signature != recorded
                    or previous["experiment"] != i
                    or previous["mode"] != args.mode
                    or previous["source"]
                    != {p.name: out.digest(p) for p in sorted(HERE.glob("*.py"))}
                ):
                    parser.error(
                        "Resume rejected: changed code, mode or configuration hash."
                    )
    report = root / (script_name(only) if only is not None else "run_all") / stamp
    report.mkdir(parents=True, exist_ok=bool(args.resume))
    summary = report / "summary.json"
    batch = dict(
        run_id=stamp,
        mode=args.mode,
        state="UNDETERMINED",
        tasks={script_name(i): "UNDETERMINED" for i in ids},
        workers=workers,
    )
    out.write_json(summary, batch)
    print(
        f"run_id={stamp} mode={args.mode} tasks={len(ids)} workers={workers} root={root}",
        flush=True,
    )
    failures = []
    done = 0
    start = time.monotonic()

    def finish(i, job):
        nonlocal done
        try:
            job()
        except Exception:
            failures.append(i)
            traceback.print_exc()
        batch["tasks"][script_name(i)] = "FAIL" if i in failures else "PASS"
        done += 1
        elapsed = time.monotonic() - start
        msg = f"Fig{i+1} {done}/{len(ids)} success={done-len(failures)} failed={len(failures)} pending={len(ids)-done} elapsed={elapsed:.1f}s ETA~{elapsed*(len(ids)-done)/done:.1f}s"
        batch.update(
            success=done - len(failures),
            failed=len(failures),
            undetermined=len(ids) - done,
            elapsed_s=elapsed,
        )
        out.write_json(summary, batch)
        print(msg, flush=True)
        if (tasks[i] / "log.txt").exists() and i not in failures:
            with (tasks[i] / "log.txt").open("a", encoding="utf8") as f:
                print(msg, file=f)

    if workers == 1:
        for i, path in tasks.items():
            finish(i, lambda: run_one(i, path, workers, bool(args.resume)))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = {
                pool.submit(run_one, i, p, workers, bool(args.resume)): i
                for i, p in tasks.items()
            }
            for job in as_completed(jobs):
                finish(jobs[job], job.result)
    if failures:
        batch["state"] = "FAIL"
        out.write_json(summary, batch)
        raise SystemExit(f"Failed: {failures}")
    if only is None and not c.SMOKE:
        from verify import verify

        try:
            report_data = verify(tasks)
            out.write_json(report / "verification.json", report_data)
        except Exception:
            batch.update(state="FAIL", regression_error=traceback.format_exc())
            out.write_json(summary, batch)
            raise
        print("Full regression PASS", flush=True)
    if not c.SMOKE and not args.no_sync:
        try:
            update_figures(tasks, args.fig_dir.resolve(), report, c)
            batch["synced_to"] = str(args.fig_dir.resolve())
        except Exception:
            batch.update(state="FAIL", figure_error=traceback.format_exc())
            out.write_json(summary,batch)
            raise
    batch.update(state="PASS", elapsed_s=time.monotonic() - start)
    out.write_json(summary, batch)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
