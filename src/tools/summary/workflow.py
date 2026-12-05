"""Build, measure, profile and summarize V0–V7 for the Colab notebook."""

from pathlib import Path
from datetime import datetime, timezone
from statistics import geometric_mean
import csv
import hashlib
import io
import json
import re
import shlex
import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from PIL import Image


SCENES = ("location1", "location2", "location3", "challenge")

RESOLUTIONS = (("720p", "small_720p", (1280, 720)),
               ("1080p", "medium_1080p", (1920, 1080)),
               ("4k", "large_4k", (3840, 2160)))

VERSIONS = range(8)

STAGES = [f"S{i}" for i in range(1, 7)]

CPU_SOURCES = [
    "src/integration/v0_pipeline.cpp",
    "src/stage_implementations/v0_stage12.cpp",
    "src/stage_implementations/v0_stage34.cpp",
    "src/stage_implementations/v0_stage5.cpp",
    "src/stage_implementations/v0_stage6.cpp",
    "src/libraries/stb_impl.cpp",
]

CUDA_SOURCES = [
    "src/stage_implementations/v1_stage12.cu",
    "src/stage_implementations/v1_stage34.cu",
    "src/stage_implementations/v1_stage5.cu",
    "src/stage_implementations/v1_stage6.cu",
    "src/stage_implementations/v2_stage4.cu",
    "src/stage_implementations/v3_stage6.cu",
    "src/stage_implementations/v4_stage6.cu",
    "src/stage_implementations/v5_stage4.cu",
    "src/stage_implementations/v5_stage6.cu",
    "src/stage_implementations/v6_stage6.cu",
    "src/stage_implementations/v7_stage5.cu",
    "src/cuda/cuda_pipeline.cu",
    *[f"src/cuda/v{v}_pipeline.cu" for v in range(2, 8)],
]

FLAGS = ["-O2", "-std=c++17", "--fmad=false", "-DPANORAMA_WITH_CUDA",
         *[f"-DPANORAMA_WITH_V{v}" for v in range(2, 8)], "-I."]

TIMING_KEYS = ("gray", "blur", "harris", "nms_topk", "describe", "match", "ransac",
               "warp_blend", "h2d", "d2h", "kernel_total", "end_to_end")

METRICS = [*STAGES, "copy", "kernel_total", "end_to_end"]

REPORTS = {
    "kernel": ("cuda_gpu_kern_sum", "Name"),
    "copy": ("cuda_gpu_mem_time_sum", "Operation"),
    "api": ("cuda_api_sum", "Name"),
}

PROF_RUNS = 5

TRANSITIONS = {
    1: {
        "name": "CUDA cơ bản cho S1–S6", "metric": "compute",
        "before": (), "after": (),
        "idea": "Ánh xạ S1–S6 lên CUDA, giữ tham số và đầu ra của CPU. So từng stage vì bản này chuyển toàn pipeline.",
    },
    2: {
        "name": "S4 descriptor tiling", "metric": "S4",
        "before": ("nearest",), "after": ("nearest_tiled_kernel",),
        "idea": "Nạp tile descriptor B vào shared memory cho nhiều query dùng chung khi tính Hamming.",
    },
    3: {
        "name": "S6 nén stack crop", "metric": "S6",
        "before": ("find_crop_rows_kernel",), "after": ("find_crop_rows_compressed_stack_kernel",),
        "idea": "Nén cột và chiều cao của mỗi phần tử stack khi quét histogram để tìm crop. Warp/blend theo V2.",
    },
    4: {
        "name": "S6 tối ưu warp/blend", "metric": "S6",
        "before": ("warp_blend_kernel",), "after": ("warp_blend_v4_kernel",),
        "idea": "Đọc ảnh B theo uchar4 với __ldg, dùng FP32 cho bilinear/feather và block 32×8.",
    },
    5: {
        "name": "GPU data residency", "metric": "copy",
        "before": (), "after": (),
        "idea": "Giữ ảnh và các buffer trung gian trên GPU. Đo thời gian và số byte H2D/D2H.",
    },
    6: {
        "name": "S6 bỏ chiếu ngược theo tile", "metric": "S6",
        "before": ("warp_blend_v5_kernel",), "after": ("classify_warp_tiles_kernel", "warp_blend_v6_kernel"),
        "idea": "Phân loại tile 32×8 trên GPU. Bỏ chiếu ngược ở tile chắc chắn nằm ngoài vùng lấy mẫu ảnh B.",
    },
    7: {
        "name": "S5 chấm RANSAC theo warp", "metric": "S5",
        "before": ("score_hypotheses_kernel", "refine_best_kernel"),
        "after": ("estimate_hypotheses_v7_kernel", "score_hypotheses_warp_v7_kernel", "refine_best_warp_v7_kernel"),
        "idea": "Dùng một warp mỗi hypothesis để chấm inlier, song song phần chọn/đếm inlier khi refine. Giữ dãy mẫu và thứ tự cộng lỗi.",
    },
}

LABELS = {0: "CPU tuần tự", **{v: config["name"] for v, config in TRANSITIONS.items()}}

SOURCES = {
    0: "src/integration/v0_pipeline.cpp", 1: "src/cuda/cuda_pipeline.cu",
    2: "src/stage_implementations/v2_stage4.cu", 3: "src/stage_implementations/v3_stage6.cu",
    4: "src/stage_implementations/v4_stage6.cu", 5: "src/cuda/v5_pipeline.cu",
    6: "src/stage_implementations/v6_stage6.cu", 7: "src/stage_implementations/v7_stage5.cu",
}


def run(args, *, cwd=None, log=None, check=True):
    args = list(map(str, args))
    process = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace")
    if log is not None:
        Path(log).write_text(f"$ {shlex.join(args)}\n{process.stdout}", encoding="utf-8")
    if check and process.returncode:
        raise RuntimeError(f"{shlex.join(args)}\n{process.stdout[-4000:]}")
    return process

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

def pack_sample(t):
    return {
        **{k: float(t[k]) for k in TIMING_KEYS},
        "S1": t["gray"] + t["blur"], "S2": t["harris"] + t["nms_topk"],
        "S3": t["describe"], "S4": t["match"], "S5": t["ransac"], "S6": t["warp_blend"],
        "copy": t["h2d"] + t["d2h"],
    }

def parse_nsys(text, label):
    header, rows = None, []
    for raw in csv.reader(io.StringIO(text)):
        values = [x.strip().lstrip("\ufeff") for x in raw]
        if "Total Time (ns)" in values and label in values:
            header = values
            continue
        if header is None or len(values) != len(header):
            continue
        row = dict(zip(header, values))
        try:
            time_ms = float(row["Total Time (ns)"].replace(",", "")) / 1e6
        except ValueError:
            continue
        if not np.isfinite(time_ms) or time_ms < 0:
            continue
        count = row.get("Instances", row.get("Num Calls", row.get("Count", "")))
        rows.append({"name": row[label], "calls": count, "total_ms": time_ms})
    result = pd.DataFrame(rows, columns=["name", "calls", "total_ms"])
    if not result.empty:
        total = result.total_ms.sum()
        result["share_pct"] = 100 * result.total_ms / total if total else np.nan
        result["ms_per_pipeline"] = result.total_ms / (PROF_RUNS + 1)
        result = result.sort_values("total_ms", ascending=False)
    return result

def valid_ratios(values):
    array = pd.Series(values, dtype=float)
    return array[np.isfinite(array) & (array > 0)]

def gm(values):
    values = valid_ratios(values)
    return geometric_mean(values) if len(values) else np.nan

def speedup(before, after):
    return before.div(after.where(after > 0)).where(before > 0)


class SummaryWorkflow:
    """One benchmark session on a single checkout and GPU."""

    def __init__(self, repo=None, *, runs=5,
                 profile_cases=("location1_720p", "location1_4k"),
                 cpu_profile_case="location1_720p"):
        self.repo = Path(repo or Path(__file__).resolve().parents[3]).expanduser().resolve()
        self.runs = runs
        self.profile_cases = tuple(profile_cases)
        self.cpu_profile_case = cpu_profile_case
        if runs < 5:
            raise ValueError("Cần ít nhất năm lượt đo.")
        required = ("src/core_headers/versions.h", "src/cuda/v7_pipeline.cu",
                    "src/stage_implementations/v6_stage6.cu", "src/tools/summary/benchmark_all.cpp")
        missing = [name for name in required if not (self.repo / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Checkout thiếu source V0–V7: {missing}")
        if "v6::warp_blend" not in (self.repo / "src/cuda/v7_pipeline.cu").read_text(encoding="utf-8"):
            raise ValueError("Checkout này chưa nối V7 với V6.")

        self.cases = {}
        for scene in SCENES:
            for resolution, folder, expected in RESOLUTIONS:
                base = self.repo / "dataset" / scene / folder
                left, right = base / "1.jpg", base / "2.jpg"
                for path in (left, right):
                    with Image.open(path) as image:
                        if image.size != expected:
                            raise ValueError((str(path), image.size, expected))
                self.cases[f"{scene}_{resolution}"] = {
                    "scene": scene, "resolution": resolution, "left": left, "right": right,
                }
        if not set(self.profile_cases + (self.cpu_profile_case,)) <= set(self.cases):
            raise ValueError("PROFILE_CASES chứa tên ca ngoài dataset.")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.out = self.repo / "out" / f"v0_v7_summary_{stamp}"
        self.build_dir = self.out / "build"
        self.build_dir.mkdir(parents=True)
        self.cli = self.build_dir / "stitch_all"
        self.runner = self.build_dir / "benchmark_all"
        self.profile_dir = self.out / "profiling"
        self.profiles = {}
        self.gpu = run(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"]).stdout.strip()
        self.metadata = {
            "gpu": self.gpu, "cpu": run(["lscpu"], check=False).stdout,
            "nvcc": run(["nvcc", "--version"]).stdout,
            "compiler": run(["g++", "--version"]).stdout,
            "commit": run(["git", "rev-parse", "HEAD"], cwd=self.repo, check=False).stdout.strip(),
            "worktree": run(["git", "status", "--short"], cwd=self.repo, check=False).stdout,
            "runs": self.runs, "warmup": 1, "profile_cases": list(self.profile_cases),
        }
        print(self.gpu)
        print("Commit", self.metadata["commit"] or "không có Git", "|", len(self.cases), "ca |", self.out)

    def build(self):
        runner_cpp = self.repo / "src/tools/summary/benchmark_all.cpp"
        build_log = self.build_dir / "build.log"
        toolchain = ["nvcc", *FLAGS]
        objects = []
        commands = []
        for index, source in enumerate(CPU_SOURCES + CUDA_SOURCES):
            obj = self.build_dir / f"{index:02d}_{Path(source).stem}.o"
            objects.append(obj)
            commands.append([*toolchain, "-c", source, "-o", obj])
        commands.extend([
            [*toolchain, "src/integration/main.cpp", *objects, "-o", self.cli],
            [*toolchain, runner_cpp, *objects, "-o", self.runner],
        ])
        with build_log.open("w", encoding="utf-8") as log:
            for cmd in commands:
                p = run(cmd, cwd=self.repo, check=False)
                log.write(f"$ {shlex.join(list(map(str, cmd)))}\n{p.stdout}\n")
                if p.returncode:
                    raise RuntimeError(f"Build lỗi. Xem {build_log}\n{p.stdout[-4000:]}")
        registered = list(map(int, run([self.cli, "--list-versions"]).stdout.split()))
        parameters = json.loads(run([self.cli, "--dump-params"]).stdout)
        assert registered == parameters["available_versions"] == list(VERSIONS)
        self.metadata.update(flags=FLAGS, parameters=parameters, binary_sha256=hashlib.sha256(self.runner.read_bytes()).hexdigest())
        save_json(self.out / "environment.json", self.metadata)
        print("CLI", registered)
        print("Build log", build_log)

    def benchmark(self):
        status_rows, means, samples = [], [], []
        benchmark_dir = self.out / "benchmark"
        benchmark_dir.mkdir(exist_ok=True)

        for index, (case, info) in enumerate(self.cases.items()):
            folder = benchmark_dir / case
            folder.mkdir(exist_ok=True)
            process = run([self.runner, "--all", info["left"], info["right"], folder, self.runs, index],
                          log=folder / "benchmark.log", check=False)
            ver_file = folder / "verification.json"
            try:
                verification = {v["version"]: v for v in read_json(ver_file)} if ver_file.exists() else {}
            except (OSError, ValueError, KeyError, TypeError):
                verification = {}
            for version in VERSIONS:
                labels = {"case": case, "scene": info["scene"], "resolution": info["resolution"],
                          "version": version}
                report_file = folder / f"v{version}.json"
                try:
                    report = read_json(report_file) if report_file.exists() else {}
                except (OSError, ValueError) as e:
                    report = {"error": f"Không đọc được {report_file.name}: {e}"}
                result = verification.get(version, {})
                verification_error = result.get("error", "")
                timing_status = "failed"
                timing_error = report.get("error", "")
                if report.get("status") == "ok" and process.returncode == 0:
                    try:
                        assert report["version"] == version and report["runs"] == self.runs and report["warmup_runs"] == 1
                        assert report["measurement_mode"] == ("same_process_interleaved" if version else "single_version")
                        raw = [pack_sample(x) for x in report["samples_ms"]]
                        positions = report["sample_positions"]
                        expected_positions = (
                            list(range(self.runs)) if version == 0 else
                            [round * 7 + (version - 1 - (index % 7) - round) % 7 for round in range(self.runs)]
                        )
                        assert len(raw) == self.runs and positions == expected_positions
                        raw_frame = pd.DataFrame(raw)
                        assert (np.isfinite(raw_frame.to_numpy()) & (raw_frame.to_numpy() >= 0)).all()
                        assert (raw_frame["end_to_end"] > 0).all()
                        avg = pack_sample(report["timings_ms"])
                        for k in avg:
                            assert np.isclose(raw_frame[k].mean(), avg[k], rtol=1e-6, atol=1e-8), k
                        if version:
                            assert np.isclose(sum(avg[k] for k in STAGES), avg["kernel_total"], rtol=1e-5)
                        means.append({**labels, **avg, "h2d_bytes": report["transfer_bytes"]["h2d"],
                                      "d2h_bytes": report["transfer_bytes"]["d2h"],
                                      "panorama": report["panorama"]["path"],
                                      **{f"{k}_min": float(raw_frame[k].min()) for k in METRICS}})
                        for position, item in zip(positions, raw):
                            samples.append({**labels, "position": position, **item})
                        timing_status = "ok"
                    except (AssertionError, KeyError, ValueError, TypeError) as e:
                        timing_error = f"Report không hợp lệ: {e}"
                elif process.returncode:
                    timing_error = timing_error or f"process exit {process.returncode}; xem benchmark.log"
                else:
                    timing_error = timing_error or "Thiếu báo cáo timing"
                cpu, prev = result.get("vs_v0") or {}, result.get("vs_previous") or {}
                status_rows.append({**labels, "timing_status": timing_status,
                                    "correctness": result.get("status", "verification_missing"),
                                    "adjacent_pass": prev.get("pass", None),
                                    "v0_features_pass": cpu.get("features", None),
                                    "v0_inliers_pass": cpu.get("inliers", None),
                                    "v0_shape_pass": cpu.get("shape", None),
                                    "v0_projection_px": cpu.get("projection_px", None),
                                    "v0_rgb_max": cpu.get("rgb_max", None), "v0_rgb_mae": cpu.get("rgb_mae", None),
                                    "error": timing_error or verification_error,
                                    "log": str(folder / "benchmark.log")})
            case_status = status_rows[-8:]
            print(case, "| timing", sum(r["timing_status"] == "ok" for r in case_status),
                  "/8 | ảnh GPU so V0 đạt", sum(r["correctness"] == "pass" for r in case_status), "/7")

        status = pd.DataFrame(status_rows)
        timing_columns = ["case", "scene", "resolution", "version", *TIMING_KEYS, *STAGES, "copy",
                          "h2d_bytes", "d2h_bytes", "panorama", *[f"{k}_min" for k in METRICS]]
        timing = pd.DataFrame(means, columns=timing_columns)
        measurements = status.merge(timing, on=["case", "scene", "resolution", "version"],
                                    how="left", validate="one_to_one")
        measurements["eligible"] = measurements.timing_status.eq("ok") & measurements.correctness.isin(["pass", "baseline"])
        measurements["compute"] = measurements[STAGES].sum(axis=1, min_count=len(STAGES))
        measurements["residual"] = measurements["end_to_end"] - measurements["compute"] - measurements["copy"]
        measurements["transfer_bytes"] = measurements["h2d_bytes"] + measurements["d2h_bytes"]
        measurements.to_csv(self.out / "case_version_metrics.csv", index=False)
        pd.DataFrame(samples).to_csv(self.out / "raw_samples.csv", index=False)
        display(status.groupby(["version", "correctness"]).size().unstack(fill_value=0))
        self.status, self.measurements = status, measurements
        self.profiles.clear()

    def show_version(self, version):
        if version not in VERSIONS:
            raise ValueError(f"Version không hợp lệ: {version}")
        if version:
            display(Markdown(f"**Cách triển khai V{version}.** {TRANSITIONS[version]['idea']}"))
        self._show_version(version)
        if version:
            self._show_transition(version)

    def _show_version(self, v):
        rows = self.measurements.loc[self.measurements.version.eq(v)].copy()
        good = rows.loc[rows.eligible].copy()
        display(Markdown(f"Source [{SOURCES[v]}]({SOURCES[v]}) · GPU: `{self.gpu}`"))
        if not good.empty:
            stage_vals = good[STAGES].to_numpy()
            order = np.argsort(-stage_vals, axis=1)
            good["stage #1"] = [STAGES[i] for i in order[:, 0]]
            good["tỷ trọng #1 (%)"] = 100 * stage_vals[np.arange(len(good)), order[:, 0]] / good["compute"]
            good["stage #2"] = [STAGES[i] for i in order[:, 1]]
            good["tỷ trọng #2 (%)"] = 100 * stage_vals[np.arange(len(good)), order[:, 1]] / good["compute"]
            good["copy / E2E (%)"] = 100 * good["copy"] / good["end_to_end"]
            display(good[["case", *STAGES, "h2d", "d2h", "residual", "kernel_total", "end_to_end", "end_to_end_min",
                          "stage #1", "tỷ trọng #1 (%)", "stage #2", "tỷ trọng #2 (%)", "copy / E2E (%)"]].round(3))
            counts = good["stage #1"].value_counts()
            description = ", ".join(f"{stage} ở {count}/{len(good)} ca" for stage, count in counts.items())
            print(f"Stage chi phối phần tính toán V{v}: {description}.")
            # Tỷ trọng trung vị từng stage theo độ phân giải để thấy rõ bottleneck #1/#2 ở 720p, 1080p, 4K.
            share_df = good[["resolution"]].copy()
            for s in STAGES:
                share_df[f"{s} (%)"] = 100 * good[s] / good["compute"]
            if v:
                share_df["copy/E2E (%)"] = good["copy / E2E (%)"]
                share_df["residual/E2E (%)"] = 100 * good["residual"] / good["end_to_end"]
            res_order = [r[0] for r in RESOLUTIONS if r[0] in set(good["resolution"])]
            display(share_df.groupby("resolution").median().reindex(res_order).round(1))
            if v:
                print(f"Tỷ trọng copy / E2E trung vị: {good['copy / E2E (%)'].median():.1f}% | "
                      f"residual / E2E trung vị: {(100 * good['residual'] / good['end_to_end']).median():.1f}%.")
        else:
            print(f"V{v}: thiếu ca đủ timing và correctness để xếp bottleneck.")
        failures = rows.loc[~rows.eligible, ["case", "timing_status", "correctness", "error", "log"]]
        if not failures.empty:
            display(failures)
        if v == 0:
            self.profile_cpu()
            return
        for case in self.profile_cases:
            p = self.profile_gpu(v, case)
            print(f"Nsight V{v} | {case} | {p['gpu']} | {p['status']} | {p['directory']}")
            if "kernel" in p["tables"]:
                display(p["tables"]["kernel"].head(6).round(3))
            if "copy" in p["tables"]:
                display(p["tables"]["copy"].head(4).round(3))
            if "api" in p["tables"]:
                display(p["tables"]["api"].head(3).round(3))

    def profile_gpu(self, version, case):
        key = (version, case)
        if key in self.profiles:
            return self.profiles[key]
        output = self.profile_dir / f"v{version}" / case
        output.mkdir(parents=True, exist_ok=True)
        result = {"version": version, "case": case, "gpu": self.gpu, "status": "unavailable",
                  "directory": str(output), "tables": {}}
        nsys = shutil.which("nsys")
        if nsys:
            # Warm-up nhẹ để GPU ở xung P0 ổn định trước khi chạy nsys profile.
            warm_case = "location1_4k" if "location1_4k" in self.cases else case
            w_meta = self.cases[warm_case]
            run([self.cli, w_meta["left"], w_meta["right"], self.profile_dir / "warmup.jpg",
                 "--version", version, "--runs", PROF_RUNS], check=False)
            meta = self.cases[case]
            trace = output / "trace"
            process = run([nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                           "--force-overwrite=true", "-o", trace, self.runner, meta["left"], meta["right"],
                           output / "diagnostic.png", version, PROF_RUNS, output / "diagnostic.json"],
                          log=output / "profile.log", check=False)
            report = trace.with_suffix(".nsys-rep")
            if process.returncode == 0 and report.exists():
                result["trace"] = str(report)
                for kind, (report_name, label) in REPORTS.items():
                    stats = run([nsys, "stats", "--force-export=true", "--report", report_name,
                                 "--format", "csv", "--output", "-", report],
                                log=output / f"{kind}.log", check=False)
                    if stats.returncode == 0:
                        table = parse_nsys(stats.stdout, label)
                        if not table.empty:
                            table.to_csv(output / f"{kind}.csv", index=False)
                            result["tables"][kind] = table
                result["status"] = "collected" if "kernel" in result["tables"] else "missing_kernel_stats"
            else:
                result["status"] = "trace_failed"
        save_json(output / "status.json", {**result, "tables": list(result["tables"])})
        self.profiles[key] = result
        return result

    def profile_cpu(self):
        output = self.profile_dir / "v0" / self.cpu_profile_case
        output.mkdir(parents=True, exist_ok=True)
        if not shutil.which("gprof"):
            print("V0 gprof: không có công cụ. Timing S1–S6 của V0 vẫn có trong bảng.")
            return
        cpu_bin = output / "stitch_v0_gprof"
        build = run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-pg",
                     "src/integration/main.cpp", *CPU_SOURCES, "-o", cpu_bin],
                    cwd=self.repo, log=output / "build.log", check=False)
        if build.returncode:
            print("V0 gprof: build lỗi.", output / "build.log")
            return
        case = self.cases[self.cpu_profile_case]
        gmon = output / "gmon.out"
        if gmon.exists():
            gmon.unlink()
        task = run([cpu_bin, case["left"], case["right"], output / "diagnostic.png",
                    "--version", 0, "--runs", PROF_RUNS],
                   cwd=output, log=output / "profile.log", check=False)
        if task.returncode or not gmon.exists():
            print("V0 gprof: thiếu gmon.out.", output / "profile.log")
            return
        stats = run(["gprof", "-b", "-p", cpu_bin, gmon], log=output / "gprof.log", check=False)
        if stats.returncode:
            print("V0 gprof: đọc profile lỗi.", output / "gprof.log")
            return
        print(f"V0 gprof | {self.cpu_profile_case} | profile gồm cả đọc/ghi ảnh")
        print("\n".join(stats.stdout.splitlines()[:18]))

    def _paired(self, v):
        keep = ["case", "resolution", "eligible", "correctness", "adjacent_pass", "error",
                *STAGES, "compute", "copy", "h2d", "d2h", "transfer_bytes", "kernel_total",
                "residual", "end_to_end", "end_to_end_min"]
        baseline = self.measurements.loc[self.measurements.version.eq(v - 1), keep]
        optimized = self.measurements.loc[self.measurements.version.eq(v), keep]
        pair = baseline.merge(optimized, on=["case", "resolution"], validate="one_to_one",
                               suffixes=("_before", "_after"))
        pair["eligible_pair"] = (pair.eligible_before & pair.eligible_after &
                                 pair.adjacent_pass_after.eq(True))
        for metric in [*STAGES, "compute", "copy", "end_to_end"]:
            pair[f"{metric}_speedup"] = speedup(pair[f"{metric}_before"], pair[f"{metric}_after"]).where(pair.eligible_pair)
        for metric in ["compute", "copy", "residual", "end_to_end", "transfer_bytes"]:
            pair[f"delta_{metric}"] = pair[f"{metric}_after"] - pair[f"{metric}_before"]
        return pair

    def _profile_focus(self, v, config):
        if v == 1:
            return
        rows = []
        for case in self.profile_cases:
            for version, names in ((v - 1, config["before"]), (v, config["after"])):
                p = self.profile_gpu(version, case)
                kind = "copy" if config["metric"] == "copy" else "kernel"
                table = p["tables"].get(kind)
                row = {"case": case, "version": version, "report": kind, "status": p["status"]}
                if table is not None:
                    if kind == "copy":
                        focus = table.loc[table.name.str.contains("Host-to-Device|Device-to-Host", regex=True)]
                        row["share basis"] = "tổng thời gian memcpy GPU"
                    else:
                        focus = table.loc[table.name.str.contains("|".join(map(re.escape, names)), regex=True)]
                        row["share basis"] = "tổng thời gian kernel GPU"
                    if not focus.empty:
                        row.update({"status": "covered", "tên kernel/copy": " • ".join(focus.name),
                                    "ms / pipeline": focus.ms_per_pipeline.sum(),
                                    "share_pct": focus.share_pct.sum()})
                    else:
                        row["status"] = "missing_target"
                elif p["status"] == "collected":
                    row["status"] = "missing_report"
                rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(self.out / f"v{v-1}_to_v{v}_profile_focus.csv", index=False)
        display(table.round(3))
        if table.status.ne("covered").any():
            print("Một số ca thiếu bằng chứng Nsight cho mục tiêu. Xem log trước khi quy nguyên nhân.")

    def _show_transition(self, v):
        config = TRANSITIONS[v]
        focus = config["metric"]
        pair = self._paired(v)
        pair.to_csv(self.out / f"v{v-1}_to_v{v}.csv", index=False)
        ok = pair.loc[pair.eligible_pair]
        cols = ["case", "eligible_pair", f"{focus}_before", f"{focus}_after", f"{focus}_speedup",
                "end_to_end_before", "end_to_end_after", "end_to_end_speedup",
                "delta_compute", "delta_copy", "delta_residual"]
        if v == 5:
            cols += ["transfer_bytes_before", "transfer_bytes_after", "delta_transfer_bytes"]
        display(Markdown(f"**V{v-1} → V{v} · mục tiêu {focus} · thời gian tính bằng ms**"))
        display(pair[cols].round(3))
        if v == 1 and not ok.empty:
            display(ok[["case", *[f"{s}_speedup" for s in STAGES], "end_to_end_speedup"]].round(3))
        if len(ok) != len(pair):
            display(pair.loc[~pair.eligible_pair, ["case", "correctness_before", "correctness_after",
                                                   "adjacent_pass_after", "error_before", "error_after"]])
        if not ok.empty:
            per_res = ok.groupby("resolution").agg(
                n=("case", "size"), speedup_muc_tieu=(f"{focus}_speedup", gm),
                speedup_e2e=("end_to_end_speedup", gm))
            display(per_res.round(3))
            for label, metric in (("Mục tiêu", focus), ("End-to-end", "end_to_end")):
                ratios = valid_ratios(ok[f"{metric}_speedup"])
                if len(ratios):
                    print(f"{label}: {(ratios > 1).sum()}/{len(ratios)} ca nhanh hơn; trung bình nhân {gm(ratios):.3f}×.")
            if focus in STAGES:
                ranks = ok[[f"{k}_before" for k in STAGES]].idxmax(axis=1)
                fraction = (100 * ok[f"{focus}_before"] / ok["compute_before"]).median()
                print(f"Trong V{v-1}, {focus} đứng đầu phần tính toán ở "
                      f"{ranks.eq(focus + '_before').sum()}/{len(ok)} ca; tỷ trọng trung vị {fraction:.1f}%.")
            elif focus == "copy":
                copy_share = 100 * ok["copy_before"] / ok["end_to_end_before"]
                print(f"Trong V{v-1}, copy chiếm trung vị {copy_share.median():.1f}% end-to-end.")
            slower = ok.loc[ok.delta_end_to_end > 0].copy()
            if not slower.empty:
                slower["delta_muc_tieu_ms"] = slower[f"{focus}_after"] - slower[f"{focus}_before"]
                slower["delta_compute_ngoai_muc_tieu_ms"] = slower.delta_compute
                slower["delta_copy_ngoai_muc_tieu_ms"] = slower.delta_copy
                if focus == "copy":
                    slower["delta_copy_ngoai_muc_tieu_ms"] = 0.0
                else:
                    slower["delta_compute_ngoai_muc_tieu_ms"] -= slower.delta_muc_tieu_ms
                display(Markdown("**Các ca end-to-end chậm hơn.** Delta là thời gian bản sau trừ bản trước."))
                display(slower[["case", "delta_muc_tieu_ms", "delta_compute_ngoai_muc_tieu_ms",
                                "delta_copy_ngoai_muc_tieu_ms", "delta_residual", "delta_end_to_end"]].round(3))
                print("Residual là E2E trừ compute và copy. Dùng profile đúng ca để khoanh vùng cấp phát, launch hoặc đồng bộ.")
        else:
            print("Chưa có cặp đạt timing và correctness để kết luận speedup.")
        self._profile_focus(v, config)

    def summary(self):
        print(f"GPU: {self.gpu}")
        eligible = self.measurements.pivot(index="case", columns="version", values="eligible")
        common_cases = eligible.index[eligible.reindex(columns=list(VERSIONS), fill_value=False).all(axis=1)]
        common = self.measurements.loc[self.measurements.case.isin(common_cases)].copy()
        print(f"Ca có timing và correctness cho đủ V0–V7: {len(common_cases)}/{len(self.cases)}.")

        overall_rows, resolution_rows = [], []
        for version in VERSIONS:
            rows = self.measurements.loc[self.measurements.version.eq(version)]
            same = common.loc[common.version.eq(version)].set_index("case")
            baseline = common.loc[common.version.eq(0)].set_index("case")
            previous = common.loc[common.version.eq(version - 1)].set_index("case") if version else None
            pair = self._paired(version) if version else None
            pair_ok = set(pair.loc[pair.eligible_pair, "case"]) if pair is not None else set()
            row = {"Version": f"V{version}", "Thay đổi": LABELS[version],
                   "Ca đạt": f"{int(rows.eligible.sum())}/{len(self.cases)}",
                   "Số ca chung": len(same)}
            for res, _, _ in RESOLUTIONS:
                r = same.loc[same.resolution.eq(res)]
                to_v0 = speedup(baseline.end_to_end.reindex(r.index), r.end_to_end)
                indices = r.index.intersection(pd.Index(list(pair_ok)))
                to_prev = speedup(previous.end_to_end.reindex(indices), r.end_to_end.reindex(indices)) if version else None
                row[f"E2E {res} (ms)"] = gm(r.end_to_end)
                row[f"{res} V0/Vn (×)"] = gm(to_v0)
                resolution_rows.append({"Version": f"V{version}", "resolution": res, "n": len(r),
                                        "E2E ms": gm(r.end_to_end), "V0/Vn (×)": gm(to_v0),
                                        "N cặp liền trước": len(indices) if version else np.nan,
                                        "V(n−1)/Vn (×)": gm(to_prev) if version else np.nan})
            row["E2E toàn bộ (ms)"] = gm(same.end_to_end)
            row["V0/Vn (×)"] = gm(speedup(baseline.end_to_end.reindex(same.index), same.end_to_end))
            indices = same.index.intersection(pd.Index(list(pair_ok)))
            row["V(n−1)/Vn (×)"] = gm(speedup(previous.end_to_end.reindex(indices), same.end_to_end.reindex(indices))) if version else np.nan
            row["N cặp liền trước"] = len(indices) if version else np.nan
            overall_rows.append(row)

        overall = pd.DataFrame(overall_rows)
        by_resolution = pd.DataFrame(resolution_rows)
        overall.to_csv(self.out / "v0_v7_summary.csv", index=False)
        by_resolution.to_csv(self.out / "v0_v7_by_resolution.csv", index=False)
        display(overall.round(3))
        display(by_resolution.round(3))

        if len(common_cases):
            chart = by_resolution.pivot(index="Version", columns="resolution", values="V0/Vn (×)")
            ax = chart.reindex(columns=[r[0] for r in RESOLUTIONS]).plot(marker="o", figsize=(9, 4), logy=True)
            ax.set_ylabel("Speedup E2E so với V0 (×, log)")
            ax.set_xlabel("Version")
            ax.grid(alpha=0.25)
            plt.tight_layout()
            plt.show()

            # Biểu đồ stacked bar thể hiện sự dịch chuyển bottleneck từ V1 -> V7 (720p và 4K).
            gpu_common = common.loc[common.version.gt(0)].copy()
            gpu_common["residual_pos"] = gpu_common["residual"].clip(lower=0)
            parts = [*STAGES, "copy", "residual_pos"]
            part_labels = [*STAGES, "H2D+D2H", "Host/Alloc"]
            plot_res = [r for r in ("720p", "4k") if r in set(gpu_common["resolution"])]
            if plot_res:
                fig, axes = plt.subplots(1, len(plot_res), figsize=(6.5 * len(plot_res), 4), squeeze=False)
                for ax_i, res in zip(axes[0], plot_res):
                    sub = (gpu_common.loc[gpu_common.resolution.eq(res)]
                           .groupby("version")[parts].median()
                           .reindex(range(1, 8)))
                    sub.index = [f"V{v}" for v in sub.index]
                    sub.columns = part_labels
                    sub.plot.bar(stacked=True, ax=ax_i, width=0.68)
                    ax_i.set_title(f"Phân rã E2E trung vị V1–V7 ({res})")
                    ax_i.set_ylabel("Thời gian (ms)")
                    ax_i.set_xlabel("Version")
                    ax_i.grid(axis="y", alpha=0.25)
                    ax_i.legend(fontsize=8, ncol=2)
                plt.tight_layout()
                plt.show()

            best = overall.dropna(subset=["E2E toàn bộ (ms)"]).sort_values("E2E toàn bộ (ms)").iloc[0]
            label = best["Version"]
            best_v = int(label[1:])
            rows = common.loc[common.version.eq(best_v)]
            print(f"{label} có E2E trung bình nhân thấp nhất trên {len(common_cases)} ca chung.")
            display(rows.groupby("resolution")[[*STAGES, "kernel_total", "h2d", "d2h", "residual", "end_to_end"]]
                    .median().round(3))
            for case in ["location1_1080p", "challenge_1080p"]:
                r = rows.loc[rows.case.eq(case)]
                if not r.empty:
                    path = Path(r.iloc[0]["panorama"])
                    with Image.open(path) as image:
                        preview = image.copy()
                    preview.thumbnail((950, 380))
                    display(Markdown(f"**{label} · {case}**"))
                    display(preview)
        else:
            print("Chưa có ca chung đủ V0–V7. Dùng bảng từng cặp và log để xem dữ liệu còn thiếu.")
        status = self.status
        failed = status.loc[~status.timing_status.eq("ok") | ~status.correctness.isin(["pass", "baseline"])]
        if not failed.empty:
            display(Markdown("**Ca lỗi hoặc thiếu kiểm chứng**"))
            display(failed[["case", "version", "timing_status", "correctness", "error", "log"]])
            first = failed.iloc[0]
            display(Markdown(f"**Ảnh đầu vào của ca {first.case} · V{first.version} · {first.correctness}**"))
            for key in ("left", "right"):
                with Image.open(self.cases[first.case][key]) as image:
                    preview = image.copy()
                preview.thumbnail((700, 320))
                display(preview)
        print("Kết quả và log", self.out)
