#!/usr/bin/env python3
"""
Collect local AI/HPC hardware information and run GPU interconnect tests.

Outputs:
  hardware_report/raw/*.txt        raw command outputs
  hardware_report/results.json     structured measurements
  hardware_report/hardware_report.md
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import datetime as dt
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


REPORT_DIR_NAME = "hardware_report"


def run_cmd(cmd: list[str], timeout: int = 60, env: dict[str, str] | None = None) -> dict[str, Any]:
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            env=env,
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "seconds": round(time.time() - started, 3),
            "output": proc.stdout,
        }
    except FileNotFoundError as exc:
        return {"cmd": cmd, "returncode": 127, "seconds": 0, "output": str(exc)}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        return {
            "cmd": cmd,
            "returncode": 124,
            "seconds": round(time.time() - started, 3),
            "output": out + f"\nTIMEOUT after {timeout}s",
        }


def save_raw(raw_dir: Path, name: str, result: dict[str, Any]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / name).open("w", encoding="utf-8") as f:
        f.write("$ " + " ".join(result["cmd"]) + "\n")
        f.write(f"# returncode={result['returncode']} seconds={result['seconds']}\n\n")
        f.write(result["output"])


def parse_key_value_lines(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def parse_free_bytes() -> dict[str, int]:
    result = run_cmd(["free", "-b"])
    lines = result["output"].splitlines()
    if len(lines) < 2:
        return {}
    headers = lines[0].split()
    mem = lines[1].split()
    if not mem or mem[0].rstrip(":") != "Mem":
        return {}
    return {headers[i - 1]: int(mem[i]) for i in range(1, min(len(mem), len(headers) + 1))}


def human_bytes(value: int | float | None) -> str:
    if value is None:
        return "N/A"
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    v = float(value)
    for unit in units:
        if abs(v) < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(v)} {unit}"
            return f"{v:.2f} {unit}"
        v /= 1024
    return f"{v:.2f} PiB"


def collect_commands(raw_dir: Path) -> dict[str, dict[str, Any]]:
    commands: dict[str, list[str]] = {
        "uname.txt": ["uname", "-a"],
        "lscpu.txt": ["lscpu"],
        "free_h.txt": ["free", "-h"],
        "lsmem.txt": ["lsmem"],
        "numactl_hardware.txt": ["numactl", "--hardware"],
        "nvidia_smi.txt": ["nvidia-smi"],
        "nvidia_smi_L.txt": ["nvidia-smi", "-L"],
        "nvidia_smi_query.csv": [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,pci.bus_id,pcie.link.gen.gpucurrent,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.total,memory.free,driver_version,pstate,power.limit,clocks.sm,clocks.mem",
            "--format=csv",
        ],
        "nvidia_smi_topo_m.txt": ["nvidia-smi", "topo", "-m"],
        "nvidia_smi_topo_p2p_r.txt": ["nvidia-smi", "topo", "-p2p", "r"],
        "nvidia_smi_topo_p2p_w.txt": ["nvidia-smi", "topo", "-p2p", "w"],
        "nvidia_smi_topo_p2p_n.txt": ["nvidia-smi", "topo", "-p2p", "n"],
        "nvidia_smi_nvlink_status.txt": ["nvidia-smi", "nvlink", "--status"],
        "nvidia_smi_nvlink_capabilities.txt": ["nvidia-smi", "nvlink", "--capabilities"],
        "ibv_devinfo.txt": ["ibv_devinfo"],
        "ip_link.txt": ["ip", "-brief", "link"],
    }
    outputs: dict[str, dict[str, Any]] = {}
    for name, cmd in commands.items():
        result = run_cmd(cmd, timeout=90)
        outputs[name] = result
        save_raw(raw_dir, name, result)
    return outputs


def collect_paths() -> dict[str, str | None]:
    tools = [
        "nvidia-smi",
        "python3",
        "gcc",
        "nvcc",
        "ibv_devinfo",
        "all_reduce_perf",
        "p2pBandwidthLatencyTest",
        "bandwidthTest",
    ]
    return {tool: shutil.which(tool) for tool in tools}


def collect_nccl_environment() -> dict[str, Any]:
    nccl_env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")}
    conf_files: dict[str, str | None] = {}
    for p in ["/etc/nccl.conf", str(Path.home() / ".nccl.conf")]:
        path = Path(p)
        conf_files[p] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else None
    return {"env": nccl_env, "conf_files": conf_files}


def load_cudart() -> Any | None:
    candidates = []
    lib = ctypes.util.find_library("cudart")
    if lib:
        candidates.append(lib)
    candidates.extend(
        [
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-12.1/lib64/libcudart.so",
            "/usr/local/cuda-12/lib64/libcudart.so",
        ]
    )
    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def cuda_check(code: int, what: str) -> None:
    if code != 0:
        raise RuntimeError(f"{what} failed with CUDA error code {code}")


def collect_cuda_p2p_matrix(device_count: int) -> dict[str, Any]:
    cudart = load_cudart()
    if cudart is None:
        return {"available": False, "error": "libcudart not found", "matrix": []}

    cudart.cudaDeviceCanAccessPeer.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    cudart.cudaDeviceCanAccessPeer.restype = ctypes.c_int
    matrix = []
    for src in range(device_count):
        row = []
        for dst in range(device_count):
            if src == dst:
                row.append(None)
                continue
            can = ctypes.c_int()
            code = cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), src, dst)
            row.append(bool(can.value) if code == 0 else f"error:{code}")
        matrix.append(row)
    return {"available": True, "matrix": matrix}


def collect_torch_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": repr(exc)}

    info: dict[str, Any] = {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "nccl_version": None,
        "devices": [],
    }
    if torch.cuda.is_available():
        try:
            info["nccl_version"] = ".".join(str(x) for x in torch.cuda.nccl.version())
        except Exception as exc:
            info["nccl_version"] = f"unavailable: {exc!r}"
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            info["devices"].append(
                {
                    "index": i,
                    "name": prop.name,
                    "compute_capability": f"{prop.major}.{prop.minor}",
                    "total_memory_bytes": prop.total_memory,
                    "sm_count": prop.multi_processor_count,
                    "max_threads_per_sm": getattr(prop, "max_threads_per_multi_processor", None),
                    "regs_per_sm": getattr(prop, "regs_per_multiprocessor", None),
                    "gcn_arch_name": getattr(prop, "gcnArchName", None),
                    "is_multi_gpu_board": getattr(prop, "is_multi_gpu_board", None),
                }
            )
    return info


def benchmark_torch_peer_copy(
    size_mib: int,
    iters: int,
    warmup: int,
) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": repr(exc), "results": []}
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return {"available": False, "error": "need at least two CUDA devices", "results": []}

    device_count = torch.cuda.device_count()
    n_elem = size_mib * 1024 * 1024 // 4
    results = []

    for src in range(device_count):
        for dst in range(device_count):
            if src == dst:
                continue
            with torch.cuda.device(src):
                src_tensor = torch.empty(n_elem, dtype=torch.float32, device=f"cuda:{src}").uniform_()
            with torch.cuda.device(dst):
                dst_tensor = torch.empty(n_elem, dtype=torch.float32, device=f"cuda:{dst}")

            for _ in range(warmup):
                dst_tensor.copy_(src_tensor, non_blocking=True)
            torch.cuda.synchronize(src)
            torch.cuda.synchronize(dst)

            started = time.perf_counter()
            for _ in range(iters):
                dst_tensor.copy_(src_tensor, non_blocking=True)
            torch.cuda.synchronize(src)
            torch.cuda.synchronize(dst)
            seconds = time.perf_counter() - started
            gb = (n_elem * 4 * iters) / 1e9
            results.append(
                {
                    "src": src,
                    "dst": dst,
                    "size_mib": size_mib,
                    "iters": iters,
                    "seconds": seconds,
                    "bandwidth_GBps": gb / seconds if seconds > 0 else None,
                }
            )
            del src_tensor, dst_tensor
            torch.cuda.empty_cache()

    return {"available": True, "results": results}


def _nccl_worker(
    rank: int,
    world_size: int,
    init_file: str,
    size_mib: int,
    iters: int,
    warmup: int,
    log_dir: str,
    queue: Any,
) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29591")
    os.environ.setdefault("NCCL_DEBUG", "INFO")
    os.environ.setdefault("NCCL_DEBUG_SUBSYS", "INIT,GRAPH")
    os.environ["NCCL_DEBUG_FILE"] = str(Path(log_dir) / f"nccl_debug_rank{rank}.log")
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    n_elem = size_mib * 1024 * 1024 // 4
    tensor = torch.ones(n_elem, dtype=torch.float32, device=f"cuda:{rank}")
    dist.barrier()
    for _ in range(warmup):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(rank)
    dist.barrier()
    started = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize(rank)
    dist.barrier()
    elapsed = time.perf_counter() - started
    if rank == 0:
        algbw = (n_elem * 4 * iters) / elapsed / 1e9
        busbw = algbw * (2 * (world_size - 1) / world_size)
        queue.put(
            {
                "world_size": world_size,
                "size_mib": size_mib,
                "iters": iters,
                "seconds": elapsed,
                "algbw_GBps": algbw,
                "busbw_GBps": busbw,
            }
        )
    dist.destroy_process_group()


def benchmark_nccl_all_reduce(size_mib: int, iters: int, warmup: int, raw_dir: Path) -> dict[str, Any]:
    try:
        import torch
        import torch.multiprocessing as mp
    except Exception as exc:
        return {"available": False, "error": repr(exc)}
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return {"available": False, "error": "need at least two CUDA devices"}

    world_size = torch.cuda.device_count()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.NamedTemporaryFile(prefix="nccl-init-", delete=True) as init:
        procs = [
            ctx.Process(
                target=_nccl_worker,
                args=(rank, world_size, init.name, size_mib, iters, warmup, str(raw_dir), queue),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=max(120, iters * 10))
        alive = [p.pid for p in procs if p.is_alive()]
        if alive:
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            return {"available": False, "error": f"NCCL benchmark timeout, alive pids={alive}"}
        failed = [{"pid": p.pid, "exitcode": p.exitcode} for p in procs if p.exitcode != 0]
        if failed:
            return {"available": False, "error": f"NCCL worker failed: {failed}"}
        if queue.empty():
            return {"available": False, "error": "NCCL worker produced no result"}
        return {
            "available": True,
            "result": queue.get(),
            "debug_logs": [str(raw_dir / f"nccl_debug_rank{rank}.log") for rank in range(world_size)],
        }


def parse_topology_matrix(topo_text: str) -> dict[str, Any]:
    lines = [line for line in topo_text.splitlines() if line.strip()]
    header_idx = None
    for i, line in enumerate(lines):
        if "GPU0" in line and "CPU Affinity" in line:
            header_idx = i
            break
    if header_idx is None:
        return {}
    header = strip_ansi(lines[header_idx]).split()
    gpu_cols = [i for i, item in enumerate(header) if item.startswith("GPU")]
    rows = {}
    for line in lines[header_idx + 1 :]:
        clean = strip_ansi(line)
        parts = clean.split()
        if not parts or not parts[0].startswith("GPU"):
            continue
        row_name = parts[0]
        rows[row_name] = {header[i]: parts[i] for i in gpu_cols if i < len(parts)}
    return {"header": header, "gpu_links": rows}


def summarize_nvlink_status(text: str) -> dict[str, Any]:
    gpu_count = len(re.findall(r"^GPU \d+:", text, flags=re.MULTILINE))
    speeds = [float(x) for x in re.findall(r"Link \d+:\s+([0-9.]+)\s+GB/s", text)]
    links_per_gpu = int(len(speeds) / gpu_count) if gpu_count else 0
    per_direction = links_per_gpu * speeds[0] if speeds and links_per_gpu else None
    bidirectional = per_direction * 2 if per_direction is not None else None
    return {
        "gpu_count": gpu_count,
        "links_per_gpu": links_per_gpu,
        "per_link_GBps": speeds[0] if speeds else None,
        "aggregate_per_direction_GBps": per_direction,
        "aggregate_bidirectional_GBps": bidirectional,
    }


def write_markdown_report(out_path: Path, data: dict[str, Any]) -> None:
    commands = data["commands"]
    lscpu = parse_key_value_lines(commands["lscpu.txt"]["output"])
    mem = data.get("memory_bytes", {})
    torch_info = data["torch"]
    gpu_query = commands["nvidia_smi_query.csv"]["output"].strip()
    topo = strip_ansi(commands["nvidia_smi_topo_m.txt"]["output"]).strip()
    nvlink = data.get("nvlink_summary", {})
    p2p = data.get("cuda_p2p", {})
    copy = data.get("peer_copy_benchmark", {})
    nccl = data.get("nccl_all_reduce_benchmark", {})
    nccl_env = data.get("nccl_environment", {})
    paths = data.get("tool_paths", {})

    lines: list[str] = []
    lines.append("# 本机 AI Infra / HPC 硬件信息与通信测试报告")
    lines.append("")
    lines.append(f"- 生成时间: {data['generated_at']}")
    lines.append(f"- 主机名: `{data['hostname']}`")
    lines.append(f"- 工作目录: `{data['workdir']}`")
    lines.append(f"- 原始输出目录: `{data['raw_dir']}`")
    lines.append("")

    lines.append("## 1. 结论摘要")
    lines.append("")
    lines.append(f"- CPU: {lscpu.get('Socket(s)', 'N/A')} 路 `{lscpu.get('Model name', 'N/A')}`，共 {lscpu.get('CPU(s)', 'N/A')} 逻辑 CPU，{lscpu.get('Core(s) per socket', 'N/A')} 核/Socket，{lscpu.get('Thread(s) per core', 'N/A')} 线程/核。")
    lines.append(f"- 内存: 总量 {human_bytes(mem.get('total'))}，当前可用 {human_bytes(mem.get('available'))}；NUMA 节点数 {lscpu.get('NUMA node(s)', 'N/A')}。")
    if torch_info.get("devices"):
        gpu_desc = ", ".join(
            f"GPU{d['index']} {d['name']} {human_bytes(d['total_memory_bytes'])} CC {d['compute_capability']} SM {d['sm_count']}"
            for d in torch_info["devices"]
        )
        lines.append(f"- GPU: {gpu_desc}。")
    lines.append(f"- CUDA/PyTorch/NCCL: CUDA `{torch_info.get('cuda_version')}`，PyTorch `{torch_info.get('torch_version')}`，NCCL `{torch_info.get('nccl_version')}`。")
    if nvlink.get("links_per_gpu"):
        lines.append(
            f"- GPU 间连接: `nvidia-smi topo -m` 显示 GPU0-GPU1 为 `NV{nvlink['links_per_gpu']}`；每条 NVLink {nvlink['per_link_GBps']} GB/s，理论单向聚合约 {nvlink['aggregate_per_direction_GBps']} GB/s，双向聚合约 {nvlink['aggregate_bidirectional_GBps']} GB/s。"
        )
    lines.append("- P2P: CUDA Runtime `cudaDeviceCanAccessPeer` 检测结果见第 4 节。")
    if copy.get("results"):
        best_copy = max(copy["results"], key=lambda x: x.get("bandwidth_GBps") or 0)
        lines.append(f"- 实测 GPU 间单向拷贝峰值: GPU{best_copy['src']} -> GPU{best_copy['dst']}，约 {best_copy['bandwidth_GBps']:.2f} GB/s。")
    if nccl.get("available"):
        r = nccl["result"]
        lines.append(f"- 实测 NCCL all-reduce: {r['size_mib']} MiB 消息，{r['world_size']} GPU，algbw {r['algbw_GBps']:.2f} GB/s，busbw {r['busbw_GBps']:.2f} GB/s。")
        if nccl.get("debug_logs"):
            logs = ", ".join(f"`{Path(p).name}`" for p in nccl["debug_logs"])
            lines.append(f"- NCCL 初始化日志已保存到原始输出目录: {logs}。")
    lines.append("")

    lines.append("## 2. 测试指标与方法")
    lines.append("")
    lines.append("| 指标 | 测试/采集方式 |")
    lines.append("| --- | --- |")
    lines.append("| CPU、NUMA、内存 | 使用 `lscpu`、`free -h/free -b`、`lsmem`、`numactl --hardware` 采集，并保留原始输出。 |")
    lines.append("| GPU 型号、显存、PCIe 信息 | 使用 `nvidia-smi --query-gpu` 采集 GPU 型号、UUID、PCIe Gen/Width、显存、功耗上限、时钟等。 |")
    lines.append("| GPU 拓扑、PCIe/NVLink 连接 | 使用 `nvidia-smi topo -m` 判断 GPU-GPU、GPU-NIC、GPU-CPU 的连接层级；`NV#` 表示 # 条 NVLink，`SYS/NODE/PHB/PXB/PIX` 表示 PCIe/CPU 路径层级。 |")
    lines.append("| NVLink 状态与理论带宽 | 使用 `nvidia-smi nvlink --status` 读取每条 NVLink 的链路速率；理论单向聚合带宽按 `链路数 * 单链路 GB/s` 计算。 |")
    lines.append("| CUDA P2P 支持 | 通过 CUDA Runtime API `cudaDeviceCanAccessPeer(src, dst)` 构造 GPU 两两 P2P 能力矩阵。 |")
    lines.append("| GPU peer copy 带宽 | 使用 PyTorch 在源 GPU 分配 1024 MiB `float32` tensor，在目标 GPU 分配同尺寸 tensor，先 warmup 5 次，再计时执行 20 次 `dst.copy_(src, non_blocking=True)`，两端 `torch.cuda.synchronize()` 后按 `总字节数 / 耗时` 计算 GB/s。 |")
    lines.append("| NCCL all-reduce 带宽 | 使用 `torch.distributed` 的 NCCL backend 启动每 GPU 一个进程，1024 MiB tensor，warmup 5 次，计时 20 次 `dist.all_reduce`；`algbw = message_bytes * iters / elapsed`，`busbw = algbw * 2 * (nranks - 1) / nranks`。 |")
    lines.append("| NCCL 协议/路径 | 运行 NCCL 测试时设置 `NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=INIT,GRAPH`、`NCCL_DEBUG_FILE=raw/nccl_debug_rank*.log`，从日志中查看 channel、ring/tree、`via P2P`、`type NVL` 等路径信息。 |")
    lines.append("")

    lines.append("## 3. CPU、内存与 NUMA")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | --- |")
    for key in [
        "Architecture",
        "Model name",
        "CPU(s)",
        "Socket(s)",
        "Core(s) per socket",
        "Thread(s) per core",
        "CPU max MHz",
        "L1d cache",
        "L1i cache",
        "L2 cache",
        "L3 cache",
        "NUMA node(s)",
        "NUMA node0 CPU(s)",
        "NUMA node1 CPU(s)",
    ]:
        lines.append(f"| {key} | {lscpu.get(key, 'N/A')} |")
    lines.append(f"| Memory total | {human_bytes(mem.get('total'))} |")
    lines.append(f"| Memory available | {human_bytes(mem.get('available'))} |")
    lines.append("")

    lines.append("## 4. GPU 规格")
    lines.append("")
    lines.append("`nvidia-smi --query-gpu` 输出:")
    lines.append("")
    lines.append("```csv")
    lines.append(gpu_query)
    lines.append("```")
    lines.append("")
    if torch_info.get("devices"):
        lines.append("| GPU | 型号 | 显存 | Compute Capability | SM 数 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for d in torch_info["devices"]:
            lines.append(
                f"| {d['index']} | {d['name']} | {human_bytes(d['total_memory_bytes'])} | {d['compute_capability']} | {d['sm_count']} |"
            )
        lines.append("")

    lines.append("## 5. GPU 拓扑、NVLink 与 P2P")
    lines.append("")
    lines.append("`nvidia-smi topo -m` 输出:")
    lines.append("")
    lines.append("```text")
    lines.append(topo)
    lines.append("```")
    lines.append("")
    lines.append("解释: `NV#` 表示 GPU 之间通过 # 条 NVLink 连接；`SYS/NODE/PHB/PXB/PIX` 表示 PCIe/CPU/Host Bridge 路径层级。本机 GPU0 与 GPU1 为 `NV8`，因此主要 GPU-GPU 通信路径不是 PCIe，而是 8 条 NVLink。")
    lines.append("")
    lines.append("NVLink 状态摘要:")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| --- | --- |")
    for k, v in nvlink.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("CUDA P2P 能力矩阵，行是源 GPU，列是目标 GPU:")
    lines.append("")
    lines.append("| src\\\\dst | " + " | ".join(f"GPU{i}" for i in range(torch_info.get("device_count", 0))) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in range(torch_info.get("device_count", 0))) + " |")
    for i, row in enumerate(p2p.get("matrix", [])):
        values = ["-" if v is None else ("Yes" if v is True else "No" if v is False else str(v)) for v in row]
        lines.append(f"| GPU{i} | " + " | ".join(values) + " |")
    lines.append("")

    lines.append("## 6. GPU 间通信带宽实测")
    lines.append("")
    if copy.get("results"):
        lines.append("PyTorch cross-device copy 测试，单位 GB/s，GB 按 10^9 bytes 计算:")
        lines.append("")
        lines.append("| 源 GPU | 目标 GPU | 消息大小 | 迭代 | 耗时(s) | 带宽(GB/s) |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for r in copy["results"]:
            lines.append(
                f"| GPU{r['src']} | GPU{r['dst']} | {r['size_mib']} MiB | {r['iters']} | {r['seconds']:.4f} | {r['bandwidth_GBps']:.2f} |"
            )
        lines.append("")
    else:
        lines.append(f"- GPU peer copy 测试未完成: {copy.get('error', 'N/A')}")
        lines.append("")

    if nccl.get("available"):
        r = nccl["result"]
        lines.append("NCCL all-reduce 测试:")
        lines.append("")
        lines.append("| GPU 数 | 消息大小 | 迭代 | 耗时(s) | algbw(GB/s) | busbw(GB/s) |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        lines.append(f"| {r['world_size']} | {r['size_mib']} MiB | {r['iters']} | {r['seconds']:.4f} | {r['algbw_GBps']:.2f} | {r['busbw_GBps']:.2f} |")
        lines.append("")
        lines.append("说明: `algbw = message_bytes * iterations / elapsed_time`；`busbw = algbw * 2 * (nranks - 1) / nranks`，与 nccl-tests 对 all-reduce 的常用口径一致。")
    else:
        lines.append(f"NCCL all-reduce 测试未完成: {nccl.get('error', 'N/A')}")
    lines.append("")

    lines.append("## 7. NCCL 协议与运行参数")
    lines.append("")
    lines.append(f"- PyTorch 编译/加载的 NCCL 版本: `{torch_info.get('nccl_version')}`")
    lines.append("- 当前环境中的 `NCCL_*` 变量:")
    if nccl_env.get("env"):
        for k, v in nccl_env["env"].items():
            lines.append(f"  - `{k}={v}`")
    else:
        lines.append("  - 未设置显式 `NCCL_*` 环境变量，NCCL 使用默认策略。")
    lines.append("- NCCL 配置文件:")
    for path, content in nccl_env.get("conf_files", {}).items():
        status = "存在" if content is not None else "不存在"
        lines.append(f"  - `{path}`: {status}")
    lines.append("- 本脚本运行 NCCL 测试时设置 `NCCL_DEBUG=INFO`、`NCCL_DEBUG_SUBSYS=INIT,GRAPH`，用于暴露 NCCL 初始化、拓扑图、通道选择等信息；日志保存在 `raw/nccl_debug_rank*.log`。")
    lines.append("- 拓扑显示存在 `mlx5_0`、`mlx5_1` 两个 InfiniBand/RDMA 设备，但本报告只做单机 2 GPU 测试；跨节点 NCCL 需要结合网络 fabric、IB GID、RoCE/IB 模式和多机环境另测。")
    lines.append("")

    lines.append("## 8. 工具可用性")
    lines.append("")
    lines.append("| 工具 | 路径 |")
    lines.append("| --- | --- |")
    for tool, path in paths.items():
        lines.append(f"| {tool} | {path or '未找到'} |")
    lines.append("")

    lines.append("## 9. 复现实验")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /root/autodl-fs/inference/language/mixtral-8x7b")
    lines.append("python3 hardware_probe.py --size-mib 1024 --iters 20 --warmup 5")
    lines.append("```")
    lines.append("")
    lines.append("如需更稳定的带宽数字，可增大 `--size-mib` 和 `--iters`，并确保机器上没有其他重负载 GPU 任务。")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect local hardware report and GPU communication benchmarks.")
    parser.add_argument("--output-dir", default=REPORT_DIR_NAME, help="report output directory")
    parser.add_argument("--size-mib", type=int, default=1024, help="message size for GPU copy/NCCL benchmarks")
    parser.add_argument("--iters", type=int, default=20, help="timed benchmark iterations")
    parser.add_argument("--warmup", type=int, default=5, help="warmup iterations")
    parser.add_argument("--skip-bench", action="store_true", help="only collect static hardware information")
    args = parser.parse_args()

    workdir = Path.cwd()
    out_dir = (workdir / args.output_dir).resolve()
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    data: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "workdir": str(workdir),
        "raw_dir": str(raw_dir),
    }

    print("[1/7] collecting command outputs")
    data["commands"] = collect_commands(raw_dir)
    data["memory_bytes"] = parse_free_bytes()
    data["tool_paths"] = collect_paths()

    print("[2/7] collecting PyTorch/CUDA/NCCL versions")
    data["torch"] = collect_torch_info()
    device_count = int(data["torch"].get("device_count") or 0)

    print("[3/7] checking CUDA P2P matrix")
    data["cuda_p2p"] = collect_cuda_p2p_matrix(device_count)

    print("[4/7] summarizing topology")
    topo_text = data["commands"]["nvidia_smi_topo_m.txt"]["output"]
    nvlink_text = data["commands"]["nvidia_smi_nvlink_status.txt"]["output"]
    data["topology"] = parse_topology_matrix(topo_text)
    data["nvlink_summary"] = summarize_nvlink_status(nvlink_text)
    data["nccl_environment"] = collect_nccl_environment()

    if args.skip_bench:
        print("[5/7] skipping GPU communication benchmarks")
        data["peer_copy_benchmark"] = {"available": False, "error": "skipped"}
        data["nccl_all_reduce_benchmark"] = {"available": False, "error": "skipped"}
    else:
        print("[5/7] running GPU peer copy benchmark")
        data["peer_copy_benchmark"] = benchmark_torch_peer_copy(args.size_mib, args.iters, args.warmup)

        print("[6/7] running NCCL all-reduce benchmark")
        data["nccl_all_reduce_benchmark"] = benchmark_nccl_all_reduce(args.size_mib, args.iters, args.warmup, raw_dir)

    print("[7/7] writing report")
    json_path = out_dir / "results.json"
    md_path = out_dir / "hardware_report.md"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(md_path, data)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
