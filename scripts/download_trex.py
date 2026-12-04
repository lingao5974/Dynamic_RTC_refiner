#!/usr/bin/env python3
"""下载官方机器人触觉 T-Rex 源码与权重；不安装或启动训练。"""

from __future__ import annotations

import argparse
from datetime import datetime
from datetime import timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request
from urllib.request import urlopen

CODE_URL = "https://github.com/ZhuoyangLiu2005/T-Rex.git"
CODE_API = "https://api.github.com/repos/ZhuoyangLiu2005/T-Rex"
CODE_ARCHIVE = "https://codeload.github.com/ZhuoyangLiu2005/T-Rex/tar.gz/"
CODE_SOURCE_FILE = ".trex_code_source.json"
MIRROR_ENDPOINT = "https://hf-mirror.com"
MODEL_REPOS = {
    "midtrain": "miniFranka/T-Rex_midtrain_mecka23k_ucb100_vqvae_epoch6",
    "pretrain": "miniFranka/T-Rex_pretrain_mecka22k_epoch1",
}


class GitCloneError(RuntimeError):
    """A failed Git transfer eligible for the official archive fallback."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="中断后运行同一命令继续下载。HF_TOKEN / HF_ENDPOINT 和代理环境变量由 Hugging Face SDK 读取。",
    )
    parser.add_argument("--code-dir", type=Path, default=Path("/workspace/mnt/lingao/model_code/T-Rex"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/workspace/mnt/lingao/checkpoints/pretrained/T-Rex"))
    parser.add_argument("--branch", choices=("main", "full-pipeline"), default="main",
                        help="main 为后训练/推理；full-pipeline 还包含预训练/中训代码")
    parser.add_argument("--code-method", choices=("auto", "git", "archive"), default="auto",
                        help="auto：Git HTTP/1.1 重试，失败后使用 GitHub 官方归档；archive：直接下载归档")
    parser.add_argument("--weights", choices=("midtrain", "pretrain", "all", "none"), default="midtrain",
                        help="默认下载含触觉 VQ-VAE 的官方中训权重；all 下载两套；none 仅下载代码")
    parser.add_argument("--weights-only", action="store_true", help="跳过源码下载")
    endpoint_group = parser.add_mutually_exclusive_group()
    endpoint_group.add_argument("--mirror", action="store_true", help="通过国内 hf-mirror.com 镜像下载权重")
    endpoint_group.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
                                help="自定义 Hugging Face 下载站点；也可使用 HF_ENDPOINT 环境变量")
    parser.add_argument("--check-remote", action="store_true", help="只查询所选站点的权重元数据，不下载源码或权重")
    parser.add_argument("--max-workers", type=int, default=4, help="权重下载并发数，默认 4")
    parser.add_argument("--retries", type=int, default=3, help="网络失败时的最大尝试次数，默认 3")
    parser.add_argument("--force-download", action="store_true", help="重新下载权重，用于修复已有损坏文件")
    parser.add_argument("--dry-run", action="store_true", help="仅显示下载计划，不联网、不创建目录")
    args = parser.parse_args(argv)
    if args.max_workers < 1 or args.retries < 1:
        parser.error("--max-workers 和 --retries 必须为正整数")
    if args.weights_only and args.weights == "none":
        parser.error("--weights-only 不能与 --weights none 同时使用")
    if args.check_remote and args.weights == "none":
        parser.error("--check-remote 需要选择权重")
    if args.mirror:
        args.hf_endpoint = MIRROR_ENDPOINT
    args.hf_endpoint = args.hf_endpoint.rstrip("/")
    endpoint = urlsplit(args.hf_endpoint)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username:
        parser.error("--hf-endpoint 必须是有效的 HTTP(S) 地址，且不包含用户名/密码")
    if endpoint.query or endpoint.fragment:
        parser.error("--hf-endpoint 不应包含查询参数或片段")
    args.code_dir = args.code_dir.expanduser().absolute()
    args.weights_dir = args.weights_dir.expanduser().absolute()
    return args


def selected_models(selection):
    if selection == "none":
        return []
    return list(MODEL_REPOS.values()) if selection == "all" else [MODEL_REPOS[selection]]


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".trex-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def git_output(directory, *arguments):
    command = ["git", "-C", str(directory), *arguments]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Git 操作失败（exit={result.returncode}）：\n{result.stdout.strip()}")
    return result.stdout.strip()


def request_url(url):
    request = Request(url, headers={"User-Agent": "T-Rex-release-downloader/1.1"})
    return urlopen(request, timeout=120)


def download_code_archive(staging, branch, attempts):
    def resolve_revision():
        with request_url(f"{CODE_API}/commits/{branch}") as response:
            commit = json.load(response)["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise RuntimeError("GitHub 返回的源码 commit 无效。")
        return commit

    commit = retry(resolve_revision, attempts, "读取 GitHub 源码版本")
    url = CODE_ARCHIVE + commit
    archive = staging / "source.tar.gz"

    def transfer():
        print(f"下载 GitHub 官方源码归档：{url}", flush=True)
        with request_url(url) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)

    retry(transfer, attempts, "下载 GitHub 源码归档")
    extraction = staging / "extracted"
    extraction.mkdir()
    with tarfile.open(archive, "r:gz") as bundle:
        if hasattr(tarfile, "data_filter"):
            bundle.extractall(extraction, filter="data")
        else:
            for member in bundle.getmembers():
                name = Path(member.name)
                if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                    raise RuntimeError(f"源码归档包含不安全的文件项：{member.name}")
            bundle.extractall(extraction)
    contents = list(extraction.iterdir())
    if len(contents) != 1 or not contents[0].is_dir():
        raise RuntimeError("GitHub 源码归档目录结构异常。")
    record = {"url": CODE_URL, "branch": branch, "commit": commit, "method": "archive",
              "archive_url": url, "archive_sha256": sha256_file(archive)}
    return contents[0], record


def clone_code(staging, branch, attempts, log_path):
    failures = []
    for attempt in range(1, attempts + 1):
        target = staging / f"git-attempt-{attempt}"
        command = ["git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1",
                   "-c", "http.lowSpeedTime=30", "clone", "--depth", "1", "--branch", branch,
                   CODE_URL, str(target)]
        print(f"克隆源码：尝试 {attempt}/{attempts}，HTTP/1.1；日志：{log_path}", flush=True)
        try:
            result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=180)
            details, status = result.stdout or "", result.returncode
        except (OSError, subprocess.TimeoutExpired) as error:
            captured = getattr(error, "output", None) or ""
            if isinstance(captured, bytes):
                captured = captured.decode("utf-8", errors="replace")
            details, status = f"{captured}\n{error}", -1
        with log_path.open("a") as stream:
            stream.write(f"\n--- attempt {attempt}: exit={status} ---\n{details}\n")
        if status == 0:
            record = {"url": CODE_URL, "branch": branch, "commit": git_output(target, "rev-parse", "HEAD"),
                      "method": "git"}
            return target, record
        message = f"Git 克隆失败（exit={status}）：\n{details.strip()}"
        failures.append(message)
        print(message, file=sys.stderr, flush=True)
        if "No space left on device" in details or "Permission denied" in details:
            raise RuntimeError(f"{message}\n请先修复磁盘/目录权限；完整日志：{log_path}")
        if attempt < attempts:
            time.sleep(min(5 * attempt, 15))
    raise GitCloneError(f"{failures[-1]}\n完整日志：{log_path}")


def download_code(directory, branch, attempts=3, method="auto"):
    if directory.exists():
        if not (directory / ".git").exists():
            source_path = directory / CODE_SOURCE_FILE
            if source_path.is_file():
                record = json.loads(source_path.read_text())
                if record.get("method") == "archive" and record.get("url") == CODE_URL:
                    if record.get("branch") != branch or not record.get("commit"):
                        raise RuntimeError(f"已有源码归档分支不匹配：{directory}；请换一个 --code-dir。")
                    print(f"复用已有官方源码归档：{directory}，commit={record['commit']}", flush=True)
                    return {**record, "directory": str(directory)}
            raise RuntimeError(f"源码目录已存在但不是完整的 Git/归档下载：{directory}；请换一个 --code-dir。")
        if shutil.which("git") is None:
            raise RuntimeError("已有目录为 Git 仓库，需要先安装 git 才能核验来源。")
        origin = git_output(directory, "remote", "get-url", "origin")
        if origin.removesuffix(".git") != CODE_URL.removesuffix(".git"):
            raise RuntimeError(f"已有源码目录的 origin 不是官方 T-Rex；请换一个 --code-dir：{directory}")
        existing_branch = git_output(directory, "branch", "--show-current")
        if existing_branch != branch:
            raise RuntimeError(
                f"已有目录分支为 {existing_branch!r}，请求分支为 {branch!r}；请使用不同的 --code-dir。"
            )
        print(f"复用已有源码，不覆盖本地改动：{directory}", flush=True)
        record = {"url": CODE_URL, "branch": branch, "method": "git",
                  "commit": git_output(directory, "rev-parse", "HEAD")}
    else:
        directory.parent.mkdir(parents=True, exist_ok=True)
        log_path = directory.parent / f"{directory.name}.download.log"
        with tempfile.TemporaryDirectory(prefix=f".{directory.name}-download-", dir=directory.parent) as temporary:
            staging = Path(temporary)
            if method != "archive" and shutil.which("git"):
                try:
                    source, record = clone_code(staging, branch, attempts, log_path)
                except GitCloneError:
                    if method == "git":
                        raise
                    print("Git 重试未成功，改用 GitHub 官方源码归档。", file=sys.stderr, flush=True)
                    source, record = download_code_archive(staging, branch, attempts)
            else:
                if method == "git":
                    raise RuntimeError("未找到 git；安装 git 或使用 --code-method archive。")
                source, record = download_code_archive(staging, branch, attempts)
            if directory.exists():
                raise RuntimeError(f"下载期间目标目录被其他进程创建：{directory}；保留现有目录。")
            atomic_json(source / CODE_SOURCE_FILE, record)
            source.rename(directory)
    record = {**record, "directory": str(directory)}
    print(f"源码 commit：{record['commit']}", flush=True)
    return record


def retry(operation, attempts, label):
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except (OSError, RuntimeError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None) or getattr(error, "code", None)
            if status in (401, 403, 404) or attempt == attempts:
                raise
            delay = min(5 * attempt, 30)
            print(f"{label}失败（{attempt}/{attempts}），{delay} 秒后继续：{error}", file=sys.stderr, flush=True)
            time.sleep(delay)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file_records(directory, records):
    """Validate a remote or saved file inventory without accessing the network."""
    if not isinstance(records, list) or not records:
        raise RuntimeError("文件清单为空，不能确认权重完整性。")
    verified = []
    names = set()
    for item in records:
        name, size, expected = item["file"], item["bytes"], item.get("sha256")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"无效的文件清单路径：{name}")
        if name in names:
            raise RuntimeError(f"文件清单包含重复项：{name}")
        names.add(name)
        path = directory / relative
        if not path.is_file() or (size is not None and path.stat().st_size != size):
            raise RuntimeError(f"文件缺失或大小不一致：{path}；请使用 --force-download 重新下载。")
        if expected:
            print(f"校验 SHA256：{relative}", flush=True)
            if sha256_file(path) != expected:
                raise RuntimeError(f"SHA256 校验失败：{path}；请使用 --force-download 重新下载。")
        verified.append({"file": name, "bytes": path.stat().st_size, "sha256": expected})
    return verified


def verify_files(directory, siblings):
    records = []
    for sibling in siblings:
        lfs = getattr(sibling, "lfs", None)
        expected = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        records.append({"file": sibling.rfilename, "bytes": getattr(sibling, "size", None), "sha256": expected})
    return verify_file_records(directory, records)


def print_checkpoint_directories(directory, records):
    for item in records:
        if Path(item["file"]).name == "model.pt":
            print(f"可加载的 checkpoint 目录：{(directory / item['file']).parent}", flush=True)


def load_hub(endpoint):
    mirror = urlsplit(endpoint).hostname == "hf-mirror.com"
    if mirror:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import HfApi
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "下载器需要 huggingface_hub。建议在独立下载环境安装：\n"
            "python3 -m venv /workspace/mnt/lingao/tmp/trex-download-env\n"
            "/workspace/mnt/lingao/tmp/trex-download-env/bin/pip install 'huggingface_hub>=0.36.2,<1'\n"
            "然后用 PYTHON_BIN=/workspace/mnt/lingao/tmp/trex-download-env/bin/python 运行本脚本。"
        ) from error
    # These official model repositories are public; mirror access does not need an account token.
    return HfApi(endpoint=endpoint, token=False if mirror else None), snapshot_download


def download_model(repo_id, args, api=None, snapshot_download=None):
    directory = args.weights_dir / repo_id.split("/")[-1]
    source_path = directory / "trex_download_source.json"
    revision = "main"
    if source_path.exists():
        saved = json.loads(source_path.read_text())
        if saved.get("repo_id") != repo_id or not saved.get("revision"):
            raise RuntimeError(f"已有权重来源记录不匹配：{source_path}；请使用不同的 --weights-dir。")
        revision = saved["revision"]
        if saved.get("status") == "complete" and not args.force_download and not args.check_remote:
            files = saved.get("files")
            if not files or not any(Path(item["file"]).name == "model.pt" for item in files):
                raise RuntimeError(f"完整性记录缺少权重文件清单：{source_path}；请使用 --force-download。")
            print(f"\n本地权重已有完整记录，直接离线校验：{directory}", flush=True)
            verify_file_records(directory, files)
            print("本地权重校验通过，已复用现有文件（未访问下载站点）。", flush=True)
            print_checkpoint_directories(directory, files)
            return {**saved, "directory": str(directory)}
    if api is None or snapshot_download is None:
        api, snapshot_download = load_hub(args.hf_endpoint)
    info = retry(lambda: api.model_info(repo_id, revision=revision, files_metadata=True, timeout=30),
                 args.retries, f"读取 {repo_id} 元数据（{args.hf_endpoint}）")
    if not info.sha or not info.siblings:
        raise RuntimeError(f"权重仓库缺少版本或文件清单：{repo_id}")
    expected_size = sum(getattr(item, "size", None) or 0 for item in info.siblings)
    print(f"\n权重：{repo_id}\n站点：{args.hf_endpoint}\n版本：{info.sha}\n目录：{directory}", flush=True)
    print(f"远端文件总大小：{expected_size / 1_000_000_000:.2f} GB；SDK 缓存支持重跑续传。", flush=True)
    record = {"repo_id": repo_id, "revision": info.sha, "directory": str(directory),
              "expected_bytes": expected_size, "endpoint": args.hf_endpoint, "status": "remote_available"}
    if args.check_remote:
        print(f"远端元数据检查通过：{len(info.siblings)} 个文件。", flush=True)
        return record
    record["status"] = "downloading"
    atomic_json(source_path, record)
    retry(lambda: snapshot_download(repo_id=repo_id, revision=info.sha, local_dir=str(directory),
                                    endpoint=args.hf_endpoint,
                                    token=False if urlsplit(args.hf_endpoint).hostname == "hf-mirror.com" else None,
                                    max_workers=args.max_workers, force_download=args.force_download),
          args.retries, f"下载 {repo_id}")
    record["files"] = verify_files(directory, info.siblings)
    record["status"] = "complete"
    record["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(source_path, record)
    print_checkpoint_directories(directory, record["files"])
    return record


def main(argv=None):
    args = parse_args(argv)
    repos = selected_models(args.weights)
    print("T-Rex 官方下载计划", flush=True)
    if not args.weights_only and not args.check_remote:
        print(f"源码获取方式：{args.code_method}；目录：{args.code_dir}", flush=True)
        if args.code_method != "archive":
            print(shlex.join(["git", "-c", "http.version=HTTP/1.1", "clone", "--depth", "1", "--branch",
                              args.branch, CODE_URL, str(args.code_dir)]), flush=True)
        else:
            print(f"GitHub 官方归档：{CODE_ARCHIVE}<commit>（分支 {args.branch}）", flush=True)
    for repo_id in repos:
        print(f"{args.hf_endpoint}/{repo_id} -> {args.weights_dir / repo_id.split('/')[-1]}", flush=True)
    if args.dry_run:
        print("DRY RUN：未联网，未创建下载目录。", flush=True)
        return 0
    manifest = {"code": None, "models": []}
    if not args.weights_only and not args.check_remote:
        manifest["code"] = download_code(args.code_dir, args.branch, args.retries, args.code_method)
    for repo_id in repos:
        manifest["models"].append(download_model(repo_id, args))
    if repos and not args.check_remote:
        atomic_json(args.weights_dir / "trex_download_manifest.json", manifest)
    print("\n远端元数据检查完成。" if args.check_remote else "\n下载与校验完成。", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n下载已中断；保留下载目录及 .cache 后运行相同命令继续。", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as error:
        print(f"\n操作失败：{error}\n已保留本地文件，请根据上方具体错误处理后重试。", file=sys.stderr)
        raise SystemExit(1) from None
