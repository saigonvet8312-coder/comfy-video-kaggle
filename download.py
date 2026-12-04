"""Tai file lon bang aria2c (nhieu luong song song), tu dong cai aria2 va co the tiep tuc khi bi ngat.
Neu aria2c khong dung duoc thi quay ve wget."""
import os, re, shutil, subprocess

_PROGRESS = re.compile(
    r"([\d.]+[KMGT]?i?B)/([\d.]+[KMGT]?i?B)\((\d+)%\).*?DL:([\d.]+[KMGT]?i?B)")


def _ensure_aria2():
    if shutil.which("aria2c"):
        return True
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], **quiet)
    if not shutil.which("aria2c"):
        subprocess.run(["apt-get", "update", "-qq"], **quiet)
        subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], **quiet)
    return bool(shutil.which("aria2c"))


def parse_progress(line):
    """-> (phan_tram, da_tai, tong, toc_do) hoac None"""
    m = _PROGRESS.search(line)
    if not m:
        return None
    return int(m.group(3)), m.group(1), m.group(2), m.group(4)


def fetch(url, tmp_path, on_progress=None):
    """Tai url vao tmp_path. Tra ve True neu tien trinh tai bao thanh cong."""
    if _ensure_aria2():
        # file do dang khong co file dieu khien .aria2 thi khong tiep tuc duoc -> tai lai tu dau
        if os.path.exists(tmp_path) and not os.path.exists(tmp_path + ".aria2"):
            os.remove(tmp_path)
        d, n = os.path.split(tmp_path)
        cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "1M", "-c",
               "--file-allocation=none", "--summary-interval=0", "--console-log-level=error",
               "--auto-file-renaming=false", "--allow-overwrite=true", "-d", d, "-o", n, url]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in proc.stdout:
                p = parse_progress(line)
                if p and on_progress:
                    on_progress(f"{p[0]}% ({p[1]}/{p[2]}, {p[3]}/s)")
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode == 0:
            return True
    # du phong: wget don luong
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return subprocess.run(["wget", "-q", "-O", tmp_path, url]).returncode == 0
