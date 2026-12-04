"""Tạo video từ ảnh bằng Wan 2.2 5B (ComfyUI), chạy hoàn toàn trên Kaggle.
Không dùng giao diện: chỉnh cấu hình ở ô 2 của notebook rồi chạy run(...)."""
import glob, json, os, random, re, shutil, subprocess, sys, time, urllib.request, uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from download import fetch
from naming import duration_from_name, parse_line


def _pick_root():
    for p in ("/kaggle/temp", "/tmp/kv"):  # vùng tạm: không tính vào giới hạn 20GB của /kaggle/working
        try:
            os.makedirs(p, exist_ok=True)
            if os.access(p, os.W_OK):
                return p
        except OSError:
            pass
    return "/tmp"


ROOT = _pick_root()
COMFY_DIR = os.path.join(ROOT, "ComfyUI")
OUT_TMP = os.path.join(ROOT, "comfy_out")
FINAL_DIR = "/kaggle/working/videos"
SERVER = "http://127.0.0.1:8188"

HF = "https://huggingface.co/Comfy-Org"
MODEL_FILES = [
    # (đường dẫn trong ComfyUI/models, link tải, dung lượng tối thiểu để coi là đầy đủ)
    ("diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
     f"{HF}/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", 9.0e9),
    ("text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     f"{HF}/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6.0e9),
    ("vae/wan2.2_vae.safetensors",
     f"{HF}/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors", 1.0e9),
]

# Prompt tiêu cực mặc định của workflow chính thức Wan 2.2
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
            "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
            "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

SIZES = {"nhe": (640, 352), "chuan": (832, 480), "cao": (1280, 704)}  # bội số của 32; ảnh dọc sẽ tự đảo
FPS = 24


def log(msg):
    print(msg, flush=True)


# ---------- cài đặt ----------
def setup():
    """Cài ComfyUI và tải model vào vùng tạm. Chạy lại nhiều lần vẫn được."""
    if not os.path.isdir(COMFY_DIR):
        subprocess.run(["git", "clone", "https://github.com/comfyanonymous/ComfyUI", COMFY_DIR], check=True)
    log("Đang cài thư viện ComfyUI...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    os.path.join(COMFY_DIR, "requirements.txt")], check=True)
    for rel, url, min_bytes in MODEL_FILES:
        path = os.path.join(COMFY_DIR, "models", rel)
        if os.path.exists(path) and os.path.getsize(path) >= min_bytes:
            log(f"Đã có {os.path.basename(path)}")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log(f"Đang tải {os.path.basename(path)} (~{min_bytes / 1e9:.0f}GB)...")
        tmp = path + ".tmp"
        last = [-10]

        def prog(t):
            pct = int(t.split("%")[0])
            if pct >= last[0] + 10:
                last[0] = pct
                log(f"  {t}")

        if os.path.exists(path):
            os.remove(path)
        ok = fetch(url, tmp, prog)
        if not ok or not os.path.exists(tmp) or os.path.getsize(tmp) < min_bytes:
            raise RuntimeError(f"Tải {rel} thất bại. Kiểm tra Internet đã bật trong Settings, rồi chạy lại ô này.")
        os.replace(tmp, path)
    log("Cài đặt xong.")


# ---------- server ComfyUI ----------
def server_alive():
    try:
        urllib.request.urlopen(f"{SERVER}/system_stats", timeout=5)
        return True
    except Exception:
        return False


def start_server():
    os.makedirs(OUT_TMP, exist_ok=True)
    logf = os.path.join(ROOT, "comfy.log")
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
         "--cuda-device", "0", "--output-directory", OUT_TMP],
        cwd=COMFY_DIR, stdout=open(logf, "w"), stderr=subprocess.STDOUT)
    for _ in range(100):
        if server_alive():
            return
        if proc.poll() is not None:
            tail = "".join(open(logf, errors="ignore").readlines()[-12:])
            raise RuntimeError("ComfyUI thoát sớm:\n" + tail)
        time.sleep(3)
    raise RuntimeError(f"Server ComfyUI không khởi động được sau 5 phút, xem {logf}")


def ensure_server():
    if not server_alive():
        log("Đang khởi động ComfyUI...")
        subprocess.run(["pkill", "-f", "main.py --listen 127.0.0.1 --port 8188"])
        time.sleep(3)
        start_server()


# ---------- workflow Wan 2.2 5B ảnh -> video (theo template chính thức của ComfyUI) ----------
def build_workflow(image_name, prompt, negative, width, height, length, steps, seed, prefix):
    return {
        "37": {"class_type": "UNETLoader",
               "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "38": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "48": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["37", 0], "shift": 8}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["38", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["38", 0]}},
        "56": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "55": {"class_type": "Wan22ImageToVideoLatent",
               "inputs": {"vae": ["39", 0], "start_image": ["56", 0],
                          "width": width, "height": height, "length": length, "batch_size": 1}},
        "3": {"class_type": "KSampler",
              "inputs": {"model": ["48", 0], "positive": ["6", 0], "negative": ["7", 0],
                         "latent_image": ["55", 0], "seed": seed, "steps": steps, "cfg": 5,
                         "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["39", 0]}},
        "57": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": FPS}},
        "58": {"class_type": "SaveVideo",
               "inputs": {"video": ["57", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }


def queue(wf):
    data = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(f"{SERVER}/prompt", data=data, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())["prompt_id"]


def wait(pid, timeout=2400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        hist = json.loads(urllib.request.urlopen(f"{SERVER}/history/{pid}").read())
        if pid in hist:
            return hist[pid]
        time.sleep(2)
    raise TimeoutError("Một clip chạy quá 40 phút, bỏ qua")


def check_error(info):
    st = info.get("status", {})
    if st.get("status_str") == "error":
        msgs = [m[1].get("exception_message", "") for m in st.get("messages", [])
                if m and m[0] == "execution_error"]
        raise RuntimeError("; ".join(x for x in msgs if x) or "ComfyUI báo lỗi khi chạy workflow")


# ---------- tiện ích ----------
def frames_for(seconds):
    return int(round(seconds * FPS / 4)) * 4 + 1  # số khung hình phải có dạng 4n+1


def pick_size(quality, img_w, img_h):
    w, h = SIZES[quality]
    return (h, w) if img_h > img_w else (w, h)


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def find_images(image_dir=""):
    roots = [image_dir] if image_dir else ["/kaggle/input"]
    exts = {".png", ".jpg", ".jpeg", ".webp"}

    def scan():
        out = []
        for r in roots:
            for dp, _, fs in os.walk(r):
                out += [os.path.join(dp, f) for f in fs if os.path.splitext(f)[1].lower() in exts]
        return out

    found = scan()
    if not found:  # dataset còn là file .zip -> giải nén
        import zipfile
        for r in roots:
            for dp, _, fs in os.walk(r):
                for f in fs:
                    if f.lower().endswith(".zip"):
                        dest = os.path.join(ROOT, "images")
                        zipfile.ZipFile(os.path.join(dp, f)).extractall(dest)
                        roots = [dest]
        found = scan()
    return sorted(found, key=natural_key)


def choose_seconds(stem, clip_seconds, use_name_duration):
    if use_name_duration:
        d = duration_from_name(stem)
        if d:
            return max(2.0, min(d, clip_seconds))
    return float(clip_seconds)


# ---------- chạy hàng loạt ----------
def run(image_dir="", quality="chuan", clip_seconds=3, use_name_duration=True, steps=20,
        motion_prompt="", scene_prompts="", negative=NEGATIVE, skip_existing=True, limit=0):
    from PIL import Image

    images = find_images(image_dir)
    if not images:
        raise RuntimeError("Không thấy ảnh nào. Bấm Add Input để thêm dataset ảnh, hoặc điền IMAGE_DIR.")
    if limit:
        images = images[:limit]

    scenes = [parse_line(l) for l in scene_prompts.splitlines() if l.strip()]
    if scenes and len(scenes) != len(images) and not limit:
        log(f"Cảnh báo: có {len(scenes)} prompt cảnh nhưng {len(images)} ảnh, bỏ qua prompt cảnh, chỉ dùng prompt chuyển động chung.")
        scenes = []
    if limit and scenes:
        scenes = scenes[:limit]

    os.makedirs(FINAL_DIR, exist_ok=True)
    os.makedirs(os.path.join(COMFY_DIR, "input"), exist_ok=True)
    total, done, failed, t_start = len(images), 0, [], time.time()
    log(f"Có {total} ảnh. Chất lượng: {quality}, steps: {steps}.")

    for n, img in enumerate(images, 1):
        stem = os.path.splitext(os.path.basename(img))[0]
        final = os.path.join(FINAL_DIR, stem + ".mp4")
        if skip_existing and os.path.exists(final):
            log(f"[{n}/{total}] {stem}: đã có, bỏ qua")
            done += 1
            continue
        t0 = time.time()
        try:
            ensure_server()
            sec = choose_seconds(stem, clip_seconds, use_name_duration)
            with Image.open(img) as im:
                w, h = pick_size(quality, *im.size)
            ext = os.path.splitext(img)[1].lower()
            src_name = f"kv_{n:03d}{ext}"
            shutil.copy(img, os.path.join(COMFY_DIR, "input", src_name))
            scene = scenes[n - 1] if scenes else ""
            prompt = f"{motion_prompt}. {scene}" if (motion_prompt and scene) else (motion_prompt or scene)
            prefix = f"video/kv_{n:03d}"
            wf = build_workflow(src_name, prompt, negative, w, h, frames_for(sec), steps,
                                random.randint(0, 2**32), prefix)
            info = wait(queue(wf))
            check_error(info)
            outs = sorted(glob.glob(os.path.join(OUT_TMP, "video", f"kv_{n:03d}_*")))
            if not outs:
                raise RuntimeError("không thấy file video đầu ra")
            shutil.move(outs[-1], final)
            done += 1
            spent = time.time() - t0
            eta = (time.time() - t_start) / max(1, n) * (total - n) / 60
            log(f"[{n}/{total}] {stem}.mp4  ({sec:.1f}s, {w}x{h}, mất {spent:.0f}s, còn khoảng {eta:.0f} phút)")
        except Exception as e:
            failed.append(stem)
            log(f"[{n}/{total}] {stem}: LỖI - {e}")

    log(f"Xong: {done}/{total} video trong {FINAL_DIR}. Lỗi: {len(failed)}" + (f" ({', '.join(failed)})" if failed else ""))
    base = os.path.join(os.path.dirname(FINAL_DIR), "videos")
    try:
        shutil.make_archive(base, "zip", FINAL_DIR)
    except Exception as e:
        log(f"(không tạo được file zip: {e})")
    else:
        try:
            from IPython.display import FileLink, display
            display(FileLink(base + ".zip"))
        except Exception:
            log(f"File zip: {base}.zip")
    return done, failed
