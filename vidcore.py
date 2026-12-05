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


# ---------- file kịch bản JSON (như M1.json) ----------
CAMERA = {
    "zoom_in": "the camera slowly pushes in",
    "zoom_out": "the camera slowly pulls back",
    "pan_right": "the camera slowly pans to the right",
    "pan_left": "the camera slowly pans to the left",
    "pan_up": "the camera slowly tilts upward",
    "pan_down": "the camera slowly tilts downward",
}


def camera_hint(effect):
    """'pan_right_crossfade' -> mô tả chuyển động máy quay bằng chữ (chỉ để gợi ý cho AI, không chạy ffmpeg)."""
    return CAMERA.get((effect or "").replace("_crossfade", ""), "")


def hms_to_sec(t):
    parts = [float(x) for x in str(t).split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def find_scenes_json():
    for dp, _, fs in os.walk("/kaggle/input"):
        for f in sorted(fs):
            if f.lower().endswith(".json"):
                p = os.path.join(dp, f)
                try:
                    d = json.load(open(p, encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(d, list) and d and isinstance(d[0], dict) and "image" in d[0]:
                    return p
    return ""


def scene_durations(scenes):
    """Thời lượng mỗi cảnh = từ lúc bắt đầu đến lúc cảnh kế bắt đầu (để không trôi lệch tiếng). Cảnh cuối: end - start."""
    out = []
    for i, sc in enumerate(scenes):
        st, en = hms_to_sec(sc["start"]), hms_to_sec(sc["end"])
        d = (hms_to_sec(scenes[i + 1]["start"]) - st) if i + 1 < len(scenes) else (en - st)
        out.append(d if d > 0 else max(en - st, 1.0))
    return out


# ---------- ghép nhiều đoạn thành 1 clip đủ độ dài ----------
def plan_segments(total_frames, seg_frames):
    """Chia đều thành các đoạn (mỗi đoạn tối đa seg_frames). Đoạn sau bắt đầu từ khung cuối đoạn trước
    (trùng 1 khung, sẽ bị cắt khi ghép)."""
    def up(x):  # làm tròn lên dạng 4n+1, tối thiểu 25 khung
        return max(25, ((x - 1 + 3) // 4) * 4 + 1)

    if total_frames <= seg_frames:
        return [up(total_frames)]
    n = -(-(total_frames - 1) // (seg_frames - 1))
    length = min(seg_frames, up(-(-(total_frames - 1) // n) + 1))
    return [length] * n


def ensure_ffmpeg():
    if not shutil.which("ffmpeg"):
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Không có ffmpeg và không cài được. Kiểm tra Internet đã bật.")


def last_frame_png(mp4, out_png):
    try:
        import av
        last = None
        with av.open(mp4) as c:
            for fr in c.decode(video=0):
                last = fr
        last.to_image().save(out_png)
    except Exception:
        ensure_ffmpeg()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.5", "-i", mp4,
                        "-update", "1", out_png], check=True)


def concat_segments(paths, total_frames, out_path):
    ensure_ffmpeg()
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for p in paths:
        cmd += ["-i", p]
    parts = []
    for k in range(len(paths)):
        trim = "trim=start_frame=1," if k > 0 else ""  # bỏ khung đầu bị trùng với khung cuối đoạn trước
        parts.append(f"[{k}:v]{trim}setpts=PTS-STARTPTS[v{k}]")
    labels = "".join(f"[v{k}]" for k in range(len(paths)))
    fc = (";".join(parts) + f";{labels}concat=n={len(paths)}:v=1:a=0[vc];"
          f"[vc]trim=end_frame={total_frames},setpts=PTS-STARTPTS[v]")
    cmd += ["-filter_complex", fc, "-map", "[v]", "-r", str(FPS), "-c:v", "libx264",
            "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", out_path]
    subprocess.run(cmd, check=True)


def render_job(n, job, quality, steps, segment_seconds, negative, motion_prompt):
    """Tạo 1 video cho 1 cảnh, nối nhiều đoạn nếu cảnh dài hơn một đoạn. Trả về (đường dẫn tạm, danh sách đoạn)."""
    from PIL import Image

    with Image.open(job["img"]) as im:
        w, h = pick_size(quality, *im.size)
    total_frames = int(round(job["seconds"] * FPS))
    segs = plan_segments(total_frames, frames_for(segment_seconds))
    prompt = ". ".join(x for x in (job.get("camera", ""), motion_prompt, job.get("scene", "")) if x)
    in_dir = os.path.join(COMFY_DIR, "input")
    ext = os.path.splitext(job["img"])[1].lower()
    first = f"kv_{n:03d}_0{ext}"
    shutil.copy(job["img"], os.path.join(in_dir, first))
    src_name, outs, temp_inputs = first, [], [first]
    for k, length in enumerate(segs):
        prefix = f"video/kv_{n:03d}_{k}"
        wf = build_workflow(src_name, prompt, negative, w, h, length, steps, random.randint(0, 2**32), prefix)
        info = wait(queue(wf))
        check_error(info)
        found = sorted(glob.glob(os.path.join(OUT_TMP, "video", f"kv_{n:03d}_{k}_*")))
        if not found:
            raise RuntimeError("không thấy file video đầu ra")
        outs.append(found[-1])
        if k < len(segs) - 1:
            src_name = f"kv_{n:03d}_{k + 1}.png"
            last_frame_png(found[-1], os.path.join(in_dir, src_name))
            temp_inputs.append(src_name)
    tmp_final = os.path.join(OUT_TMP, f"kv_{n:03d}_final.mp4")
    concat_segments(outs, total_frames, tmp_final)
    for p in outs:
        os.remove(p)
    for name in temp_inputs:
        try:
            os.remove(os.path.join(in_dir, name))
        except OSError:
            pass
    return tmp_final, segs, (w, h)


# ---------- chạy hàng loạt ----------
SEC_PER_FRAME = 3.6  # ước tính từ lần đo thực tế: 263 giây cho 73 khung hình ở 832x480, 20 steps


def run(image_dir="", scenes_json="auto", quality="chuan", segment_seconds=4, max_scene_seconds=0,
        steps=20, use_effect_as_camera=True, use_scene_prompt=True, motion_prompt="",
        clip_seconds=3, use_name_duration=True, scene_prompts="",
        negative=NEGATIVE, skip_existing=True, limit=0):
    images = find_images(image_dir)
    if not images:
        raise RuntimeError("Không thấy ảnh nào. Bấm Add Input để thêm dataset ảnh, hoặc điền IMAGE_DIR.")
    segment_seconds = max(2, min(5, segment_seconds))

    jpath = find_scenes_json() if scenes_json == "auto" else scenes_json
    jobs = []
    if jpath:
        scenes = json.load(open(jpath, encoding="utf-8"))
        log(f"Dùng kịch bản: {jpath} ({len(scenes)} cảnh)")
        by_name = {os.path.basename(p).lower(): p for p in images}
        for sc, dur in zip(scenes, scene_durations(scenes)):
            p = by_name.get(str(sc["image"]).lower())
            if not p:
                log(f"Cảnh {sc.get('scene')}: không thấy ảnh {sc['image']} trong dataset, bỏ qua")
                continue
            cam = camera_hint(sc.get("effect")) if use_effect_as_camera else ""
            jobs.append(dict(stem=os.path.splitext(sc["image"])[0], img=p, seconds=dur,
                             scene=sc.get("prompt", "") if use_scene_prompt else "",
                             camera=cam or "the camera slowly pushes in"))
    else:
        lines = [parse_line(l) for l in scene_prompts.splitlines() if l.strip()]
        if lines and len(lines) != len(images):
            log(f"Cảnh báo: có {len(lines)} prompt cảnh nhưng {len(images)} ảnh, bỏ qua prompt cảnh.")
            lines = []
        for i, p in enumerate(images):
            stem = os.path.splitext(os.path.basename(p))[0]
            jobs.append(dict(stem=stem, img=p, seconds=choose_seconds(stem, clip_seconds, use_name_duration),
                             scene=lines[i] if lines else "", camera="the camera slowly pushes in"))

    if max_scene_seconds:
        for j in jobs:
            j["seconds"] = min(j["seconds"], max_scene_seconds)
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        raise RuntimeError("Không có cảnh nào để chạy.")

    os.makedirs(FINAL_DIR, exist_ok=True)
    os.makedirs(os.path.join(COMFY_DIR, "input"), exist_ok=True)
    total = len(jobs)
    all_frames = sum(int(round(j["seconds"] * FPS)) for j in jobs)
    w0, h0 = SIZES[quality]
    est_h = all_frames * SEC_PER_FRAME * (w0 * h0 / (832 * 480)) * (steps / 20) / 3600
    log(f"{total} cảnh, tổng {all_frames / FPS:.0f} giây video. Chất lượng: {quality}, steps: {steps}, đoạn tối đa {segment_seconds}s.")
    log(f"Ước tính khoảng {est_h:.1f} giờ GPU (dựa trên tốc độ bạn đã đo; chỉ là ước lượng).")

    done, failed, frames_done, manifest, t_start = 0, [], 0, [], time.time()
    for n, job in enumerate(jobs, 1):
        stem = job["stem"]
        final = os.path.join(FINAL_DIR, stem + ".mp4")
        frames = int(round(job["seconds"] * FPS))
        if skip_existing and os.path.exists(final):
            log(f"[{n}/{total}] {stem}: đã có, bỏ qua")
            done += 1
            continue
        t0 = time.time()
        try:
            ensure_server()
            tmp_final, segs, (w, h) = render_job(n, job, quality, steps, segment_seconds, negative, motion_prompt)
            shutil.move(tmp_final, final)
            done += 1
            frames_done += frames
            remaining = sum(int(round(j["seconds"] * FPS)) for j in jobs[n:])
            eta = (time.time() - t_start) / max(1, frames_done) * remaining / 60
            manifest.append(dict(image=stem, video=stem + ".mp4", seconds=round(frames / FPS, 2), segments=segs))
            log(f"[{n}/{total}] {stem}.mp4  ({frames / FPS:.1f}s, {len(segs)} đoạn, {w}x{h}, mất {time.time() - t0:.0f}s, còn khoảng {eta:.0f} phút)")
        except Exception as e:
            failed.append(stem)
            log(f"[{n}/{total}] {stem}: LỖI - {e}")

    try:
        json.dump(manifest, open(os.path.join(FINAL_DIR, "manifest.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    except OSError:
        pass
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
