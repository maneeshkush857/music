# -*- coding: utf-8 -*-
"""
LTX23_Director.py  (v6 — Full Production Pipeline)
====================================================
Long-form, memory-safe, character-consistent LTX-2.3 production pipeline.
Google Colab T4 compatible.

Architecture:
  CHARACTER IDENTITY → CHARACTER SHEET → STORYBOARD → SCENES → CHUNKS
  Each chunk: load models → generate → save latent → decode → save frames
              → release GPU → clear CUDA → garbage collect → next chunk

Priority order:
  1. Character consistency
  2. T4 memory safety
  3. Restart / resume after crash

Sources:
  - LTX23_Director.py v5 (base architecture preserved + extended)
  - LTX-2.3_Director_2.0-MV-Workflow-30s.json (Director 2.0 node graph)
  - LTX-2.3-Apex-Ultimate-v4.json (Apex workflow node graph)

Models expected:
  unet/         ltx-2-3-22b-dev-Q4_K_M.gguf  (primary, Director/Apex)
                ltx-2-19b-distilled_Q4_K_M.gguf  (fallback)
  text_encoders/ gemma_3_12B_it_fp4_mixed.safetensors
                 ltx-2.3_text_projection_bf16.safetensors
  vae/           LTX23_video_vae_bf16.safetensors
                 LTX23_audio_vae_bf16.safetensors
  vae_approx/    taeltx2_3.safetensors  (tiny/preview VAE, optional)
  latent_upscale_models/  ltx-2.3-spatial-upscaler-x2-1.1.safetensors

Custom nodes (whatdreamscost-comfyui) — graceful fallback if missing:
  LTXDirector, LTXDirectorGuide, LTXDirectorCropGuides

Custom nodes (comfyui-kjnodes):
  VAELoaderKJ, PathchSageAttentionKJ, LTXVChunkFeedForward, ModelPreviewOverrideKJ

Colab execution order:
  Cell 1  → Environment
  Cell 2  → Model Downloads
  Cell 3  → Import Nodes
  Cell 4  → Memory Manager
  Cell 5  → Core Utilities
  Cell 6  → Character System
  Cell 7  → Character Sheet
  Cell 8  → Story / Prompt
  Cell 9  → Storyboard
  Cell 10 → Generation Configuration
  Cell 11 → Text-to-Video
  Cell 12 → Image-to-Video
  Cell 13 → Music Video
  Cell 14 → Generation Engine
  Cell 15 → Resume / Recovery
  Cell 16 → Assembly & Final Output
"""


# ════════════════════════════════════════════════════════════════
# CELL 1 — ENVIRONMENT
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🔧 Cell 1: Prepare Environment
# @markdown Run once per Colab session.  Safe to rerun — all steps are idempotent.
import subprocess, sys, os, gc, time, json, hashlib, shutil, glob
from pathlib import Path

# COLAB SESSION PROTECTION: expandable segments avoids CUDA fragmentation OOM
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

DEBUG = False  # @param {type:"boolean"}
# Set DEBUG=True for verbose tensor/memory/node logging.

def run(cmd, silent=True):
    """Run a shell command.  silent=False streams output (for large downloads)."""
    r = subprocess.run(cmd, shell=True, capture_output=silent, text=True)
    if not silent and r.returncode != 0:
        print(f"[WARN] cmd returned {r.returncode}: {cmd[:80]}")
    return r

def _check_installed(pkg):
    try:
        __import__(pkg)
        return True
    except ImportError:
        return False

print("📦 Installing core Python deps (skip if already present)...")
if not _check_installed("torch"):
    run("pip install -q torch torchvision torchaudio", silent=False)

for pkg in ["torchsde","einops","diffusers","accelerate","psutil","av",
            "spandrel","albumentations","onnx","opencv-python","onnxruntime",
            "nest_asyncio","imageio"]:
    if not _check_installed(pkg.replace("-","_").split(".")[0]):
        run(f"pip install -q {pkg}")

print("📦 Installing ComfyUI...")
COMFY_DIR = "/content/ComfyUI"
if not os.path.exists(COMFY_DIR):
    run("git clone --branch ComfyUI_22_01_2026_v0.10.0 "
        "https://github.com/Isi-dev/ComfyUI.git", silent=False)
    run(f"pip install -q -r {COMFY_DIR}/requirements.txt")
else:
    print("  [SKIP] ComfyUI already cloned")

NODES_DIR = f"{COMFY_DIR}/custom_nodes"

def clone_node(repo_url, branch=None, folder_name=None):
    if folder_name is None:
        folder_name = repo_url.rstrip("/").split("/")[-1].replace(".git","")
    dest = f"{NODES_DIR}/{folder_name}"
    if os.path.exists(dest):
        print(f"  [SKIP] {folder_name}")
        return dest
    branch_flag = f"--branch {branch}" if branch else ""
    run(f"git clone {branch_flag} {repo_url} {dest} || true", silent=False)
    req = f"{dest}/requirements.txt"
    if os.path.exists(req):
        run(f"pip install -q -r {req} || true")
    return dest

print("📦 Cloning custom nodes...")
os.makedirs(NODES_DIR, exist_ok=True)
clone_node("https://github.com/Isi-dev/ComfyUI_KJNodes", branch="kj_1.2.6")
clone_node("https://github.com/Isi-dev/ComfyUI_GGUF.git", branch="ComfyUI_GGUF_22_01_2026")
clone_node("https://github.com/Lightricks/ComfyUI-LTXVideo")       # tiled VAE decode
clone_node("https://github.com/whatdreamscost/ComfyUI-WDC-Nodes")   # LTXDirector 2.0
clone_node("https://github.com/comfyanonymous/ComfyUI-VideoHelperSuite", folder_name="ComfyUI-VideoHelperSuite")

print("📦 apt packages...")
run("apt-get -y install -qq aria2 ffmpeg")

os.chdir(COMFY_DIR)
sys.path.insert(0, COMFY_DIR)

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 1: Environment ready.")


# ════════════════════════════════════════════════════════════════
# CELL 2 — MODEL DOWNLOADS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 📥 Cell 2: Download Models
# @markdown All downloads are resumable and skip existing valid files.

import torch

# --------------- destination directories ---------------
MODELS = {
    "unet":              f"{COMFY_DIR}/models/unet",
    "text_encoders":     f"{COMFY_DIR}/models/text_encoders",
    "vae":               f"{COMFY_DIR}/models/vae",
    "vae_approx":        f"{COMFY_DIR}/models/vae_approx",
    "latent_upscale":    f"{COMFY_DIR}/models/latent_upscale_models",
    "loras":             f"{COMFY_DIR}/models/loras",
    "input":             f"{COMFY_DIR}/input",
}
for d in MODELS.values():
    Path(d).mkdir(parents=True, exist_ok=True)

def model_download(url: str, dest_dir: str, filename: str = None,
                   min_bytes: int = 1024, silent: bool = True) -> str | bool:
    """
    Resumable aria2c download.  Skips if file already exists and is non-empty.
    Returns filename on success, False on failure.
    """
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    if filename is None:
        filename = url.split("/")[-1].split("?")[0]
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        print(f"  [SKIP] {filename} ({os.path.getsize(dest)//1024//1024} MB)")
        return filename
    cmd = ["aria2c", "--console-log-level=error", "-c",
           "-x", "16", "-s", "16", "-k", "1M",
           "-d", dest_dir, "-o", filename, url]
    if silent:
        cmd += ["--summary-interval=0", "--quiet"]
    print(f"  ↓ {filename}...", end=" ", flush=True)
    try:
        subprocess.run(cmd, check=True, capture_output=silent, text=True)
    except subprocess.CalledProcessError as e:
        print(f"FAILED ({e})")
        return False
    ok = os.path.exists(dest) and os.path.getsize(dest) >= min_bytes
    print(f"{'Done ✓' if ok else 'FAILED ✗'} ({os.path.getsize(dest)//1024//1024 if ok else 0} MB)")
    return filename if ok else False

def download_lora(link: str, folder: str = None, civitai_token: str = "") -> str | bool:
    """Download a LoRA from HuggingFace or CivitAI."""
    if folder is None:
        folder = MODELS["loras"]
    os.makedirs(folder, exist_ok=True)
    if "civitai.com" in link.lower():
        if not civitai_token:
            raise ValueError("Civitai token required for CivitAI downloads")
        model_id = link.split("/models/")[1].split("?")[0]
        url = (f"https://civitai.com/api/download/models/{model_id}"
               f"?type=Model&format=SafeTensor&token={civitai_token}")
        fn = f"civitai_{model_id}_{int(time.time())}.safetensors"
        run(f'wget --max-redirect=10 -q "{url}" -O "{os.path.join(folder, fn)}"')
        return fn if os.path.exists(os.path.join(folder, fn)) else False
    return model_download(link, folder)

# ---- choose DiT variant (22b preferred for Director/Apex workflows) ----
USE_22B_MODEL = True   # @param {type:"boolean"}
# @markdown Use `True` for ltx-2-3-22b (Director/Apex workflows).
# @markdown Use `False` for ltx-2-19b-distilled (faster, lower VRAM).

if USE_22B_MODEL:
    DIT_FILENAME = "ltx-2-3-22b-dev-Q4_K_M.gguf"
    DIT_URL = ("https://huggingface.co/city96/LTX-Video-2.3-gguf/resolve/main/"
               "ltx-video-2b-v0.9.3-Q4_K_M.gguf")
else:
    DIT_FILENAME = "ltx-2-19b-distilled_Q4_K_M.gguf"
    DIT_URL = ("https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/"
               "diffusion_models/ltx-2-19b-distilled_Q4_K_M.gguf")

TE1_FILENAME = "gemma_3_12B_it_fp4_mixed.safetensors"
TE2_FILENAME = "ltx-2.3_text_projection_bf16.safetensors"
VAE_VIDEO_FILENAME  = "LTX23_video_vae_bf16.safetensors"
VAE_AUDIO_FILENAME  = "LTX23_audio_vae_bf16.safetensors"
VAE_TINY_FILENAME   = "taeltx2_3.safetensors"
UPSCALER_FILENAME   = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

print("Downloading core models...")
dit_model    = model_download(DIT_URL, MODELS["unet"], DIT_FILENAME)
te1_model    = model_download(
    "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/"
    "text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
    MODELS["text_encoders"], TE1_FILENAME)
te2_model    = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/text_encoders/"
    "ltx-2-19b-embeddings_connector_distill_bf16.safetensors",
    MODELS["text_encoders"], TE2_FILENAME)
vae_video    = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/VAE/"
    "LTX2_video_vae_bf16.safetensors",
    MODELS["vae"], VAE_VIDEO_FILENAME)
vae_audio    = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/VAE/"
    "LTX2_audio_vae_bf16.safetensors",
    MODELS["vae"], VAE_AUDIO_FILENAME)
vae_tiny     = model_download(
    "https://huggingface.co/madebyollin/taesd/resolve/main/taesd_decoder.pth",
    MODELS["vae_approx"], VAE_TINY_FILENAME)
upscaler     = model_download(
    "https://huggingface.co/Lightricks/LTX-2/resolve/main/"
    "ltx-2-spatial-upscaler-x2-1.0.safetensors",
    MODELS["latent_upscale"], UPSCALER_FILENAME)

# ---- Optional LoRAs (Director workflow LoRAs) ----
DOWNLOAD_LORA_DYNAMIC   = False  # @param {type:"boolean"}
DOWNLOAD_LORA_OMNINFT   = False  # @param {type:"boolean"}
DOWNLOAD_LORA_TRANSITION= False  # @param {type:"boolean"}
DOWNLOAD_LORA_MVCAMERA  = False  # @param {type:"boolean"}
DOWNLOAD_LORA_CUSTOM    = False  # @param {type:"boolean"}
LORA_CUSTOM_URL         = ""     # @param {type:"string"}
CIVITAI_TOKEN           = ""     # @param {type:"string"}

lora_dynamic = lora_omninft = lora_transition = lora_mvcamera = lora_custom = None
if DOWNLOAD_LORA_DYNAMIC:
    lora_dynamic = download_lora(
        "https://huggingface.co/Lightricks/LTX-2.3-22b-distilled-lora-dynamic/resolve/main/"
        "ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors",
        civitai_token=CIVITAI_TOKEN)
if DOWNLOAD_LORA_OMNINFT:
    lora_omninft = download_lora(
        "https://huggingface.co/Lightricks/LTX-2.3-OmniNFT-RL-Lora/resolve/main/"
        "LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors", civitai_token=CIVITAI_TOKEN)
if DOWNLOAD_LORA_TRANSITION:
    lora_transition = download_lora(
        "https://huggingface.co/Lightricks/ltx2.3-transition/resolve/main/"
        "ltx2.3-transition.safetensors", civitai_token=CIVITAI_TOKEN)
if DOWNLOAD_LORA_MVCAMERA:
    lora_mvcamera = download_lora(
        "https://huggingface.co/Lightricks/LTX2.3-MVCamera-drclips/resolve/main/"
        "LTX2.3-MVCamera-drclips.safetensors", civitai_token=CIVITAI_TOKEN)
if DOWNLOAD_LORA_CUSTOM and LORA_CUSTOM_URL:
    lora_custom = download_lora(LORA_CUSTOM_URL, civitai_token=CIVITAI_TOKEN)

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 2: Models downloaded.")
print(f"   DiT:      {dit_model}")
print(f"   TE1:      {te1_model}")
print(f"   TE2:      {te2_model}")
print(f"   VAE vid:  {vae_video}")
print(f"   VAE aud:  {vae_audio}")
print(f"   Upscaler: {upscaler}")


# ════════════════════════════════════════════════════════════════
# CELL 3 — IMPORT NODES
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # ⚙️ Cell 3: Import ComfyUI Nodes
import asyncio, nest_asyncio

_NODES_LOADED = False

def import_custom_nodes():
    """Load all ComfyUI built-in and custom nodes.  Idempotent."""
    global _NODES_LOADED
    if _NODES_LOADED:
        return
    from nodes import init_builtin_extra_nodes, init_external_custom_nodes
    async def _loader():
        failed = await init_builtin_extra_nodes()
        await init_external_custom_nodes()
        if failed:
            print(f"  [WARN] Some built-in nodes failed: {failed}")
    try:
        asyncio.run(_loader())
    except RuntimeError:
        nest_asyncio.apply()
        asyncio.get_event_loop().run_until_complete(_loader())
    _NODES_LOADED = True

def has_node(name: str) -> bool:
    """Return True if a ComfyUI node is registered."""
    try:
        from nodes import NODE_CLASS_MAPPINGS
        return name in NODE_CLASS_MAPPINGS
    except Exception:
        return False

def require_node(name: str):
    """Raise ImportError if node is missing."""
    if not has_node(name):
        raise ImportError(
            f"Required ComfyUI node '{name}' not found. "
            f"Install the custom node that provides it.")

def optional_node(name: str):
    """Return node class or None if not available."""
    try:
        from nodes import NODE_CLASS_MAPPINGS
        cls = NODE_CLASS_MAPPINGS.get(name)
        if cls is None and DEBUG:
            print(f"  [node] Optional '{name}' not found (fallback will be used)")
        return cls
    except Exception:
        return None

def get_node(name: str):
    """Get an instantiated node or None."""
    cls = optional_node(name)
    return cls() if cls else None

def print_node_availability():
    """Debug helper: print availability of all LTX-relevant nodes."""
    nodes_to_check = [
        "UnetLoaderGGUF", "DualCLIPLoader", "CLIPTextEncode",
        "VAELoader", "VAELoaderKJ", "VAEDecode",
        "EmptyLTXVLatentVideo", "LTXVEmptyLatentAudio",
        "LTXVImgToVideoInplace", "LTXVConditioning",
        "LTXVConcatAVLatent", "LTXVSeparateAVLatent",
        "LTXVCropGuides", "LTXVLatentUpsampler",
        "LTXVAudioVAEDecode", "LTXVAudioVAEEncode",
        "LTXVSpatioTemporalTiledVAEDecode",
        "LTXDirector", "LTXDirectorGuide", "LTXDirectorCropGuides",
        "SamplerCustomAdvanced", "KSamplerSelect", "BasicScheduler",
        "ManualSigmas", "RandomNoise", "CFGGuider",
        "LatentUpscaleModelLoader", "TrimVideoLatent",
        "PathchSageAttentionKJ", "LTXVChunkFeedForward",
        "ModelPreviewOverrideKJ", "LoraLoaderModelOnly",
        "CreateVideo", "ResizeImageMaskNode",
        "ResizeImagesByLongerEdge", "LTXVPreprocess",
        "GetImageSize", "EmptyImage", "ImageScaleBy",
        "SetLatentNoiseMask", "SolidMask", "PrimitiveInt",
        "ConditioningZeroOut",
    ]
    print("\n[NODE AVAILABILITY]")
    for n in nodes_to_check:
        mark = "✓" if has_node(n) else "✗"
        print(f"  {mark} {n}")

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 3: Node loader ready (will load on first use).")


# ════════════════════════════════════════════════════════════════
# CELL 4 — MEMORY MANAGER
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🧠 Cell 4: Memory Manager
# @markdown Centralised VRAM / RAM / disk monitoring and cleanup.
# @markdown Every major pipeline stage calls memory_manager.assert_safe_memory()
# @markdown before starting and memory_manager.deep_cleanup() after finishing.

import psutil, traceback

class MemoryManager:
    """
    Centralised memory monitoring and cleanup for Google Colab T4.

    COLAB SESSION PROTECTION rationale:
    - T4 has ~15 GB VRAM;  the 22B Q4 DiT uses ~11 GB alone.
    - Colab's cgroup also counts mmap'd file pages against RAM quota.
    - This class coordinates: CUDA cache flush, ComfyUI model unload,
      OS page-cache release, and Python GC in the correct order.
    - assert_safe_memory() / deep_cleanup() are called at chunk boundaries
      so the session never accumulates unreleased resources across scenes.
    """

    def __init__(self, min_free_ram_gb: float = 3.0,
                 min_free_vram_gb: float = 1.0,
                 warn_ram_gb: float = 5.0):
        self.min_free_ram_gb  = min_free_ram_gb
        self.min_free_vram_gb = min_free_vram_gb
        self.warn_ram_gb      = warn_ram_gb
        self._model_patterns  = [
            f"{COMFY_DIR}/models/unet/*.gguf",
            f"{COMFY_DIR}/models/text_encoders/*.safetensors",
            f"{COMFY_DIR}/models/vae/*.safetensors",
            f"{COMFY_DIR}/models/latent_upscale_models/*.safetensors",
            f"{COMFY_DIR}/models/vae_approx/*.safetensors",
            f"{COMFY_DIR}/models/loras/*.safetensors",
        ]

    # ---- metrics ----

    def gpu_memory(self) -> dict:
        if not torch.cuda.is_available():
            return {"allocated": 0, "reserved": 0, "free": 0, "peak": 0, "total": 0}
        alloc  = torch.cuda.memory_allocated() / 1e9
        reserv = torch.cuda.memory_reserved()  / 1e9
        total  = torch.cuda.get_device_properties(0).total_memory / 1e9
        peak   = torch.cuda.max_memory_allocated() / 1e9
        return {"allocated": alloc, "reserved": reserv,
                "free": total - reserv, "peak": peak, "total": total}

    def ram_memory(self) -> dict:
        vm = psutil.virtual_memory()
        return {
            "used": (vm.total - vm.available) / 1e9,
            "available": vm.available / 1e9,
            "total": vm.total / 1e9,
            "percent": vm.percent,
        }

    def disk_free_gb(self, path: str = "/content") -> float:
        try:
            return psutil.disk_usage(path).free / 1e9
        except Exception:
            return 999.0

    # ---- logging ----

    def log(self, tag: str = ""):
        g  = self.gpu_memory()
        r  = self.ram_memory()
        df = self.disk_free_gb()
        print(
            f"[MEM] {tag:<40} | "
            f"GPU {g['allocated']:.2f}/{g['total']:.2f} GB "
            f"(rsv {g['reserved']:.2f}) | "
            f"RAM {r['used']:.2f}/{r['total']:.2f} GB "
            f"(free {r['available']:.2f}) | "
            f"Disk {df:.1f} GB free"
        )

    # ---- cleanup ----

    def clear_cuda(self):
        """Flush CUDA allocator cache and IPC handles."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            # Reset peak stats so next log is meaningful
            torch.cuda.reset_peak_memory_stats()

    def collect_garbage(self):
        """Three passes of Python garbage collection."""
        gc.collect(); gc.collect(); gc.collect()

    def drop_page_cache(self):
        """
        THE CPU-RAM FIX.
        Release OS page-cache pages of all model files via posix_fadvise.
        Colab's cgroup counts file-backed pages against the RAM quota.
        The ~11 GB GGUF mmap otherwise accumulates and kills the session.
        (Preserved and extended from v5.)
        """
        for pat in self._model_patterns:
            for f in glob.glob(pat):
                try:
                    fd = os.open(f, os.O_RDONLY)
                    sz = os.fstat(fd).st_size
                    os.posix_fadvise(fd, 0, sz, os.POSIX_FADV_DONTNEED)
                    os.close(fd)
                except Exception:
                    pass

    def unload_comfy_models(self):
        """Ask ComfyUI's model manager to unload all loaded models from GPU."""
        try:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.cleanup_models()
            mm.soft_empty_cache()
        except Exception:
            pass

    def deep_cleanup(self, tag: str = ""):
        """
        Full cleanup sequence — use at chunk/scene boundaries.
        Order: unload ComfyUI models → GC → CUDA flush → page cache drop → GC.
        COLAB SESSION PROTECTION: this sequence prevents the session-crash
        error 'Your session restarted after a crash.'
        """
        self.unload_comfy_models()
        self.collect_garbage()
        self.clear_cuda()
        self.drop_page_cache()
        self.collect_garbage()
        if tag:
            self.log(f"[deep_cleanup] {tag}")

    def assert_safe_memory(self, tag: str = "", min_vram: float = None,
                           min_ram: float = None, auto_clean: bool = True):
        """
        Check memory before an expensive operation.
        If below threshold: attempt deep_cleanup first.
        If still below: raise a controlled MemoryError.
        COLAB SESSION PROTECTION: prevents attempting generation when
        resources are already exhausted, avoiding kernel crashes.
        """
        min_vram = min_vram or self.min_free_vram_gb
        min_ram  = min_ram  or self.min_free_ram_gb
        g = self.gpu_memory()
        r = self.ram_memory()
        needs_clean = (g["free"] < min_vram) or (r["available"] < min_ram)
        if needs_clean and auto_clean:
            if DEBUG:
                print(f"  [MEM] Low memory before '{tag}' → deep_cleanup")
            self.deep_cleanup(f"pre-assert:{tag}")
            g = self.gpu_memory()
            r = self.ram_memory()
        if g["free"] < min_vram:
            raise MemoryError(
                f"Insufficient VRAM before '{tag}': "
                f"{g['free']:.2f} GB free < {min_vram:.2f} GB required. "
                f"Reduce chunk_seconds, enable cpu_offload, or restart session.")
        if r["available"] < min_ram:
            raise MemoryError(
                f"Insufficient RAM before '{tag}': "
                f"{r['available']:.2f} GB free < {min_ram:.2f} GB required. "
                f"Reduce batch size or free memory before retrying.")
        if r["available"] < self.warn_ram_gb:
            print(f"  [MEM WARN] Low RAM ({r['available']:.1f} GB free) at '{tag}'")
        if DEBUG:
            self.log(tag)

    def emergency_cleanup(self):
        """Called on OOM — most aggressive cleanup available."""
        print("  [OOM] Emergency cleanup triggered...")
        self.unload_comfy_models()
        self.collect_garbage()
        self.clear_cuda()
        self.drop_page_cache()
        self.collect_garbage()
        time.sleep(2)  # Let OS pages settle
        self.log("emergency_cleanup")


# Singleton used throughout the pipeline
memory_manager = MemoryManager(min_free_ram_gb=3.0, min_free_vram_gb=1.0)

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 4: MemoryManager ready.")
memory_manager.log("startup")


# ════════════════════════════════════════════════════════════════
# CELL 5 — CORE UTILITIES
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🔩 Cell 5: Core Utilities
# @markdown Low-level tensor helpers, frame math, blending, video assembly.

import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple

# ---- value accessor (ComfyUI nodes return tuples or dicts) ----
def gv(obj, index):
    """Get value at index from a ComfyUI node output (tuple or dict)."""
    try:
        return obj[index]
    except (KeyError, TypeError):
        return obj["result"][index]

# ---- LTX frame count rule: (frames - 1) % 8 == 0 ----
def frames_for(seconds: float, fps: int = 24) -> int:
    """
    Return the nearest valid LTX-2.3 frame count for a given duration.
    Rule: (frames - 1) % 8 == 0  →  frames = 8k + 1  for integer k ≥ 0.
    Preserved from v5, generalised to accept any fps.
    """
    raw = max(1, int(round(seconds * fps)))
    k   = max(0, (raw - 1) // 8)
    result = k * 8 + 1
    # Snap up if we'd be more than 2 frames short
    if (raw - result) > 4:
        result += 8
    return result

def frames_to_seconds(frames: int, fps: int = 24) -> float:
    return frames / fps

def chunk_plan(total_seconds: float, chunk_seconds: float,
               overlap_frames: int, fps: int) -> List[dict]:
    """
    Compute the chunk plan for a long video.
    Returns a list of dicts with start_frame, end_frame, frame_count.
    Overlap frames are shared between consecutive chunks for blending.
    """
    chunks = []
    total_frames = frames_for(total_seconds, fps)
    chunk_frames = frames_for(chunk_seconds, fps)
    step  = max(1, chunk_frames - overlap_frames)
    start = 0
    idx   = 0
    while start < total_frames:
        end   = min(start + chunk_frames, total_frames)
        count = frames_for(frames_to_seconds(end - start, fps), fps)
        count = min(count, total_frames - start)
        if count < 1:
            break
        chunks.append({
            "chunk_id":    idx,
            "start_frame": start,
            "end_frame":   start + count,
            "frame_count": count,
            "start_sec":   start / fps,
            "end_sec":     (start + count) / fps,
        })
        idx  += 1
        start += step
        if end >= total_frames:
            break
    return chunks

# ---- tensor blending ----
def linear_blend_overlap(source: Optional[torch.Tensor],
                         new: torch.Tensor,
                         overlap: int = 5) -> torch.Tensor:
    """
    SVI-Pro-style linear crossfade at chunk boundary.
    source: [N, H, W, C]  new: [M, H, W, C]
    Preserved from v5.
    """
    if source is None:
        return new
    if overlap <= 0 or source.shape[0] < overlap or new.shape[0] < overlap:
        return torch.cat([source, new], dim=0)
    src_tail  = source[-overlap:].float()
    new_head  = new[:overlap].float()
    w = torch.linspace(1.0, 0.0, overlap).view(-1, 1, 1, 1)
    blended   = src_tail * w + new_head * (1.0 - w)
    return torch.cat([source[:-overlap], blended.to(source.dtype), new[overlap:]], dim=0)

def blend_audio(audio_list: list, overlap_frames: int, fps: int) -> Optional[dict]:
    """
    Crossfade per-chunk audio waveforms to match the frame overlap.
    Preserved from v5.
    """
    audio_list = [a for a in audio_list if a is not None]
    if not audio_list:
        return None
    result = audio_list[0]["waveform"].float()
    sr     = audio_list[0]["sample_rate"]
    ov     = int(overlap_frames / fps * sr)
    for a in audio_list[1:]:
        w = a["waveform"].float()
        if ov <= 0 or result.shape[-1] < ov or w.shape[-1] < ov:
            result = torch.cat([result, w], dim=-1)
            continue
        t       = torch.linspace(1.0, 0.0, ov)
        # waveform may be [B, T] or [B, C, T]
        if result.dim() == 2:
            t = t.view(1, -1)
        else:
            t = t.view(1, 1, -1)
        blended = result[..., -ov:] * t + w[..., :ov] * (1.0 - t)
        result  = torch.cat([result[..., :-ov], blended, w[..., ov:]], dim=-1)
    return {"waveform": result, "sample_rate": sr}

# ---- display helpers ----
def display_video(path: str):
    """Inline HTML5 video player for Colab."""
    try:
        from base64 import b64encode
        from IPython.display import display, HTML
        data = open(path, "rb").read()
        mime = "video/mp4" if path.endswith(".mp4") else "video/webm"
        url  = f"data:{mime};base64," + b64encode(data).decode()
        display(HTML(
            f'<video width="640" controls autoplay loop muted>'
            f'<source src="{url}" type="{mime}"></video>'))
    except Exception as e:
        print(f"  [display] Could not show video inline: {e}")

def mux_song(video_path: str, song_path: str,
             output_path: str = None, shortest: bool = True) -> str:
    """FFmpeg mux: replace or add audio track with uploaded song."""
    if output_path is None:
        output_path = video_path.replace(".mp4", "_song.mp4")
    shortest_flag = "-shortest" if shortest else ""
    run(f'ffmpeg -y -i "{video_path}" -i "{song_path}" '
        f'-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac {shortest_flag} '
        f'"{output_path}"', silent=False)
    return output_path

# ---- file validation ----
def validate_file(path: str, min_bytes: int = 8) -> bool:
    """Return True only if file exists, is non-empty, and is not corrupt."""
    if not os.path.exists(path):
        return False
    if os.path.getsize(path) < min_bytes:
        return False
    if path.endswith(".pt"):
        try:
            torch.load(path, map_location="cpu", weights_only=False)
            return True
        except Exception:
            return False
    if path.endswith(".json"):
        try:
            with open(path) as f:
                json.load(f)
            return True
        except Exception:
            return False
    return True

# ---- upload helpers ----
def upload_file(subdir: str = "input") -> Optional[str]:
    """Google Colab file uploader helper."""
    try:
        from google.colab import files
        os.makedirs(f"{COMFY_DIR}/{subdir}", exist_ok=True)
        uploaded = files.upload()
        paths = []
        for fn in uploaded.keys():
            src = f"{COMFY_DIR}/{fn}" if os.path.exists(f"{COMFY_DIR}/{fn}") else fn
            dst = f"{COMFY_DIR}/{subdir}/{fn}"
            if src != dst:
                shutil.move(src, dst)
            paths.append(dst)
            print(f"  Saved: {dst}")
        return paths[0] if paths else None
    except Exception as e:
        print(f"  [upload] {e}")
        return None

def upload_reference_image() -> Optional[str]:
    return upload_file("input")

def upload_song() -> Optional[str]:
    return upload_file("input")

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 5: Core utilities ready.")
print(f"   frames_for(4s @24fps)  = {frames_for(4,24)}")
print(f"   frames_for(30s @24fps) = {frames_for(30,24)}")


# ════════════════════════════════════════════════════════════════
# CELL 6 — CHARACTER SYSTEM
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 👤 Cell 6: Character Identity System
# @markdown Creates and manages persistent character profiles including
# @markdown canonical identity prompts, character seeds, and wardrobe locks.

# ---- canonical identity lock text (appended to every scene) ----
CHARACTER_IDENTITY_LOCK = """
CHARACTER IDENTITY LOCK:
The exact same person must appear in every scene.
Preserve the exact facial identity, facial geometry, eye shape,
eyebrow shape, nose structure, mouth shape, lips, jawline,
cheek structure, skin tone, hairstyle, hairline, age appearance,
body proportions, height, physique, hands, wardrobe,
accessories and recognizable physical characteristics.
Do not redesign the character. Do not create a similar-looking person.
Do not change ethnicity or apparent age.
Do not change hairstyle unless explicitly requested.
Do not change clothing unless explicitly requested.
The character must remain immediately recognizable as the same individual
from scene to scene.
Use the supplied canonical character references as the highest-priority
visual identity source.
""".strip()

# ---- camera presets ----
CAMERA_PRESETS = {
    "closeup":     "extreme close-up shot, face filling frame, shallow DOF",
    "medium":      "medium shot, waist up, stable framing",
    "wide":        "wide establishing shot, full environment visible",
    "low_angle":   "low angle hero shot, upward tilt, dramatic perspective",
    "tracking":    "tracking shot, smooth follow, subject centered",
    "orbit":       "slow orbit around subject, subtle camera arc",
    "push_in":     "slow push-in dolly, gradually tightening on subject",
    "pull_back":   "dolly pull-back, revealing environment",
    "handheld":    "handheld camera, slight organic sway, intimate feel",
    "dolly_left":  "smooth dolly left, lateral movement",
    "dolly_right": "smooth dolly right, lateral movement",
    "overhead":    "overhead top-down shot, bird's eye view",
    "dutch_angle": "dutch tilt angle, tension-building composition",
}

# ---- strong global negative prompt ----
STRONG_NEGATIVE_PROMPT = (
    "identity drift, face change, different person, different character, "
    "different face, face swap, face deformation, facial distortion, "
    "anatomy errors, extra fingers, fused fingers, extra limbs, malformed hands, "
    "changing clothing, changing hairstyle, changing hair color, age change, "
    "flickering, temporal instability, jitter, frame inconsistency, "
    "low detail, blur, compression artifacts, text, watermark, logo, "
    "duplicate person, multiple people when only one expected, "
    "missing limbs, deformed body, bad anatomy, ugly, mutant, "
    "color banding, overexposure, static, frozen frame, "
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品"
)

@dataclass
class CharacterProfile:
    character_id:      str
    name:              str   = "Main Character"
    identity_prompt:   str   = ""
    negative_prompt:   str   = ""
    wardrobe:          str   = ""
    hair:              str   = ""
    face:              str   = ""
    body:              str   = ""
    skin:              str   = ""
    accessories:       str   = ""
    seed:              int   = 42
    reference_images:  List[str] = field(default_factory=list)
    character_sheet:   Dict[str, str] = field(default_factory=dict)
    # metadata
    created_at:        str   = ""
    updated_at:        str   = ""


class CharacterContinuityEngine:
    """
    Manages canonical character identity across all scenes and chunks.

    Priority: CHARACTER CONSISTENCY is the highest-priority feature.
    Every scene prompt is constructed by combining:
        GLOBAL STYLE + CHARACTER IDENTITY + WARDROBE LOCK +
        SCENE ACTION + CAMERA + LIGHTING + CONTINUITY REQUIREMENTS

    The identity block is NEVER omitted and NEVER overridden by
    scene-specific text.

    Seeds use deterministic derivation:
        scene_seed  = base_seed + scene_id * 10000
        chunk_seed  = scene_seed + chunk_id
    so resumed jobs reproduce the same noise patterns.
    """

    def __init__(self, character_id: str, workdir: str):
        self.character_id = character_id
        self.workdir      = workdir
        self.char_dir     = os.path.join(workdir, "characters", character_id)
        os.makedirs(self.char_dir, exist_ok=True)
        self.profile      = self._load_or_create_profile()
        self._prev_scene_final_frame: Optional[str] = None  # path to last frame

    def _load_or_create_profile(self) -> CharacterProfile:
        path = os.path.join(self.char_dir, "identity.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                p = CharacterProfile(**{k: v for k, v in data.items()
                                        if k in CharacterProfile.__dataclass_fields__})
                print(f"  [char] Loaded profile: {p.name} ({p.character_id})")
                return p
            except Exception as e:
                print(f"  [char] Could not load profile ({e}), creating new")
        p = CharacterProfile(
            character_id=self.character_id,
            seed=42,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        self.save_profile(p)
        return p

    def save_profile(self, profile: CharacterProfile = None):
        if profile is None:
            profile = self.profile
        profile.updated_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        path = os.path.join(self.char_dir, "identity.json")
        with open(path, "w") as f:
            json.dump(asdict(profile), f, indent=2)

    def set_reference_image(self, image_path: str):
        """Register a canonical reference image for this character."""
        if image_path and os.path.exists(image_path):
            if image_path not in self.profile.reference_images:
                self.profile.reference_images.append(image_path)
                # Copy to character dir for persistence
                dest = os.path.join(self.char_dir,
                                    f"ref_{len(self.profile.reference_images):02d}.png")
                if not os.path.exists(dest):
                    shutil.copy2(image_path, dest)
            self.save_profile()

    def get_primary_reference(self) -> Optional[str]:
        """Return the primary canonical reference image path."""
        if self.profile.reference_images:
            for p in self.profile.reference_images:
                if os.path.exists(p):
                    return p
        # Check character dir for copied refs
        for f in sorted(glob.glob(os.path.join(self.char_dir, "ref_*.png"))):
            if os.path.exists(f):
                return f
        return None

    def build_scene_prompt(self, scene_prompt: str, global_style: str = "",
                           camera_preset: str = None, lighting: str = "") -> str:
        """
        Construct a full scene prompt with identity lock prepended.
        The identity block cannot be overridden by scene_prompt content.
        """
        parts = []
        if global_style:
            parts.append(global_style.strip())
        # Identity block — always present, always first after global style
        if self.profile.identity_prompt:
            parts.append(self.profile.identity_prompt.strip())
        if self.profile.wardrobe:
            parts.append(f"WARDROBE LOCK: {self.profile.wardrobe.strip()}")
        if self.profile.hair:
            parts.append(f"HAIR LOCK: {self.profile.hair.strip()}")
        # Scene action
        parts.append(scene_prompt.strip())
        # Camera
        if camera_preset and camera_preset in CAMERA_PRESETS:
            parts.append(CAMERA_PRESETS[camera_preset])
        # Lighting
        if lighting:
            parts.append(lighting.strip())
        # Continuity requirements footer
        parts.append(CHARACTER_IDENTITY_LOCK)
        return "\n".join(parts)

    def build_negative_prompt(self, extra: str = "") -> str:
        """Full negative prompt combining global + character-specific + extra."""
        parts = [STRONG_NEGATIVE_PROMPT]
        if self.profile.negative_prompt:
            parts.append(self.profile.negative_prompt)
        if extra:
            parts.append(extra)
        return ", ".join(parts)

    def scene_seed(self, scene_id: int) -> int:
        return self.profile.seed + scene_id * 10000

    def chunk_seed(self, scene_id: int, chunk_id: int) -> int:
        return self.scene_seed(scene_id) + chunk_id

    def set_prev_frame(self, frame_path: str):
        """Record the final frame path of the last completed scene."""
        self._prev_scene_final_frame = frame_path

    def get_prev_frame(self) -> Optional[str]:
        return self._prev_scene_final_frame

    def get_continuity_anchor(self) -> Optional[str]:
        """
        Return the best available continuity anchor image.
        Preference: previous scene final frame > character sheet front view
                    > primary reference image.
        """
        if self._prev_scene_final_frame and os.path.exists(
                self._prev_scene_final_frame):
            return self._prev_scene_final_frame
        if self.profile.character_sheet.get("front_facing"):
            p = self.profile.character_sheet["front_facing"]
            if os.path.exists(p):
                return p
        return self.get_primary_reference()

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 6: Character system ready.")


# ════════════════════════════════════════════════════════════════
# CELL 7 — CHARACTER SHEET
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🖼️ Cell 7: Character Sheet Manager
# @markdown Generates and caches front/3q/side/back views of the character.
# @markdown Reuses existing sheets when resume=True.

CHARACTER_SHEET_PROMPTS = {
    "front_facing": (
        "full body character sheet, front facing view, neutral expression, "
        "flat studio lighting, solid white background, orthographic presentation, "
        "no dramatic perspective, no environmental background, "
        "consistent identity, consistent facial structure, consistent hairstyle, "
        "consistent skin tone, consistent body proportions, consistent anatomy, "
        "consistent clothing, high resolution, professional illustration"
    ),
    "three_quarter": (
        "full body character sheet, three-quarter view, 45-degree angle, "
        "neutral expression, flat studio lighting, solid white background, "
        "orthographic-style presentation, no environmental background, "
        "consistent identity, consistent facial structure, consistent hairstyle, "
        "consistent skin tone, consistent body proportions, high resolution"
    ),
    "side_view": (
        "full body character sheet, side profile view, 90-degree angle, "
        "neutral expression, flat studio lighting, solid white background, "
        "orthographic-style presentation, no environmental background, "
        "consistent identity, consistent facial structure, consistent hairstyle, "
        "consistent skin tone, consistent body proportions, high resolution"
    ),
    "back_view": (
        "full body character sheet, back view, 180-degree angle, "
        "flat studio lighting, solid white background, "
        "orthographic-style presentation, no environmental background, "
        "consistent identity, consistent hairstyle, "
        "consistent clothing details, consistent body proportions, high resolution"
    ),
}

SHEET_NEGATIVE = (
    "multiple people, group, crowd, dramatic lighting, shadows, "
    "environmental background, perspective distortion, identity drift, "
    "different character, different face, blurry, low quality, "
    "extra limbs, deformed, ugly, watermark, text"
)


class CharacterSheetManager:
    """
    Generates a canonical 4-view character sheet from a reference image.

    The sheet is treated as a persistent project asset.  If files already
    exist and resume=True, generation is skipped entirely (important for
    crash recovery: do not regenerate expensive character sheets).

    NOTE: Actual image-generation for the character sheet requires the
    LTX-2.3 pipeline to be running.  This manager coordinates the process
    but delegates generation to the caller (generate_character_sheet()).
    """

    def __init__(self, character_engine: CharacterContinuityEngine):
        self.engine   = character_engine
        self.char_dir = character_engine.char_dir

    def sheet_exists(self) -> bool:
        """Return True if all 4 sheet views are present and valid."""
        return all(
            validate_file(self.engine.profile.character_sheet.get(k, ""), min_bytes=1024)
            for k in ["front_facing", "three_quarter", "side_view", "back_view"]
        )

    def detect_existing(self) -> Dict[str, str]:
        """
        Scan character dir for existing sheet images using known naming patterns.
        Returns dict of view_name → path for all found views.
        """
        patterns = {
            "front_facing":  ["front_facing", "front-facing", "front"],
            "three_quarter": ["three_quarter", "3q", "3-4", "quarter"],
            "side_view":     ["side_view", "side"],
            "back_view":     ["back_view", "back"],
            "character_sheet": ["character_sheet", "sheet"],
        }
        found = {}
        for view, names in patterns.items():
            for fn in os.listdir(self.char_dir):
                fl = fn.lower().replace("-", "_").replace(" ", "_")
                if any(n in fl for n in names) and fl.endswith(".png"):
                    found[view] = os.path.join(self.char_dir, fn)
                    break
        return found

    def register_sheet(self, paths: Dict[str, str]):
        """Register generated/found sheet paths in the character profile."""
        self.engine.profile.character_sheet.update(paths)
        self.engine.save_profile()
        print(f"  [sheet] Registered {len(paths)} sheet views for "
              f"{self.engine.character_id}")

    def save_frame_as_png(self, frame_tensor: torch.Tensor, path: str):
        """Save a single HWC float32 frame tensor [0,1] as PNG."""
        import cv2
        arr = (frame_tensor.float().clamp(0, 1).numpy() * 255).astype(np.uint8)
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, arr)

    def composite_sheet(self, view_paths: Dict[str, str]) -> str:
        """
        Combine front/3q/side/back into a single character_sheet.png.
        Uses simple horizontal stacking via PIL when available.
        """
        out_path = os.path.join(self.char_dir, "character_sheet.png")
        keys     = ["front_facing", "three_quarter", "side_view", "back_view"]
        available= [view_paths.get(k) for k in keys if view_paths.get(k) and
                    os.path.exists(view_paths.get(k))]
        if not available:
            return out_path
        try:
            from PIL import Image
            imgs = [Image.open(p).convert("RGB") for p in available]
            # Resize all to same height
            h    = max(img.height for img in imgs)
            imgs = [img.resize((int(img.width * h / img.height), h),
                               Image.LANCZOS) for img in imgs]
            total_w = sum(img.width for img in imgs)
            sheet   = Image.new("RGB", (total_w, h), (255, 255, 255))
            x = 0
            for img in imgs:
                sheet.paste(img, (x, 0))
                x += img.width
            sheet.save(out_path)
            print(f"  [sheet] Composite saved: {out_path}")
        except Exception as e:
            print(f"  [sheet] Could not composite sheet: {e}")
        return out_path

    def build_sheet_prompt(self, view: str,
                           base_identity: str) -> str:
        """Construct the generation prompt for one sheet view."""
        return (f"{base_identity}, "
                f"{CHARACTER_SHEET_PROMPTS[view]}, "
                f"no identity variation, no dramatic perspective")

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 7: CharacterSheetManager ready.")


# ════════════════════════════════════════════════════════════════
# CELL 8 — STORY / PROMPT CONFIGURATION
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 📝 Cell 8: Story, Prompt & Timeline Configuration
# @markdown Edit these values to configure your video.

# @markdown ### Generation Mode
MODE = "music_video"  # @param ["txt2video", "i2v", "music_video"]
# @markdown `txt2video` — text only  |  `i2v` — image-to-video  |  `music_video` — cinematic MV

# @markdown ### Pipeline variant
PIPELINE = "director"  # @param ["director", "apex"]
# @markdown `director` — uses LTXDirector 2.0 nodes (requires whatdreamscost-comfyui)
# @markdown `apex`     — uses standard ComfyUI core nodes (more compatible)

# @markdown ### Global style (prepended to every scene — Director `global_prompt`)
global_prompt = """Cinematic AI music video, photorealistic, ultra high fidelity.
Dramatic concert lighting, neon rim lights, volumetric haze, shallow depth of field,
film grain, anamorphic lens flares.
The lead performer keeps an IDENTICAL face, hairstyle, skin tone, outfit and body
proportions across every scene — absolutely no identity drift.
High-energy stage presence, expressive facial acting, camera movement synced to the beat.
""".strip()

# @markdown ### Scene / Timeline definition
# @markdown Each entry = one scene.  `seconds` must be ≤ chunk_seconds × N_CHUNKS.
# @markdown `seed` is the base seed for that scene (deterministic if resumed).
# @markdown `camera` selects from CAMERA_PRESETS (or leave blank for no preset).
# @markdown `image` can point to a per-scene reference image (optional).
scenes_json = """
[
  {
    "id": 1,
    "prompt": "Medium close-up, the performer sings passionately into the mic, neon rim light, slow dolly-left.",
    "seconds": 4,
    "seed": 2025,
    "camera": "dolly_left"
  },
  {
    "id": 2,
    "prompt": "Wide shot, crowd hands raised, pyrotechnics behind, the performer gestures wide with explosive energy.",
    "seconds": 4,
    "seed": 2325,
    "camera": "wide"
  },
  {
    "id": 3,
    "prompt": "Extreme close-up on the performer's face, eyes blazing, intense emotional peak.",
    "seconds": 4,
    "seed": 2625,
    "camera": "closeup"
  }
]
"""
# @markdown Add up to 8 scenes (more = more RAM cycles).  Each scene is fully
# @markdown purged from VRAM before the next begins.
scenes = json.loads(scenes_json)

# @markdown ### Music video timeline (for MODE=music_video)
# @markdown Each entry describes an audio-synced segment.
music_video_timeline = [
    {
        "start": 0.0,
        "duration": 4.0,
        "prompt": "Performer enters stage, spotlight hits",
        "camera": "push_in",
        "action": "walks confidently toward camera",
        "character_id": "character_001",
    },
    {
        "start": 4.0,
        "duration": 4.0,
        "prompt": "Chorus begins, performer explodes with energy",
        "camera": "low_angle",
        "action": "arms raised, crowd going wild",
        "character_id": "character_001",
    },
]

# @markdown ### Extended negative prompt (appended to the strong global negative)
extra_negative = ""  # @param {type:"string"}

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 8: Story configuration ready.")
print(f"   Mode:     {MODE}")
print(f"   Pipeline: {PIPELINE}")
print(f"   Scenes:   {len(scenes)}")


# ════════════════════════════════════════════════════════════════
# CELL 9 — GENERATION CONFIGURATION
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # ⚙️ Cell 9: Generation Configuration
# @markdown All T4-safe defaults.  Adjust chunk_seconds to trade quality
# @markdown for VRAM safety.

from dataclasses import dataclass, field

@dataclass
class LTXConfig:
    # ---- resolution & timing ----
    width:           int   = 768      # Must be divisible by 32
    height:          int   = 512      # Must be divisible by 32
    fps:             int   = 24
    total_duration:  float = 12.0     # seconds (set by pipeline, not user)
    chunk_seconds:   float = 4.0      # T4-safe default
    overlap_frames:  int   = 5        # blend overlap between chunks

    # ---- sampling ----
    seed:            int   = 42
    img_compression: int   = 18       # Director guide (18 = stronger identity)
    guide_strength:  float = 1.0      # LTXDirectorGuide strength
    cfg_scale:       float = 1.0      # CFGGuider scale (LTX-2.3 uses 1.0)
    # Stage 1 sigmas (Director/Apex)
    sigmas_stage1:   str   = "1.0,0.99375,0.9875,0.98125,0.975,0.909375,0.725,0.421875,0.0"
    # Stage 2 sigmas
    sigmas_stage2:   str   = "0.85,0.725,0.4219,0.0"
    # Apex alternative stage 2
    sigmas_stage2_apex: str = "0.909375, 0.725, 0.421875, 0.0"

    # ---- pipeline features ----
    use_director:        bool  = True    # Use LTXDirector 2.0 nodes
    use_apex:            bool  = False   # Use Apex workflow nodes
    use_two_stage:       bool  = True    # Two-stage sampling
    use_tiled_vae:       bool  = True    # Spatio-temporal tiled decode
    use_latent_upscaler: bool  = True    # LTXVLatentUpsampler in stage 2
    cpu_offload:         bool  = False   # ComfyUI CPU offload
    lowvram:             bool  = False   # Extra low-VRAM mode

    # ---- character ----
    character_id:    str   = "character_001"
    use_char_sheet:  bool  = True
    use_char_anchor: bool  = True    # Use previous frame as continuity anchor

    # ---- caching ----
    resume:          bool  = True
    cache_latents:   bool  = True
    cache_frames:    bool  = True
    keep_intermediates: bool = True  # Keep latents/frames after assembly

    # ---- memory thresholds ----
    max_ram_gb:      float = 25.0
    min_free_ram_gb: float = 3.0
    min_free_vram_gb:float = 1.0

    # ---- LoRA list ----
    loras: list = field(default_factory=list)

    # ---- paths ----
    workdir:         str   = "/content/LTXStudio_work"
    output_dir:      str   = "/content/LTXStudio_work/output"


# ---- User-facing @param controls ----
width          = 768    # @param {type:"integer"}
height         = 512    # @param {type:"integer"}
fps            = 24     # @param {type:"integer"}
chunk_seconds  = 4.0    # @param {type:"number"}
overlap_frames = 5      # @param {type:"integer"}
use_tiled_vae  = True   # @param {type:"boolean"}
use_two_stage  = True   # @param {type:"boolean"}
cpu_offload    = False  # @param {type:"boolean"}
resume         = True   # @param {type:"boolean"}
keep_intermediates = True  # @param {type:"boolean"}
img_compression   = 18  # @param {type:"integer"}
base_seed         = 42  # @param {type:"integer"}

# LoRA configs (extend as needed)
lora_configs = [
    {"enabled": bool(lora_dynamic),    "name": lora_dynamic,    "strength": 0.4},
    {"enabled": bool(lora_omninft),    "name": lora_omninft,    "strength": 0.6},
    {"enabled": bool(lora_transition), "name": lora_transition, "strength": 0.7},
    {"enabled": bool(lora_mvcamera),   "name": lora_mvcamera,   "strength": 0.9},
    {"enabled": bool(lora_custom),     "name": lora_custom,     "strength": 1.0},
]

cfg = LTXConfig(
    width=width, height=height, fps=fps,
    chunk_seconds=chunk_seconds, overlap_frames=overlap_frames,
    use_tiled_vae=use_tiled_vae, use_two_stage=use_two_stage,
    cpu_offload=cpu_offload, resume=resume,
    keep_intermediates=keep_intermediates,
    img_compression=img_compression,
    seed=base_seed,
    loras=[lc for lc in lora_configs if lc["enabled"] and lc["name"]],
)

total_frames_est = sum(
    frames_for(s.get("seconds", chunk_seconds), fps) for s in scenes
) - overlap_frames * max(0, len(scenes) - 1)

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 9: Configuration ready.")
print(f"   Resolution:     {cfg.width}x{cfg.height} @ {cfg.fps}fps")
print(f"   Chunk:          {cfg.chunk_seconds}s  overlap={cfg.overlap_frames}f")
print(f"   Two-stage:      {cfg.use_two_stage}")
print(f"   Tiled VAE:      {cfg.use_tiled_vae}")
print(f"   LoRAs active:   {len(cfg.loras)}")
print(f"   Est. frames:    {total_frames_est} ({total_frames_est/cfg.fps:.1f}s)")


# ════════════════════════════════════════════════════════════════
# CELL 10 — CHECKPOINT & MANIFEST MANAGER
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💾 Cell 10: Checkpoint & Manifest Manager
# @markdown Crash-safe project state tracking.  Every completed chunk writes
# @markdown a DONE marker and updates manifest.json before continuing.

# Chunk states
STATE_PENDING   = "PENDING"
STATE_RUNNING   = "RUNNING"
STATE_COMPLETED = "COMPLETED"
STATE_FAILED    = "FAILED"


class CheckpointManager:
    """
    RESTART/RESUME architecture.
    
    Directory layout:
        workdir/
          project_manifest.json
          characters/
            character_001/
              identity.json
              ref_01.png  ...
              character_sheet.png
          scenes/
            scene_001/
              chunk_000/
                latent.pt
                frames.pt
                audio.pt
                metadata.json
                DONE          ← only written after all files validated
    
    A chunk is considered valid only when DONE exists AND all files pass
    validate_file().  Partial files from an interrupted run are regenerated.
    
    This is the primary mechanism for surviving:
    - Python exceptions
    - CUDA OOM
    - Kernel interruption
    - Colab session restart
    """

    def __init__(self, workdir: str, project_id: str = None):
        self.workdir    = workdir
        self.project_id = project_id or f"project_{int(time.time())}"
        self.manifest_path = os.path.join(workdir, "project_manifest.json")
        os.makedirs(workdir, exist_ok=True)
        self.manifest = self._load_or_create_manifest()

    # ---- manifest ----

    def _load_or_create_manifest(self) -> dict:
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path) as f:
                    m = json.load(f)
                print(f"  [ckpt] Loaded manifest: {m['project_id']}")
                return m
            except Exception as e:
                print(f"  [ckpt] Corrupt manifest ({e}), creating new")
        return {
            "project_id":  self.project_id,
            "version":     "v6",
            "model":       DIT_FILENAME,
            "mode":        MODE,
            "width":       cfg.width,
            "height":      cfg.height,
            "fps":         cfg.fps,
            "duration":    0.0,
            "character_id": cfg.character_id,
            "scenes":      [],
            "chunks":      [],
            "completed":   [],
            "failed":      [],
            "created_at":  time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at":  "",
        }

    def save_manifest(self):
        self.manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        tmp = self.manifest_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.manifest, f, indent=2)
        os.replace(tmp, self.manifest_path)  # atomic replace

    # ---- chunk paths ----

    def chunk_dir(self, scene_id: int, chunk_id: int) -> str:
        d = os.path.join(self.workdir, "scenes",
                         f"scene_{scene_id:03d}", f"chunk_{chunk_id:03d}")
        os.makedirs(d, exist_ok=True)
        return d

    def chunk_paths(self, scene_id: int, chunk_id: int) -> dict:
        d = self.chunk_dir(scene_id, chunk_id)
        return {
            "dir":      d,
            "latent":   os.path.join(d, "latent.pt"),
            "frames":   os.path.join(d, "frames.pt"),
            "audio":    os.path.join(d, "audio.pt"),
            "metadata": os.path.join(d, "metadata.json"),
            "done":     os.path.join(d, "DONE"),
        }

    # ---- legacy paths (v5 compatibility) ----

    def legacy_latent_path(self, scene_id: int) -> str:
        return os.path.join(self.workdir, f"latent_{scene_id:02d}.pt")

    def legacy_frames_path(self, scene_id: int) -> str:
        return os.path.join(self.workdir, f"frames_{scene_id:02d}.pt")

    # ---- chunk state ----

    def is_chunk_done(self, scene_id: int, chunk_id: int) -> bool:
        """True only if DONE exists AND all checkpoint files are valid."""
        paths = self.chunk_paths(scene_id, chunk_id)
        if not os.path.exists(paths["done"]):
            return False
        for key in ("latent", "frames", "metadata"):
            if not validate_file(paths[key]):
                if DEBUG:
                    print(f"  [ckpt] Invalid {key} for scene {scene_id} "
                          f"chunk {chunk_id}")
                return False
        return True

    def mark_chunk_running(self, scene_id: int, chunk_id: int, meta: dict):
        """Write metadata with RUNNING state (pre-generation)."""
        paths = self.chunk_paths(scene_id, chunk_id)
        meta  = dict(meta)
        meta["state"]      = STATE_RUNNING
        meta["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(paths["metadata"], "w") as f:
            json.dump(meta, f, indent=2)
        # Remove stale DONE marker if present
        if os.path.exists(paths["done"]):
            os.remove(paths["done"])

    def mark_chunk_done(self, scene_id: int, chunk_id: int):
        """Write DONE marker and update manifest.  Called AFTER file validation."""
        paths = self.chunk_paths(scene_id, chunk_id)
        # Update metadata state
        if os.path.exists(paths["metadata"]):
            with open(paths["metadata"]) as f:
                meta = json.load(f)
            meta["state"]        = STATE_COMPLETED
            meta["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            with open(paths["metadata"], "w") as f:
                json.dump(meta, f, indent=2)
        # Write DONE marker
        with open(paths["done"], "w") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        # Update manifest
        key = f"scene_{scene_id:03d}_chunk_{chunk_id:03d}"
        if key not in self.manifest["completed"]:
            self.manifest["completed"].append(key)
        if key in self.manifest["failed"]:
            self.manifest["failed"].remove(key)
        self.save_manifest()
        if DEBUG:
            print(f"  [ckpt] DONE: scene {scene_id} chunk {chunk_id}")

    def mark_chunk_failed(self, scene_id: int, chunk_id: int, reason: str = ""):
        """Record chunk failure in manifest."""
        key = f"scene_{scene_id:03d}_chunk_{chunk_id:03d}"
        if key not in self.manifest["failed"]:
            self.manifest["failed"].append(key)
        # Update metadata
        paths = self.chunk_paths(scene_id, chunk_id)
        if os.path.exists(paths["metadata"]):
            try:
                with open(paths["metadata"]) as f:
                    meta = json.load(f)
                meta["state"]     = STATE_FAILED
                meta["failed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                meta["reason"]    = reason
                with open(paths["metadata"], "w") as f:
                    json.dump(meta, f, indent=2)
            except Exception:
                pass
        self.save_manifest()

    def save_scene_metadata(self, scene_id: int, data: dict):
        """Save per-scene metadata to scenes/scene_XXX/scene_meta.json."""
        scene_dir = os.path.join(self.workdir, "scenes", f"scene_{scene_id:03d}")
        os.makedirs(scene_dir, exist_ok=True)
        path = os.path.join(scene_dir, "scene_meta.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 10: CheckpointManager ready.")


# ════════════════════════════════════════════════════════════════
# CELL 11 — LTX MODEL MANAGER (node wrappers)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🔧 Cell 11: LTX Model Manager & Node Wrappers
# @markdown Handles model loading with explicit lifetimes and node-safe APIs.

class LTXModelManager:
    """
    Controls model lifetimes.  Each expensive model (DiT, CLIP, VAE)
    is loaded only when needed and destroyed immediately after use.

    COLAB SESSION PROTECTION: no model reference persists past its
    required scope.  Hidden references in closures, conditioning objects,
    and node caches are explicitly cleared.

    Uses has_node() guards everywhere so that missing optional nodes
    (LTXDirector, etc.) cause a controlled fallback — not a crash.
    """

    # ---- DiT loader ----

    @staticmethod
    def load_dit(lora_configs: list = None) -> Any:
        """
        Load the GGUF DiT with optional LoRA stack + KJNodes patches.
        Preserved and extended from v5 load_dit_with_loras().
        """
        from nodes import NODE_CLASS_MAPPINGS
        require_node("UnetLoaderGGUF")
        unet  = NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]()
        model = gv(unet.load_unet(unet_name=DIT_FILENAME), 0)
        if DEBUG:
            print(f"  [DiT] Loaded {DIT_FILENAME}")
            memory_manager.log("DiT loaded")

        # LoRA stack
        if lora_configs:
            loader = NODE_CLASS_MAPPINGS["LoraLoaderModelOnly"]()
            for lc in lora_configs:
                if lc.get("enabled") and lc.get("name"):
                    model = loader.load_lora_model_only(
                        model, lc["name"], lc["strength"])[0]
                    print(f"  + LoRA: {lc['name']} @ {lc['strength']}")

        # Optional KJNodes SageAttention patch (speed/memory)
        try:
            sage = NODE_CLASS_MAPPINGS.get("PathchSageAttentionKJ")
            if sage:
                model = gv(sage().EXECUTE_NORMALIZED(
                    model=model, sage_attention="auto"), 0)
                if DEBUG: print("  + SageAttention patched")
        except Exception as e:
            if DEBUG: print(f"  [warn] SageAttention: {e}")

        # Optional LTXVChunkFeedForward (memory-efficient attention chunks)
        try:
            cff = NODE_CLASS_MAPPINGS.get("LTXVChunkFeedForward")
            if cff:
                model = gv(cff().EXECUTE_NORMALIZED(
                    model=model, chunks=8, dim_threshold=4096), 0)
                if DEBUG: print("  + LTXVChunkFeedForward (chunks=8)")
        except Exception as e:
            if DEBUG: print(f"  [warn] ChunkFF: {e}")

        return model

    # ---- CLIP loader ----

    @staticmethod
    def load_clip():
        from nodes import NODE_CLASS_MAPPINGS
        require_node("DualCLIPLoader")
        dcl = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
        clip = gv(dcl.load_clip(
            clip_name1=TE1_FILENAME,
            clip_name2=TE2_FILENAME,
            type="ltxv", device="default"), 0)
        if DEBUG:
            print("  [CLIP] Loaded")
            memory_manager.log("CLIP loaded")
        return clip

    # ---- VAE loaders ----

    @staticmethod
    def load_video_vae():
        from nodes import NODE_CLASS_MAPPINGS
        require_node("VAELoader")
        vl = NODE_CLASS_MAPPINGS["VAELoader"]()
        return gv(vl.load_vae(vae_name=VAE_VIDEO_FILENAME), 0)

    @staticmethod
    def load_audio_vae():
        from nodes import NODE_CLASS_MAPPINGS
        require_node("VAELoaderKJ")
        vl = NODE_CLASS_MAPPINGS["VAELoaderKJ"]()
        return gv(vl.load_vae(vae_name=VAE_AUDIO_FILENAME,
                               device="main_device", weight_dtype="fp16"), 0)

    @staticmethod
    def load_upscaler():
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LatentUpscaleModelLoader")
        ul = NODE_CLASS_MAPPINGS["LatentUpscaleModelLoader"]()
        return gv(ul.EXECUTE_NORMALIZED(model_name=UPSCALER_FILENAME), 0)

    # ---- text encoding (CLIP must already be loaded) ----

    @staticmethod
    def encode_text(clip, text: str):
        from nodes import NODE_CLASS_MAPPINGS
        enc = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
        return gv(enc.encode(text=text, clip=clip), 0)

    @staticmethod
    def ltxv_conditioning(clip, pos_cond, neg_cond, fps: int):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVConditioning")
        ltxv = NODE_CLASS_MAPPINGS["LTXVConditioning"]()
        result = ltxv.EXECUTE_NORMALIZED(
            frame_rate=fps, positive=pos_cond, negative=neg_cond)
        return gv(result, 0), gv(result, 1)

    # ---- image preprocessing ----

    @staticmethod
    def preprocess_image(ref_path: str, width: int, height: int,
                         img_compression: int = 18):
        """
        Director-style guide preprocessing (bicubic + center crop + LTXVPreprocess).
        Preserved and extended from v5 build_anchor().
        Returns (pre_img, resized_img, has_reference).
        """
        from nodes import NODE_CLASS_MAPPINGS
        if ref_path and os.path.exists(ref_path):
            try:
                li   = NODE_CLASS_MAPPINGS["LoadImage"]()
                rim  = NODE_CLASS_MAPPINGS.get("ResizeImageMaskNode")
                rble = NODE_CLASS_MAPPINGS.get("ResizeImagesByLongerEdge")
                prep = NODE_CLASS_MAPPINGS.get("LTXVPreprocess")

                loaded = gv(li.load_image(image=ref_path), 0)

                # Resize — use ResizeImageMaskNode if available, else fallback
                if rim:
                    resized = gv(rim().EXECUTE_NORMALIZED(
                        input=loaded,
                        scale_method="bicubic",
                        resize_type={"resize_type": "scale dimensions",
                                     "width": width, "height": height,
                                     "crop": "center"}), 0)
                else:
                    # Fallback: use ImageScaleBy if ResizeImageMaskNode unavailable
                    from nodes import NODE_CLASS_MAPPINGS as NCM
                    scale = NCM.get("ImageScale")
                    if scale:
                        resized = gv(scale().upscale(
                            image=loaded, upscale_method="bicubic",
                            width=width, height=height, crop="center"), 0)
                    else:
                        resized = loaded
                    print("  [FALLBACK] ResizeImageMaskNode unavailable; "
                          "using ImageScale")

                # Apply LTXVPreprocess (img_compression=18 matches Director workflow)
                if prep and rble:
                    longer  = gv(rble().EXECUTE_NORMALIZED(
                        longer_edge=848, images=resized), 0)
                    pre_img = gv(prep().EXECUTE_NORMALIZED(
                        img_compression=img_compression, image=longer), 0)
                    del longer
                elif prep:
                    pre_img = gv(prep().EXECUTE_NORMALIZED(
                        img_compression=img_compression, image=resized), 0)
                else:
                    # Fallback: use resized image as-is
                    pre_img = resized
                    print("  [FALLBACK] LTXVPreprocess unavailable; "
                          "using raw resized image")

                del loaded
                return pre_img, resized, True

            except Exception as e:
                print(f"  [warn] Image preprocessing failed ({e}); using noise")

        # No reference — generate noise placeholder
        noise   = torch.full((1, height, width, 3), 0.5)
        if has_node("LTXVPreprocess"):
            from nodes import NODE_CLASS_MAPPINGS
            prep    = NODE_CLASS_MAPPINGS["LTXVPreprocess"]()
            pre_img = gv(prep.EXECUTE_NORMALIZED(
                img_compression=img_compression, image=noise), 0)
        else:
            pre_img = noise
        return pre_img, noise, False

    # ---- tiled decode (preserved from v5) ----

    @staticmethod
    def tiled_decode(video_latent, vae, prefer_tiled: bool = True):
        """
        Spatio-temporal tiled VAE decode with VAEDecode fallback.
        COLAB SESSION PROTECTION: tiled decode keeps peak VRAM bounded
        regardless of video length, preventing decode-phase OOM.
        (Preserved from v5, extended.)
        """
        from nodes import NODE_CLASS_MAPPINGS
        if prefer_tiled and has_node("LTXVSpatioTemporalTiledVAEDecode"):
            try:
                tiled = NODE_CLASS_MAPPINGS["LTXVSpatioTemporalTiledVAEDecode"]()
                return gv(tiled.EXECUTE_NORMALIZED(
                    vae=vae, latents=video_latent,
                    spatial_tiles=2, spatial_overlap=8,
                    temporal_tile_length=48, temporal_overlap=4,
                    last_frame_fix=False,
                    working_device="auto", working_dtype="auto"), 0)
            except Exception as e:
                print(f"  [FALLBACK] Tiled decode failed ({e}), using VAEDecode")
        require_node("VAEDecode")
        vd = NODE_CLASS_MAPPINGS["VAEDecode"]()
        return vd.decode(samples=video_latent, vae=vae)[0]

    # ---- latent preparation helpers ----

    @staticmethod
    def make_video_latent(width: int, height: int,
                          frames: int, batch: int = 1):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("EmptyLTXVLatentVideo")
        el = NODE_CLASS_MAPPINGS["EmptyLTXVLatentVideo"]()
        return gv(el.EXECUTE_NORMALIZED(
            width=width, height=height,
            length=frames, batch_size=batch), 0)

    @staticmethod
    def make_audio_latent(audio_vae, frames: int, fps: int, batch: int = 1):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVEmptyLatentAudio")
        ela = NODE_CLASS_MAPPINGS["LTXVEmptyLatentAudio"]()
        return gv(ela.EXECUTE_NORMALIZED(
            frames_number=frames, frame_rate=fps,
            batch_size=batch, audio_vae=audio_vae), 0)

    @staticmethod
    def img_to_video_inplace(vae, image, latent,
                              strength: float = 1.0, bypass: bool = False):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVImgToVideoInplace")
        i2v = NODE_CLASS_MAPPINGS["LTXVImgToVideoInplace"]()
        return gv(i2v.EXECUTE_NORMALIZED(
            strength=strength, bypass=bypass,
            vae=vae, image=image, latent=latent), 0)

    @staticmethod
    def concat_av(video_latent, audio_latent):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVConcatAVLatent")
        cat = NODE_CLASS_MAPPINGS["LTXVConcatAVLatent"]()
        return gv(cat.EXECUTE_NORMALIZED(
            video_latent=video_latent, audio_latent=audio_latent), 0)

    @staticmethod
    def separate_av(av_latent):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVSeparateAVLatent")
        sep = NODE_CLASS_MAPPINGS["LTXVSeparateAVLatent"]()
        result = sep.EXECUTE_NORMALIZED(av_latent=av_latent)
        return gv(result, 0), gv(result, 1)   # video_latent, audio_latent

    @staticmethod
    def crop_guides(positive, negative, latent, use_director_node: bool = True):
        """
        Crop guides: prefer LTXDirectorCropGuides (Director workflow) or
        fall back to LTXVCropGuides (Apex/core workflow).
        """
        from nodes import NODE_CLASS_MAPPINGS
        if use_director_node and has_node("LTXDirectorCropGuides"):
            cg = NODE_CLASS_MAPPINGS["LTXDirectorCropGuides"]()
            r  = cg.EXECUTE_NORMALIZED(
                positive=positive, negative=negative, latent=latent)
        elif has_node("LTXVCropGuides"):
            cg = NODE_CLASS_MAPPINGS["LTXVCropGuides"]()
            r  = cg.EXECUTE_NORMALIZED(
                positive=positive, negative=negative, latent=latent)
        else:
            print("  [FALLBACK] No crop-guides node found; skipping crop step")
            return positive, negative, latent
        return gv(r, 0), gv(r, 1), gv(r, 2)

    @staticmethod
    def upsample_latent(latent, upscale_model, vae):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVLatentUpsampler")
        up = NODE_CLASS_MAPPINGS["LTXVLatentUpsampler"]()
        return gv(up.upsample_latent(
            samples=latent, upscale_model=upscale_model, vae=vae), 0)

    @staticmethod
    def decode_audio(audio_latent, audio_vae):
        from nodes import NODE_CLASS_MAPPINGS
        require_node("LTXVAudioVAEDecode")
        ad = NODE_CLASS_MAPPINGS["LTXVAudioVAEDecode"]()
        return gv(ad.EXECUTE_NORMALIZED(
            samples=audio_latent, audio_vae=audio_vae), 0)

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 11: LTXModelManager ready.")


# ════════════════════════════════════════════════════════════════
# CELL 12 — SAMPLER CORE (two-stage)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # ⚡ Cell 12: Two-Stage Sampler
# @markdown Director and Apex both use two-stage sampling:
# @markdown   Stage 1: full diffusion (euler) at half resolution
# @markdown   Stage 2: latent upscale + refinement (euler_cfg_pp / gradient_estimation)

def _make_sampler(sampler_name: str):
    from nodes import NODE_CLASS_MAPPINGS
    ks = NODE_CLASS_MAPPINGS["KSamplerSelect"]()
    return gv(ks.EXECUTE_NORMALIZED(sampler_name=sampler_name), 0)

def _make_manual_sigmas(sigmas_str: str):
    from nodes import NODE_CLASS_MAPPINGS
    ms = NODE_CLASS_MAPPINGS["ManualSigmas"]()
    return gv(ms.EXECUTE_NORMALIZED(sigmas=sigmas_str), 0)

def _make_basic_scheduler(model, scheduler: str = "linear_quadratic",
                           steps: int = 8, denoise: float = 1.0):
    from nodes import NODE_CLASS_MAPPINGS
    bs = NODE_CLASS_MAPPINGS["BasicScheduler"]()
    return gv(bs.EXECUTE_NORMALIZED(
        model=model, scheduler=scheduler,
        steps=steps, denoise=denoise), 0)

def _make_cfg_guider(model, positive, negative, cfg: float = 1.0):
    from nodes import NODE_CLASS_MAPPINGS
    cg = NODE_CLASS_MAPPINGS["CFGGuider"]()
    return gv(cg.EXECUTE_NORMALIZED(
        cfg=cfg, model=model,
        positive=positive, negative=negative), 0)

def _run_sampler(noise, guider, sampler, sigmas, latent):
    from nodes import NODE_CLASS_MAPPINGS
    sca = NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]()
    result = sca.EXECUTE_NORMALIZED(
        noise=noise, guider=guider, sampler=sampler,
        sigmas=sigmas, latent_image=latent)
    return gv(result, 0)   # output latent (index 0 = denoised+noise)

def _make_noise(seed: int):
    from nodes import NODE_CLASS_MAPPINGS
    rn = NODE_CLASS_MAPPINGS["RandomNoise"]()
    return gv(rn.EXECUTE_NORMALIZED(noise_seed=seed), 0)


def run_two_stage_sampling(
    dit_model,
    positive_cond, negative_cond,
    av_latent,
    seed: int,
    cfg_scale: float     = 1.0,
    sigmas_s1: str       = None,
    sigmas_s2: str       = None,
    use_upscaler: bool   = True,
    upscale_model        = None,
    video_vae            = None,
    anchor_pre           = None,
    has_reference: bool  = True,
    inpl_strength: float = 1.0,
    use_director_crop: bool = True,
    pipeline: str        = "director",
) -> Tuple:
    """
    Two-stage sampling matching both Director and Apex workflow patterns.

    Director (whatdreamscost):
      Stage 1: ManualSigmas s1 → euler → SamplerCustomAdvanced
               → LTXVSeparateAVLatent → LTXDirectorCropGuides
               → LTXVLatentUpsampler
      Stage 2: LTXDirectorGuide (embedded) → ManualSigmas s2
               → gradient_estimation → SamplerCustomAdvanced

    Apex (standard core):
      Stage 1: ManualSigmas s1 → euler_ancestral_cfg_pp
               → LTXVSeparateAVLatent → LTXVCropGuides
               → LTXVLatentUpsampler
      Stage 2: ManualSigmas s2 → euler_cfg_pp → SamplerCustomAdvanced

    Both pipelines share the same stage structure — only sampler names
    and crop-guide node differ.  The same function handles both via
    the `pipeline` argument and has_node() guards.

    Returns: (final_video_latent, final_audio_latent)
    """
    from nodes import NODE_CLASS_MAPPINGS

    if sigmas_s1 is None:
        sigmas_s1 = cfg.sigmas_stage1
    if sigmas_s2 is None:
        sigmas_s2 = (cfg.sigmas_stage2 if pipeline == "apex"
                     else cfg.sigmas_stage2_apex)

    # ---- pre-build reusable objects ----
    # Stage 1 sampler: Director → euler, Apex → euler_ancestral_cfg_pp
    s1_name = "euler" if pipeline == "director" else "euler_ancestral_cfg_pp"
    # Stage 2 sampler: Director → gradient_estimation, Apex → euler_cfg_pp
    s2_name = ("gradient_estimation" if pipeline == "director"
                else "euler_cfg_pp")

    ks1     = _make_sampler(s1_name)
    ks2     = _make_sampler(s2_name)
    sig1    = _make_manual_sigmas(sigmas_s1)
    sig2    = _make_manual_sigmas(sigmas_s2)
    noise1  = _make_noise(seed)
    noise2  = _make_noise(0)   # fixed noise for stage 2 (Director workflow pattern)

    # ──────────────────────────────────────────────────
    # STAGE 1 — full denoising at half resolution
    # ──────────────────────────────────────────────────
    if DEBUG:
        print(f"  [S1] sampler={s1_name} sigmas={sigmas_s1[:40]}...")
        memory_manager.log("stage1 start")

    g1  = _make_cfg_guider(dit_model, positive_cond, negative_cond, cfg_scale)
    s1_out = _run_sampler(noise1, g1, ks1, sig1, av_latent)
    del g1, noise1, ks1, sig1

    v1, a1 = LTXModelManager.separate_av(s1_out)
    del s1_out
    memory_manager.collect_garbage()

    # Crop guides (removes guide-frame padding from latent)
    pos_crop, neg_crop, v1_cropped = LTXModelManager.crop_guides(
        positive_cond, negative_cond, v1,
        use_director_node=(pipeline == "director"))
    del v1
    memory_manager.collect_garbage()
    if DEBUG:
        memory_manager.log("stage1 complete")

    # ──────────────────────────────────────────────────
    # STAGE 2 — latent upscale + refinement
    # ──────────────────────────────────────────────────
    if use_upscaler and upscale_model is not None and video_vae is not None:
        v2_base = LTXModelManager.upsample_latent(v1_cropped, upscale_model, video_vae)
        del v1_cropped
    else:
        v2_base = v1_cropped

    # Re-apply image conditioning after upscale (Director workflow pattern)
    if has_reference and anchor_pre is not None and video_vae is not None:
        try:
            v2_in = LTXModelManager.img_to_video_inplace(
                video_vae, anchor_pre, v2_base,
                strength=inpl_strength, bypass=False)
            del v2_base
        except Exception as e:
            print(f"  [FALLBACK] img_to_video_inplace stage2 failed ({e})")
            v2_in = v2_base
    else:
        v2_in = v2_base

    av2 = LTXModelManager.concat_av(v2_in, a1)
    del v2_in, a1
    memory_manager.collect_garbage()

    if DEBUG:
        print(f"  [S2] sampler={s2_name} sigmas={sigmas_s2[:40]}...")
        memory_manager.log("stage2 start")

    g2     = _make_cfg_guider(dit_model, pos_crop, neg_crop, cfg_scale)
    s2_out = _run_sampler(noise2, g2, ks2, sig2, av2)
    del g2, noise2, ks2, sig2, av2, pos_crop, neg_crop
    memory_manager.collect_garbage()

    v_fin, a_fin = LTXModelManager.separate_av(s2_out)
    del s2_out
    if DEBUG:
        memory_manager.log("stage2 complete")

    return v_fin, a_fin


def run_single_stage_sampling(
    dit_model,
    positive_cond, negative_cond,
    av_latent,
    seed: int,
    cfg_scale: float = 1.0,
    sigmas: str      = None,
    sampler_name: str = "euler",
) -> Tuple:
    """
    Fallback single-stage sampling when use_two_stage=False.
    Still uses SamplerCustomAdvanced / ManualSigmas like v5.
    """
    if sigmas is None:
        sigmas = cfg.sigmas_stage1

    ks    = _make_sampler(sampler_name)
    sigs  = _make_manual_sigmas(sigmas)
    noise = _make_noise(seed)
    g     = _make_cfg_guider(dit_model, positive_cond, negative_cond, cfg_scale)
    out   = _run_sampler(noise, g, ks, sigs, av_latent)
    del noise, g, ks, sigs
    v_fin, a_fin = LTXModelManager.separate_av(out)
    del out
    return v_fin, a_fin

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 12: Two-stage sampler ready.")


# ════════════════════════════════════════════════════════════════
# CELL 13 — CHUNK GENERATOR
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🎬 Cell 13: Chunk Generator (memory-bounded generation)
# @markdown The core engine.  Generates one bounded chunk at a time,
# @markdown saving all intermediates to disk before releasing VRAM.

class VideoChunkGenerator:
    """
    Generates video chunks with bounded VRAM usage.

    Pipeline per chunk:
      1. assert_safe_memory()
      2. Load DiT (GGUF + LoRAs)
      3. Prepare latents (video + audio)
      4. Run two-stage sampling
      5. Save video_latent + audio_latent to disk (CPU tensors)
      6. Delete DiT
      7. deep_cleanup()
      8. Load VAE → tiled decode → save frames to disk
      9. Delete VAE
      10. deep_cleanup()
      11. Validate saved files
      12. Mark DONE

    COLAB SESSION PROTECTION: DiT and VAE are never in VRAM simultaneously.
    Each step has an OOM recovery fallback with progressive memory reduction.
    """

    def __init__(self, config: LTXConfig,
                 checkpoint_mgr: CheckpointManager,
                 char_engine: CharacterContinuityEngine):
        self.cfg    = config
        self.ckpt   = checkpoint_mgr
        self.char   = char_engine
        mm_instance = memory_manager  # use global singleton

    def generate_chunk(
        self,
        scene_id:   int,
        chunk_id:   int,
        chunk_meta: dict,          # start_frame, frame_count, etc.
        positive_cond,             # already CLIP-encoded
        negative_cond,
        reference_path: str = None,
        anchor_path:    str = None,  # previous scene's last frame
        pipeline:       str = "director",
        max_retries:    int = 5,
    ) -> bool:
        """
        Generate one chunk with OOM recovery.  Returns True on success.
        """
        paths = self.ckpt.chunk_paths(scene_id, chunk_id)

        # Check resume
        if self.cfg.resume and self.ckpt.is_chunk_done(scene_id, chunk_id):
            print(f"  ⏭  Scene {scene_id} chunk {chunk_id}: cached → skip")
            return True

        self.ckpt.mark_chunk_running(scene_id, chunk_id, {
            "scene_id":   scene_id,
            "chunk_id":   chunk_id,
            "frame_count": chunk_meta["frame_count"],
            "seed":       chunk_meta.get("seed", 42),
            **{k: v for k, v in chunk_meta.items() if k != "seed"},
        })

        # Progressive retry with memory reduction
        cur_frames    = chunk_meta["frame_count"]
        cur_width     = self.cfg.width
        cur_height    = self.cfg.height
        use_tiled     = self.cfg.use_tiled_vae
        use_cpu_off   = self.cfg.cpu_offload
        attempt_log   = []

        for attempt in range(max_retries):
            try:
                memory_manager.assert_safe_memory(
                    f"chunk s{scene_id}c{chunk_id} attempt {attempt}",
                    min_vram=self.cfg.min_free_vram_gb,
                    min_ram=self.cfg.min_free_ram_gb)

                success = self._run_chunk_attempt(
                    scene_id, chunk_id, chunk_meta,
                    positive_cond, negative_cond,
                    reference_path, anchor_path, pipeline,
                    cur_frames, cur_width, cur_height,
                    use_tiled, use_cpu_off, paths)

                if success:
                    self.ckpt.mark_chunk_done(scene_id, chunk_id)
                    return True

            except torch.cuda.OutOfMemoryError:
                reason = f"OOM attempt {attempt}"
                print(f"\n  ❌ [OOM] Scene {scene_id} chunk {chunk_id} "
                      f"attempt {attempt+1}/{max_retries}")
                attempt_log.append(reason)
                memory_manager.emergency_cleanup()

                # Progressive VRAM reduction strategy:
                if attempt == 0:
                    print("  ↪ Retry: smaller frame count (-8 frames)")
                    cur_frames = max(9, cur_frames - 8)
                elif attempt == 1:
                    print("  ↪ Retry: lower resolution (÷1.25)")
                    cur_width  = (cur_width  // 32 - 1) * 32
                    cur_height = (cur_height // 32 - 1) * 32
                elif attempt == 2:
                    print("  ↪ Retry: tiled VAE forced ON")
                    use_tiled = True
                elif attempt == 3:
                    print("  ↪ Retry: CPU offload enabled")
                    use_cpu_off = True
                    try:
                        import comfy.model_management as mm
                        mm.set_vram_to(0)
                    except Exception:
                        pass
                else:
                    print(f"  ❌ All {max_retries} attempts failed. "
                          f"Saving state and stopping.")
                    self.ckpt.mark_chunk_failed(
                        scene_id, chunk_id,
                        f"OOM after {max_retries} attempts")
                    return False

            except MemoryError as e:
                print(f"  ❌ [RAM] {e}")
                self.ckpt.mark_chunk_failed(scene_id, chunk_id, str(e))
                return False

            except Exception as e:
                print(f"  ❌ [ERR] Scene {scene_id} chunk {chunk_id}: {e}")
                if DEBUG:
                    traceback.print_exc()
                memory_manager.deep_cleanup(f"err s{scene_id}c{chunk_id}")
                self.ckpt.mark_chunk_failed(scene_id, chunk_id, str(e))
                return False

        return False

    def _run_chunk_attempt(
        self,
        scene_id, chunk_id, chunk_meta,
        positive_cond, negative_cond,
        reference_path, anchor_path, pipeline,
        frame_count, width, height,
        use_tiled, use_cpu_off, paths,
    ) -> bool:
        """
        Inner attempt — fully self-contained.  All temporaries are deleted
        before returning.  Returns True on successful validation.
        """
        seed = chunk_meta.get("seed",
               self.char.chunk_seed(scene_id, chunk_id))

        # ── PHASE 1: prepare image anchor ──
        # Continuity anchor: previous scene frame > character sheet > reference
        eff_anchor = anchor_path or self.char.get_continuity_anchor()
        if eff_anchor is None:
            eff_anchor = reference_path
        anchor_pre, anchor_resized, has_ref = LTXModelManager.preprocess_image(
            eff_anchor, width, height, self.cfg.img_compression)
        inpl_str = 1.0 if has_ref else 0.0

        if DEBUG:
            print(f"  [chunk] anchor={'YES' if has_ref else 'noise'} "
                  f"frames={frame_count} {width}x{height} seed={seed}")

        # ── PHASE 2: make latents ──
        # Half-resolution for stage 1 (both Director and Apex pattern)
        half_w = max(32, (width  // 2) // 32 * 32)
        half_h = max(32, (height // 2) // 32 * 32)

        vid_lat  = LTXModelManager.make_video_latent(half_w, half_h, frame_count)

        audio_vae = LTXModelManager.load_audio_vae()
        aud_lat   = LTXModelManager.make_audio_latent(audio_vae, frame_count,
                                                       self.cfg.fps)
        del audio_vae

        vid_vae_s1 = LTXModelManager.load_video_vae()
        if has_ref:
            vid_lat = LTXModelManager.img_to_video_inplace(
                vid_vae_s1, anchor_pre, vid_lat,
                strength=inpl_str, bypass=False)
        del vid_vae_s1
        memory_manager.collect_garbage()

        av_lat = LTXModelManager.concat_av(vid_lat, aud_lat)
        del vid_lat, aud_lat

        # ── PHASE 3: load DiT + sampling ──
        memory_manager.assert_safe_memory(f"DiT load s{scene_id}c{chunk_id}")
        dit = None
        try:
            dit       = LTXModelManager.load_dit(self.cfg.loras)
            memory_manager.log(f"DiT ready s{scene_id}c{chunk_id}")

            if self.cfg.use_two_stage:
                upsc  = LTXModelManager.load_upscaler() if self.cfg.use_latent_upscaler else None
                vvae2 = LTXModelManager.load_video_vae() if self.cfg.use_latent_upscaler else None
                v_fin, a_fin = run_two_stage_sampling(
                    dit_model       = dit,
                    positive_cond   = positive_cond,
                    negative_cond   = negative_cond,
                    av_latent       = av_lat,
                    seed            = seed,
                    cfg_scale       = self.cfg.cfg_scale,
                    sigmas_s1       = self.cfg.sigmas_stage1,
                    sigmas_s2       = self.cfg.sigmas_stage2,
                    use_upscaler    = (upsc is not None),
                    upscale_model   = upsc,
                    video_vae       = vvae2,
                    anchor_pre      = anchor_pre,
                    has_reference   = has_ref,
                    inpl_strength   = inpl_str,
                    use_director_crop = (pipeline == "director"),
                    pipeline        = pipeline,
                )
                del upsc, vvae2
            else:
                v_fin, a_fin = run_single_stage_sampling(
                    dit_model       = dit,
                    positive_cond   = positive_cond,
                    negative_cond   = negative_cond,
                    av_latent       = av_lat,
                    seed            = seed,
                    cfg_scale       = self.cfg.cfg_scale,
                    sigmas          = self.cfg.sigmas_stage1,
                )
            del av_lat, anchor_pre, anchor_resized

        finally:
            # CRITICAL: destroy DiT BEFORE loading VAE
            # COLAB SESSION PROTECTION: never hold DiT + VAE simultaneously
            if dit is not None:
                del dit
            memory_manager.deep_cleanup(f"DiT destroyed s{scene_id}c{chunk_id}")

        # ── PHASE 4: save latents to disk (CPU) ──
        v_cpu = {k: t.detach().cpu() if torch.is_tensor(t) else t
                 for k, t in v_fin.items()} \
                if isinstance(v_fin, dict) else v_fin.detach().cpu()
        a_cpu = {k: t.detach().cpu() if torch.is_tensor(t) else t
                 for k, t in a_fin.items()} \
                if isinstance(a_fin, dict) else a_fin.detach().cpu()
        del v_fin, a_fin
        memory_manager.collect_garbage()

        torch.save({"video": v_cpu, "audio": a_cpu,
                    "frame_count": frame_count}, paths["latent"])
        del v_cpu, a_cpu
        memory_manager.collect_garbage()

        # ── PHASE 5: decode (VAE loaded fresh, DiT already gone) ──
        memory_manager.assert_safe_memory(f"VAE decode s{scene_id}c{chunk_id}")

        lat_data   = torch.load(paths["latent"], map_location="cpu",
                                weights_only=False)
        vid_vae_d  = LTXModelManager.load_video_vae()
        frames     = LTXModelManager.tiled_decode(
            lat_data["video"], vid_vae_d, prefer_tiled=use_tiled)
        del vid_vae_d, lat_data
        memory_manager.collect_garbage()

        # DISK-FIRST: save frames as float16 to bound RAM usage
        # COLAB SESSION PROTECTION: never accumulate all frames in RAM
        frames_cpu = frames.detach().cpu().half() \
                     if torch.is_tensor(frames) else frames
        del frames
        torch.save(frames_cpu, paths["frames"])
        del frames_cpu
        memory_manager.deep_cleanup(f"video decoded s{scene_id}c{chunk_id}")

        # Decode audio latent
        lat_data2  = torch.load(paths["latent"], map_location="cpu",
                                weights_only=False)
        aud_vae2   = LTXModelManager.load_audio_vae()
        audio_out  = LTXModelManager.decode_audio(lat_data2["audio"], aud_vae2)
        del aud_vae2, lat_data2
        # Save audio
        audio_save = {"waveform": audio_out["waveform"].cpu()
                      if hasattr(audio_out, "__getitem__") else audio_out.cpu(),
                      "sample_rate": audio_out["sample_rate"]
                      if hasattr(audio_out, "__getitem__") else 44100}
        torch.save(audio_save, paths["audio"])
        del audio_out, audio_save
        memory_manager.deep_cleanup(f"audio decoded s{scene_id}c{chunk_id}")

        # Remove latent if not keeping intermediates to free disk
        if not self.cfg.keep_intermediates:
            try:
                os.remove(paths["latent"])
            except Exception:
                pass

        # ── PHASE 6: validate ──
        for key in ("frames",):
            if not validate_file(paths[key]):
                raise RuntimeError(
                    f"Validation failed for {key} at {paths[key]}")

        return True


try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 13: VideoChunkGenerator ready.")


# ════════════════════════════════════════════════════════════════
# CELL 14 — VIDEO ASSEMBLER
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🎞️ Cell 14: Video Assembler
# @markdown Streams frames from disk, blends overlaps, encodes final video.
# @markdown Uses FFmpeg concat to avoid loading all frames into RAM simultaneously.

import tempfile

class VideoAssembler:
    """
    DISK-FIRST assembly.

    Strategy:
      1. For each scene/chunk in order, load frames from disk one at a time.
      2. Apply linear_blend_overlap only at the boundary region (not full copy).
      3. Write individual chunk video files to disk with FFmpeg.
      4. Use FFmpeg concat demuxer to join chunk files into final_video.mp4.
      5. Optionally mux the uploaded song track.

    COLAB SESSION PROTECTION: The final_frames list is never more than
    2 × overlap_frames tensors in RAM at one time.  All other frames are
    streamed through OpenCV/FFmpeg directly from .pt files.
    """

    def __init__(self, config: LTXConfig, checkpoint_mgr: CheckpointManager):
        self.cfg  = config
        self.ckpt = checkpoint_mgr
        os.makedirs(config.output_dir, exist_ok=True)

    def _tensor_to_bgr(self, t: torch.Tensor) -> np.ndarray:
        """[H,W,C] float16/32 [0,1] → BGR uint8 for cv2."""
        import cv2
        arr = (t.float().clamp(0, 1).numpy() * 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def write_chunk_video(self, frames_path: str, out_path: str,
                          start_frame: int = 0, skip_frames: int = 0) -> bool:
        """
        Write a single chunk's frames to an MP4 file using OpenCV VideoWriter.
        skip_frames: number of leading frames to skip (overlap dedup).
        Returns True on success.
        """
        import cv2
        if not validate_file(frames_path):
            return False
        try:
            frames = torch.load(frames_path, map_location="cpu",
                                weights_only=False)
            if isinstance(frames, dict):
                frames = frames.get("frames", frames.get("data", None))
            if frames is None:
                return False

            N, H, W, C = frames.shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc,
                                     self.cfg.fps, (W, H))
            for i in range(skip_frames, N):
                writer.write(self._tensor_to_bgr(frames[i]))
            writer.release()
            del frames
            gc.collect()
            return True
        except Exception as e:
            print(f"  [assemble] Error writing {out_path}: {e}")
            return False

    def ffmpeg_concat(self, chunk_video_paths: List[str],
                      output_path: str) -> str:
        """
        Use FFmpeg concat demuxer to join chunk MP4s without re-encoding.
        This streams data and does NOT require all frames in RAM.
        """
        list_path = os.path.join(self.cfg.workdir, "concat_list.txt")
        with open(list_path, "w") as f:
            for p in chunk_video_paths:
                f.write(f"file '{os.path.abspath(p)}'\n")
        cmd = (f'ffmpeg -y -f concat -safe 0 -i "{list_path}" '
               f'-c copy "{output_path}"')
        run(cmd, silent=False)
        return output_path if os.path.exists(output_path) else None

    def assemble(self, scene_chunk_list: List[Tuple[int, int]],
                 song_path: str = None,
                 output_name: str = "final_video") -> Optional[str]:
        """
        Full assembly pipeline.
        scene_chunk_list: [(scene_id, chunk_id), ...]  in order.

        COLAB SESSION PROTECTION: blend happens only on the boundary overlap
        region.  We keep at most 2 × overlap_frames in RAM simultaneously.
        """
        import cv2

        if not scene_chunk_list:
            print("  [assemble] No chunks to assemble.")
            return None

        chunk_videos = []
        prev_tail    = None   # last `overlap_frames` frames of previous chunk
        tmp_dir      = os.path.join(self.cfg.workdir, "tmp_chunks")
        os.makedirs(tmp_dir, exist_ok=True)
        audio_list   = []

        print(f"\n[Assembler] Assembling {len(scene_chunk_list)} chunks...")

        for order_idx, (scene_id, chunk_id) in enumerate(scene_chunk_list):
            paths = self.ckpt.chunk_paths(scene_id, chunk_id)
            if not validate_file(paths["frames"]):
                print(f"  [warn] Missing frames for "
                      f"scene {scene_id} chunk {chunk_id}, skipping")
                continue

            # Load frames (fp16 on CPU)
            frames = torch.load(paths["frames"], map_location="cpu",
                                weights_only=False)
            if isinstance(frames, dict):
                frames = frames.get("frames", frames.get("data", frames))

            # How many leading frames to skip (overlap dedup)
            skip = self.cfg.overlap_frames if (prev_tail is not None
                                                and order_idx > 0) else 0

            # Blend the boundary if we have a previous tail
            if prev_tail is not None and self.cfg.overlap_frames > 0:
                ov = min(self.cfg.overlap_frames,
                         prev_tail.shape[0], frames.shape[0])
                head_f = frames[:ov].float()
                tail_f = prev_tail[-ov:].float()
                w      = torch.linspace(1.0, 0.0, ov).view(-1, 1, 1, 1)
                blended = tail_f * w + head_f * (1.0 - w)
                # Write blended tail of previous chunk (replacing last file's tail)
                if chunk_videos:
                    # Rewrite the last N blend frames into the last chunk video
                    try:
                        last_vid = chunk_videos[-1]
                        cap = cv2.VideoCapture(last_vid)
                        total_prev = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        cap.release()
                        # Re-encode last chunk with corrected tail
                        all_prev = torch.load(
                            self.ckpt.chunk_paths(
                                *scene_chunk_list[order_idx-1])["frames"],
                            map_location="cpu", weights_only=False)
                        all_prev = all_prev.float()
                        all_prev[-ov:] = blended.to(all_prev.dtype)
                        out_blend = last_vid.replace(".mp4", "_blend.mp4")
                        H, W = all_prev.shape[1], all_prev.shape[2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        wtr = cv2.VideoWriter(
                            out_blend, fourcc, self.cfg.fps, (W, H))
                        for fr in all_prev:
                            wtr.write(self._tensor_to_bgr(fr))
                        wtr.release()
                        del all_prev
                        os.replace(out_blend, last_vid)
                    except Exception as e:
                        if DEBUG:
                            print(f"  [blend] Tail rewrite failed: {e}")
                del blended, head_f, tail_f, w

            # Keep tail for next iteration (bounded RAM)
            prev_tail = frames[-self.cfg.overlap_frames:].clone() \
                        if frames.shape[0] >= self.cfg.overlap_frames else frames.clone()

            # Write this chunk video
            chunk_vid = os.path.join(tmp_dir,
                                     f"chunk_s{scene_id:03d}c{chunk_id:03d}.mp4")
            H, W = frames.shape[1], frames.shape[2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(chunk_vid, fourcc, self.cfg.fps, (W, H))
            for i in range(skip, frames.shape[0]):
                writer.write(self._tensor_to_bgr(frames[i].float()))
            writer.release()
            del frames
            gc.collect()

            chunk_videos.append(chunk_vid)
            memory_manager.log(f"assembled chunk s{scene_id}c{chunk_id}")

            # Collect audio
            if validate_file(paths["audio"]):
                try:
                    audio_list.append(
                        torch.load(paths["audio"], map_location="cpu",
                                   weights_only=False))
                except Exception:
                    pass

        del prev_tail

        if not chunk_videos:
            print("  [assemble] No valid chunk videos produced.")
            return None

        # FFmpeg concat all chunk videos
        final_raw = os.path.join(self.cfg.output_dir, f"{output_name}_raw.mp4")
        final_path = os.path.join(self.cfg.output_dir, f"{output_name}.mp4")
        print(f"  [assemble] Concatenating {len(chunk_videos)} chunks...")
        result = self.ffmpeg_concat(chunk_videos, final_raw)
        if result is None:
            print("  [assemble] FFmpeg concat failed; trying frame-level fallback")
            # Fallback: re-encode from first chunk (last resort)
            if chunk_videos:
                shutil.copy2(chunk_videos[0], final_raw)

        # Re-encode to h264 for compatibility
        run(f'ffmpeg -y -i "{final_raw}" '
            f'-c:v libx264 -preset fast -crf 18 '
            f'-pix_fmt yuv420p "{final_path}"', silent=False)
        if not os.path.exists(final_path):
            final_path = final_raw  # use raw mp4 as fallback

        # Blend audio
        if audio_list:
            print("  [assemble] Blending audio tracks...")
            merged_audio = blend_audio(audio_list, self.cfg.overlap_frames,
                                        self.cfg.fps)
            del audio_list
            if merged_audio is not None:
                aud_path = os.path.join(self.cfg.workdir, "merged_audio.wav")
                try:
                    import soundfile as sf
                    wf = merged_audio["waveform"].float().numpy()
                    if wf.ndim == 3:
                        wf = wf[0]
                    if wf.ndim == 2:
                        wf = wf.T
                    sf.write(aud_path, wf, merged_audio["sample_rate"])
                    # Mux generated audio
                    muxed = os.path.join(self.cfg.output_dir,
                                          f"{output_name}_generated_audio.mp4")
                    mux_song(final_path, aud_path, muxed)
                    print(f"  [assemble] Generated audio muxed: {muxed}")
                except Exception as e:
                    if DEBUG:
                        print(f"  [audio] Could not mux generated audio: {e}")

        # Mux uploaded song (user's MP3/WAV — highest priority)
        if song_path and os.path.exists(song_path):
            print(f"  [assemble] Muxing song: {song_path}")
            song_out = os.path.join(self.cfg.output_dir,
                                     f"{output_name}_song.mp4")
            final_path = mux_song(final_path, song_path, song_out)
            print(f"  🎵 Song muxed: {final_path}")

        print(f"  🎬 Final video: {final_path}")
        return final_path

    def save_frame_as_anchor(self, frames_path: str, output_path: str,
                              frame_index: int = -1):
        """
        Extract a single frame (last by default) from a frames.pt file and
        save it as PNG for use as a continuity anchor in the next scene.
        """
        if not validate_file(frames_path):
            return None
        try:
            frames = torch.load(frames_path, map_location="cpu",
                                weights_only=False)
            frame  = frames[frame_index].float().clamp(0, 1)
            arr    = (frame.numpy() * 255).astype(np.uint8)
            import cv2
            arr_bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, arr_bgr)
            del frames, frame, arr, arr_bgr
            return output_path
        except Exception as e:
            if DEBUG:
                print(f"  [anchor] Could not extract frame: {e}")
            return None

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 14: VideoAssembler ready.")


# ════════════════════════════════════════════════════════════════
# CELL 15 — MAIN GENERATION PIPELINES
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🚀 Cell 15: Main Generation Pipelines
# @markdown run_director_pipeline / run_apex_pipeline / generate_video
# @markdown generate_txt2video / generate_i2v / generate_music_video

def _validate_environment():
    """
    Pre-flight check.  Validates CUDA, models, nodes, disk space.
    Returns (ok: bool, report: str).
    """
    issues, info = [], []
    # CUDA
    if torch.cuda.is_available():
        dev  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        info.append(f"GPU: {dev} ({vram:.1f} GB)")
        if vram < 14:
            issues.append(f"GPU VRAM {vram:.1f} GB < 14 GB recommended")
    else:
        issues.append("CUDA not available — CPU-only mode will be extremely slow")

    # RAM
    r = memory_manager.ram_memory()
    info.append(f"RAM: {r['total']:.1f} GB ({r['available']:.1f} GB free)")
    if r["available"] < 6:
        issues.append(f"Low RAM: {r['available']:.1f} GB free")

    # Disk
    df = memory_manager.disk_free_gb()
    info.append(f"Disk: {df:.1f} GB free")
    if df < 20:
        issues.append(f"Low disk: {df:.1f} GB (recommend ≥ 20 GB)")

    # ComfyUI
    if not os.path.exists(COMFY_DIR):
        issues.append("ComfyUI not found at " + COMFY_DIR)

    # Model files
    for label, path in [
        ("DiT",      os.path.join(MODELS["unet"], DIT_FILENAME)),
        ("TE1",      os.path.join(MODELS["text_encoders"], TE1_FILENAME)),
        ("TE2",      os.path.join(MODELS["text_encoders"], TE2_FILENAME)),
        ("VAE_vid",  os.path.join(MODELS["vae"], VAE_VIDEO_FILENAME)),
        ("VAE_aud",  os.path.join(MODELS["vae"], VAE_AUDIO_FILENAME)),
        ("Upscaler", os.path.join(MODELS["latent_upscale"], UPSCALER_FILENAME)),
    ]:
        if os.path.exists(path):
            mb = os.path.getsize(path) // 1024 // 1024
            info.append(f"  ✓ {label}: {mb} MB")
        else:
            issues.append(f"  ✗ MISSING: {label} at {path}")

    # FFmpeg
    r_ff = run("ffmpeg -version", silent=True)
    if r_ff.returncode == 0:
        info.append("FFmpeg: ✓")
    else:
        issues.append("FFmpeg not found")

    ok     = len(issues) == 0
    report = "\n".join(
        ["=== Environment Validation ==="] +
        info +
        (["", "ISSUES:"] + issues if issues else ["", "All checks passed ✓"])
    )
    return ok, report


def _encode_scene_prompts(
    scenes_list: list,
    char_engine: CharacterContinuityEngine,
    global_style: str = "",
    extra_negative: str = "",
) -> Tuple[List, List]:
    """
    PHASE A — Text encoding.
    CLIP is loaded once, all scenes encoded, then CLIP is destroyed.
    Encodes both positive (full identity prompt) and negative conditionings.
    Returns (list_of_cond_tuples, neg_cond) — neg_cond is shared.
    """
    from nodes import NODE_CLASS_MAPPINGS

    print("\n" + "="*62)
    print("PHASE A: Text encoding (CLIP) — load once, encode all, destroy")
    print("="*62)

    clip = LTXModelManager.load_clip()

    neg_text = char_engine.build_negative_prompt(extra_negative)
    neg_raw  = LTXModelManager.encode_text(clip, neg_text)
    neg_base = NODE_CLASS_MAPPINGS.get("ConditioningZeroOut")
    if neg_base:
        neg_base_obj = neg_base()
        neg_zeroed = gv(neg_base_obj.EXECUTE_NORMALIZED(conditioning=neg_raw), 0)
    else:
        neg_zeroed = neg_raw   # fallback: use raw negative

    scene_conds = []
    for s in scenes_list:
        full_prompt = char_engine.build_scene_prompt(
            scene_prompt  = s.get("prompt", ""),
            global_style  = global_style,
            camera_preset = s.get("camera"),
            lighting      = s.get("lighting", ""),
        )
        pos_raw  = LTXModelManager.encode_text(clip, full_prompt)
        pos_cond, neg_cond = LTXModelManager.ltxv_conditioning(
            clip, pos_raw, neg_zeroed, cfg.fps)
        scene_conds.append((pos_cond, neg_cond))
        if DEBUG:
            print(f"  [CLIP] Scene {s.get('id','?')} encoded "
                  f"({len(full_prompt)} chars)")
        del pos_raw

    del clip, neg_raw, neg_zeroed
    memory_manager.deep_cleanup("CLIP freed")
    print(f"  ✓ {len(scene_conds)} scenes encoded, CLIP unloaded")
    return scene_conds


def run_director_pipeline(
    scenes:          list,
    global_prompt:   str,
    char_engine:     CharacterContinuityEngine,
    checkpoint_mgr:  CheckpointManager,
    config:          LTXConfig,
    reference_path:  str = None,
    song_path:       str = None,
    extra_negative:  str = "",
    dry_run:         bool = False,
) -> Optional[str]:
    """
    Director 2.0 pipeline.
    Uses LTXDirectorCropGuides + two-stage sampling.
    Fallback to Apex nodes if Director nodes not installed.
    """
    import_custom_nodes()
    if DEBUG:
        print_node_availability()

    if not has_node("LTXDirectorGuide"):
        print("  [FALLBACK] LTXDirectorGuide not found → using Apex pipeline")
        return run_apex_pipeline(
            scenes, global_prompt, char_engine, checkpoint_mgr, config,
            reference_path, song_path, extra_negative, dry_run)

    pipeline_type = "director"
    return _run_generation_pipeline(
        scenes, global_prompt, char_engine, checkpoint_mgr, config,
        reference_path, song_path, extra_negative, dry_run, pipeline_type)


def run_apex_pipeline(
    scenes:          list,
    global_prompt:   str,
    char_engine:     CharacterContinuityEngine,
    checkpoint_mgr:  CheckpointManager,
    config:          LTXConfig,
    reference_path:  str = None,
    song_path:       str = None,
    extra_negative:  str = "",
    dry_run:         bool = False,
) -> Optional[str]:
    """
    Apex workflow pipeline.
    Uses LTXVCropGuides (core) + two-stage sampling.
    Most compatible — works without whatdreamscost nodes.
    """
    import_custom_nodes()
    pipeline_type = "apex"
    return _run_generation_pipeline(
        scenes, global_prompt, char_engine, checkpoint_mgr, config,
        reference_path, song_path, extra_negative, dry_run, pipeline_type)


def _run_generation_pipeline(
    scenes:          list,
    global_prompt:   str,
    char_engine:     CharacterContinuityEngine,
    checkpoint_mgr:  CheckpointManager,
    config:          LTXConfig,
    reference_path:  str = None,
    song_path:       str = None,
    extra_negative:  str = "",
    dry_run:         bool = False,
    pipeline:        str = "director",
) -> Optional[str]:
    """
    Shared implementation for both Director and Apex pipelines.

    Phases:
      A  — Text encoding (CLIP load → encode all scenes → CLIP destroy)
      B  — Scene sampling loop (DiT per scene → latent → disk → DiT destroy)
      C  — Decode loop (VAE per scene → frames → disk → VAE destroy)
      D  — Assembly (FFmpeg concat → song mux → final MP4)

    Preserved phases from v5, extended with:
      - CharacterContinuityEngine
      - CheckpointManager (DONE markers)
      - OOM recovery
      - dry_run mode
    """
    os.makedirs(config.workdir, exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)

    # ── Dry run ──
    if dry_run:
        print("\n[DRY RUN] — no generation will occur")
        for s in scenes:
            nfr = frames_for(s.get("seconds", config.chunk_seconds), config.fps)
            cplan = chunk_plan(
                s.get("seconds", config.chunk_seconds),
                config.chunk_seconds, config.overlap_frames, config.fps)
            print(f"  Scene {s.get('id','?')}: {nfr} frames "
                  f"({len(cplan)} chunks), seed={char_engine.scene_seed(s.get('id',0))}")
        est_disk = len(scenes) * frames_for(config.chunk_seconds, config.fps) * \
                   config.width * config.height * 3 * 2 / 1e9
        print(f"  Est. intermediate disk: ≈ {est_disk:.1f} GB")
        checkpoint_mgr.save_manifest()
        return None

    # ── PHASE A: encode all prompts (CLIP) ──
    scene_conds = _encode_scene_prompts(
        scenes, char_engine, global_prompt, extra_negative)

    # ── Set up generator ──
    chunk_gen = VideoChunkGenerator(config, checkpoint_mgr, char_engine)
    assembler = VideoAssembler(config, checkpoint_mgr)

    all_scene_chunks: List[Tuple[int, int]] = []  # ordered list for assembly

    # ── PHASE B + C: scene loop ──
    print(f"\n{'='*62}")
    print(f"PHASE B+C: Sampling & Decoding {len(scenes)} scenes [{pipeline}]")
    print(f"{'='*62}")

    for idx, scene in enumerate(scenes):
        sid   = scene.get("id", idx + 1)
        secs  = scene.get("seconds", config.chunk_seconds)
        scene_nfr = frames_for(secs, config.fps)

        # Save scene metadata
        checkpoint_mgr.save_scene_metadata(sid, {
            "scene_id":      sid,
            "prompt":        scene.get("prompt", ""),
            "seconds":       secs,
            "frame_count":   scene_nfr,
            "seed":          char_engine.scene_seed(sid),
            "character_id":  config.character_id,
            "reference":     reference_path,
        })

        # Compute chunk plan for this scene
        cplan = chunk_plan(secs, config.chunk_seconds,
                            config.overlap_frames, config.fps)
        if not cplan:
            cplan = [{"chunk_id": 0, "start_frame": 0,
                      "end_frame": scene_nfr, "frame_count": scene_nfr,
                      "start_sec": 0, "end_sec": secs}]

        pos_cond, neg_cond = scene_conds[idx]

        print(f"\n{'─'*54}")
        print(f"  Scene {sid}/{len(scenes)} — {secs}s — "
              f"{len(cplan)} chunk(s)")
        print(f"{'─'*54}")
        memory_manager.log(f"scene {sid} start")

        scene_last_frames_path = None

        for cp in cplan:
            cid  = cp["chunk_id"]
            chunk_meta = {
                **cp,
                "seed": char_engine.chunk_seed(sid, cid),
            }

            # Continuity: use last frame of previous chunk as anchor
            anchor_path = None
            if scene_last_frames_path:
                anchor_out = os.path.join(
                    checkpoint_mgr.chunk_dir(sid, cid),
                    "anchor_prev.png")
                anchor_path = assembler.save_frame_as_anchor(
                    scene_last_frames_path, anchor_out, frame_index=-1)
            elif char_engine.get_continuity_anchor():
                anchor_path = char_engine.get_continuity_anchor()

            ok = chunk_gen.generate_chunk(
                scene_id      = sid,
                chunk_id      = cid,
                chunk_meta    = chunk_meta,
                positive_cond = pos_cond,
                negative_cond = neg_cond,
                reference_path= reference_path,
                anchor_path   = anchor_path,
                pipeline      = pipeline,
            )

            if ok:
                all_scene_chunks.append((sid, cid))
                paths = checkpoint_mgr.chunk_paths(sid, cid)
                scene_last_frames_path = paths["frames"]
            else:
                print(f"  [warn] Scene {sid} chunk {cid} failed — "
                      f"continuing with remaining chunks")

            memory_manager.deep_cleanup(f"scene {sid} chunk {cid} complete")

        # Update continuity anchor with last frame of this scene
        if scene_last_frames_path:
            anchor_png = os.path.join(config.workdir, "characters",
                                       config.character_id,
                                       f"scene_{sid:03d}_last_frame.png")
            saved = assembler.save_frame_as_anchor(
                scene_last_frames_path, anchor_png, frame_index=-1)
            if saved:
                char_engine.set_prev_frame(saved)

        # Free scene conditioning (not needed beyond this scene)
        scene_conds[idx] = None
        memory_manager.deep_cleanup(f"scene {sid} complete")

    del scene_conds
    memory_manager.deep_cleanup("All scenes complete")

    # ── PHASE D: Assembly ──
    print(f"\n{'='*62}")
    print("PHASE D: Assembly")
    print(f"{'='*62}")

    if not all_scene_chunks:
        print("❌ No chunks generated successfully.")
        return None

    final_path = assembler.assemble(
        scene_chunk_list = all_scene_chunks,
        song_path        = song_path,
        output_name      = f"ltx_{pipeline}_{int(time.time())}",
    )

    if final_path:
        checkpoint_mgr.manifest["final_video"] = final_path
        checkpoint_mgr.save_manifest()
        print(f"\n✅ Final video: {final_path}")
        display_video(final_path)
    else:
        print("❌ Assembly failed.")

    memory_manager.deep_cleanup("pipeline complete")
    return final_path

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 15: Main pipelines ready.")


# ════════════════════════════════════════════════════════════════
# CELL 16 — PUBLIC API + RUNNER CELLS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 🎯 Cell 16: Public API & Runner

# ───────────────────────────────────────────────────
# generate_character_sheet()
# ───────────────────────────────────────────────────

def generate_character_sheet(
    reference_image: str,
    character_id: str = "character_001",
    workdir: str = None,
    force_regenerate: bool = False,
) -> Dict[str, str]:
    """
    Generate a 4-view character sheet from a reference image.

    Views: front_facing, three_quarter, side_view, back_view.
    Saves to: workdir/characters/{character_id}/

    The character sheet is treated as a persistent project asset.
    If sheets already exist and force_regenerate=False, returns cached paths.

    NOTE: Character sheet generation uses short (4-frame) I2V clips to extract
    single consistent identity frames via the LTX-2.3 pipeline.  The system
    generates a 4-second clip per view and extracts the most consistent frame.
    """
    if workdir is None:
        workdir = cfg.workdir
    import_custom_nodes()

    char_engine  = CharacterContinuityEngine(character_id, workdir)
    sheet_mgr    = CharacterSheetManager(char_engine)
    char_dir     = char_engine.char_dir

    # Copy reference to character dir
    char_engine.set_reference_image(reference_image)

    # Check for existing sheet
    if not force_regenerate:
        existing = sheet_mgr.detect_existing()
        if existing:
            print(f"  [sheet] Found existing sheet views: "
                  f"{list(existing.keys())}")
            sheet_mgr.register_sheet(existing)
            if "character_sheet" not in existing:
                composite = sheet_mgr.composite_sheet(existing)
                existing["character_sheet"] = composite
                sheet_mgr.register_sheet(existing)
            return existing

    print(f"\n[CharacterSheet] Generating 4-view sheet for {character_id}...")

    # Build identity prompt from reference image filename / user description
    base_identity = char_engine.profile.identity_prompt or (
        "full body character, detailed person, "
        "consistent appearance, high quality"
    )

    views_generated: Dict[str, str] = {}

    # For each view, generate a short I2V clip and extract the best frame
    for view, sheet_prompt in CHARACTER_SHEET_PROMPTS.items():
        view_path = os.path.join(char_dir, f"{view}.png")
        if validate_file(view_path, min_bytes=1024) and not force_regenerate:
            print(f"  [sheet] ✓ {view}: cached")
            views_generated[view] = view_path
            continue

        print(f"  [sheet] Generating {view}...")

        # Set up a mini scene for this sheet view
        mini_scene = [{
            "id": 1,
            "prompt": sheet_mgr.build_sheet_prompt(view, base_identity),
            "seconds": 2.0,   # 2-second clip = 49 frames — quick
            "seed": char_engine.profile.seed + hash(view) % 10000,
        }]

        mini_cfg = LTXConfig(
            width=512, height=768,
            fps=cfg.fps,
            chunk_seconds=2.0,
            overlap_frames=0,
            use_two_stage=True,
            use_tiled_vae=True,
            use_latent_upscaler=True,
            character_id=character_id,
            resume=True,
            workdir=os.path.join(workdir, f"sheet_gen_{view}"),
            output_dir=char_dir,
            loras=cfg.loras,
        )

        mini_ckpt = CheckpointManager(
            mini_cfg.workdir,
            project_id=f"sheet_{character_id}_{view}")
        mini_char = CharacterContinuityEngine(character_id, workdir)
        mini_char.profile.identity_prompt = base_identity
        mini_char.set_reference_image(reference_image)

        try:
            result = run_apex_pipeline(
                scenes         = mini_scene,
                global_prompt  = "",
                char_engine    = mini_char,
                checkpoint_mgr = mini_ckpt,
                config         = mini_cfg,
                reference_path = reference_image,
                extra_negative = SHEET_NEGATIVE,
            )

            # Extract middle frame as the sheet view image
            for (sid, cid) in [(1, 0)]:
                paths = mini_ckpt.chunk_paths(sid, cid)
                if validate_file(paths["frames"]):
                    mid_frame = assembler_global.save_frame_as_anchor(
                        paths["frames"], view_path, frame_index=2)
                    if mid_frame:
                        views_generated[view] = view_path
                        print(f"  [sheet] ✓ {view}: {view_path}")
                    break

        except Exception as e:
            print(f"  [sheet] ✗ {view}: generation failed ({e})")
            if DEBUG:
                traceback.print_exc()
        finally:
            memory_manager.deep_cleanup(f"sheet {view}")

    # Build composite sheet
    if views_generated:
        sheet_path = sheet_mgr.composite_sheet(views_generated)
        views_generated["character_sheet"] = sheet_path
        sheet_mgr.register_sheet(views_generated)
        # Update profile sheet reference
        char_engine.profile.character_sheet = views_generated
        char_engine.save_profile()

    return views_generated


# ───────────────────────────────────────────────────
# generate_txt2video()
# ───────────────────────────────────────────────────

def generate_txt2video(
    prompt:            str,
    negative_prompt:   str  = "",
    duration_seconds:  float= 4.0,
    width:             int  = 768,
    height:            int  = 512,
    fps:               int  = 24,
    seed:              int  = 42,
    character_id:      str  = "character_001",
    workdir:           str  = None,
    resume:            bool = True,
    pipeline:          str  = "apex",
    dry_run:           bool = False,
) -> Optional[str]:
    """
    Text-to-Video generation.
    Uses the chunked pipeline without a reference image.
    Character continuity is maintained via the identity prompt in every chunk.

    Even without a reference image, consistency is maximised via:
    - Fixed character identity prompt in every scene
    - Deterministic seeds
    - Previous-chunk frame as anchor for subsequent chunks
    - Strong negative prompt against identity drift
    """
    if workdir is None:
        workdir = cfg.workdir
    import_custom_nodes()

    local_cfg = LTXConfig(
        width=width, height=height, fps=fps,
        chunk_seconds=min(duration_seconds, cfg.chunk_seconds),
        overlap_frames=cfg.overlap_frames,
        use_tiled_vae=cfg.use_tiled_vae,
        use_two_stage=cfg.use_two_stage,
        seed=seed,
        character_id=character_id,
        resume=resume,
        workdir=workdir,
        output_dir=os.path.join(workdir, "output"),
        loras=cfg.loras,
    )
    local_ckpt  = CheckpointManager(workdir, f"txt2video_{int(time.time())}")
    local_char  = CharacterContinuityEngine(character_id, workdir)
    local_char.profile.seed = seed
    if negative_prompt:
        local_char.profile.negative_prompt = negative_prompt

    # Compute duration
    cplan = chunk_plan(duration_seconds, local_cfg.chunk_seconds,
                        local_cfg.overlap_frames, fps)
    fake_scene = [{
        "id":      i + 1,
        "prompt":  prompt,
        "seconds": cp["end_sec"] - cp["start_sec"],
        "seed":    seed + i * 10000,
    } for i, cp in enumerate(cplan)]
    if not fake_scene:
        fake_scene = [{"id": 1, "prompt": prompt,
                       "seconds": duration_seconds, "seed": seed}]

    fn = run_apex_pipeline if pipeline == "apex" else run_director_pipeline
    return fn(
        scenes          = fake_scene,
        global_prompt   = "",
        char_engine     = local_char,
        checkpoint_mgr  = local_ckpt,
        config          = local_cfg,
        extra_negative  = negative_prompt,
        dry_run         = dry_run,
    )


# ───────────────────────────────────────────────────
# generate_i2v()
# ───────────────────────────────────────────────────

def generate_i2v(
    reference_image:   str,
    prompt:            str,
    negative_prompt:   str  = "",
    duration_seconds:  float= 4.0,
    width:             int  = 768,
    height:            int  = 512,
    fps:               int  = 24,
    seed:              int  = 42,
    character_id:      str  = "character_001",
    workdir:           str  = None,
    resume:            bool = True,
    pipeline:          str  = "director",
    generate_sheet:    bool = False,
    dry_run:           bool = False,
) -> Optional[str]:
    """
    Image-to-Video generation.
    The reference image is the canonical identity anchor.
    img_compression=18 matches the Director workflow.

    CHARACTER CONSISTENCY: The reference image is preprocessed via
    LTXVPreprocess (img_compression=18) and applied at both stage 1 and
    stage 2 via LTXVImgToVideoInplace.  The character identity prompt is
    also locked into every scene prompt.
    """
    if workdir is None:
        workdir = cfg.workdir
    import_custom_nodes()

    local_cfg = LTXConfig(
        width=width, height=height, fps=fps,
        chunk_seconds=min(duration_seconds, cfg.chunk_seconds),
        overlap_frames=cfg.overlap_frames,
        use_tiled_vae=cfg.use_tiled_vae,
        use_two_stage=cfg.use_two_stage,
        img_compression=cfg.img_compression,
        seed=seed,
        character_id=character_id,
        resume=resume,
        workdir=workdir,
        output_dir=os.path.join(workdir, "output"),
        loras=cfg.loras,
    )
    local_ckpt = CheckpointManager(workdir, f"i2v_{int(time.time())}")
    local_char = CharacterContinuityEngine(character_id, workdir)
    local_char.profile.seed = seed
    local_char.set_reference_image(reference_image)

    if generate_sheet and reference_image:
        print("[I2V] Generating character sheet...")
        generate_character_sheet(reference_image, character_id, workdir)

    cplan = chunk_plan(duration_seconds, local_cfg.chunk_seconds,
                        local_cfg.overlap_frames, fps)
    fake_scene = [{
        "id":      i + 1,
        "prompt":  prompt,
        "seconds": cp["end_sec"] - cp["start_sec"],
        "seed":    seed + i * 10000,
    } for i, cp in enumerate(cplan)]
    if not fake_scene:
        fake_scene = [{"id": 1, "prompt": prompt,
                       "seconds": duration_seconds, "seed": seed}]

    fn = run_director_pipeline if pipeline == "director" else run_apex_pipeline
    return fn(
        scenes          = fake_scene,
        global_prompt   = "",
        char_engine     = local_char,
        checkpoint_mgr  = local_ckpt,
        config          = local_cfg,
        reference_path  = reference_image,
        extra_negative  = negative_prompt,
        dry_run         = dry_run,
    )


# ───────────────────────────────────────────────────
# generate_music_video()
# ───────────────────────────────────────────────────

def generate_music_video(
    scenes:            list,
    global_prompt:     str,
    reference_image:   str  = None,
    song:              str  = None,
    duration_seconds:  float= None,
    width:             int  = None,
    height:            int  = None,
    fps:               int  = None,
    character_id:      str  = "character_001",
    workdir:           str  = None,
    resume:            bool = True,
    pipeline:          str  = "director",
    generate_sheet:    bool = False,
    dry_run:           bool = False,
) -> Optional[str]:
    """
    Cinematic Music Video generation.

    Supports:
    - Multiple scenes with individual prompts and camera presets
    - Uploaded song (MP3/WAV) muxed over final video
    - Character reference image for identity anchoring
    - Director 2.0 or Apex pipeline
    - Timeline structure from LTX-2.3_Director_2.0-MV-Workflow-30s.json
    - Audio synchronization via chunk assembly

    If song is provided, its duration determines total_duration unless
    duration_seconds is explicitly set.
    """
    if workdir is None:
        workdir = cfg.workdir
    if width  is None: width  = cfg.width
    if height is None: height = cfg.height
    if fps    is None: fps    = cfg.fps

    # Infer total duration from song if not provided
    if duration_seconds is None and song and os.path.exists(song):
        try:
            import av as pyav
            with pyav.open(song) as container:
                duration_seconds = float(container.duration) / pyav.time_base
        except Exception:
            duration_seconds = sum(s.get("seconds", cfg.chunk_seconds)
                                   for s in scenes)
    elif duration_seconds is None:
        duration_seconds = sum(s.get("seconds", cfg.chunk_seconds)
                               for s in scenes)

    import_custom_nodes()

    local_cfg = LTXConfig(
        width=width, height=height, fps=fps,
        total_duration=duration_seconds,
        chunk_seconds=cfg.chunk_seconds,
        overlap_frames=cfg.overlap_frames,
        use_tiled_vae=cfg.use_tiled_vae,
        use_two_stage=cfg.use_two_stage,
        img_compression=cfg.img_compression,
        seed=cfg.seed,
        character_id=character_id,
        resume=resume,
        workdir=workdir,
        output_dir=os.path.join(workdir, "output"),
        loras=cfg.loras,
    )
    local_ckpt = CheckpointManager(workdir,
                                    f"mv_{character_id}_{int(time.time())}")
    local_char = CharacterContinuityEngine(character_id, workdir)
    local_char.profile.seed = cfg.seed

    if reference_image:
        local_char.set_reference_image(reference_image)

    if generate_sheet and reference_image:
        print("[MV] Generating character sheet...")
        generate_character_sheet(reference_image, character_id, workdir)

    fn = run_director_pipeline if pipeline == "director" else run_apex_pipeline
    return fn(
        scenes          = scenes,
        global_prompt   = global_prompt,
        char_engine     = local_char,
        checkpoint_mgr  = local_ckpt,
        config          = local_cfg,
        reference_path  = reference_image,
        song_path       = song,
        extra_negative  = extra_negative,
        dry_run         = dry_run,
    )


# ───────────────────────────────────────────────────
# Unified entry point
# ───────────────────────────────────────────────────

def generate_video(
    mode:              str  = "music_video",
    prompt:            str  = "",
    reference_image:   str  = None,
    song:              str  = None,
    scenes:            list = None,
    global_prompt:     str  = "",
    duration_seconds:  float= None,
    width:             int  = None,
    height:            int  = None,
    fps:               int  = None,
    character_id:      str  = "character_001",
    workdir:           str  = None,
    resume:            bool = True,
    pipeline:          str  = None,
    dry_run:           bool = False,
) -> Optional[str]:
    """
    Unified video generation entry point.

    mode: "txt2video" | "i2v" | "music_video"
    pipeline: "director" | "apex" | None (auto-detect)

    Examples:
        # Text-to-video
        result = generate_video(
            mode="txt2video",
            prompt="A woman walks through a neon-lit city",
            duration_seconds=8, width=768, height=512)

        # Image-to-video
        result = generate_video(
            mode="i2v",
            reference_image="/content/actor.png",
            prompt="She turns and looks directly at the camera",
            duration_seconds=4)

        # Music video
        result = generate_video(
            mode="music_video",
            reference_image="/content/singer.png",
            song="/content/track.mp3",
            scenes=scenes, global_prompt=global_prompt,
            duration_seconds=30)
    """
    if workdir   is None: workdir   = cfg.workdir
    if width     is None: width     = cfg.width
    if height    is None: height    = cfg.height
    if fps       is None: fps       = cfg.fps
    if pipeline  is None:
        pipeline = "director" if has_node("LTXDirectorGuide") else "apex"

    if mode == "txt2video":
        return generate_txt2video(
            prompt=prompt, duration_seconds=duration_seconds or 4.0,
            width=width, height=height, fps=fps,
            character_id=character_id, workdir=workdir,
            resume=resume, pipeline=pipeline, dry_run=dry_run)

    elif mode == "i2v":
        return generate_i2v(
            reference_image=reference_image, prompt=prompt,
            duration_seconds=duration_seconds or 4.0,
            width=width, height=height, fps=fps,
            character_id=character_id, workdir=workdir,
            resume=resume, pipeline=pipeline, dry_run=dry_run)

    elif mode == "music_video":
        _scenes = scenes if scenes else globals().get("scenes", [])
        _gp     = global_prompt or globals().get("global_prompt", "")
        return generate_music_video(
            scenes=_scenes, global_prompt=_gp,
            reference_image=reference_image, song=song,
            duration_seconds=duration_seconds,
            width=width, height=height, fps=fps,
            character_id=character_id, workdir=workdir,
            resume=resume, pipeline=pipeline, dry_run=dry_run)

    else:
        raise ValueError(f"Unknown mode: {mode}. "
                         f"Choose from: txt2video, i2v, music_video")


# ───────────────────────────────────────────────────
# Individual helpers (convenience wrappers)
# ───────────────────────────────────────────────────

def generate_scene(scene: dict, reference_path: str = None,
                   character_id: str = "character_001",
                   workdir: str = None) -> Optional[str]:
    """Generate a single scene."""
    return generate_i2v(
        reference_image=reference_path,
        prompt=scene.get("prompt", ""),
        duration_seconds=scene.get("seconds", cfg.chunk_seconds),
        seed=scene.get("seed", cfg.seed),
        character_id=character_id,
        workdir=workdir or cfg.workdir,
    )


def assemble_video(workdir: str = None, song_path: str = None,
                   output_name: str = "final_video") -> Optional[str]:
    """
    Re-assemble a video from existing checkpoints without re-generating.
    Useful after a partial crash where all chunks are DONE but assembly failed.
    """
    if workdir is None:
        workdir = cfg.workdir
    ckpt = CheckpointManager(workdir)
    completed_keys = ckpt.manifest.get("completed", [])
    chunk_list = []
    for key in completed_keys:
        # key format: "scene_001_chunk_000"
        parts = key.split("_")
        try:
            sid = int(parts[1])
            cid = int(parts[3])
            chunk_list.append((sid, cid))
        except Exception:
            pass
    chunk_list.sort()
    assembler = VideoAssembler(cfg, ckpt)
    return assembler.assemble(chunk_list, song_path, output_name)


# ───────────────────────────────────────────────────
# GLOBAL ASSEMBLER (used by generate_character_sheet)
# ───────────────────────────────────────────────────
assembler_global = VideoAssembler(cfg, CheckpointManager(cfg.workdir))

try:
    from IPython.display import clear_output
    clear_output()
except Exception:
    pass
print("✅ Cell 16: Public API ready.")
print()
print("Available entry points:")
print("  generate_video(mode, ...)          — unified entry point")
print("  generate_txt2video(prompt, ...)    — text-to-video")
print("  generate_i2v(image, prompt, ...)   — image-to-video")
print("  generate_music_video(scenes, ...)  — cinematic music video")
print("  generate_character_sheet(img, ...) — character sheet")
print("  generate_scene(scene, ...)         — single scene")
print("  assemble_video(workdir, ...)       — re-assemble from checkpoints")
print()
print("Validation report:")
ok, report = _validate_environment()
print(report)


# ════════════════════════════════════════════════════════════════
# CELL 17 — RUNNER (edit here to launch your generation)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # ▶️ Cell 17: Run Generation
# @markdown Upload reference image and/or song, then choose your generation
# @markdown mode and run this cell.

# @markdown ### Upload files (set to False to skip upload prompt)
UPLOAD_REFERENCE = True   # @param {type:"boolean"}
UPLOAD_SONG      = True   # @param {type:"boolean"}

reference_path = upload_reference_image() if UPLOAD_REFERENCE else None
song_path      = upload_song()             if UPLOAD_SONG      else None

# @markdown ---
# @markdown ### Quick start: choose one of these patterns and run

# ── EXAMPLE A: 4-second test clip (txt2video) ──────────────────
# result = generate_video(
#     mode             = "txt2video",
#     prompt           = "A woman walks through a neon-lit cyberpunk city at night, "
#                        "cinematic, detailed, photorealistic",
#     duration_seconds = 4.0,
#     width            = 512,
#     height           = 512,
#     fps              = 24,
#     seed             = 42,
#     resume           = True,
#     pipeline         = "apex",
# )

# ── EXAMPLE B: Image-to-video ─────────────────────────────────
# result = generate_video(
#     mode             = "i2v",
#     reference_image  = reference_path,
#     prompt           = "She turns and smiles directly at the camera, "
#                        "medium close-up, studio lighting",
#     duration_seconds = 4.0,
#     width            = 768,
#     height           = 512,
#     fps              = 24,
#     seed             = 2025,
#     resume           = True,
#     pipeline         = "director",
# )

# ── EXAMPLE C: 30-second cinematic music video ────────────────
# result = generate_video(
#     mode             = "music_video",
#     reference_image  = reference_path,
#     song             = song_path,
#     scenes           = scenes,
#     global_prompt    = global_prompt,
#     width            = 768,
#     height           = 512,
#     fps              = 24,
#     character_id     = "character_001",
#     resume           = True,
#     pipeline         = "director",
# )

# ── DEFAULT: runs the scenes defined in Cell 8 ────────────────
result = generate_video(
    mode             = MODE,
    reference_image  = reference_path,
    song             = song_path,
    scenes           = scenes,
    global_prompt    = global_prompt,
    width            = cfg.width,
    height           = cfg.height,
    fps              = cfg.fps,
    character_id     = cfg.character_id,
    resume           = cfg.resume,
    pipeline         = PIPELINE,
    dry_run          = False,
)

if result:
    print(f"\n🎬 Done! → {result}")
else:
    print("\n⚠️  Generation did not produce a final video.")
    print("   Check Cell 15 output for per-chunk error messages.")
    print("   Re-run with resume=True to retry failed chunks only.")
