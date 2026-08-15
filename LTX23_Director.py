# -*- coding: utf-8 -*-
"""
LTX23_Director.py  (v6 — LTX-2.3 Director Studio)
Full-featured multi-scene pipeline for Google Colab T4 (16 GB VRAM)
Modes: t2v | i2v | music_video | apex_dialog
Targets: 30+ second multi-scene video, no session crashes
References:
  LTX-2.3_Director_2.0-MV-Workflow-30s.json  (LTXDirector suite, two-stage)
  LTX-2.3-Apex-Ultimate-v4.json              (PromptRelay, LTXVAddGuide, dialog)
  LTX23_Director.py v5                       (base 9-cell architecture)
"""

# ════════════════════════════════════════════════════════════════
# CELL 1 — ENVIRONMENT
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 1 — Prepare Environment
import subprocess, sys, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def run(cmd, silent=True):
    if silent:
        subprocess.run(cmd, shell=True, capture_output=True, text=True)
    else:
        subprocess.run(cmd, shell=True)

print("Installing PyTorch …")
run("pip install -q torch torchvision torchaudio", silent=False)
os.chdir("/content")
from IPython.display import clear_output
clear_output()

print("Installing Python deps …")
run("pip install -q torchsde einops diffusers accelerate psutil")
run("pip install -q av spandrel albumentations onnx opencv-python onnxruntime nest_asyncio imageio")

print("Cloning ComfyUI …")
run("git clone --branch ComfyUI_22_01_2026_v0.10.0 https://github.com/Isi-dev/ComfyUI.git")
run("pip install -q -r /content/ComfyUI/requirements.txt")
clear_output()

os.chdir("/content/ComfyUI/custom_nodes")
print("Cloning custom nodes …")
run("git clone --branch kj_1.2.6    https://github.com/Isi-dev/ComfyUI_KJNodes")
run("git clone --branch ComfyUI_GGUF_22_01_2026 https://github.com/Isi-dev/ComfyUI_GGUF.git")
# LTXVideo: tiled VAE decode + LTXVAddGuide + LTXVCropGuides + LTXVPreprocess
run("git clone https://github.com/Lightricks/ComfyUI-LTXVideo || true")
# WhatDreamsCost: LTXDirector + LTXDirectorGuide + LTXDirectorCropGuides
run("git clone https://github.com/WhatDreamsCost/ComfyUI-LTXDirector || true")
# PromptRelay: PromptRelayEncode
run("git clone https://github.com/jimmynl/ComfyUI-PromptRelay || true")


os.chdir("/content/ComfyUI/custom_nodes/ComfyUI_KJNodes")
run("pip install -q -r requirements.txt")
os.chdir("/content/ComfyUI/custom_nodes/ComfyUI_GGUF")
run("pip install -q -r requirements.txt")
os.chdir("/content/ComfyUI/custom_nodes/ComfyUI-LTXVideo")
run("pip install -q -r requirements.txt || true")
os.chdir("/content/ComfyUI/custom_nodes/ComfyUI-LTXDirector")
run("pip install -q -r requirements.txt || true")
os.chdir("/content/ComfyUI/custom_nodes/ComfyUI-PromptRelay")
run("pip install -q -r requirements.txt || true")

print("apt packages …")
run("apt-get -y install -qq aria2 ffmpeg")
clear_output()
os.chdir("/content/ComfyUI")
print("✅ Cell 1: Environment ready.")

# ════════════════════════════════════════════════════════════════
# CELL 2 — MODEL DOWNLOADS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 2 — Download Models
sys.path.insert(0, "/content/ComfyUI")
from pathlib import Path
import torch, gc, numpy as np

def model_download(url, dest_dir, filename=None, silent=True):
    """aria2c download with skip-if-exists."""
    try:
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        if filename is None:
            filename = url.split("/")[-1].split("?")[0]
        dest = os.path.join(dest_dir, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  [SKIP] {filename}")
            return filename
        cmd = ["aria2c", "--console-log-level=error", "-c", "-x", "16",
               "-s", "16", "-k", "1M", "-d", dest_dir, "-o", filename, url]
        if silent:
            cmd += ["--summary-interval=0", "--quiet"]
        print(f"  ↓ {filename} …", end=" ", flush=True)
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        ok = os.path.exists(dest) and os.path.getsize(dest) > 0
        print("Done!" if ok else "FAILED")
        return filename if ok else False
    except Exception as e:
        print(f"\n  Error {filename}: {e}")
        return False


def download_lora(link, folder="/content/ComfyUI/models/loras", civitai_token=None):
    os.makedirs(folder, exist_ok=True)
    if "civitai.com" in link.lower():
        if not civitai_token:
            raise ValueError("Civitai token required for civitai links")
        model_id = link.split("/models/")[1].split("?")[0]
        url = (f"https://civitai.com/api/download/models/{model_id}"
               f"?type=Model&format=SafeTensor&token={civitai_token}")
        import time
        fn = f"civitai_{time.strftime('%Y%m%d_%H%M%S')}.safetensors"
        run(f'wget --max-redirect=10 -q "{url}" -O "{os.path.join(folder, fn)}"')
        return fn
    return model_download(link, folder)

print("Downloading core models …")

# ── DiT (GGUF Q4_K_M — mandatory for T4, NOT fp8) ──────────────
dit_model = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/diffusion_models/"
    "ltx-2-3-22b-distilled-1.1-Q4_K_M.gguf",
    "/content/ComfyUI/models/unet")
if not dit_model:          # fallback to 19b if 22b unavailable
    dit_model = model_download(
        "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/diffusion_models/"
        "ltx-2-19b-distilled_Q4_K_M.gguf",
        "/content/ComfyUI/models/unet")

# ── Text encoders (DualCLIPLoader type="ltxv") ──────────────────
text_encoder_model = model_download(
    "https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/"
    "text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
    "/content/ComfyUI/models/text_encoders")
text_encoder2_model = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/"
    "text_encoders/ltx-2.3_text_projection_bf16.safetensors",
    "/content/ComfyUI/models/text_encoders")

# ── VAEs ────────────────────────────────────────────────────────
vae_model = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/"
    "VAE/LTX23_video_vae_bf16.safetensors",
    "/content/ComfyUI/models/vae")
vae_audio_model = model_download(
    "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/"
    "VAE/LTX23_audio_vae_bf16.safetensors",
    "/content/ComfyUI/models/vae")

# ── Latent upscaler ─────────────────────────────────────────────
upscaler_model = model_download(
    "https://huggingface.co/Lightricks/LTX-2/resolve/main/"
    "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    "/content/ComfyUI/models/latent_upscale_models")


# ── MV LoRAs (music_video mode) ─────────────────────────────────
download_mv_loras    = True   # @param {type:"boolean"}
download_dialog_lora = False  # @param {type:"boolean"}
civitai_token        = ""     # @param {type:"string"}

lora_mv_dynamic = lora_mv_omni = lora_mv_transition = lora_mv_camera = None
lora_dialog_talking_head = None

if download_mv_loras:
    lora_mv_dynamic = model_download(
        "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/loras/"
        "ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors",
        "/content/ComfyUI/models/loras")
    lora_mv_omni = model_download(
        "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/loras/"
        "LTX-2.3-OmniNFT-RL-Lora_bf16.safetensors",
        "/content/ComfyUI/models/loras")
    lora_mv_transition = model_download(
        "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/loras/"
        "ltx2.3-transition.safetensors",
        "/content/ComfyUI/models/loras")
    lora_mv_camera = model_download(
        "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/loras/"
        "LTX2.3-MVCamera-drclips.safetensors",
        "/content/ComfyUI/models/loras")

if download_dialog_lora:
    lora_dialog_talking_head = model_download(
        "https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/loras/"
        "LTX-2.3-22b-AV-LoRA-talking-head-v1.safetensors",
        "/content/ComfyUI/models/loras")

# ── Optional extra LoRAs (user-defined) ─────────────────────────
lora_extra_1 = lora_extra_2 = None
download_extra_lora_1 = False  # @param {type:"boolean"}
download_extra_lora_2 = False  # @param {type:"boolean"}
lora_extra_1_url = ""          # @param {type:"string"}
lora_extra_2_url = ""          # @param {type:"string"}
lora_extra_1_strength = 1.0    # @param {type:"number"}
lora_extra_2_strength = 1.0    # @param {type:"number"}
if download_extra_lora_1 and lora_extra_1_url:
    lora_extra_1 = download_lora(lora_extra_1_url, civitai_token=civitai_token or None)
if download_extra_lora_2 and lora_extra_2_url:
    lora_extra_2 = download_lora(lora_extra_2_url, civitai_token=civitai_token or None)

clear_output()
print("✅ Cell 2: Models downloaded.")
print(f"  DiT:       {dit_model}")
print(f"  CLIP:      {text_encoder_model} + {text_encoder2_model}")
print(f"  Video VAE: {vae_model}")
print(f"  Audio VAE: {vae_audio_model}")
print(f"  Upscaler:  {upscaler_model}")


# ════════════════════════════════════════════════════════════════
# CELL 3 — IMPORT NODES
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 3 — Import Custom Nodes
import asyncio, nest_asyncio

def import_custom_nodes():
    """Async loader for all ComfyUI built-in + external nodes."""
    from nodes import init_builtin_extra_nodes, init_external_custom_nodes
    async def _loader():
        failed = await init_builtin_extra_nodes()
        await init_external_custom_nodes()
        if failed:
            print(f"  WARN: nodes failed to load: {failed}")
    try:
        asyncio.run(_loader())
    except RuntimeError:
        nest_asyncio.apply()
        asyncio.get_event_loop().run_until_complete(_loader())

clear_output()
print("✅ Cell 3: Node loader ready.")

# ════════════════════════════════════════════════════════════════
# CELL 4 — UPLOAD HELPERS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 4 — Upload Helpers
import cv2, shutil
from google.colab import files
from IPython.display import display, HTML

def upload_file(subdir="input"):
    os.makedirs(f"/content/ComfyUI/{subdir}", exist_ok=True)
    uploaded = files.upload()
    paths = []
    for fn in uploaded.keys():
        dst = f"/content/ComfyUI/{subdir}/{fn}"
        shutil.move(f"/content/ComfyUI/{fn}", dst)
        paths.append(dst)
        print(f"  Saved: {dst}")
    return paths[0] if paths else None

def upload_reference_image():
    """Upload a single character reference image (for i2v / apex_dialog)."""
    return upload_file("input")

def upload_song():
    """Upload background music (mp3/wav) for song muxing."""
    return upload_file("input")

def upload_storyboard_images():
    """Upload multiple storyboard keyframe images (for music_video mode)."""
    os.makedirs("/content/ComfyUI/input/storyboard", exist_ok=True)
    uploaded = files.upload()
    paths = []
    for fn in sorted(uploaded.keys()):
        dst = f"/content/ComfyUI/input/storyboard/{fn}"
        shutil.move(f"/content/ComfyUI/{fn}", dst)
        paths.append(dst)
        print(f"  Saved: {dst}")
    print(f"  {len(paths)} storyboard image(s) uploaded.")
    return paths

def upload_reference_audio():
    """Upload reference audio for apex_dialog reference_audio=True mode."""
    return upload_file("input")

clear_output()
print("✅ Cell 4: Upload helpers ready.")


# ════════════════════════════════════════════════════════════════
# CELL 5 — CORE UTILITIES  (v6: page-cache drop + RAM guard + blends)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 5 — Core Utilities
import glob, json, math

# ── gv helper ───────────────────────────────────────────────────
def get_value_at_index(obj, index):
    try:
        return obj[index]
    except KeyError:
        return obj["result"][index]

gv = get_value_at_index

# ── Memory logging ───────────────────────────────────────────────
def _mem_log(tag):
    gpu = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    try:
        import psutil
        vm  = psutil.virtual_memory()
        used = (vm.total - vm.available) / 1e9
        free = vm.available / 1e9
        print(f"[MEM] {tag:<50} | GPU {gpu:.2f} GB | RAM used {used:.2f} / free {free:.2f} GB")
    except Exception:
        print(f"[MEM] {tag:<50} | GPU {gpu:.2f} GB")

def ram_free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return 99.0

# ── THE CPU-RAM FIX: advise kernel to drop mmap'd model pages ───
def drop_page_cache():
    """
    posix_fadvise(POSIX_FADV_DONTNEED) on every model file.
    Colab's cgroup counts file-backed pages against system RAM;
    the ~11 GB GGUF mmap accumulates and kills the session otherwise.
    """
    patterns = [
        "/content/ComfyUI/models/unet/*.gguf",
        "/content/ComfyUI/models/text_encoders/*.safetensors",
        "/content/ComfyUI/models/vae/*.safetensors",
        "/content/ComfyUI/models/latent_upscale_models/*.safetensors",
        "/content/ComfyUI/models/vae_approx/*.safetensors",
        "/content/ComfyUI/models/loras/*.safetensors",
    ]
    for pat in patterns:
        for f in glob.glob(pat):
            try:
                fd = os.open(f, os.O_RDONLY)
                size = os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except Exception:
                pass


# ── purge levels ─────────────────────────────────────────────────
def purge(tag=""):
    """gc + ComfyUI model-cache cleanup + CUDA cache."""
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.cleanup_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
    if tag:
        _mem_log(tag)

def purge_deep(tag=""):
    """purge + unload all models from GPU + drop OS page cache."""
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
    except Exception:
        pass
    purge()
    drop_page_cache()
    gc.collect()
    if tag:
        _mem_log(tag + " [deep]")

def ram_guard(min_free=3.0, tag=""):
    """Emergency deep purge when system free RAM falls below threshold."""
    if ram_free_gb() < min_free:
        print(f"[GUARD] free RAM {ram_free_gb():.2f} GB < {min_free} GB @ '{tag}' → deep purge")
        purge_deep(f"ram_guard:{tag}")

# ── Frame-count math ─────────────────────────────────────────────
def frames_for(seconds, fps=24):
    """
    Nearest valid LTX-2 frame count: (frames-1) % 8 == 0.
    Minimum 9 frames (1 second at 8fps, enough for a single-frame char sheet).
    """
    raw = max(9, int(round(seconds * fps)))
    snapped = ((raw - 1) // 8) * 8 + 1
    return max(9, snapped)

# ── Video overlap blend ──────────────────────────────────────────
def linear_blend_overlap(source, new_frames, overlap=5):
    """
    SVI-Pro ImageBatchExtendWithOverlap(overlap, side='source', mode='linear_blend').
    source shape: (T, H, W, C) fp16/fp32
    """
    if source is None:
        return new_frames
    if overlap <= 0 or source.shape[0] < overlap or new_frames.shape[0] < overlap:
        return torch.cat([source, new_frames], dim=0)
    src_tail  = source[-overlap:].float()
    new_head  = new_frames[:overlap].float()
    w = torch.linspace(1.0, 0.0, overlap).view(-1, 1, 1, 1)
    blended = src_tail * w + new_head * (1.0 - w)
    return torch.cat(
        [source[:-overlap], blended.to(source.dtype), new_frames[overlap:]], dim=0
    )

# ── Audio crossfade blend ────────────────────────────────────────
def blend_audio(audio_list, overlap_frames, fps):
    """Crossfade per-scene audio waveforms matching the frame-overlap window."""
    audio_list = [a for a in audio_list if a is not None]
    if not audio_list:
        return None
    result = audio_list[0]["waveform"].float()
    sr = audio_list[0]["sample_rate"]
    ov_samples = int(overlap_frames / fps * sr)
    for a in audio_list[1:]:
        w = a["waveform"].float()
        if ov_samples <= 0 or result.shape[-1] < ov_samples or w.shape[-1] < ov_samples:
            result = torch.cat([result, w], dim=-1)
            continue
        fade = torch.linspace(1.0, 0.0, ov_samples)
        result_fade = result[..., -ov_samples:] * fade
        w_fade      = w[..., :ov_samples]       * (1.0 - fade)
        blended     = result_fade + w_fade
        result = torch.cat([result[..., :-ov_samples], blended, w[..., ov_samples:]], dim=-1)
    return {"waveform": result, "sample_rate": sr}

clear_output()
print("✅ Cell 5: Utilities ready.")


# ════════════════════════════════════════════════════════════════
# CELL 6 — STORYBOARD & MODE CONFIGURATION
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 6 — Mode & Storyboard Configuration

# ── Generation mode ──────────────────────────────────────────────
# @markdown ## Generation Mode
# @markdown `t2v` | `i2v` | `music_video` | `apex_dialog`
MODE = "music_video"  # @param ["t2v", "i2v", "music_video", "apex_dialog"]

# ── Output dimensions (FINAL resolution after 2× upscale) ───────
# @markdown ## Output Dimensions (final after 2× upscale)
width  = 1280  # @param {type:"integer"}
height = 720   # @param {type:"integer"}
fps    = 24    # @param {type:"integer"}

# ── Global prompt ────────────────────────────────────────────────
# @markdown ## Global Prompt (identity anchor — prepended to every scene)
global_prompt = """\
Create a highly realistic cinematic AI music video using the provided reference image. \
Preserve the person's identity, facial structure, hairstyle, skin tone, clothing, \
body proportions, and overall appearance exactly as in the reference image. \
The singer must remain fully recognizable throughout the entire video with absolutely no identity drift.

The person is performing directly to the camera as a world-class pop, hip-hop and rap singer \
during a sold-out stadium concert. Generate perfectly synchronized lip movements.

Performance Energy: explosive stage presence, highly expressive facial acting throughout, \
constant body groove with the beat, large expressive hand gestures, camera movement synced to the beat.

Camera: drclipz, Aggressive cinematic music video camera. Fast push-in, fast pull-back, \
energetic handheld movement, rhythmic tracking shots, dynamic low-angle hero shots, \
cinematic motion blur. Camera movement follows the beat and amplifies the performance.

Lighting: Premium concert lighting with cinematic key light, colorful neon rim lights, \
volumetric atmosphere, dramatic contrast, realistic skin tones, vibrant electronic music video mood.

Overall Style: Photorealistic, blockbuster-quality AI music video, premium live concert performance, \
ultra-high facial fidelity, charismatic superstar, emotionally captivating, explosive stage energy.\
"""

# @markdown ## Negative Prompt
negative_prompt = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)


# ── APEX DIALOG extra prompts ────────────────────────────────────
# @markdown ## Apex Dialog (apex_dialog mode only)
# @markdown Local prompts separated by ` | ` (one per scene/segment)
apex_local_prompts = """\
[speaker_1][neutral]: The cat is calmly sitting in the passenger seat of a car at night, \
lips sync to the audio. | \
[speaker_1][thoughtful]: The cat gazes out the window at passing neon lights, \
lips sync to the audio.\
"""
# @markdown PromptRelay epsilon blending weight (0.001 = nearly full local override)
apex_epsilon = 0.001  # @param {type:"number"}

# ── Scene list ───────────────────────────────────────────────────
# @markdown ## Scene List (up to 8 scenes)
# @markdown Fields: id, prompt, seconds, seed, image (path or null), view, speaker, emotion
# @markdown `image` = storyboard keyframe path for music_video; null for t2v/apex_dialog.
# @markdown `view`  = "front" | "three_quarter" | "back"  (which character-sheet crop to use).
scenes_json = """
[
  {"id":1, "prompt":"Medium close-up, the performer sings into the mic, neon rim light, slow dolly-left.",
   "seconds":9.4, "seed":2025, "image":null, "view":"front",       "speaker":null, "emotion":null},
  {"id":2, "prompt":"Wide shot, crowd hands raised, pyrotechnics behind, performer gestures wide.",
   "seconds":6.7, "seed":2125, "image":null, "view":"three_quarter","speaker":null, "emotion":null},
  {"id":3, "prompt":"Low-angle hero shot, performer points directly at camera, spotlight burst.",
   "seconds":5.5, "seed":2225, "image":null, "view":"front",       "speaker":null, "emotion":null},
  {"id":4, "prompt":"Tracking shot circling the performer mid-song, crowd silhouettes.",
   "seconds":9.4, "seed":2325, "image":null, "view":"three_quarter","speaker":null, "emotion":null},
  {"id":5, "prompt":"Extreme close-up on face, emotional peak, tears forming, final note.",
   "seconds":3.5, "seed":2425, "image":null, "view":"front",       "speaker":null, "emotion":null}
]
"""
scenes = json.loads(scenes_json)

# ── Per-mode LoRA config ─────────────────────────────────────────
# @markdown ## LoRA Configuration
img_compression = 18   # @param {type:"integer"}   # Director uses 18 (strong identity)
overlap_frames  = 5    # @param {type:"integer"}
continuity = "chain_last_frame"  # @param ["chain_last_frame", "shared_anchor"]
# chain_last_frame: last frame of scene N → anchor for scene N+1
# shared_anchor:   same reference image throughout all scenes

# ── Audio flags ──────────────────────────────────────────────────
# @markdown ## Audio Flags
use_song_audio   = True   # @param {type:"boolean"}  mux uploaded song over final video
reference_audio  = False  # @param {type:"boolean"}  apex_dialog: use uploaded reference audio

# ── System flags ─────────────────────────────────────────────────
# @markdown ## System Flags
use_tiled_vae              = True   # @param {type:"boolean"}
resume                     = True   # @param {type:"boolean"}
generate_character_sheet   = True   # @param {type:"boolean"}
# @markdown Character description for auto-generated character sheet
character_desc = "a young woman with long dark hair, wearing a black leather jacket"  # @param {type:"string"}

# ── Computed totals ──────────────────────────────────────────────
_total_frames = (sum(frames_for(s.get("seconds", 6), fps) for s in scenes)
                 - overlap_frames * max(0, len(scenes) - 1))
print(f"✅ Cell 6: MODE={MODE} | {len(scenes)} scenes | {width}×{height} @ {fps} fps")
print(f"   Est. final length ≈ {_total_frames/fps:.1f}s ({_total_frames} frames after blend)")
print(f"   Continuity={continuity} | img_compression={img_compression}")


# ════════════════════════════════════════════════════════════════
# CELL 7 — BUILDING BLOCKS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 7 — Pipeline Building Blocks

from nodes import NODE_CLASS_MAPPINGS, LoraLoaderModelOnly
import folder_paths

# ── Safe node getter ──────────────────────────────────────────────
def _node(name):
    """Return a node instance or raise KeyError with a clear message."""
    if name not in NODE_CLASS_MAPPINGS:
        raise KeyError(f"Node '{name}' not found — is the custom node repo installed?")
    return NODE_CLASS_MAPPINGS[name]()

def _node_optional(name):
    """Return node instance or None if not available."""
    try:
        return NODE_CLASS_MAPPINGS[name]()
    except (KeyError, Exception):
        return None

# ── DiT + LoRA loader ────────────────────────────────────────────
def load_dit_with_loras(lora_configs):
    """
    Load DiT GGUF + stack LoRAs + optional KJNodes speed patches.
    lora_configs: list of {enabled, name, strength}
    """
    unet  = _node("UnetLoaderGGUF")
    model = gv(unet.load_unet(unet_name=dit_model), 0)

    loader = LoraLoaderModelOnly()
    for cfg in lora_configs:
        if cfg.get("enabled") and cfg.get("name"):
            model = loader.load_lora_model_only(model, cfg["name"], cfg["strength"])[0]
            print(f"  + LoRA: {cfg['name']} @ {cfg['strength']}")

    # KJNodes speed patches (optional, gracefully skipped if unavailable)
    try:
        sage  = _node("PathchSageAttentionKJ")
        model = gv(sage.EXECUTE_NORMALIZED(model=model, sage_attention="auto"), 0)
        print("  + SageAttention patched")
    except Exception:
        pass
    try:
        cff   = _node("LTXVChunkFeedForward")
        model = gv(cff.EXECUTE_NORMALIZED(model=model, chunks=8, dim_threshold=4096), 0)
        print("  + LTXVChunkFeedForward (chunks=8)")
    except Exception:
        pass

    return model


# ── Image preprocessing (Director-strength) ──────────────────────
def preprocess_image(img_path, target_w, target_h, img_compression=18, longer_edge=848):
    """
    Director guide preprocessing:
      LoadImage → ResizeImageMaskNode(bicubic, center-crop) →
      ResizeImagesByLongerEdge(848) → LTXVPreprocess(img_compression=18).
    Returns (preprocessed_tensor, resized_tensor, has_image:bool).
    Falls back to noise if img_path is None or missing.
    """
    prep = _node("LTXVPreprocess")

    if img_path and os.path.exists(img_path):
        li   = _node("LoadImage")
        loaded      = li.load_image(image=img_path)
        raw_img     = gv(loaded, 0)
        del loaded

        # Resize to target dimensions with center-crop
        try:
            rim    = _node("ResizeImageMaskNode")
            resized_out = rim.EXECUTE_NORMALIZED(
                input=raw_img,
                scale_method="bicubic",
                resize_type={"resize_type": "scale dimensions",
                             "width": target_w, "height": target_h,
                             "crop": "center"})
            resized_img = gv(resized_out, 0)
            del resized_out
        except Exception:
            # Fallback: ImageResizeKJv2 if ResizeImageMaskNode unavailable
            try:
                rkj = _node("ImageResizeKJv2")
                resized_out = rkj.EXECUTE_NORMALIZED(
                    image=raw_img, width=target_w, height=target_h,
                    upscale_method="lanczos", keep_proportion="crop",
                    pad_color="0, 0, 0", crop_position="center",
                    divisible_by=32, device="cpu")
                resized_img = gv(resized_out, 0)
                del resized_out
            except Exception:
                resized_img = raw_img

        # Resize longer edge to 848 (Director recommendation)
        try:
            rble  = _node("ResizeImagesByLongerEdge")
            longer_out  = rble.EXECUTE_NORMALIZED(longer_edge=longer_edge, images=resized_img)
            longer_img  = gv(longer_out, 0)
            del longer_out
        except Exception:
            longer_img = resized_img

        pre_out = prep.EXECUTE_NORMALIZED(img_compression=img_compression, image=longer_img)
        pre_img = gv(pre_out, 0)
        del raw_img, longer_img, pre_out
        return pre_img, resized_img, True

    # No image — generate grey noise placeholder
    noise       = torch.full((1, target_h, target_w, 3), 0.5)
    pre_out     = prep.EXECUTE_NORMALIZED(img_compression=img_compression, image=noise)
    pre_img     = gv(pre_out, 0)
    del pre_out
    return pre_img, noise, False


# ── Character sheet (auto-generate once, crop into views) ────────
_anchor_cache = {}   # {path_key → (pre_img, resized_img, has_image)}

def get_or_build_character_sheet(character_desc, workdir, dit_model_name,
                                 lora_configs, target_w, target_h, fps_val):
    """
    1. If {workdir}/character_sheet.png exists → load it, skip generation.
    2. Otherwise run a 1-frame T2V pass through the same pipeline → save PNG.
    3. Crop into thirds → front_view.png, three_quarter.png, back_view.png.
    Returns dict of view_name → path.
    """
    sheet_path      = f"{workdir}/character_sheet.png"
    front_path      = f"{workdir}/front_view.png"
    tq_path         = f"{workdir}/three_quarter.png"
    back_path       = f"{workdir}/back_view.png"

    view_paths = {"front": front_path, "three_quarter": tq_path, "back": back_path}

    if all(os.path.exists(p) for p in view_paths.values()):
        print("  [CharSheet] All view crops found on disk — skipping generation.")
        return view_paths

    if os.path.exists(sheet_path) and os.path.getsize(sheet_path) > 0:
        print("  [CharSheet] Sheet found on disk — deriving view crops.")
    else:
        # ── Generate character sheet via 1-frame T2V ──
        print("  [CharSheet] Generating character reference sheet …")
        sheet_prompt = (
            f"Character reference sheet of {character_desc}: three full-body views "
            "arranged side by side — front facing view, 3/4 side view, and back view. "
            "High resolution, flat studio lighting, consistent anatomical proportions "
            "across all views, solid white background, neutral standing pose, "
            "character turnaround sheet."
        )
        nfr = frames_for(1 / fps_val, fps_val)   # single frame (snaps to 9)

        from nodes import NODE_CLASS_MAPPINGS as NCM
        dcl     = NCM["DualCLIPLoader"]()
        cte     = NCM["CLIPTextEncode"]()
        ltxvc   = NCM["LTXVConditioning"]()
        czout   = NCM["ConditioningZeroOut"]()
        evl     = NCM["EmptyLTXVLatentVideo"]()
        eal     = NCM["LTXVEmptyLatentAudio"]()
        vvl_kj  = NCM["VAELoaderKJ"]()
        concat  = NCM["LTXVConcatAVLatent"]()
        rn      = NCM["RandomNoise"]()
        ksels   = NCM["KSamplerSelect"]()
        msigsm  = NCM["ManualSigmas"]()
        cfg_g   = NCM["CFGGuider"]()
        sca     = NCM["SamplerCustomAdvanced"]()
        sep     = NCM["LTXVSeparateAVLatent"]()
        upl     = NCM["LatentUpscaleModelLoader"]()
        vvl     = NCM["VAELoader"]()
        ltxvlu  = NCM["LTXVLatentUpsampler"]()
        cg      = NCM["LTXVCropGuides"]()
        trim    = NCM["TrimVideoLatent"]()

        half_w, half_h = target_w // 2, target_h // 2

        with torch.inference_mode():
            clip_obj = gv(dcl.load_clip(
                clip_name1=text_encoder_model, clip_name2=text_encoder2_model,
                type="ltxv", device="default"), 0)
            pos_enc  = gv(cte.encode(text=sheet_prompt, clip=clip_obj), 0)
            neg_raw  = gv(cte.encode(text="", clip=clip_obj), 0)
            del clip_obj, dcl, cte
            purge_deep("CharSheet: CLIP freed")

            cond_out = ltxvc.EXECUTE_NORMALIZED(
                frame_rate=fps_val, positive=pos_enc, negative=neg_raw)
            neg_enc  = gv(czout.zero_out(gv(cond_out, 0)), 0)
            pos_cond = gv(cond_out, 0)
            del cond_out, pos_enc, neg_raw

            empty_lat = evl.EXECUTE_NORMALIZED(
                width=half_w, height=half_h, length=nfr, batch_size=1)
            ava       = gv(vvl_kj.load_vae(
                vae_name=vae_audio_model, device="main_device", weight_dtype="fp16"), 0)
            aud_lat   = eal.EXECUTE_NORMALIZED(
                frames_number=nfr, frame_rate=fps_val, batch_size=1, audio_vae=ava)
            del ava
            av_in  = concat.EXECUTE_NORMALIZED(
                video_latent=gv(empty_lat, 0), audio_latent=gv(aud_lat, 0))
            del empty_lat

            sig_s1 = msigsm.EXECUTE_NORMALIZED(
                sigmas="1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")
            sig_s2 = msigsm.EXECUTE_NORMALIZED(sigmas="0.909375, 0.725, 0.421875, 0.0")
            ks_euler = ksels.EXECUTE_NORMALIZED(sampler_name="euler")

            dit = load_dit_with_loras(lora_configs)
            purge("CharSheet: DiT loaded")

            n1  = rn.EXECUTE_NORMALIZED(noise_seed=42)
            g1  = cfg_g.EXECUTE_NORMALIZED(cfg=1, model=dit,
                    positive=pos_cond, negative=neg_enc)
            s1  = sca.EXECUTE_NORMALIZED(
                    noise=gv(n1, 0), guider=gv(g1, 0),
                    sampler=gv(ks_euler, 0), sigmas=gv(sig_s1, 0),
                    latent_image=gv(av_in, 0))
            del n1, g1, av_in
            sep1  = sep.EXECUTE_NORMALIZED(av_latent=gv(s1, 0))
            del s1
            v1, a1 = gv(sep1, 0), gv(sep1, 1)
            del sep1
            crop1 = cg.EXECUTE_NORMALIZED(positive=pos_cond, negative=neg_enc, latent=v1)
            del v1
            purge("CharSheet: stage1 done")

            up_model = gv(upl.EXECUTE_NORMALIZED(model_name=upscaler_model), 0)
            vva      = gv(vvl.load_vae(vae_name=vae_model), 0)
            ups      = ltxvlu.upsample_latent(
                         samples=gv(crop1, 2), upscale_model=up_model, vae=vva)
            del up_model
            av2 = concat.EXECUTE_NORMALIZED(
                video_latent=gv(ups, 0), audio_latent=a1)
            del ups, a1
            n2  = rn.EXECUTE_NORMALIZED(noise_seed=0)
            g2  = cfg_g.EXECUTE_NORMALIZED(cfg=1, model=dit,
                    positive=gv(crop1, 0), negative=gv(crop1, 1))
            s2  = sca.EXECUTE_NORMALIZED(
                    noise=gv(n2, 0), guider=gv(g2, 0),
                    sampler=gv(ks_euler, 0), sigmas=gv(sig_s2, 0),
                    latent_image=gv(av2, 0))
            del n2, g2, av2, crop1
            sep2 = sep.EXECUTE_NORMALIZED(av_latent=gv(s2, 0))
            del s2, dit
            purge_deep("CharSheet: DiT freed")

            v_fin   = gv(sep2, 0)
            trimmed = trim.EXECUTE_NORMALIZED(samples=v_fin, trim_amount=0)
            del sep2, v_fin

            ram_guard(min_free=3.0, tag="CharSheet decode")
            vva_d = gv(vvl.load_vae(vae_name=vae_model), 0)
            frames = tiled_decode(gv(trimmed, 0), vva_d, prefer_tiled=True)
            del vva_d, trimmed
            purge("CharSheet: decoded")

        # Save sheet PNG (first frame only)
        frame0 = frames[0].float().cpu().numpy()
        del frames
        frame0 = (frame0 * 255).clip(0, 255).astype("uint8")
        cv2.imwrite(sheet_path, cv2.cvtColor(frame0, cv2.COLOR_RGB2BGR))
        print(f"  [CharSheet] Saved → {sheet_path}")
        purge_deep("CharSheet: complete")

    # ── Crop sheet into thirds → front / three_quarter / back ──
    import cv2 as cv2_
    sheet = cv2_.imread(sheet_path)
    if sheet is not None:
        h_s, w_s = sheet.shape[:2]
        third = w_s // 3
        crops = [
            ("front",         sheet[:, 0:third]),
            ("three_quarter", sheet[:, third:2*third]),
            ("back",          sheet[:, 2*third:]),
        ]
        for view_name, crop in crops:
            cv2_.imwrite(view_paths[view_name], crop)
            print(f"  [CharSheet] Saved {view_name} → {view_paths[view_name]}")
    else:
        print("  [CharSheet] WARN: Could not load sheet for cropping.")

    return view_paths


# ── Tiled decode ─────────────────────────────────────────────────
def tiled_decode(video_latent, vae, prefer_tiled=True):
    """
    Tiled video VAE decode with cascading fallbacks:
      1. LTXVSpatioTemporalTiledVAEDecode (KJNodes/LTXVideo)
      2. VAEDecodeTiled (Apex style, tile_size=512)
      3. VAEDecode plain
    DiT must already be freed before calling this.
    """
    if prefer_tiled:
        # Option A: LTXVideo spatio-temporal tiled decode
        try:
            tiled = _node("LTXVSpatioTemporalTiledVAEDecode")
            return gv(tiled.EXECUTE_NORMALIZED(
                vae=vae, latents=video_latent,
                spatial_tiles=2, spatial_overlap=8,
                temporal_tile_length=48, temporal_overlap=4,
                last_frame_fix=False,
                working_device="auto", working_dtype="auto"), 0)
        except Exception as e:
            print(f"  [decode] LTXVSpatioTemporalTiledVAEDecode unavailable ({e})")

        # Option B: VAEDecodeTiled (Apex parameters)
        try:
            vdt = _node("VAEDecodeTiled")
            return gv(vdt.decode(
                samples=video_latent, vae=vae,
                tile_size=512, overlap=64,
                temporal_size=512, temporal_overlap=4), 0)
        except Exception as e:
            print(f"  [decode] VAEDecodeTiled unavailable ({e})")

    # Option C: plain VAEDecode
    vd = _node("VAEDecode")
    return gv(vd.decode(samples=video_latent, vae=vae), 0)

# ── Save / display / mux ─────────────────────────────────────────
def save_video(frames_f32, fps_val, filename_prefix="LTXStudio/final"):
    """
    Save float32 (T,H,W,3) tensor as mp4 via ComfyUI CreateVideo node.
    Returns output path string.
    """
    cv  = _node("CreateVideo")
    out = cv.EXECUTE_NORMALIZED(fps=fps_val, images=frames_f32, audio=None)
    vid = gv(out, 0)

    # Persist to disk
    w_px = frames_f32.shape[2]
    h_px = frames_f32.shape[1]
    full_dir, fn, counter, _, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), w_px, h_px)
    path = os.path.join(full_dir, f"{fn}_{counter:05d}_.mp4")
    try:
        vid.save_to(path, format="video/mp4", codec="h264", metadata=None)
    except Exception:
        # Fallback save via imageio
        import imageio
        writer = imageio.get_writer(path, fps=fps_val, codec="libx264",
                                    quality=8, macro_block_size=16)
        for i in range(frames_f32.shape[0]):
            frame = (frames_f32[i].numpy() * 255).clip(0, 255).astype("uint8")
            writer.append_data(frame)
        writer.close()
    return path

def display_video(path):
    from base64 import b64encode
    data = open(path, "rb").read()
    b64  = b64encode(data).decode()
    mime = "video/mp4"
    display(HTML(
        f'<video width="720" controls autoplay loop muted>'
        f'<source src="data:{mime};base64,{b64}" type="{mime}"></video>'
    ))

def mux_song(video_path, song_path, output_path=None):
    """Mux audio track from song_path over video_path (video wins on length)."""
    if output_path is None:
        output_path = video_path.replace(".mp4", "_song.mp4")
    run(
        f'ffmpeg -y -i "{video_path}" -i "{song_path}" '
        f'-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest "{output_path}"',
        silent=False
    )
    return output_path

clear_output()
print("✅ Cell 7: Building blocks ready.")


# ════════════════════════════════════════════════════════════════
# CELL 8 — MAIN PIPELINE  mainLTX_Studio_Director()
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 8 — Main Pipeline

def mainLTX_Studio_Director(
    # ── scene graph ──────────────────────────────────────────
    scenes,
    global_prompt,
    negative_prompt,
    mode             = "t2v",        # "t2v"|"i2v"|"music_video"|"apex_dialog"
    # ── geometry ─────────────────────────────────────────────
    width            = 1280,
    height           = 720,
    fps              = 24,
    # ── reference inputs ─────────────────────────────────────
    reference_path   = None,         # i2v / apex_dialog anchor image
    song_path        = None,         # mp3/wav to mux at the end
    reference_audio_path = None,     # apex_dialog: pre-existing audio latent source
    # ── mode-specific flags ───────────────────────────────────
    apex_local_prompts_str = "",      # "|"-separated local prompts
    apex_epsilon     = 0.001,
    reference_audio  = False,        # True → encode+mask ref audio instead of empty
    continuity       = "chain_last_frame",  # "chain_last_frame"|"shared_anchor"
    # ── memory / quality ─────────────────────────────────────
    img_compression  = 18,
    overlap_frames   = 5,
    use_tiled_vae    = True,
    use_song_audio   = True,
    resume           = True,
    generate_character_sheet = True,
    character_desc   = "",
    lora_configs     = None,
    workdir          = "/content/LTXStudio_work",
):
    """
    Phase A  — CLIP encode all scene prompts → destroy CLIP
    Phase A2 — Character sheet (auto-gen or skip) + anchor cache
    Phase B  — Per-scene two-stage sampling (DiT load → sample → destroy → cache)
    Phase C  — Per-scene tiled decode (video + audio → disk)
    Phase D  — Stream-assembly + overlap blend + audio blend + song mux + display
    """
    import_custom_nodes()
    clear_output()
    os.makedirs(workdir, exist_ok=True)
    if lora_configs is None:
        lora_configs = []

    mode = mode.lower().strip()
    print(f"\n{'═'*62}")
    print(f"  LTX-2.3 Director Studio  |  mode={mode.upper()}  |  {width}×{height}@{fps}fps")
    print(f"  {len(scenes)} scene(s)  |  workdir={workdir}")
    print(f"{'═'*62}\n")

    # ── Instantiate reusable lightweight nodes ──────────────────
    cliptextencode       = _node("CLIPTextEncode")
    ltxvconditioning     = _node("LTXVConditioning")
    conditioningzeroout  = _node("ConditioningZeroOut")
    emptyltxvlatentvideo = _node("EmptyLTXVLatentVideo")
    ltxvemptylatentaudio = _node("LTXVEmptyLatentAudio")
    ltxvconcatavlatent   = _node("LTXVConcatAVLatent")
    samplercustomadvanced= _node("SamplerCustomAdvanced")
    ltxvseparateavlatent = _node("LTXVSeparateAVLatent")
    ltxvcropguides       = _node("LTXVCropGuides")
    ltxvlatentupsampler  = _node("LTXVLatentUpsampler")
    ltxvaudiovaedecode   = _node("LTXVAudioVAEDecode")
    vaeloader            = _node("VAELoader")
    vaeloaderkj          = _node("VAELoaderKJ")
    latentupscaleloader  = _node("LatentUpscaleModelLoader")
    ksamplerselect       = _node("KSamplerSelect")
    manualsigmas         = _node("ManualSigmas")
    randomnoise          = _node("RandomNoise")
    cfgguider            = _node("CFGGuider")
    trimvideolat         = _node("TrimVideoLatent")

    # Mode-specific nodes (optional with fallback)
    ltxv_img_cond_only   = _node_optional("LTXVImgToVideoConditionOnly")
    ltxv_img_inplace     = _node_optional("LTXVImgToVideoInplace")
    director_guide       = _node_optional("LTXDirectorGuide")
    director_crop        = _node_optional("LTXDirectorCropGuides")
    prompt_relay         = _node_optional("PromptRelayEncode")
    ltxv_add_guide       = _node_optional("LTXVAddGuide")
    solidmask_node       = _node_optional("SolidMask")
    setlatentnoisemask   = _node_optional("SetLatentNoiseMask")
    ltxvaudiovaeencode   = _node_optional("LTXVAudioVAEEncode")
    loadaudio_node       = _node_optional("LoadAudioUI")

    # ── Sampler / sigma presets ─────────────────────────────────
    ks_euler           = ksamplerselect.EXECUTE_NORMALIZED(sampler_name="euler")
    ks_euler_anc_pp    = ksamplerselect.EXECUTE_NORMALIZED(sampler_name="euler_ancestral_cfg_pp")
    ks_euler_cfg_pp    = ksamplerselect.EXECUTE_NORMALIZED(sampler_name="euler_cfg_pp")

    # Stage-1 sigmas (8-step distilled schedule)
    sig_s1_std  = manualsigmas.EXECUTE_NORMALIZED(
        sigmas="1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")
    # Stage-2 sigmas (4-step refinement)
    sig_s2_std  = manualsigmas.EXECUTE_NORMALIZED(sigmas="0.909375, 0.725, 0.421875, 0.0")
    # Apex stage-2 alternative
    sig_s2_apex = manualsigmas.EXECUTE_NORMALIZED(sigmas="0.85, 0.7250, 0.4219, 0.0")

    # Stage-2 noise is FIXED (seed=0) for deterministic refinement every scene
    noise_s2_fixed = randomnoise.EXECUTE_NORMALIZED(noise_seed=0)

    is_apex    = mode == "apex_dialog"
    is_mv      = mode == "music_video"
    is_i2v     = mode == "i2v"
    is_t2v     = mode == "t2v"

    # Half-resolution for sampling (Stage 1) → 2× upscale (Stage 2)
    half_w = width  // 2
    half_h = height // 2


    # ════════════════════════════════════════════════════════
    # PHASE A — CLIP encode all prompts, then destroy CLIP
    # Memory rationale: Gemma-12B encoder is ~6 GB; keeping it
    # resident during DiT sampling would OOM the T4.
    # ════════════════════════════════════════════════════════
    print(f"{'='*62}\nPHASE A: Text encoding (CLIP → destroy)\n{'='*62}")

    dcl      = _node("DualCLIPLoader")
    clip_obj = gv(dcl.load_clip(
        clip_name1=text_encoder_model, clip_name2=text_encoder2_model,
        type="ltxv", device="default"), 0)
    _mem_log("CLIP loaded")

    # Parse "|" separated local prompts for apex_dialog
    if is_apex and apex_local_prompts_str.strip():
        local_segs = [s.strip() for s in apex_local_prompts_str.split("|")]
    else:
        local_segs = [None] * len(scenes)

    # Encode per-scene positives + global negative
    neg_raw_enc = gv(cliptextencode.encode(text=negative_prompt, clip=clip_obj), 0)

    scene_conds = []   # list of (pos_cond, neg_cond, nfr) per scene
    for idx, scene in enumerate(scenes):
        # Build per-scene prompt
        scene_prompt = scene.get("prompt", "")
        speaker  = scene.get("speaker")
        emotion  = scene.get("emotion")

        if is_apex:
            # apex_dialog: format dialog tag + use local_seg override if available
            local_override = local_segs[idx] if idx < len(local_segs) else None
            if speaker and emotion:
                dialog_tag = f"[{speaker}][{emotion}]: {scene_prompt}"
            elif local_override:
                dialog_tag = local_override
            else:
                dialog_tag = scene_prompt
            full_prompt = f"{global_prompt} {dialog_tag}".strip()
        else:
            # t2v / i2v / music_video: prepend global identity block
            full_prompt = f"{global_prompt} {scene_prompt}".strip()

        pos_enc  = gv(cliptextencode.encode(text=full_prompt, clip=clip_obj), 0)
        nfr      = frames_for(scene.get("seconds", 6), fps)
        cond_out = ltxvconditioning.EXECUTE_NORMALIZED(
            frame_rate=fps, positive=pos_enc, negative=neg_raw_enc)
        # Zero-out negative (both MV and Apex use ConditioningZeroOut)
        neg_zero = gv(conditioningzeroout.zero_out(gv(cond_out, 1)), 0)
        scene_conds.append((gv(cond_out, 0), neg_zero, nfr, full_prompt))
        del pos_enc, cond_out
        print(f"  ✓ Scene {scene.get('id', idx+1)} encoded ({nfr} frames, "
              f"{nfr/fps:.1f}s)")

    del dcl, clip_obj, neg_raw_enc
    purge_deep("PHASE A: CLIP destroyed")


    # ════════════════════════════════════════════════════════
    # PHASE A2 — Character sheet + anchor cache
    # Memory rationale: sheet generation uses a full DiT pass
    # but completes before any scene sampling begins.
    # ════════════════════════════════════════════════════════
    print(f"\n{'='*62}\nPHASE A2: Character sheet + anchor cache\n{'='*62}")

    view_paths    = {}
    anchor_images = {}   # view_name → (pre_img, resized_img, has_image)

    if generate_character_sheet and character_desc.strip() and (is_t2v or is_i2v):
        view_paths = get_or_build_character_sheet(
            character_desc, workdir, dit_model,
            lora_configs, width, height, fps)
        purge_deep("A2: character sheet complete")

    def _get_anchor(img_path, view="front"):
        """
        Return preprocessed anchor for a given image path + view.
        - If img_path provided → use it directly.
        - If view_paths has a view crop → use that crop.
        - Else → noise placeholder.
        Priority: explicit img_path > view_crop > reference_path > noise.
        """
        key = img_path or (view_paths.get(view) if view_paths else reference_path)
        if key not in _anchor_cache:
            effective = (img_path or view_paths.get(view) or reference_path)
            _anchor_cache[key] = preprocess_image(
                effective, width, height, img_compression)
        return _anchor_cache[key]

    # Pre-warm shared reference anchor once
    shared_anchor = _get_anchor(reference_path, view="front")
    has_ref_global = shared_anchor[2]
    print(f"  Shared reference: {'YES' if has_ref_global else 'none (noise placeholder)'}")

    # ── Apex-specific: prepare reference audio latent if needed ──
    ref_audio_latent = None
    if is_apex and reference_audio and reference_audio_path and os.path.exists(reference_audio_path):
        if ltxvaudiovaeencode and solidmask_node and setlatentnoisemask:
            print("  Encoding reference audio (apex_dialog, reference_audio=True) …")
            try:
                ava_tmp = gv(vaeloaderkj.load_vae(
                    vae_name=vae_audio_model, device="main_device",
                    weight_dtype="fp16"), 0)
                if loadaudio_node:
                    raw_audio = gv(loadaudio_node.load_audio(
                        audio=reference_audio_path, start_time=0.0,
                        duration=0.0), 0)
                else:
                    import torchaudio
                    wav, sr = torchaudio.load(reference_audio_path)
                    raw_audio = {"waveform": wav.unsqueeze(0), "sample_rate": sr}

                enc_latent = gv(ltxvaudiovaeencode.encode(
                    audio=raw_audio, audio_vae=ava_tmp), 0)
                # SolidMask(value=0) → SetLatentNoiseMask so audio passes unnoised
                mask = gv(solidmask_node.solid(
                    value=0.0, width=half_w, height=half_h), 0)
                ref_audio_latent = gv(setlatentnoisemask.set_noise_mask(
                    samples=enc_latent, mask=mask), 0)
                del ava_tmp, enc_latent, mask, raw_audio
                purge("A2: ref audio encoded")
                print("  ✓ Reference audio latent ready (noise-mask=0 → unnoised).")
            except Exception as e:
                print(f"  WARN: reference audio encode failed ({e}); using empty latent.")
                ref_audio_latent = None
        else:
            print("  WARN: SolidMask/SetLatentNoiseMask nodes missing; using empty latent.")


    # ════════════════════════════════════════════════════════
    # PHASE B — Per-scene two-stage sampling
    # Memory rationale: DiT (~8 GB) loaded once per scene and
    # FULLY destroyed before the next scene to keep GPU headroom.
    # CLIP is already gone. We only hold one scene latent at a time.
    # ════════════════════════════════════════════════════════
    print(f"\n{'='*62}\nPHASE B: Sampling ({len(scenes)} scene(s))\n{'='*62}")

    latent_paths = []
    scene_ids    = []
    # Track last-frame anchor for chain continuity
    chain_anchor_path = None

    for idx, scene in enumerate(scenes):
        sid    = scene.get("id", idx + 1)
        seed   = scene.get("seed", 2025 + idx * 100)
        nfr    = frames_for(scene.get("seconds", 6), fps)
        view   = scene.get("view", "front")
        scene_ids.append(sid)

        lat_path = f"{workdir}/latent_{sid:02d}.pt"
        latent_paths.append(lat_path)

        if resume and os.path.exists(lat_path) and os.path.getsize(lat_path) > 0:
            print(f"  ⏭  Scene {sid}: cached latent found — skipping sampling.")
            # For chain continuity, load last frame from already-decoded frames if available
            if continuity == "chain_last_frame":
                fr_path = f"{workdir}/frames_{sid:02d}.pt"
                if os.path.exists(fr_path):
                    try:
                        fr = torch.load(fr_path, map_location="cpu")
                        last_frame_path = f"{workdir}/last_frame_{sid:02d}.png"
                        lf = (fr[-1].float().numpy() * 255).clip(0,255).astype("uint8")
                        import cv2 as _cv2
                        _cv2.imwrite(last_frame_path,
                                     _cv2.cvtColor(lf, _cv2.COLOR_RGB2BGR))
                        chain_anchor_path = last_frame_path
                        del fr
                    except Exception:
                        pass
            continue

        print(f"\n{'─'*54}\n  Scene {sid}/{len(scenes)} | seed={seed} | {nfr}fr ({nfr/fps:.1f}s)")
        print(f"{'─'*54}")

        pos_cond, neg_cond, _, _ = scene_conds[idx]

        # Determine anchor for this scene
        scene_img_path = scene.get("image")
        if continuity == "chain_last_frame" and chain_anchor_path and not scene_img_path:
            anchor_pre, anchor_res, has_ref = _get_anchor(chain_anchor_path, view)
        else:
            anchor_pre, anchor_res, has_ref = _get_anchor(scene_img_path, view)

        dit = None
        try:
            ram_guard(min_free=3.5, tag=f"scene {sid} pre-load")
            dit = load_dit_with_loras(lora_configs)
            purge(f"scene {sid}: DiT + LoRAs loaded")
            _mem_log(f"scene {sid}: ready")

            # ── Build audio latent ────────────────────────────
            ava = gv(vaeloaderkj.load_vae(
                    vae_name=vae_audio_model, device="main_device",
                    weight_dtype="fp16"), 0)
            if is_apex and reference_audio and ref_audio_latent is not None:
                aud_lat_in = ref_audio_latent   # pre-encoded, noise-masked
                del ava
            else:
                aud_lat_out = ltxvemptylatentaudio.EXECUTE_NORMALIZED(
                    frames_number=nfr, frame_rate=fps,
                    batch_size=1, audio_vae=ava)
                aud_lat_in  = gv(aud_lat_out, 0)
                del ava, aud_lat_out
            purge(f"scene {sid}: audio latent ready")


            # ── Build video latent (half-res for Stage 1) ────────
            vva_s1 = gv(vaeloader.load_vae(vae_name=vae_model), 0)
            empty_lat = emptyltxvlatentvideo.EXECUTE_NORMALIZED(
                width=half_w, height=half_h, length=nfr, batch_size=1)
            vid_lat_in = gv(empty_lat, 0)
            del empty_lat

            # i2v / music_video: inject image conditioning into half-res latent
            if (is_i2v or is_mv) and has_ref:
                if ltxv_img_inplace:
                    i2v_out    = ltxv_img_inplace.EXECUTE_NORMALIZED(
                        strength=1.0, bypass=False, vae=vva_s1,
                        image=anchor_pre, latent=vid_lat_in)
                    vid_lat_in = gv(i2v_out, 0)
                    del i2v_out
                elif ltxv_img_cond_only:
                    i2v_out    = ltxv_img_cond_only.EXECUTE_NORMALIZED(
                        strength=1.0, bypass=False, vae=vva_s1,
                        image=anchor_pre, latent=vid_lat_in)
                    vid_lat_in = gv(i2v_out, 0)
                    del i2v_out

            # apex_dialog: LTXVImgToVideoConditionOnly on half-res latent
            if is_apex and has_ref and ltxv_img_cond_only:
                i2v_out    = ltxv_img_cond_only.EXECUTE_NORMALIZED(
                    strength=1.0, bypass=False, vae=vva_s1,
                    image=anchor_pre, latent=vid_lat_in)
                vid_lat_in = gv(i2v_out, 0)
                del i2v_out

            del vva_s1
            purge(f"scene {sid}: video latent ready")

            # ── Apex: LTXVAddGuide chain (frame 0, 1, -1) ────────
            # Memory: guide node injects image info into conditioning in-place
            # without loading a new model; safe to call before sampler.
            if is_apex and ltxv_add_guide and has_ref:
                vva_guide = gv(vaeloader.load_vae(vae_name=vae_model), 0)
                # chain: frame_idx=0 (anchor, always active)
                g0 = ltxv_add_guide.EXECUTE_NORMALIZED(
                    positive=pos_cond, negative=neg_cond,
                    vae=vva_guide, latent=vid_lat_in,
                    image=anchor_pre, frame_idx=0, strength=1.0)
                pos_cond_g = gv(g0, 0)
                neg_cond_g = gv(g0, 1)
                vid_lat_in = gv(g0, 2)
                del g0
                # frame_idx=1 (first-frame continuation, same image)
                g1 = ltxv_add_guide.EXECUTE_NORMALIZED(
                    positive=pos_cond_g, negative=neg_cond_g,
                    vae=vva_guide, latent=vid_lat_in,
                    image=anchor_pre, frame_idx=1, strength=1.0)
                pos_cond_g = gv(g1, 0)
                neg_cond_g = gv(g1, 1)
                vid_lat_in = gv(g1, 2)
                del g1
                # frame_idx=-1 (last frame, optional — use same anchor)
                gm1 = ltxv_add_guide.EXECUTE_NORMALIZED(
                    positive=pos_cond_g, negative=neg_cond_g,
                    vae=vva_guide, latent=vid_lat_in,
                    image=anchor_pre, frame_idx=-1, strength=1.0)
                pos_cond  = gv(gm1, 0)
                neg_cond  = gv(gm1, 1)
                vid_lat_in = gv(gm1, 2)
                del gm1, vva_guide
                purge(f"scene {sid}: AddGuide chain applied")

            # Concat AV latent for Stage 1
            av_in = ltxvconcatavlatent.EXECUTE_NORMALIZED(
                video_latent=vid_lat_in, audio_latent=aud_lat_in)
            del vid_lat_in, aud_lat_in


            # ════════════════════════════════════════════════
            # STAGE 1 — Base pass (8-step distilled schedule)
            # Sampler: euler (std) | euler_ancestral_cfg_pp (apex)
            # Sigmas:  1.0 → 0.909375 → 0.0   (8 steps)
            # ════════════════════════════════════════════════
            print(f"  ▶ Stage 1 (base pass, seed={seed}) …")
            s1_sampler = gv(ks_euler_anc_pp, 0) if is_apex else gv(ks_euler, 0)

            n1  = randomnoise.EXECUTE_NORMALIZED(noise_seed=seed)
            g1  = cfgguider.EXECUTE_NORMALIZED(
                    cfg=1, model=dit,
                    positive=pos_cond, negative=neg_cond)
            s1  = samplercustomadvanced.EXECUTE_NORMALIZED(
                    noise=gv(n1, 0), guider=gv(g1, 0),
                    sampler=s1_sampler, sigmas=gv(sig_s1_std, 0),
                    latent_image=gv(av_in, 0))
            del n1, g1, av_in

            # Separate video/audio from Stage-1 output
            sep1     = ltxvseparateavlatent.EXECUTE_NORMALIZED(av_latent=gv(s1, 0))
            del s1
            v1_lat   = gv(sep1, 0)   # video latent (half-res)
            a1_lat   = gv(sep1, 1)   # audio latent (pass through)
            del sep1

            # Music-video mode uses LTXDirectorCropGuides; others use LTXVCropGuides
            if is_mv and director_crop:
                crop1 = director_crop.EXECUTE_NORMALIZED(
                    positive=pos_cond, negative=neg_cond, latent=v1_lat)
            else:
                crop1 = ltxvcropguides.EXECUTE_NORMALIZED(
                    positive=pos_cond, negative=neg_cond, latent=v1_lat)
            del v1_lat
            purge(f"scene {sid}: stage 1 done")
            ram_guard(min_free=3.0, tag=f"scene {sid} pre-stage2")

            # ════════════════════════════════════════════════
            # BRIDGE — Latent 2× upscale + re-inject anchor
            # ════════════════════════════════════════════════
            print(f"  ▶ Bridge (latent upscale 2×) …")
            up_model = gv(latentupscaleloader.EXECUTE_NORMALIZED(
                            model_name=upscaler_model), 0)
            vva_up   = gv(vaeloader.load_vae(vae_name=vae_model), 0)
            ups      = ltxvlatentupsampler.upsample_latent(
                            samples=gv(crop1, 2),
                            upscale_model=up_model, vae=vva_up)
            del up_model
            purge(f"scene {sid}: upsampler done")

            # Re-inject image conditioning at full resolution after upscale
            vid_upscaled = gv(ups, 0)
            del ups

            if (is_i2v or is_mv) and has_ref and ltxv_img_cond_only:
                i2v2_out     = ltxv_img_cond_only.EXECUTE_NORMALIZED(
                    strength=1.0, bypass=False, vae=vva_up,
                    image=anchor_pre, latent=vid_upscaled)
                vid_upscaled = gv(i2v2_out, 0)
                del i2v2_out

            if is_apex and has_ref and ltxv_img_cond_only:
                i2v2_out     = ltxv_img_cond_only.EXECUTE_NORMALIZED(
                    strength=1.0, bypass=False, vae=vva_up,
                    image=anchor_pre, latent=vid_upscaled)
                vid_upscaled = gv(i2v2_out, 0)
                del i2v2_out

            del vva_up
            purge(f"scene {sid}: stage 2 prep")

            # Concat upscaled video + pass-through audio for Stage 2
            av2 = ltxvconcatavlatent.EXECUTE_NORMALIZED(
                video_latent=vid_upscaled, audio_latent=a1_lat)
            del vid_upscaled, a1_lat


            # ════════════════════════════════════════════════
            # STAGE 2 — Refinement pass (4-step, denoise 0.42)
            # Noise seed FIXED = 0 for deterministic refinement.
            # Sampler: euler (std) | euler_cfg_pp (apex)
            # Sigmas: apex uses 0.85, 0.725, 0.4219, 0.0
            # ════════════════════════════════════════════════
            print(f"  ▶ Stage 2 (refinement, seed=0) …")
            s2_sampler = gv(ks_euler_cfg_pp, 0) if is_apex else gv(ks_euler, 0)
            sig_s2     = sig_s2_apex if is_apex else sig_s2_std

            g2  = cfgguider.EXECUTE_NORMALIZED(
                    cfg=1, model=dit,
                    positive=gv(crop1, 0), negative=gv(crop1, 1))
            s2  = samplercustomadvanced.EXECUTE_NORMALIZED(
                    noise=gv(noise_s2_fixed, 0), guider=gv(g2, 0),
                    sampler=s2_sampler, sigmas=gv(sig_s2, 0),
                    latent_image=gv(av2, 0))
            del g2, av2, crop1

            sep2   = ltxvseparateavlatent.EXECUTE_NORMALIZED(av_latent=gv(s2, 0))
            del s2
            v_fin  = gv(sep2, 0)
            a_fin  = gv(sep2, 1)
            del sep2

            # TrimVideoLatent(trim=0) strips guide frames added by AddGuide chain
            trim_out = trimvideolat.EXECUTE_NORMALIZED(samples=v_fin, trim_amount=0)
            v_fin    = gv(trim_out, 0)
            del trim_out

            purge(f"scene {sid}: stage 2 done")

            # ── Cache latents to disk (fp16) ──────────────────────
            # Detach to CPU immediately — GPU holds only the DiT until del below
            def _to_cpu_dict(t_or_dict):
                if isinstance(t_or_dict, dict):
                    return {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                            for k, v in t_or_dict.items()}
                return t_or_dict.detach().cpu()

            v_cpu = _to_cpu_dict(v_fin)
            a_cpu = _to_cpu_dict(a_fin)
            del v_fin, a_fin
            torch.save({"video": v_cpu, "audio": a_cpu, "frames": nfr}, lat_path)
            del v_cpu, a_cpu
            print(f"  ✅ Scene {sid} latent cached → {lat_path}")

        except torch.cuda.OutOfMemoryError:
            print(f"  ❌ GPU OOM on scene {sid}")
            purge("OOM recovery")
        except Exception as exc:
            import traceback
            print(f"  ❌ Scene {sid} error: {exc}")
            traceback.print_exc()
            purge(f"error recovery scene {sid}")
        finally:
            # THE KEY v6 CLEANUP:
            # Destroy DiT completely after every scene regardless of success/failure.
            if dit is not None:
                del dit
                dit = None
            # Clear this scene's conditioning — no longer needed
            scene_conds[idx] = (None, None, None, None)
            gc.collect()
            purge_deep(f"scene {sid}: DiT destroyed")

        # For chain_last_frame continuity: decode last frame of this scene now
        if continuity == "chain_last_frame" and os.path.exists(lat_path):
            try:
                pack      = torch.load(lat_path, map_location="cpu")
                v_tmp     = pack["video"]
                vva_tmp   = gv(vaeloader.load_vae(vae_name=vae_model), 0)
                frames_tmp = tiled_decode(v_tmp, vva_tmp, prefer_tiled=use_tiled_vae)
                del vva_tmp, v_tmp, pack
                last_frame = frames_tmp[-1].float().cpu().numpy()
                del frames_tmp
                last_frame = (last_frame * 255).clip(0, 255).astype("uint8")
                import cv2 as _cv2
                lf_path = f"{workdir}/last_frame_{sid:02d}.png"
                _cv2.imwrite(lf_path, _cv2.cvtColor(last_frame, _cv2.COLOR_RGB2BGR))
                chain_anchor_path = lf_path
                del last_frame
                purge_deep(f"scene {sid}: chain frame extracted")
                print(f"  🔗 Chain anchor updated → {lf_path}")
            except Exception as e:
                print(f"  WARN: chain last-frame extraction failed ({e}); keeping shared anchor.")

    del scene_conds
    purge_deep("PHASE B complete")


    # ════════════════════════════════════════════════════════
    # PHASE C — Tiled decode (video + audio) → disk
    # Memory rationale: VAE (~2.5 GB) loaded per scene and freed.
    # DiT is already gone. We hold at most one scene's frames.
    # ════════════════════════════════════════════════════════
    print(f"\n{'='*62}\nPHASE C: Tiled decode (video + audio)\n{'='*62}")

    for sid, lat_path in zip(scene_ids, latent_paths):
        fr_path  = f"{workdir}/frames_{sid:02d}.pt"
        aud_path = f"{workdir}/audio_{sid:02d}.pt"

        if resume and os.path.exists(fr_path) and os.path.getsize(fr_path) > 0:
            print(f"  ⏭  Scene {sid}: cached frames found — skipping decode.")
            continue

        if not (os.path.exists(lat_path) and os.path.getsize(lat_path) > 0):
            print(f"  ⚠  Scene {sid}: no latent file — skipping decode.")
            continue

        try:
            print(f"\n  Decoding scene {sid} …")
            ram_guard(min_free=3.0, tag=f"scene {sid} pre-decode")

            pack  = torch.load(lat_path, map_location="cpu")
            v_lat = pack["video"]
            a_lat = pack["audio"]
            del pack

            # Video decode
            vva   = gv(vaeloader.load_vae(vae_name=vae_model), 0)
            frames = tiled_decode(v_lat, vva, prefer_tiled=use_tiled_vae)
            del vva, v_lat

            # Save frames as fp16 to halve disk size
            frames_cpu = frames.detach().cpu().half()
            del frames
            torch.save(frames_cpu, fr_path)
            del frames_cpu
            purge(f"scene {sid}: video decoded → {fr_path}")

            # Audio decode
            ava   = gv(vaeloaderkj.load_vae(
                        vae_name=vae_audio_model,
                        device="main_device", weight_dtype="fp16"), 0)
            audio_out = gv(ltxvaudiovaedecode.EXECUTE_NORMALIZED(
                            samples=a_lat, audio_vae=ava), 0)
            del ava, a_lat
            torch.save(audio_out, aud_path)
            del audio_out
            purge(f"scene {sid}: audio decoded → {aud_path}")

        except torch.cuda.OutOfMemoryError:
            print(f"  ❌ GPU OOM decode scene {sid}")
            purge("OOM decode recovery")
        except Exception as exc:
            import traceback
            print(f"  ❌ Decode error scene {sid}: {exc}")
            traceback.print_exc()
            purge(f"decode error scene {sid}")

    purge_deep("PHASE C complete")

    # ════════════════════════════════════════════════════════
    # PHASE D — Stream assembly: load frames scene-by-scene,
    # linear-blend overlap, crossfade audio, save, mux, display.
    # Memory rationale: never hold more than 2 scenes of frames
    # in RAM simultaneously (source + new, then source grows).
    # ════════════════════════════════════════════════════════
    print(f"\n{'='*62}\nPHASE D: Assembly\n{'='*62}")

    final_frames = None
    audio_list   = []

    for sid in scene_ids:
        fr_path  = f"{workdir}/frames_{sid:02d}.pt"
        aud_path = f"{workdir}/audio_{sid:02d}.pt"

        if not os.path.exists(fr_path):
            print(f"  ⚠  Scene {sid}: frames missing — skipping.")
            continue

        fr = torch.load(fr_path, map_location="cpu")        # fp16, (T,H,W,3)
        final_frames = linear_blend_overlap(final_frames, fr, overlap_frames)
        del fr
        gc.collect()
        _mem_log(f"blended scene {sid} ({final_frames.shape[0]} frames total)")

        if os.path.exists(aud_path):
            try:
                audio_list.append(torch.load(aud_path, map_location="cpu"))
            except Exception:
                pass

    if final_frames is None:
        print("❌ No decoded scenes found. Pipeline output is empty.")
        return None

    n_frames = final_frames.shape[0]
    duration = n_frames / fps
    print(f"  Final: {n_frames} frames = {duration:.1f}s @ {fps}fps")

    final_audio = blend_audio(audio_list, overlap_frames, fps)
    del audio_list

    # Ensure enough RAM before converting to float32 for CreateVideo
    ram_guard(min_free=4.0, tag="assembly fp32 conversion")
    final_f32 = final_frames.float()
    del final_frames
    gc.collect()

    out_path = save_video(final_f32, fps, filename_prefix="LTXStudio/final")
    del final_f32
    print(f"  🎬 Video saved: {out_path}")

    # Mux song if provided
    if use_song_audio and song_path and os.path.exists(song_path):
        out_path = mux_song(out_path, song_path)
        print(f"  🎵 Song muxed:  {out_path}")

    purge_deep("PHASE D complete")
    print(f"\n{'═'*62}")
    print(f"  ✅ DONE — {duration:.1f}s video → {out_path}")
    print(f"{'═'*62}\n")

    display_video(out_path)
    return out_path

clear_output()
print("✅ Cell 8: mainLTX_Studio_Director() defined.")


# ════════════════════════════════════════════════════════════════
# CELL 9 — RUN
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 9 — Run Generation
# @markdown Upload files based on selected mode, then execute the pipeline.

# ── Upload control ───────────────────────────────────────────────
# @markdown ## Upload Options
upload_reference  = True   # @param {type:"boolean"}  reference image (i2v / apex_dialog)
upload_song_file  = True   # @param {type:"boolean"}  background music
upload_storyboard = False  # @param {type:"boolean"}  storyboard images (music_video mode)
upload_ref_audio  = False  # @param {type:"boolean"}  reference audio  (apex_dialog only)

reference_path_run    = None
song_path_run         = None
storyboard_paths_run  = []
ref_audio_path_run    = None

if upload_reference:
    reference_path_run = upload_reference_image()

if upload_song_file:
    song_path_run = upload_song()

if upload_storyboard and MODE == "music_video":
    storyboard_paths_run = upload_storyboard_images()
    # Inject storyboard paths into scene list (in order)
    for i, s in enumerate(scenes):
        if i < len(storyboard_paths_run):
            s["image"] = storyboard_paths_run[i]
    print(f"  Storyboard: {len(storyboard_paths_run)} image(s) assigned to scenes.")

if upload_ref_audio and MODE == "apex_dialog":
    ref_audio_path_run = upload_reference_audio()

# ── Build LoRA config list for selected mode ─────────────────────
def _lora_cfg(name, strength, enabled=True):
    return {"enabled": enabled and bool(name), "name": name, "strength": strength}

if MODE == "music_video":
    active_lora_configs = [
        _lora_cfg(lora_mv_dynamic,       0.4),
        _lora_cfg(lora_mv_omni,          0.6),
        _lora_cfg(lora_mv_transition,    0.7),
        _lora_cfg(lora_mv_camera,        0.9),
        _lora_cfg(lora_extra_1, lora_extra_1_strength, download_extra_lora_1),
        _lora_cfg(lora_extra_2, lora_extra_2_strength, download_extra_lora_2),
    ]
elif MODE == "apex_dialog":
    active_lora_configs = [
        _lora_cfg(lora_dialog_talking_head, 1.0),
        _lora_cfg(lora_extra_1, lora_extra_1_strength, download_extra_lora_1),
        _lora_cfg(lora_extra_2, lora_extra_2_strength, download_extra_lora_2),
    ]
else:  # t2v / i2v
    active_lora_configs = [
        _lora_cfg(lora_extra_1, lora_extra_1_strength, download_extra_lora_1),
        _lora_cfg(lora_extra_2, lora_extra_2_strength, download_extra_lora_2),
    ]

# ── Print run summary ────────────────────────────────────────────
print("="*62)
print(f"  RUN SUMMARY")
print(f"  MODE             : {MODE}")
print(f"  Scenes           : {len(scenes)}")
print(f"  Output res       : {width}×{height} @ {fps}fps")
print(f"  Reference image  : {reference_path_run}")
print(f"  Song             : {song_path_run}")
print(f"  Ref audio        : {ref_audio_path_run} (apex_dialog only)")
print(f"  Continuity       : {continuity}")
print(f"  Character sheet  : {generate_character_sheet}")
print(f"  LoRAs active     : {[c['name'] for c in active_lora_configs if c['enabled']]}")
print(f"  resume           : {resume}")
print("="*62)

# ── Execute ──────────────────────────────────────────────────────
result = mainLTX_Studio_Director(
    scenes               = scenes,
    global_prompt        = global_prompt,
    negative_prompt      = negative_prompt,
    mode                 = MODE,
    width                = width,
    height               = height,
    fps                  = fps,
    reference_path       = reference_path_run,
    song_path            = song_path_run,
    reference_audio_path = ref_audio_path_run,
    apex_local_prompts_str = apex_local_prompts,
    apex_epsilon         = apex_epsilon,
    reference_audio      = reference_audio,
    continuity           = continuity,
    img_compression      = img_compression,
    overlap_frames       = overlap_frames,
    use_tiled_vae        = use_tiled_vae,
    use_song_audio       = use_song_audio,
    resume               = resume,
    generate_character_sheet = generate_character_sheet,
    character_desc       = character_desc,
    lora_configs         = active_lora_configs,
    workdir              = "/content/LTXStudio_work",
)

if result:
    print(f"\n🎉 Pipeline complete. Output: {result}")
else:
    print("\n⚠️  Pipeline returned None — check the logs above for errors.")
