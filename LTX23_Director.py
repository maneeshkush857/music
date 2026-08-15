# -*- coding: utf-8 -*-
"""
LTX_Studio_Director_T4.py  (v5 — CPU-RAM-safe build)
Character-consistent multi-scene music-video pipeline — Google Colab T4
Model: ltx-2-19b-distilled_Q4_K_M.gguf
References: ltx2_ti2v_distilled-.py | SVI-Pro (anchor+overlap blend)
            | LTX-2.3 Director (guide/img_compression=18) | LD-I2V (tiled decode)
"""

# ════════════════════════════════════════════════════════════════
# CELL 1 — ENVIRONMENT
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 1: Prepare Environment
import subprocess, sys, os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def run(cmd, silent=True):
    if silent: subprocess.run(cmd, shell=True, capture_output=True, text=True)
    else:      subprocess.run(cmd, shell=True)

print("Installing PyTorch..."); run("pip install -q torch torchvision torchaudio", silent=False)
os.chdir("/content")
from IPython.display import clear_output
clear_output()

print("Installing deps...")
run("pip install -q torchsde einops diffusers accelerate psutil")
run("pip install -q av spandrel albumentations onnx opencv-python onnxruntime nest_asyncio imageio")

print("Cloning ComfyUI...")
run("git clone --branch ComfyUI_22_01_2026_v0.10.0 https://github.com/Isi-dev/ComfyUI.git")
run("pip install -q -r /content/ComfyUI/requirements.txt")
clear_output()

os.chdir("/content/ComfyUI/custom_nodes")
print("Cloning custom nodes...")
run("git clone --branch kj_1.2.6 https://github.com/Isi-dev/ComfyUI_KJNodes")
run("git clone --branch ComfyUI_GGUF_22_01_2026 https://github.com/Isi-dev/ComfyUI_GGUF.git")
run("git clone https://github.com/Lightricks/ComfyUI-LTXVideo || true")   # tiled VAE decode (optional)

os.chdir("/content/ComfyUI/custom_nodes/ComfyUI_KJNodes");  run("pip install -q -r requirements.txt")
os.chdir("/content/ComfyUI/custom_nodes/ComfyUI_GGUF");      run("pip install -q -r requirements.txt")
os.chdir("/content/ComfyUI/custom_nodes/ComfyUI-LTXVideo");  run("pip install -q -r requirements.txt || true")

print("apt packages..."); run("apt-get -y install -qq aria2 ffmpeg")
clear_output()
os.chdir("/content/ComfyUI")
print("✅ Cell 1: Environment ready.")

# ════════════════════════════════════════════════════════════════
# CELL 2 — MODEL DOWNLOADS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 2: Download Models
sys.path.insert(0, '/content/ComfyUI')
from pathlib import Path
from typing import Sequence, Mapping, Any, Union
import torch, gc, numpy as np

def model_download(url, dest_dir, filename=None, silent=True):
    try:
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        if filename is None: filename = url.split('/')[-1].split('?')[0]
        dest = os.path.join(dest_dir, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  [SKIP] {filename}"); return filename
        cmd = ['aria2c','--console-log-level=error','-c','-x','16','-s','16','-k','1M',
               '-d',dest_dir,'-o',filename,url]
        if silent: cmd += ['--summary-interval=0','--quiet']
        print(f"  ↓ {filename}...", end=' ', flush=True)
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        ok = os.path.exists(dest) and os.path.getsize(dest) > 0
        print("Done!" if ok else "FAILED")
        return filename if ok else False
    except Exception as e:
        print(f"\n  Error {filename}: {e}"); return False

def download_lora(link, folder="/content/ComfyUI/models/loras", civitai_token=None):
    os.makedirs(folder, exist_ok=True)
    if "civitai.com" in link.lower():
        if not civitai_token: raise ValueError("Civitai token required")
        model_id = link.split("/models/")[1].split("?")[0]
        url = f"https://civitai.com/api/download/models/{model_id}?type=Model&format=SafeTensor"
        if civitai_token: url += f"&token={civitai_token}"
        import time; fn = f"model_{time.strftime('%Y%m%d_%H%M%S')}.safetensors"
        run(f'wget --max-redirect=10 -q "{url}" -O "{os.path.join(folder, fn)}"')
        return fn
    return model_download(link, folder)

print("Downloading core models...")
dit_model           = model_download("https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/diffusion_models/ltx-2-19b-distilled_Q4_K_M.gguf", "/content/ComfyUI/models/unet")
text_encoder_model  = model_download("https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors", "/content/ComfyUI/models/text_encoders")
text_encoder2_model = model_download("https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/text_encoders/ltx-2-19b-embeddings_connector_distill_bf16.safetensors", "/content/ComfyUI/models/text_encoders")
vae_model           = model_download("https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/VAE/LTX2_video_vae_bf16.safetensors", "/content/ComfyUI/models/vae")
vae_audio_model     = model_download("https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/VAE/LTX2_audio_vae_bf16.safetensors", "/content/ComfyUI/models/vae")
upscaler_model      = model_download("https://huggingface.co/Lightricks/LTX-2/resolve/main/ltx-2-spatial-upscaler-x2-1.0.safetensors", "/content/ComfyUI/models/latent_upscale_models")

# --- Optional LoRAs ---
lora_1 = lora_2 = lora_3 = None
download_lora_1 = True   # @param {type:"boolean"}
lora_1_url = "https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left/resolve/main/ltx-2-19b-lora-camera-control-dolly-left.safetensors"
download_lora_2 = False;  lora_2_url = ""
download_lora_3 = False;  lora_3_url = ""
civitai_token = ""
if download_lora_1 and lora_1_url: lora_1 = download_lora(lora_1_url, civitai_token=civitai_token)
if download_lora_2 and lora_2_url: lora_2 = download_lora(lora_2_url, civitai_token=civitai_token)
if download_lora_3 and lora_3_url: lora_3 = download_lora(lora_3_url, civitai_token=civitai_token)
clear_output()
print("✅ Cell 2: Models downloaded.")

# ════════════════════════════════════════════════════════════════
# CELL 3 — IMPORT NODES
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 3: Import Nodes
import asyncio, nest_asyncio
def import_custom_nodes():
    from nodes import init_builtin_extra_nodes, init_external_custom_nodes
    async def loader():
        failed = await init_builtin_extra_nodes()
        await init_external_custom_nodes()
        if failed: print("WARN: some nodes failed:", failed)
    try:
        asyncio.run(loader())
    except RuntimeError:
        nest_asyncio.apply()
        return asyncio.get_event_loop().run_until_complete(loader())
clear_output()
print("✅ Cell 3: Node loader ready.")

# ════════════════════════════════════════════════════════════════
# CELL 4 — UPLOAD HELPERS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 4: Upload Helpers
import cv2, shutil
from google.colab import files
from IPython.display import display, HTML, Image as IPImage

def upload_file(subdir="input"):
    os.makedirs(f'/content/ComfyUI/{subdir}', exist_ok=True)
    uploaded = files.upload(); paths = []
    for fn in uploaded.keys():
        dst = f'/content/ComfyUI/{subdir}/{fn}'
        shutil.move(f'/content/ComfyUI/{fn}', dst); paths.append(dst)
        print(f"  Saved: {dst}")
    return paths[0] if paths else None

def upload_reference_image(): return upload_file("input")
def upload_song():            return upload_file("input")
clear_output()
print("✅ Cell 4: Upload helpers ready.")

# ════════════════════════════════════════════════════════════════
# CELL 5 — CORE UTILITIES (v5: page-cache drop + RAM guard)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 5: Core Utilities
import glob

def get_value_at_index(obj, index):
    try:    return obj[index]
    except KeyError: return obj["result"][index]

gv = get_value_at_index

def _mem_log(tag):
    gpu = torch.cuda.memory_allocated()/1e9 if torch.cuda.is_available() else 0
    try:
        import psutil
        vm = psutil.virtual_memory()
        used = (vm.total - vm.available)/1e9
        free = vm.available/1e9
        print(f"[MEM] {tag:<42} | GPU {gpu:.2f} GB | RAM used {used:.2f} / free {free:.2f} GB")
    except Exception:
        print(f"[MEM] {tag:<42} | GPU {gpu:.2f} GB")

def ram_free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return 99.0

def drop_page_cache():
    """
    THE CPU-RAM FIX. Release OS page-cache pages of all model files.
    Colab's cgroup counts file-backed pages against the RAM limit; the
    ~11 GB GGUF mmap otherwise accumulates and kills the session.
    """
    patterns = [
        "/content/ComfyUI/models/unet/*.gguf",
        "/content/ComfyUI/models/text_encoders/*.safetensors",
        "/content/ComfyUI/models/vae/*.safetensors",
        "/content/ComfyUI/models/latent_upscale_models/*.safetensors",
        "/content/ComfyUI/models/vae_approx/*.safetensors",
        "/content/ComfyUI/models/loras/*.safetensors",
    ]
    try:
        for pat in patterns:
            for f in glob.glob(pat):
                try:
                    fd = os.open(f, os.O_RDONLY)
                    size = os.fstat(fd).st_size
                    os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
                    os.close(fd)
                except Exception:
                    pass
    except Exception:
        pass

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
        torch.cuda.empty_cache(); torch.cuda.ipc_collect()
    gc.collect()
    _mem_log(tag)

def purge_deep(tag=""):
    """purge + unload all models from GPU + drop OS page cache."""
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
    except Exception:
        pass
    purge(tag)
    drop_page_cache()
    gc.collect()
    _mem_log(tag + " [deep]")

def ram_guard(min_free=3.0, tag=""):
    """Emergency deep purge when system free RAM is low."""
    if ram_free_gb() < min_free:
        print(f"[GUARD] free RAM {ram_free_gb():.2f} GB < {min_free} GB at '{tag}' → deep purge")
        purge_deep(f"ram_guard:{tag}")

def frames_for(seconds, fps=25):
    """Nearest valid LTX-2 frame count: (frames-1) % 8 == 0."""
    raw = int(seconds * fps)
    return ((raw - 1) // 8) * 8 + 1

def linear_blend_overlap(source, new, overlap=5):
    """SVI-Pro ImageBatchExtendWithOverlap(overlap=5, side='source', mode='linear_blend')."""
    if source is None: return new
    if overlap <= 0 or source.shape[0] < overlap or new.shape[0] < overlap:
        return torch.cat([source, new], dim=0)
    src_tail = source[-overlap:].float(); new_head = new[:overlap].float()
    w = torch.linspace(1.0, 0.0, overlap).view(-1,1,1,1)
    blended = src_tail * w + new_head * (1.0 - w)
    return torch.cat([source[:-overlap], blended.to(source.dtype), new[overlap:]], dim=0)

def blend_audio(audio_list, overlap_frames, fps):
    """Crossfade per-scene audio waveforms to match the frame overlap."""
    audio_list = [a for a in audio_list if a is not None]
    if not audio_list: return None
    result = audio_list[0]["waveform"].float()
    sr = audio_list[0]["sample_rate"]
    ov = int(overlap_frames / fps * sr)
    for a in audio_list[1:]:
        w = a["waveform"].float()
        if ov <= 0 or result.shape[1] < ov or w.shape[1] < ov:
            result = torch.cat([result, w], dim=1); continue
        t = torch.linspace(1, 0, ov).view(1,-1,1)
        blended = result[:, -ov:, :] * t + w[:, :ov, :] * (1 - t)
        result = torch.cat([result[:, :-ov, :], blended, w[:, ov:, :]], dim=1)
    return {"waveform": result, "sample_rate": sr}
clear_output()
print("✅ Cell 5: Utilities ready.")

# ════════════════════════════════════════════════════════════════
# CELL 6 — STORYBOARD (Director scene graph)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 6: Storyboard / Scene Configuration
import json

# @markdown ### Global prompt (prepended to every scene — Director `global_prompt`)
global_prompt = """Cinematic AI music video, photorealistic. Dramatic concert lighting,
neon rim lights, volumetric haze, shallow depth of field, film grain.
The lead performer keeps an IDENTICAL face, hairstyle, skin tone, outfit and body
proportions across every scene — absolutely no identity drift. High-energy stage
presence, expressive facial acting, camera movement synced to the beat."""

# @markdown ### Scene list (Director timeline segments)
scenes_json = """
[
  {"id":1,"prompt":"Medium close-up, the performer sings into the mic, neon rim light, slow dolly-left.","seconds":4,"seed":2025},
  {"id":2,"prompt":"Wide shot, crowd hands raised, pyrotechnics behind, the performer gestures wide.","seconds":4,"seed":2325}
]
"""
# @markdown Add up to 8 scenes (more scenes = more RAM cycles; each scene is fully purged).
scenes = json.loads(scenes_json)

# @markdown ### Negative prompt (SVI-Pro reference)
negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

# @markdown ### Generation parameters
width  = 480   # @param {type:"number"}
height = 832   # @param {type:"number"}
fps    = 25    # @param {type:"integer"}
scene_seconds  = 4    # @param {type:"number"}
overlap_frames = 5    # @param {type:"integer"}
img_compression = 18  # @param {type:"integer"}  # Director uses 18 (stronger identity than 33)

# @markdown ### LoRA strengths
use_lora_1 = True;  lora_strength_1 = 1.0
use_lora_2 = False; lora_strength_2 = 1.0
use_lora_3 = False; lora_strength_3 = 1.0

# @markdown ### Memory & audio
use_tiled_vae  = True   # @param {type:"boolean"}  # LTXVSpatioTemporalTiledVAEDecode if available
use_song_audio = True   # @param {type:"boolean"}  # mux uploaded song over final video
resume         = True   # @param {type:"boolean"}  # reuse cached latents/frames after a crash

total_frames = sum(frames_for(s.get("seconds", scene_seconds), fps) for s in scenes) \
               - overlap_frames * max(0, len(scenes) - 1)
print(f"✅ Cell 6: {len(scenes)} scenes | {width}x{height} @ {fps}fps")
print(f"   Est. final length ≈ {total_frames/fps:.1f}s ({total_frames} frames after blend)")

# ════════════════════════════════════════════════════════════════
# CELL 7 — BUILDING BLOCKS
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 7: Pipeline Building Blocks
from nodes import NODE_CLASS_MAPPINGS, LoraLoaderModelOnly
import folder_paths
from comfy_api.latest import Input, Types

def load_dit_with_loras(lora_configs):
    """Load DiT GGUF + stack LoRAs (+ optional KJNodes patches if available)."""
    unet = NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]()
    model = gv(unet.load_unet(unet_name="ltx-2-19b-distilled_Q4_K_M.gguf"), 0)
    loader = LoraLoaderModelOnly()
    for cfg in lora_configs:
        if cfg["enabled"] and cfg["name"]:
            model = loader.load_lora_model_only(model, cfg["name"], cfg["strength"])[0]
            print(f"  + LoRA: {cfg['name']} @ {cfg['strength']}")
    try:  # LD-I2V memory/speed patches (only in newer KJNodes)
        sage = NODE_CLASS_MAPPINGS["PathchSageAttentionKJ"]()
        model = gv(sage.EXECUTE_NORMALIZED(model=model, sage_attention="auto"), 0)
        print("  + SageAttention patched")
    except (KeyError, Exception):
        pass
    try:
        cff = NODE_CLASS_MAPPINGS["LTXVChunkFeedForward"]()
        model = gv(cff.EXECUTE_NORMALIZED(model=model, chunks=8, dim_threshold=4096), 0)
        print("  + LTXVChunkFeedForward (chunks=8)")
    except (KeyError, Exception):
        pass
    return model

def build_anchor(ref_path, width, height, img_compression=18):
    """Director-style guide preprocessing. Returns extracted tensors."""
    prep = NODE_CLASS_MAPPINGS["LTXVPreprocess"]()
    if ref_path and os.path.exists(ref_path):
        li   = NODE_CLASS_MAPPINGS["LoadImage"]()
        rim  = NODE_CLASS_MAPPINGS["ResizeImageMaskNode"]()
        rble = NODE_CLASS_MAPPINGS["ResizeImagesByLongerEdge"]()
        loaded = li.load_image(image=ref_path)
        resized = rim.EXECUTE_NORMALIZED(
            input=gv(loaded, 0),
            scale_method="bicubic",                       # Director uses bicubic
            resize_type={"resize_type":"scale dimensions",
                         "width":width, "height":height, "crop":"center"})
        resized_img = gv(resized, 0)
        longer = rble.EXECUTE_NORMALIZED(longer_edge=848, images=resized_img)
        pre = prep.EXECUTE_NORMALIZED(img_compression=img_compression,
                                      image=gv(longer, 0))
        pre_img = gv(pre, 0)
        del loaded, resized, longer, pre
        return pre_img, resized_img, True
    noise = torch.full((1, height, width, 3), 0.5)
    pre = prep.EXECUTE_NORMALIZED(img_compression=img_compression, image=noise)
    return gv(pre, 0), noise, False

def tiled_decode(video_latent, vae, prefer_tiled=True):
    """LD-I2V tiled decode with VAEDecode fallback (DiT is already freed here)."""
    if prefer_tiled:
        try:
            tiled = NODE_CLASS_MAPPINGS["LTXVSpatioTemporalTiledVAEDecode"]()
            return gv(tiled.EXECUTE_NORMALIZED(
                vae=vae, latents=video_latent,
                spatial_tiles=2, spatial_overlap=8,
                temporal_tile_length=48, temporal_overlap=4,
                last_frame_fix=False, working_device="auto", working_dtype="auto"), 0)
        except (KeyError, Exception) as e:
            print(f"  [warn] tiled decode unavailable ({e}); using VAEDecode")
    vd = NODE_CLASS_MAPPINGS["VAEDecode"]()
    return vd.decode(samples=video_latent, vae=vae)[0]

def save_video_from_components(video, filename_prefix="LTXStudio/final", format="auto", codec="auto"):
    w, h = video.get_dimensions()
    full, fn, counter, _, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), w, h)
    ext = Types.VideoContainer.get_extension(format)
    path = os.path.join(full, f"{fn}_{counter:05}_.{ext}")
    video.save_to(path, format=Types.VideoContainer(format), codec=codec, metadata=None)
    return path

def display_video(path):
    from base64 import b64encode
    data = open(path,'rb').read()
    mime = "video/mp4" if path.endswith('.mp4') else "video/webm"
    url = f"data:{mime};base64," + b64encode(data).decode()
    display(HTML(f'<video width=512 controls autoplay loop><source src="{url}" type="{mime}"></video>'))

def mux_song(video_path, song_path, output_path=None):
    if output_path is None: output_path = video_path.replace('.mp4','_song.mp4')
    run(f'ffmpeg -y -i "{video_path}" -i "{song_path}" '
        f'-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest "{output_path}"', silent=False)
    return output_path
clear_output()
print("✅ Cell 7: Building blocks ready.")

# ════════════════════════════════════════════════════════════════
# CELL 8 — MAIN PIPELINE (v5)
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 8: mainLTX_Studio_Director()

def mainLTX_Studio_Director(
    scenes, global_prompt, negative_prompt,
    reference_path=None, song_path=None,
    width=480, height=832, fps=25, scene_seconds=4,
    overlap_frames=5, img_compression=18,
    lora_configs=None,
    use_tiled_vae=True, use_song_audio=True, resume=True,
    workdir="/content/LTXStudio_work",
):
    import_custom_nodes(); clear_output()
    os.makedirs(workdir, exist_ok=True)
    if lora_configs is None: lora_configs = []

    # lightweight reusable node instances
    cliptextencode       = NODE_CLASS_MAPPINGS["CLIPTextEncode"]()
    ltxvconditioning     = NODE_CLASS_MAPPINGS["LTXVConditioning"]()
    getimagesize         = NODE_CLASS_MAPPINGS["GetImageSize"]()
    emptyimage           = NODE_CLASS_MAPPINGS["EmptyImage"]()
    imagescaleby         = NODE_CLASS_MAPPINGS["ImageScaleBy"]()
    emptyltxvlatentvideo = NODE_CLASS_MAPPINGS["EmptyLTXVLatentVideo"]()
    ltxvimgtovideoinplace= NODE_CLASS_MAPPINGS["LTXVImgToVideoInplace"]()
    ltxvemptylatentaudio = NODE_CLASS_MAPPINGS["LTXVEmptyLatentAudio"]()
    ltxvconcatavlatent   = NODE_CLASS_MAPPINGS["LTXVConcatAVLatent"]()
    samplercustomadvanced= NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]()
    ltxvseparateavlatent = NODE_CLASS_MAPPINGS["LTXVSeparateAVLatent"]()
    ltxvlatentupsampler  = NODE_CLASS_MAPPINGS["LTXVLatentUpsampler"]()
    ltxvcropguides       = NODE_CLASS_MAPPINGS["LTXVCropGuides"]()
    ltxvaudiovaedecode   = NODE_CLASS_MAPPINGS["LTXVAudioVAEDecode"]()
    vaedecode            = NODE_CLASS_MAPPINGS["VAEDecode"]()
    createvideo          = NODE_CLASS_MAPPINGS["CreateVideo"]()
    ksamplerselect       = NODE_CLASS_MAPPINGS["KSamplerSelect"]()
    manualsigmas         = NODE_CLASS_MAPPINGS["ManualSigmas"]()
    randomnoise          = NODE_CLASS_MAPPINGS["RandomNoise"]()
    primitiveint         = NODE_CLASS_MAPPINGS["PrimitiveInt"]()
    cfgguider            = NODE_CLASS_MAPPINGS["CFGGuider"]()
    vaeloader            = NODE_CLASS_MAPPINGS["VAELoader"]()
    vaeloaderkj          = NODE_CLASS_MAPPINGS["VAELoaderKJ"]()
    latentupscaleloader  = NODE_CLASS_MAPPINGS["LatentUpscaleModelLoader"]()

    ks_euler = ksamplerselect.EXECUTE_NORMALIZED(sampler_name="euler")
    ks_grad  = ksamplerselect.EXECUTE_NORMALIZED(sampler_name="gradient_estimation")
    sig_s1 = manualsigmas.EXECUTE_NORMALIZED(
        sigmas="1., 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")
    sig_s2 = manualsigmas.EXECUTE_NORMALIZED(sigmas="0.909375, 0.725, 0.421875, 0.0")
    noise_s2_fixed = randomnoise.EXECUTE_NORMALIZED(noise_seed=0)

    with torch.inference_mode():

        # ──────────────────────────────────────────────────────────
        # PHASE A: text encoding (CLIP loaded once, then destroyed)
        # ──────────────────────────────────────────────────────────
        print("\n" + "="*62 + "\nPHASE A: Text encoding (CLIP)\n" + "="*62)
        dcl = NODE_CLASS_MAPPINGS["DualCLIPLoader"]()
        clip_obj = gv(dcl.load_clip(
            clip_name1=text_encoder_model, clip_name2=text_encoder2_model,
            type="ltxv", device="default"), 0)
        neg_enc = gv(cliptextencode.encode(text=negative_prompt, clip=clip_obj), 0)
        scene_conds = []
        for s in scenes:
            pos = gv(cliptextencode.encode(
                text=f"{global_prompt} {s['prompt']}", clip=clip_obj), 0)
            scene_conds.append(ltxvconditioning.EXECUTE_NORMALIZED(
                frame_rate=fps, positive=pos, negative=neg_enc))
        del dcl, clip_obj, neg_enc
        purge_deep("CLIP freed")

        # ──────────────────────────────────────────────────────────
        # PHASE A2: character anchor (Director guide preprocessing)
        # ──────────────────────────────────────────────────────────
        print("\n" + "="*62 + "\nPHASE A2: Character anchor\n" + "="*62)
        anchor_cache = {}
        def get_anchor(path_key):
            if path_key not in anchor_cache:
                anchor_cache[path_key] = build_anchor(path_key, width, height, img_compression)
            return anchor_cache[path_key]
        anchor_pre_shared, anchor_resized_shared, has_ref_shared = get_anchor(reference_path)
        print(f"  Reference image: {'YES' if has_ref_shared else 'none (noise)'}")

        # ── nested: sample one scene (all locals freed on return) ──
        def _sample_scene(idx, scene, dit, cond):
            sid  = scene.get("id", idx+1)
            seed = scene.get("seed", 2025 + idx*100)
            nfr  = frames_for(scene.get("seconds", scene_seconds), fps)

            # per-scene or shared anchor
            scene_img = scene.get("image", None)
            if scene_img and os.path.exists(scene_img):
                anchor_pre, anchor_resized, has_ref = get_anchor(scene_img)
            else:
                anchor_pre, anchor_resized, has_ref = anchor_pre_shared, anchor_resized_shared, has_ref_shared
            inpl_strength = 1.0 if has_ref else 0.0
            inpl_bypass   = False if has_ref else True

            prim = primitiveint.EXECUTE_NORMALIZED(value=nfr)
            frames_val = gv(prim, 0)

            gsz  = getimagesize.EXECUTE_NORMALIZED(image=anchor_resized)
            eimg = emptyimage.generate(width=gv(gsz,0), height=gv(gsz,1), batch_size=1, color=0)
            scl  = imagescaleby.upscale(upscale_method="lanczos", scale_by=0.5, image=gv(eimg,0))
            gsz2 = getimagesize.EXECUTE_NORMALIZED(image=gv(scl,0))
            half_w, half_h = gv(gsz2,0), gv(gsz2,1)
            del gsz, eimg, scl, gsz2
            empty_lat = emptyltxvlatentvideo.EXECUTE_NORMALIZED(
                width=half_w, height=half_h, length=frames_val, batch_size=1)

            ava = gv(vaeloaderkj.load_vae(
                vae_name=vae_audio_model, device="main_device", weight_dtype="fp16"), 0)
            aud_lat = ltxvemptylatentaudio.EXECUTE_NORMALIZED(
                frames_number=frames_val, frame_rate=fps, batch_size=1, audio_vae=ava)
            del ava

            vva = gv(vaeloader.load_vae(vae_name=vae_model), 0)
            if has_ref:
                i2v = ltxvimgtovideoinplace.EXECUTE_NORMALIZED(
                    strength=inpl_strength, bypass=inpl_bypass, vae=vva,
                    image=anchor_pre, latent=gv(empty_lat,0))
                vid_in = gv(i2v, 0)
            else:
                vid_in = gv(empty_lat, 0)
            del vva, empty_lat
            purge(f"scene {sid}: latent prep")

            av_in = ltxvconcatavlatent.EXECUTE_NORMALIZED(
                video_latent=vid_in, audio_latent=gv(aud_lat,0))
            del vid_in, aud_lat

            # ── STAGE 1 (first pass, distilled sigmas) ──
            print("  Stage 1 …")
            n1 = randomnoise.EXECUTE_NORMALIZED(noise_seed=seed)
            g1 = cfgguider.EXECUTE_NORMALIZED(cfg=1, model=dit,
                    positive=gv(cond,0), negative=gv(cond,1))
            s1 = samplercustomadvanced.EXECUTE_NORMALIZED(
                    noise=gv(n1,0), guider=gv(g1,0),
                    sampler=gv(ks_euler,0), sigmas=gv(sig_s1,0),
                    latent_image=gv(av_in,0))
            del n1, g1, av_in
            sep1 = ltxvseparateavlatent.EXECUTE_NORMALIZED(av_latent=gv(s1,0))
            del s1
            v1 = gv(sep1, 0); a1 = gv(sep1, 1)
            del sep1
            crop = ltxvcropguides.EXECUTE_NORMALIZED(
                    positive=gv(cond,0), negative=gv(cond,1), latent=v1)
            del v1
            purge(f"scene {sid}: stage 1 done")
            ram_guard(min_free=3.0, tag=f"scene {sid} pre-stage2")

            # ── STAGE 2 (upscale pass) ──
            print("  Stage 2 …")
            up  = gv(latentupscaleloader.EXECUTE_NORMALIZED(model_name=upscaler_model), 0)
            vva = gv(vaeloader.load_vae(vae_name=vae_model), 0)
            ups = ltxvlatentupsampler.upsample_latent(
                    samples=gv(crop,2), upscale_model=up, vae=vva)
            del up
            purge(f"scene {sid}: upscaler done")
            if has_ref:
                i2v2 = ltxvimgtovideoinplace.EXECUTE_NORMALIZED(
                    strength=inpl_strength, bypass=inpl_bypass, vae=vva,
                    image=anchor_pre, latent=gv(ups,0))
                v2_in = gv(i2v2, 0)
            else:
                v2_in = gv(ups, 0)
            del vva, ups
            purge(f"scene {sid}: stage 2 prep")

            av2 = ltxvconcatavlatent.EXECUTE_NORMALIZED(video_latent=v2_in, audio_latent=a1)
            del v2_in
            g2 = cfgguider.EXECUTE_NORMALIZED(cfg=1, model=dit,
                    positive=gv(crop,0), negative=gv(crop,1))
            s2 = samplercustomadvanced.EXECUTE_NORMALIZED(
                    noise=gv(noise_s2_fixed,0), guider=gv(g2,0),
                    sampler=gv(ks_grad,0), sigmas=gv(sig_s2,0),
                    latent_image=gv(av2,0))
            del g2, av2
            sep2 = ltxvseparateavlatent.EXECUTE_NORMALIZED(av_latent=gv(s2,1))
            del s2
            v_fin = gv(sep2, 0); a_fin = gv(sep2, 1)
            del sep2, crop, a1
            purge(f"scene {sid}: stage 2 done")
            return v_fin, a_fin, nfr

        # ──────────────────────────────────────────────────────────
        # PHASE B: sampling — DiT loaded PER SCENE, destroyed after
        # ──────────────────────────────────────────────────────────
        print("\n" + "="*62 + f"\nPHASE B: Sampling {len(scenes)} scenes\n" + "="*62)
        latent_paths, scene_ids = [], []
        for idx, scene in enumerate(scenes):
            sid = scene.get("id", idx+1)
            scene_ids.append(sid)
            lat_path = f"{workdir}/latent_{sid:02d}.pt"
            latent_paths.append(lat_path)
            if resume and os.path.exists(lat_path) and os.path.getsize(lat_path) > 0:
                print(f"  ⏭  Scene {sid}: cached latent found, skipping sampling")
                continue
            print(f"\n{'─'*54}\n  Scene {sid}/{len(scenes)}\n{'─'*54}")
            dit = None
            try:
                dit = load_dit_with_loras(lora_configs)
                purge(f"scene {sid}: DiT loaded")
                v_fin, a_fin, nfr = _sample_scene(idx, scene, dit, scene_conds[idx])
                v_cpu = {k: t.detach().cpu() if torch.is_tensor(t) else t for k, t in v_fin.items()} \
                        if isinstance(v_fin, dict) else v_fin.detach().cpu()
                a_cpu = {k: t.detach().cpu() if torch.is_tensor(t) else t for k, t in a_fin.items()} \
                        if isinstance(a_fin, dict) else a_fin.detach().cpu()
                del v_fin, a_fin
                torch.save({"video": v_cpu, "audio": a_cpu, "frames": nfr}, lat_path)
                del v_cpu, a_cpu
                print(f"  ✅ Scene {sid} latent cached to disk")
            except torch.cuda.OutOfMemoryError:
                print(f"  ❌ GPU OOM scene {sid}"); purge("OOM recovery")
            except Exception as e:
                print(f"  ❌ Scene {sid} error: {e}"); purge(f"err {sid}")
            finally:
                # THE KEY v5 CLEANUP: destroy DiT completely after every scene
                if dit is not None:
                    del dit
                scene_conds[idx] = None
                gc.collect()
                purge_deep(f"scene {sid}: DiT destroyed")

        del scene_conds
        purge_deep("Phase B complete")

        # ──────────────────────────────────────────────────────────
        # PHASE C: decode each scene (VAE per scene, frames → disk)
        # ──────────────────────────────────────────────────────────
        print("\n" + "="*62 + "\nPHASE C: Decode (tiled VAE)\n" + "="*62)
        for sid, lat_path in zip(scene_ids, latent_paths):
            fr_path  = f"{workdir}/frames_{sid:02d}.pt"
            aud_path = f"{workdir}/audio_{sid:02d}.pt"
            if resume and os.path.exists(fr_path) and os.path.getsize(fr_path) > 0:
                print(f"  ⏭  Scene {sid}: cached frames found, skipping decode")
                continue
            if not (os.path.exists(lat_path) and os.path.getsize(lat_path) > 0):
                print(f"  ⚠  Scene {sid}: no latent, skipping decode")
                continue
            try:
                print(f"\n  Decoding scene {sid} …")
                ram_guard(min_free=3.0, tag=f"scene {sid} pre-decode")
                pack = torch.load(lat_path, map_location="cpu")
                v_fin, a_fin = pack["video"], pack["audio"]
                del pack
                vva = gv(vaeloader.load_vae(vae_name=vae_model), 0)
                frames = tiled_decode(v_fin, vva, prefer_tiled=use_tiled_vae)
                del vva, v_fin
                frames_cpu = frames.detach().cpu().half() if torch.is_tensor(frames) else frames
                del frames
                torch.save(frames_cpu, fr_path)
                del frames_cpu
                purge(f"scene {sid}: video decoded → disk")
                ava = gv(vaeloaderkj.load_vae(
                    vae_name=vae_audio_model, device="main_device", weight_dtype="fp16"), 0)
                audio = ltxvaudiovaedecode.EXECUTE_NORMALIZED(samples=a_fin, audio_vae=ava)
                del ava, a_fin
                audio_out = gv(audio, 0)
                del audio
                torch.save(audio_out, aud_path)
                del audio_out
                purge(f"scene {sid}: audio decoded → disk")
            except torch.cuda.OutOfMemoryError:
                purge(f"decode OOM scene {sid}")
            except Exception as e:
                print(f"  decode err scene {sid}: {e}"); purge("decode err")

        purge_deep("Phase C complete")

        # ──────────────────────────────────────────────────────────
        # PHASE D: assembly (stream from disk, blend, save)
        # ──────────────────────────────────────────────────────────
        print("\n" + "="*62 + "\nPHASE D: Assembly\n" + "="*62)
        final_frames = None
        audio_list = []
        for sid in scene_ids:
            fr_path  = f"{workdir}/frames_{sid:02d}.pt"
            aud_path = f"{workdir}/audio_{sid:02d}.pt"
            if not os.path.exists(fr_path): continue
            fr = torch.load(fr_path, map_location="cpu")          # fp16
            final_frames = linear_blend_overlap(final_frames, fr, overlap_frames)
            del fr
            if os.path.exists(aud_path):
                try: audio_list.append(torch.load(aud_path, map_location="cpu"))
                except Exception: pass
            gc.collect()
            _mem_log(f"blended scene {sid}")

        if final_frames is None:
            print("❌ No scenes decoded."); return None

        print(f"  Final frames: {final_frames.shape[0]} ({final_frames.shape[0]/fps:.1f}s)")
        final_audio = blend_audio(audio_list, overlap_frames, fps)
        del audio_list

        ram_guard(min_free=4.0, tag="assembly")
        final_f32 = final_frames.float()
        del final_frames
        gc.collect()

        cv = createvideo.EXECUTE_NORMALIZED(
            fps=fps, images=final_f32,
            audio=final_audio if final_audio else None)
        del final_f32, final_audio
        out_path = save_video_from_components(gv(cv, 0), filename_prefix="LTXStudio/final")
        del cv
        print(f"  🎬 Video saved: {out_path}")

        if use_song_audio and song_path and os.path.exists(song_path):
            out_path = mux_song(out_path, song_path)
            print(f"  🎵 Song muxed:  {out_path}")

        display_video(out_path)
        purge_deep("pipeline complete")
        return out_path
clear_output()
print("✅ Cell 8: mainLTX_Studio_Director() defined.")

# ════════════════════════════════════════════════════════════════
# CELL 9 — RUN
# ════════════════════════════════════════════════════════════════
# @title {"single-column":true}
# @markdown # 💥 Cell 9: Run Generation
# @markdown Upload a **reference image** (character anchor) and optionally a **song**.
upload_reference = True   # @param {type:"boolean"}
upload_song_file = True   # @param {type:"boolean"}

reference_path = upload_reference_image() if upload_reference else None
song_path      = upload_song() if upload_song_file else None

result = mainLTX_Studio_Director(
    scenes=scenes,
    global_prompt=global_prompt,
    negative_prompt=negative_prompt,
    reference_path=reference_path,
    song_path=song_path,
    width=width, height=height, fps=fps, scene_seconds=scene_seconds,
    overlap_frames=overlap_frames, img_compression=img_compression,
    lora_configs=[
        {"enabled":use_lora_1, "name":lora_1, "strength":lora_strength_1},
        {"enabled":use_lora_2, "name":lora_2, "strength":lora_strength_2},
        {"enabled":use_lora_3, "name":lora_3, "strength":lora_strength_3},
    ],
    use_tiled_vae=use_tiled_vae, use_song_audio=use_song_audio, resume=resume,
)