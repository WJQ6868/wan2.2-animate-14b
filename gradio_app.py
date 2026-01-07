#!/usr/bin/env python
import argparse
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import gradio as gr
import torch
import threading



def _patch_gradio_client_bool_schema():
    """Work around gradio_client==1.3.0 JSON-schema bug.

    gradio 4.44.1 + gradio_client 1.3.0 can throw `TypeError: argument of type 'bool' is not iterable`
    when encountering boolean JSON schemas (e.g., `additionalProperties: true`).

    This patch treats boolean schemas as `Any` so the UI can render.
    """

    try:
        import gradio_client.utils as client_utils

        # 1) Boolean schemas are valid JSON Schema, but gradio_client 1.3.0 can't parse them.
        original__json_schema_to_python_type = getattr(client_utils, "_json_schema_to_python_type", None)
        if original__json_schema_to_python_type is not None:
            def patched__json_schema_to_python_type(schema, defs=None):
                if isinstance(schema, bool):
                    return "Any"
                return original__json_schema_to_python_type(schema, defs)

            client_utils._json_schema_to_python_type = patched__json_schema_to_python_type

        # 2) Defensive: also guard get_type() in case it's called directly with a bool.
        original_get_type = getattr(client_utils, "get_type", None)
        if original_get_type is not None:
            def patched_get_type(schema):
                if isinstance(schema, bool):
                    return "any"
                return original_get_type(schema)

            client_utils.get_type = patched_get_type
    except Exception:
        return

from wan import WanAnimate
from wan.configs import WAN_CONFIGS
from wan.utils.utils import save_video
from wan.modules.animate.preprocess.process_pipepline import ProcessPipeline

PROJECT_DIR = Path(__file__).resolve().parent
CKPT_DIR = PROJECT_DIR / "Wan2.2-Animate-14B"
PROCESS_CKPT_DIR = CKPT_DIR / "process_checkpoint"
OUTPUT_ROOT = PROJECT_DIR / "outputs" / "gradio_runs"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

WAN_CFG = WAN_CONFIGS["animate-14B"]

# Force deterministic torch randomness for reproducibility across workers.
torch.backends.cudnn.benchmark = False

def _env_setup():
    os.environ.setdefault("MKL_INTERFACE_LAYER", "GNU")
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


_process_pipeline_basic = None
_process_pipeline_replace = None

# Multi-GPU runtime (one in-flight job per GPU by default)
GPU_IDS = None
_gpu_lock = threading.Lock()
_gpu_rr = 0
_gpu_semaphores = {}
TOTAL_CONCURRENCY = 1

# Model cache lock (protects eviction/load across concurrent requests)
_model_lock = threading.Lock()


def _get_gpu_free_mem_mb() -> dict[int, int]:
    """Return {gpu_index: free_mem_mb} using nvidia-smi.

    If nvidia-smi is unavailable, returns an empty dict.
    """

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return {}

    result: dict[int, int] = {}
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            gpu_idx = int(parts[0])
            free_mb = int(parts[1])
        except ValueError:
            continue
        result[gpu_idx] = free_mb
    return result


def _min_free_mem_mb_for_load() -> int:
    # 14B load can easily need ~16GiB+; keep headroom.
    min_gb = float(os.environ.get("WAN_MIN_FREE_GB", "18"))
    return int(min_gb * 1024)



_process_pipeline_basic_by_gpu = {}
_process_pipeline_replace_by_gpu = {}


def _parse_gpus(gpus_str: str) -> list[int]:
    gpus_str = (gpus_str or "").strip().lower()
    if gpus_str in ("", "auto"):
        count = torch.cuda.device_count()
        return list(range(count)) if count > 0 else [0]
    parts = [p.strip() for p in gpus_str.split(",") if p.strip()]
    return [int(p) for p in parts]


def _init_multi_gpu(gpus: list[int], per_gpu_concurrency: int = 1):
    global GPU_IDS, _gpu_semaphores
    GPU_IDS = gpus
    _gpu_semaphores = {gpu: threading.Semaphore(per_gpu_concurrency) for gpu in gpus}


def _acquire_gpu(prefer_relighting: bool) -> int:
    """Acquire one available GPU slot (blocks until one is free).

    Priority:
      1) A GPU that already has the needed model variant cached.
      2) Otherwise, a GPU with enough free VRAM to load the needed variant.
    """

    global _gpu_rr
    assert GPU_IDS is not None and len(GPU_IDS) > 0

    while True:
        with _gpu_lock:
            start = _gpu_rr
            order = GPU_IDS[start:] + GPU_IDS[:start]
            _gpu_rr = (start + 1) % len(GPU_IDS)

        # Pass 1: reuse a GPU that already has the correct model variant.
        with _model_lock:
            cached_ok = {
                gpu
                for gpu, entry in _wan_models_by_gpu.items()
                if entry.get("relighting") == bool(prefer_relighting)
            }
        for gpu in order:
            if gpu not in cached_ok:
                continue
            sem = _gpu_semaphores[gpu]
            if sem.acquire(blocking=False):
                return gpu

        # Pass 2: pick any free GPU that has enough memory to load.
        free_mem = _get_gpu_free_mem_mb()
        min_free = _min_free_mem_mb_for_load()
        order2 = sorted(order, key=lambda g: free_mem.get(g, 0), reverse=True)
        for gpu in order2:
            sem = _gpu_semaphores[gpu]
            if not sem.acquire(blocking=False):
                continue

            with _model_lock:
                has_any = gpu in _wan_models_by_gpu

            if has_any or free_mem.get(gpu, 0) >= min_free:
                return gpu

            sem.release()

        # No GPU free yet; avoid busy loop
        time.sleep(0.05)


def _release_gpu(gpu: int):
    _gpu_semaphores[gpu].release()


def get_process_pipeline(replace_flag: bool, gpu_id: int):
    det_ckpt = PROCESS_CKPT_DIR / "det" / "yolov10m.onnx"
    pose_ckpt = PROCESS_CKPT_DIR / "pose2d" / "vitpose_h_wholebody.onnx"
    sam_ckpt = PROCESS_CKPT_DIR / "sam2" / "sam2_hiera_large.pt"

    if replace_flag:
        if gpu_id not in _process_pipeline_replace_by_gpu:
            _process_pipeline_replace_by_gpu[gpu_id] = ProcessPipeline(
                det_checkpoint_path=str(det_ckpt),
                pose2d_checkpoint_path=str(pose_ckpt),
                sam_checkpoint_path=str(sam_ckpt),
                flux_kontext_path=None,
                device=f"cuda:{gpu_id}",
            )
        return _process_pipeline_replace_by_gpu[gpu_id]

    # Animation mode does not require SAM2/masking; keep it optional to reduce deps.
    if gpu_id not in _process_pipeline_basic_by_gpu:
        _process_pipeline_basic_by_gpu[gpu_id] = ProcessPipeline(
            det_checkpoint_path=str(det_ckpt),
            pose2d_checkpoint_path=str(pose_ckpt),
            sam_checkpoint_path=None,
            flux_kontext_path=None,
            device=f"cuda:{gpu_id}",
        )
    return _process_pipeline_basic_by_gpu[gpu_id]


_wan_model = None
_wan_model_relighting = None

_wan_models_by_gpu = {}


def _evict_wan_model(gpu_id: int):
    entry = _wan_models_by_gpu.pop(gpu_id, None)
    if entry is not None:
        try:
            del entry["model"]
        except Exception:
            pass
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass


def get_wan_model(gpu_id: int, use_relighting_lora: bool):
    """Get cached model for a GPU.

    To reduce OOM risk, keep at most ONE model instance per GPU.
    If the requested relighting variant differs, evict and reload.
    """

    want_relighting = bool(use_relighting_lora)

    with _model_lock:
        entry = _wan_models_by_gpu.get(gpu_id)
        if entry is not None and entry.get("relighting") == want_relighting:
            return entry["model"]

        if entry is not None:
            _evict_wan_model(gpu_id)

        try:
            model = WanAnimate(
                config=WAN_CFG,
                checkpoint_dir=str(CKPT_DIR),
                device_id=gpu_id,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=False,
                convert_model_dtype=False,
                use_relighting_lora=want_relighting,
            )
        except torch.OutOfMemoryError:
            _evict_wan_model(gpu_id)
            raise

        _wan_models_by_gpu[gpu_id] = {"relighting": want_relighting, "model": model}
        return model


def _copy_input(src_path: str, dst_path: Path) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_path, dst_path)
    return dst_path


def run_pipeline(mode, video_file, image_file, width, height, fps, refert_num, clip_len, sample_steps, guide_scale, shift, seed, use_relighting_lora, progress=gr.Progress(track_tqdm=True)):
    _env_setup()
    # Always emit a log line for each request so users can verify the call reached backend.
    try:
        print(
            f"[wan22] request mode={mode} width={width} height={height} fps={fps} refert_num={refert_num} "
            f"clip_len={clip_len} steps={sample_steps} guide={guide_scale} shift={shift} seed={seed} "
            f"relighting={bool(use_relighting_lora)}",
            flush=True,
        )
    except Exception:
        pass
    assert video_file is not None, "请上传驱动视频。"
    assert image_file is not None, "请上传参考形象图片。"

    replace_flag = (mode == "replacement")
    need_relighting = bool(use_relighting_lora) or replace_flag

    gpu_id = _acquire_gpu(prefer_relighting=need_relighting)
    try:
        torch.cuda.set_device(gpu_id)
        try:
            free_mb = _get_gpu_free_mem_mb().get(gpu_id)
            if free_mb is not None:
                print(f"[wan22] acquired gpu={gpu_id} free_mem={free_mb}MB", flush=True)
            else:
                print(f"[wan22] acquired gpu={gpu_id}", flush=True)
        except Exception:
            pass

        session_dir = OUTPUT_ROOT / f"session-{int(time.time())}"
        session_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = session_dir / "inputs"
        preprocess_dir = session_dir / "preprocess"
        outputs_dir = session_dir / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        preprocess_dir.mkdir(parents=True, exist_ok=True)

        progress(0, desc="复制输入文件")
        local_video = _copy_input(video_file, inputs_dir / "video.mp4")
        local_image = _copy_input(image_file, inputs_dir / "refer.jpg")

        process = get_process_pipeline(replace_flag=replace_flag, gpu_id=gpu_id)
        progress(0.25, desc=f"预处理 (GPU {gpu_id})")
        try:
            print(f"[wan22] preprocess start gpu={gpu_id} replace={replace_flag}", flush=True)
        except Exception:
            pass
        process(
            video_path=str(local_video),
            refer_image_path=str(local_image),
            output_path=str(preprocess_dir),
            resolution_area=[int(width), int(height)],
            fps=int(fps),
            iterations=3,
            k=7,
            w_len=1,
            h_len=1,
            retarget_flag=False,
            use_flux=False,
            replace_flag=replace_flag,
        )
        try:
            print(f"[wan22] preprocess done gpu={gpu_id}", flush=True)
        except Exception:
            pass

        clip_len = int(clip_len) if clip_len is not None else WAN_CFG.frame_num
        sample_steps = int(sample_steps) if sample_steps is not None else WAN_CFG.sample_steps
        guide_scale = float(guide_scale) if guide_scale is not None else WAN_CFG.sample_guide_scale
        shift = float(shift) if shift is not None else WAN_CFG.sample_shift
        refert_num = int(refert_num)
        seed_val = seed if seed >= 0 else random.randint(0, 2**31 - 1)

        try:
            model = get_wan_model(gpu_id=gpu_id, use_relighting_lora=need_relighting)
        except torch.OutOfMemoryError:
            free_mb = _get_gpu_free_mem_mb().get(gpu_id)
            free_gb = (free_mb / 1024.0) if free_mb is not None else None
            if free_gb is None:
                msg = f"GPU {gpu_id} 显存不足，无法加载 Wan2.2-Animate-14B。"
            else:
                msg = (
                    f"GPU {gpu_id} 显存不足，无法加载 Wan2.2-Animate-14B。\n"
                    f"当前空闲显存约：{free_gb:.1f} GiB"
                )
            msg += (
                "\n\n建议：\n"
                "1) 运行 `nvidia-smi`，结束/迁移占用显存的其它进程；\n"
                "2) 或设置 `WAN_GPUS=2,3,7` 之类避开忙的卡；\n"
                "3) 或避免频繁切换 Relighting（每张卡只保留一个模型实例）。"
            )
            raise gr.Error(msg)
        progress(0.6, desc=f"生成视频 (GPU {gpu_id})")
        try:
            print(f"[wan22] generate start gpu={gpu_id} relighting={need_relighting}", flush=True)
        except Exception:
            pass
        video_tensor = model.generate(
            src_root_path=str(preprocess_dir),
            replace_flag=replace_flag,
            clip_len=clip_len,
            refert_num=refert_num,
            shift=shift,
            sample_solver="dpm++",
            sampling_steps=sample_steps,
            guide_scale=guide_scale,
            seed=seed_val,
            offload_model=True,
        )
        try:
            print(f"[wan22] generate done gpu={gpu_id}", flush=True)
        except Exception:
            pass

        progress(0.9, desc="保存视频")
        output_path = outputs_dir / "wan_animate_output.mp4"
        save_video(
            tensor=video_tensor[None],
            save_file=str(output_path),
            fps=WAN_CFG.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )

        torch.cuda.empty_cache()
        progress(1, desc=f"完成 (GPU {gpu_id})")
        return str(output_path), seed_val
    finally:
        try:
            print(f"[wan22] release gpu={gpu_id}", flush=True)
        except Exception:
            pass
        _release_gpu(gpu_id)


def _run_pipeline_no_ui(
    mode,
    video_file,
    image_file,
    width,
    height,
    fps,
    refert_num,
    clip_len,
    sample_steps,
    guide_scale,
    shift,
    seed,
    use_relighting_lora,
):
    """Run pipeline without Gradio Progress (used by custom HTTP API)."""

    class _NoopProgress:
        def __call__(self, *args, **kwargs):
            return None

    return run_pipeline(
        mode,
        video_file,
        image_file,
        width,
        height,
        fps,
        refert_num,
        clip_len,
        sample_steps,
        guide_scale,
        shift,
        seed,
        use_relighting_lora,
        progress=_NoopProgress(),
    )


def build_ui():
    with gr.Blocks(title="Wan2.2-Animate-14B") as demo:
        gr.Markdown("## Wan2.2-Animate-14B 本地推理\n上传驱动视频与角色形象，选择模式即可生成。默认在 0.0.0.0:8030。")
        with gr.Row():
            with gr.Column():
                mode = gr.Radio(
                    ["animation", "replacement"],
                    value="animation",
                    label="模式"
                )
                video_input = gr.Video(label="驱动视频", sources=["upload"], format="mp4")
                image_input = gr.Image(label="参考形象", type="filepath")
                width = gr.Number(value=1280, label="目标宽度", precision=0)
                height = gr.Number(value=720, label="目标高度", precision=0)
                fps = gr.Number(value=-1, label="处理 FPS (-1 表示原始)", precision=0)
                refert_num = gr.Radio([1, 5], value=1, label="参考帧数量")
                clip_len = gr.Slider(minimum=17, maximum=121, step=4, value=WAN_CFG.frame_num, label="每段帧数(4n+1)")
                sample_steps = gr.Slider(minimum=10, maximum=40, step=1, value=WAN_CFG.sample_steps, label="采样步数")
                guide_scale = gr.Slider(minimum=1.0, maximum=8.0, step=0.1, value=WAN_CFG.sample_guide_scale, label="引导系数")
                shift = gr.Slider(minimum=1.0, maximum=8.0, step=0.1, value=WAN_CFG.sample_shift, label="噪声 shift")
                seed = gr.Number(value=-1, label="随机种子 (-1 随机)", precision=0)
                use_relighting_lora = gr.Checkbox(value=False, label="启用 Relighting LoRA (替换推荐开启)")
                run_btn = gr.Button("开始生成", variant="primary")
            with gr.Column():
                output_video = gr.Video(label="输出视频")
                used_seed = gr.Number(label="实际种子", precision=0)
        run_btn.click(
            fn=run_pipeline,
            inputs=[
                mode,
                video_input,
                image_input,
                width,
                height,
                fps,
                refert_num,
                clip_len,
                sample_steps,
                guide_scale,
                shift,
                seed,
                use_relighting_lora,
            ],
            outputs=[output_video, used_seed],
            concurrency_limit=TOTAL_CONCURRENCY,
        )
    return demo


def _register_simple_http_api(demo: gr.Blocks):
    """Add a simple JSON API for callers that cannot speak Gradio's file protocol.

    Endpoint:
      POST /api/predict_paths
    Body:
      {
        "mode": "animation" | "replacement",
        "video_path": "/abs/path/to/video.mp4",
        "image_path": "/abs/path/to/refer.jpg",
        ... optional params matching UI ...
      }

    Returns:
      {"output_video": "/abs/path/to/output.mp4", "seed": 123}
    """

    try:
        import anyio
        from fastapi import Body
        from pydantic import BaseModel
    except Exception:
        # Gradio bundles fastapi/pydantic; if somehow missing, skip.
        return

    class PredictPathsRequest(BaseModel):
        mode: str = "animation"
        video_path: str
        image_path: str
        width: int = 1280
        height: int = 720
        fps: int = -1
        refert_num: int = 1
        clip_len: int = int(WAN_CFG.frame_num)
        sample_steps: int = int(WAN_CFG.sample_steps)
        guide_scale: float = float(WAN_CFG.sample_guide_scale)
        shift: float = float(WAN_CFG.sample_shift)
        seed: int = -1
        use_relighting_lora: bool = False

    # NOTE: Do NOT use `/api/*` here because Gradio reserves `/api/{api_name}`.
    @demo.app.post("/v1/predict_paths")
    async def predict_paths(payload: PredictPathsRequest = Body(...)):
        v = Path(payload.video_path)
        i = Path(payload.image_path)
        if not v.is_file():
            return {"error": f"video_path not found: {payload.video_path}"}
        if not i.is_file():
            return {"error": f"image_path not found: {payload.image_path}"}

        print(
            f"[wan22_api] predict_paths mode={payload.mode} video={payload.video_path} image={payload.image_path}",
            flush=True,
        )

        try:
            out, used_seed = await anyio.to_thread.run_sync(
                _run_pipeline_no_ui,
                payload.mode,
                str(v),
                str(i),
                payload.width,
                payload.height,
                payload.fps,
                payload.refert_num,
                payload.clip_len,
                payload.sample_steps,
                payload.guide_scale,
                payload.shift,
                payload.seed,
                payload.use_relighting_lora,
            )
        except gr.Error as e:
            return {"error": str(e)}
        except Exception as e:
            return {"error": repr(e)}

        return {"output_video": out, "seed": used_seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("WAN_GRADIO_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("WAN_GRADIO_PORT", 8030)))
    parser.add_argument("--share", action="store_true", help="启用公网分享")
    parser.add_argument(
        "--gpus",
        default=os.environ.get("WAN_GPUS", "auto"),
        help="使用哪些 GPU（例如 '0,1'）。默认 auto=全部可用卡。",
    )
    parser.add_argument(
        "--per-gpu-concurrency",
        type=int,
        default=int(os.environ.get("WAN_PER_GPU_CONCURRENCY", "1")),
        help="每张 GPU 同时跑几个任务（默认 1，更高可能爆显存）。",
    )
    args = parser.parse_args()

    gpus = _parse_gpus(args.gpus)
    _init_multi_gpu(gpus=gpus, per_gpu_concurrency=max(1, int(args.per_gpu_concurrency)))

    global TOTAL_CONCURRENCY
    total_concurrency = max(1, len(gpus) * max(1, int(args.per_gpu_concurrency)))
    TOTAL_CONCURRENCY = total_concurrency

    _patch_gradio_client_bool_schema()
    demo = build_ui()
    # Enable queue so requests can run concurrently; control concurrency via event listener limit + max_threads.
    demo.queue()
    # Work around a gradio_client JSON-schema edge case that can throw on boolean schemas.
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        show_api=False,
        show_error=True,
        max_threads=total_concurrency,
        prevent_thread_lock=True,
    )

    # Gradio recreates the underlying FastAPI app during launch, so register custom
    # routes AFTER launch (otherwise they get discarded).
    _register_simple_http_api(demo)

    # Keep process alive when prevent_thread_lock=True.
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
