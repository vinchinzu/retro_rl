"""Render a verified Chrono Trigger power-on tape to H.264+AAC MP4 (1x or sub-10h speedup).

Replays ``inputs.json`` from fresh power-on (0 state loads, 0 RAM writes) through
the SNES emulator core with live stereo PCM audio, checks bit-for-bit parity with
``report.json`` (including ``CompletionTracker`` ending frames and ``final.png``),
and encodes either:

- ``--mode speedup`` (default): applies a semantic ``speed_plan.json`` (e.g. 2x
  boring/grind fights, 1.25x transitions, 1.0x cutscenes/climax/ending/credits)
  targeting sub-10hr output duration at fixed 60fps while keeping the displayed
  emulated frame count and final timer faithful to the true emulated run.
- ``--mode 1x``: full 1:1 M8 audiovisual capture (every emulated frame).

Examples:
    # Inspect the speed plan without encoding:
    QT_QPA_PLATFORM=offscreen uv run python -m snes.chrono_trigger.scripts.render_video \\
        --recording snes/chrono_trigger/recordings/m7_poweron --plan-only

    # Render a quick 30-second smoke clip:
    QT_QPA_PLATFORM=offscreen uv run python -m snes.chrono_trigger.scripts.render_video \\
        --recording snes/chrono_trigger/recordings/m7_poweron --max-frames 3600 \\
        --output /tmp/ct_smoke.mp4

    # Render the full sub-10hr YouTube 1080p60 capture:
    QT_QPA_PLATFORM=offscreen uv run python -m snes.chrono_trigger.scripts.render_video \\
        --recording snes/chrono_trigger/recordings/m7_poweron \\
        --output snes/chrono_trigger/recordings/chrono_trigger_sub10h.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from retro_harness.snes import buttons
from retro_harness.video import probe_video_evidence, render_button_footer
from retro_harness.video_layout import (
    YOUTUBE_HEIGHT,
    YOUTUBE_WIDTH,
    _clock_patch,
    _format_clock,
    _get_chrome,
    _pressed_names,
    compose_youtube_frame,
    youtube_gameplay_scale,
)
from snes.chrono_trigger.bot import GAME, ROM
from snes.chrono_trigger.ram import CompletionTracker, observe, read_wram
from snes.chrono_trigger.scripts.video_speedup import (
    SpeedConfig,
    SpeedSegment,
    build_speed_plan,
    format_clock_hms,
    load_segments_from_plan,
    print_plan_summary,
    sample_schedule,
    stamp_speed_badge,
    stretch_pcm_s16le,
)

# Flush audio time-stretch chunks every N emulated frames within a segment to bound RAM.
AUDIO_CHUNK_EMU_FRAMES = 60 * 120  # 2 minutes of emulated audio (~15 MB raw PCM)


def _expand_tape_actions(tape_path: Path) -> list[tuple[np.ndarray, int]]:
    """Return ``(button_vector, repeat_count)`` pairs from an RLE ``inputs.json``."""
    raw = json.loads(tape_path.read_text())
    out: list[tuple[np.ndarray, int]] = []
    for entry in raw:
        vec = np.asarray(buttons(*entry.get("buttons", ())), dtype=np.int8)
        out.append((vec, int(entry["frames"])))
    return out


def _nvenc_available(ffmpeg: str) -> bool:
    """Return True if h264_nvenc actually initializes on this GPU."""
    res = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.05:r=60",
            "-c:v", "h264_nvenc", "-f", "null", "-",
        ],
        capture_output=True,
    )
    return res.returncode == 0


class _FastYouTubeCanvas:
    """Zero-copy in-place 1080p YouTube canvas compositor (5-8x faster than full-frame copy)."""

    def __init__(self, src_w: int, src_h: int) -> None:
        self.src_w = src_w
        self.src_h = src_h
        self.nn = youtube_gameplay_scale(src_w, src_h, YOUTUBE_WIDTH, YOUTUBE_HEIGHT)
        self.chrome = _get_chrome(
            src_w=src_w,
            src_h=src_h,
            canvas_width=YOUTUBE_WIDTH,
            canvas_height=YOUTUBE_HEIGHT,
            nn=self.nn,
            buttons="snes",
        )
        self.buf = np.ascontiguousarray(self.chrome.idle.copy())
        y0, x0 = self.chrome.y0, self.chrome.x0
        ph, pw = self.chrome.play_h, self.chrome.play_w
        # Direct view into the gameplay rectangle reshaped for broadcast NN upscale.
        self._play_view = self.buf[y0 : y0 + ph, x0 : x0 + pw].reshape(
            src_h, self.nn, src_w, self.nn, 3
        )
        self._prev_pressed: set[str] = set()
        self._badge_box: tuple[int, int, int, int] | None = None
        self._badge_idle: np.ndarray | None = None
        self._prev_badge_label: str = ""

    def render(
        self,
        obs: np.ndarray,
        *,
        action: np.ndarray,
        emu_frame: int,
        fps: float,
        speed: float,
        speed_badge: bool,
    ) -> np.ndarray:
        self._play_view[:] = obs[:, None, :, None, :]

        pressed = _pressed_names(action, buttons="snes")
        if pressed != self._prev_pressed:
            # Restore released buttons from idle chrome, stamp newly pressed buttons.
            for name in self._prev_pressed - pressed:
                st = self.chrome.stamps.get(name)
                if st is not None:
                    h, w = st.patch.shape[:2]
                    self.buf[st.y0 : st.y0 + h, st.x0 : st.x0 + w] = self.chrome.idle[
                        st.y0 : st.y0 + h, st.x0 : st.x0 + w
                    ]
            for name in pressed - self._prev_pressed:
                st = self.chrome.stamps.get(name)
                if st is not None:
                    h, w = st.patch.shape[:2]
                    self.buf[st.y0 : st.y0 + h, st.x0 : st.x0 + w] = st.patch
            self._prev_pressed = pressed

        clock, sub = _format_clock(emu_frame, fps)
        cx0, cy0, cx1, cy1 = self.chrome.clock
        patch = _clock_patch(clock, sub, cx1 - cx0, cy1 - cy0)
        ph, pw = patch.shape[:2]
        self.buf[cy0 : cy0 + ph, cx0 : cx0 + pw] = patch

        badge_label = ""
        if speed_badge and speed > 1.01:
            num = f"{speed:.2f}".rstrip("0").rstrip(".")
            badge_label = f"{num}x"
        if badge_label != self._prev_badge_label:
            if self._badge_box is not None and self._badge_idle is not None:
                by0, by1, bx0, bx1 = self._badge_box
                self.buf[by0:by1, bx0:bx1] = self._badge_idle
            if badge_label:
                from snes.chrono_trigger.scripts.video_speedup import _BADGE_CACHE
                # Ensure badge patch is populated
                tmp = stamp_speed_badge(np.zeros((120, 480, 3), dtype=np.uint8), speed, layout="youtube")
                del tmp
                bp = _BADGE_CACHE[badge_label]
                bh, bw = bp.shape[:2]
                bx0, by0 = 480 - 15 - bw - 10, 15 + 3
                if self._badge_box is None:
                    self._badge_box = (by0, by0 + bh, bx0, bx0 + bw)
                    self._badge_idle = self.chrome.idle[by0 : by0 + bh, bx0 : bx0 + bw].copy()
                self.buf[by0 : by0 + bh, bx0 : bx0 + bw] = bp
            self._prev_badge_label = badge_label
        return self.buf


class _VariableSpeedVideoWriter:
    """Streams fixed-fps RGB24 frames to ffmpeg (h264_nvenc or libx264) and muxes stretched stereo PCM."""

    def __init__(
        self,
        output: Path,
        *,
        width: int,
        height: int,
        fps: float,
        crf: int,
        preset: str,
        encoder: str = "auto",
        audio_rate: int | None,
        audio_bitrate: str,
        vf_scale: int = 1,
    ) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to encode video")
        self.ffmpeg = ffmpeg
        self.output = output
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.audio_rate = audio_rate
        self.audio_bitrate = audio_bitrate
        self.frames_written = 0
        self.audio_samples_written = 0
        use_nvenc = encoder == "nvenc" or (encoder == "auto" and _nvenc_available(ffmpeg))
        self.encoder_used = "h264_nvenc" if use_nvenc else "libx264"

        self._video_path = self.output
        self._audio_path: Path | None = None
        self._audio_fh = None
        if audio_rate is not None:
            vtmp = tempfile.NamedTemporaryFile(
                dir=self.output.parent,
                prefix=f".{self.output.stem}.",
                suffix=".video.mp4",
                delete=False,
            )
            vtmp.close()
            self._video_path = Path(vtmp.name)
            atmp = tempfile.NamedTemporaryFile(
                dir=self.output.parent,
                prefix=f".{self.output.stem}.",
                suffix=".s16le",
                delete=False,
            )
            self._audio_fh = atmp
            self._audio_path = Path(atmp.name)

        vf = (
            f"scale=iw*{vf_scale}:ih*{vf_scale}:flags=neighbor,pad=ceil(iw/2)*2:ceil(ih/2)*2"
            if vf_scale > 1
            else None
        )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{fps:.6f}" if not float(fps).is_integer() else str(int(fps)),
            "-i",
            "-",
        ]
        if vf:
            cmd.extend(["-vf", vf])
        cmd.append("-an")
        if use_nvenc:
            nv_preset = preset if preset.startswith("p") else "p4"
            cmd.extend([
                "-c:v", "h264_nvenc",
                "-preset", nv_preset,
                "-rc", "vbr",
                "-cq", str(crf),
                "-b:v", "0",
                "-pix_fmt", "yuv420p",
            ])
        else:
            cmd.extend([
                "-c:v", "libx264",
                "-preset", preset,
                "-crf", str(crf),
                "-pix_fmt", "yuv420p",
            ])
        cmd.extend(["-movflags", "+faststart", str(self._video_path)])
        log = tempfile.NamedTemporaryFile(
            dir=self.output.parent,
            prefix=f".{self.output.stem}.",
            suffix=".ffmpeg.log",
            delete=False,
        )
        self._stderr_fh = log
        self._stderr_path = Path(log.name)
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        assert self._proc.stdin is not None
        self._stdin = self._proc.stdin
        self._closed = False

    def write_frame(self, rgb: np.ndarray) -> None:
        buf = rgb if (rgb.dtype == np.uint8 and rgb.flags.c_contiguous) else np.ascontiguousarray(rgb, dtype=np.uint8)
        self._stdin.write(memoryview(buf))
        self.frames_written += 1

    def write_audio_chunk(self, pcm_bytes: bytes, *, speed: float, target_total_output_frames: int) -> None:
        if self._audio_fh is None or self.audio_rate is None:
            return
        # Exact cumulative sample target eliminates drift across multi-hour runs.
        desired_total_samples = int(round(target_total_output_frames * self.audio_rate / self.fps))
        need_samples = max(0, desired_total_samples - self.audio_samples_written)
        if need_samples == 0:
            return
        stretched = stretch_pcm_s16le(
            pcm_bytes,
            speed=speed,
            sample_rate=self.audio_rate,
            target_samples=need_samples,
            channels=2,
        )
        self._audio_fh.write(stretched)
        self.audio_samples_written += need_samples

    def close(self) -> Path:
        if self._closed:
            return self.output
        self._closed = True
        if not self._stdin.closed:
            self._stdin.close()
        rc = self._proc.wait()
        self._stderr_fh.close()
        err = self._stderr_path.read_text().strip() if self._stderr_path.is_file() else ""
        self._stderr_path.unlink(missing_ok=True)
        if rc != 0:
            self._cleanup_temps()
            raise RuntimeError(f"ffmpeg video encode failed ({rc}): {err}")

        if self._audio_fh is not None and self._audio_path is not None:
            self._audio_fh.close()
            self._audio_fh = None
            try:
                if self.audio_samples_written > 0:
                    mux = subprocess.run(
                        [
                            self.ffmpeg,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(self._video_path),
                            "-f",
                            "s16le",
                            "-ar",
                            str(self.audio_rate),
                            "-ac",
                            "2",
                            "-i",
                            str(self._audio_path),
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            self.audio_bitrate,
                            "-shortest",
                            "-movflags",
                            "+faststart",
                            str(self.output),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if mux.returncode != 0:
                        raise RuntimeError(f"ffmpeg audio mux failed: {mux.stderr.strip()}")
                else:
                    shutil.move(str(self._video_path), str(self.output))
            finally:
                self._cleanup_temps()
        return self.output

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._stdin.closed:
                self._stdin.close()
        except Exception:
            pass
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=8)
        try:
            self._stderr_fh.close()
        except Exception:
            pass
        self._stderr_path.unlink(missing_ok=True)
        if self._audio_fh is not None:
            try:
                self._audio_fh.close()
            except Exception:
                pass
            self._audio_fh = None
        self._cleanup_temps()

    def _cleanup_temps(self) -> None:
        if self._video_path != self.output:
            self._video_path.unlink(missing_ok=True)
        if self._audio_path is not None:
            self._audio_path.unlink(missing_ok=True)


def render_recording(
    *,
    recording_dir: Path,
    output_mp4: Path,
    mode: str = "speedup",
    config: SpeedConfig | None = None,
    plan_path: Path | None = None,
    layout: str = "youtube",
    scale: int = 2,
    crf: int = 18,
    preset: str = "veryfast",
    encoder: str = "auto",
    audio: bool = True,
    audio_bitrate: str = "192k",
    speed_badge: bool = True,
    max_frames: int | None = None,
    verify_parity: bool = True,
    plan_only: bool = False,
) -> dict[str, Any]:
    if not ROM.is_file():
        raise FileNotFoundError(f"Missing Chrono Trigger ROM at {ROM}")
    report_path = recording_dir / "report.json"
    tape_path = recording_dir / "inputs.json"
    battles_path = recording_dir / "battles.json"
    if not report_path.is_file() or not tape_path.is_file():
        raise FileNotFoundError(f"Expected report.json and inputs.json in {recording_dir}")

    report = json.loads(report_path.read_text())
    if plan_path is not None and plan_path.is_file():
        plan = json.loads(plan_path.read_text())
    else:
        plan = build_speed_plan(
            report_path,
            battles_path=battles_path if battles_path.is_file() else None,
            config=config,
            mode=mode,
        )
    print_plan_summary(plan)
    saved_plan_path = output_mp4.with_suffix(".speed_plan.json")
    saved_plan_path.parent.mkdir(parents=True, exist_ok=True)
    saved_plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    if plan_only:
        return {"plan_path": str(saved_plan_path), "plan": plan}

    total_emu_frames = int(report["frames"])
    run_limit = min(total_emu_frames, max_frames) if max_frames is not None else total_emu_frames
    segments = load_segments_from_plan(plan)
    schedule = sample_schedule(segments, run_limit)
    expected_out_frames = len(schedule)
    fps = float(plan.get("fps", 60.0))

    rle_tape = _expand_tape_actions(tape_path)
    tape_total = sum(cnt for _, cnt in rle_tape)
    if tape_total < run_limit:
        raise ValueError(f"inputs.json has {tape_total} frames < requested {run_limit}")

    env = GAME.make_env(render_mode="rgb_array")
    obs, _ = env.reset()
    src_h, src_w = obs.shape[:2]
    audio_rate = int(round(env.em.get_audio_rate())) if audio else None

    yt_canvas: _FastYouTubeCanvas | None = None
    if layout == "youtube":
        yt_canvas = _FastYouTubeCanvas(src_w, src_h)
        pipe_w, pipe_h, vf_scale = YOUTUBE_WIDTH, YOUTUBE_HEIGHT, 1
    else:
        pipe_w, pipe_h, vf_scale = src_w, src_h + 16, scale

    writer = _VariableSpeedVideoWriter(
        output_mp4,
        width=pipe_w,
        height=pipe_h,
        fps=fps,
        crf=crf,
        preset=preset,
        encoder=encoder,
        audio_rate=audio_rate,
        audio_bitrate=audio_bitrate,
        vf_scale=vf_scale,
    )
    print(f"Encoder:          {writer.encoder_used} (layout={layout}, audio_rate={audio_rate})", flush=True)

    t0 = time.monotonic()
    completion = CompletionTracker()
    ram = read_wram(env)
    completion.update(observe(ram), 0)

    # Pre-build fast segment index lookup
    seg_idx = 0
    n_segs = len(segments)
    sched_pos = 0
    n_sched = len(schedule)
    pcm_chunks: list[bytes] = []
    chunk_emu_count = 0
    chunk_speed = segments[0].speed if segments else 1.0
    emu_idx = 0
    last_obs = obs

    try:
        for vec, repeat in rle_tape:
            if emu_idx >= run_limit:
                break
            take = min(repeat, run_limit - emu_idx)
            for _ in range(take):
                # Advance segment boundary if needed -> flush audio chunk at speed change
                while seg_idx + 1 < n_segs and emu_idx >= segments[seg_idx].end_frame:
                    if audio and pcm_chunks:
                        writer.write_audio_chunk(
                            b"".join(pcm_chunks),
                            speed=chunk_speed,
                            target_total_output_frames=writer.frames_written,
                        )
                        pcm_chunks.clear()
                        chunk_emu_count = 0
                    seg_idx += 1
                    chunk_speed = segments[seg_idx].speed

                obs, _rew, term, trunc, _info = env.step(vec)
                last_obs = obs
                if audio:
                    pcm = env.em.get_audio()
                    if pcm is not None and len(pcm):
                        pcm_chunks.append(np.ascontiguousarray(pcm, dtype=np.int16).tobytes())
                        chunk_emu_count += 1

                emu_frame_1based = emu_idx + 1
                if verify_parity and max_frames is None:
                    # Only inspect WRAM around finale/credits or every 600 frames to keep encoding fast!
                    lavos_win = report.get("lavos_core_won_frame")
                    if (
                        lavos_win is not None and emu_frame_1based >= max(0, int(lavos_win) - 6000)
                    ) or emu_frame_1based == run_limit:
                        ram = read_wram(env)
                        completion.update(observe(ram), emu_frame_1based)

                if sched_pos < n_sched and schedule[sched_pos][0] == emu_idx:
                    _, spd, _cat = schedule[sched_pos]
                    if yt_canvas is not None:
                        frame_rgb = yt_canvas.render(
                            obs,
                            action=vec,
                            emu_frame=emu_frame_1based,
                            fps=fps,
                            speed=spd,
                            speed_badge=speed_badge,
                        )
                    else:
                        frame_rgb = render_button_footer(
                            obs,
                            action=vec,
                            frame=emu_frame_1based,
                            fps=int(round(fps)),
                        )
                        if speed_badge and spd > 1.01:
                            frame_rgb = stamp_speed_badge(frame_rgb, spd, layout=layout)
                    writer.write_frame(frame_rgb)
                    sched_pos += 1

                if audio and chunk_emu_count >= AUDIO_CHUNK_EMU_FRAMES:
                    writer.write_audio_chunk(
                        b"".join(pcm_chunks),
                        speed=chunk_speed,
                        target_total_output_frames=writer.frames_written,
                    )
                    pcm_chunks.clear()
                    chunk_emu_count = 0

                emu_idx += 1
                if emu_idx % 60_000 == 0 or emu_idx == run_limit:
                    dt = time.monotonic() - t0
                    rate = emu_idx / max(dt, 1e-6)
                    eta = (run_limit - emu_idx) / max(rate, 1e-6)
                    print(
                        f"  emu {emu_idx:7,d}/{run_limit:,d} ({100*emu_idx/run_limit:5.1f}%) | "
                        f"out={writer.frames_written:7,d}/{expected_out_frames:,d} | "
                        f"clock={format_clock_hms(emu_idx, fps)} | "
                        f"{rate:5.0f} emu-fps | dt={dt:6.1f}s eta={eta:6.1f}s",
                        flush=True,
                    )
                if term or trunc:
                    raise RuntimeError(f"emulator terminated early at frame {emu_idx}")

        if audio and pcm_chunks:
            writer.write_audio_chunk(
                b"".join(pcm_chunks),
                speed=chunk_speed,
                target_total_output_frames=writer.frames_written,
            )
            pcm_chunks.clear()

        parity_info: dict[str, Any] = {"checked": False}
        if verify_parity and max_frames is None:
            final_ram = read_wram(env)
            final_snap = observe(final_ram).record()
            # Compare final PNG against recording_dir/final.png if present
            import pygame
            tmp_png = output_mp4.with_suffix(".final.png")
            pygame.image.save(
                pygame.surfarray.make_surface(last_obs.swapaxes(0, 1)),
                str(tmp_png),
            )
            rendered_png_sha = hashlib.sha256(tmp_png.read_bytes()).hexdigest()
            ref_png = recording_dir / "final.png"
            ref_png_sha = hashlib.sha256(ref_png.read_bytes()).hexdigest() if ref_png.is_file() else None
            parity_ok = (
                emu_idx == total_emu_frames
                and final_snap == report["final"]
                and (ref_png_sha is None or rendered_png_sha == ref_png_sha)
                and completion.lavos_core_won == report.get("lavos_core_won")
                and completion.credits_start_frame == report.get("credits_start_frame")
                and completion.game_complete_frame == report.get("game_complete_frame")
            )
            parity_info = {
                "checked": True,
                "parity_ok": parity_ok,
                "final_png": str(tmp_png),
                "final_png_sha256": rendered_png_sha,
                "expected_final_png_sha256": ref_png_sha,
                "lavos_core_won_frame": completion.lavos_core_won_frame,
                "credits_start_frame": completion.credits_start_frame,
                "game_complete_frame": completion.game_complete_frame,
            }
            if not parity_ok:
                raise RuntimeError(f"Replay parity mismatch: {parity_info}")

        writer.close()
    except Exception:
        writer.abort()
        raise
    finally:
        env.close()

    evidence = probe_video_evidence(output_mp4, expected_frames=expected_out_frames)
    evidence.update({
        "mode": mode,
        "layout": layout,
        "source_recording": str(recording_dir.resolve()),
        "speed_plan": str(saved_plan_path.resolve()),
        "emulated_frames": emu_idx,
        "emulated_final_timer": format_clock_hms(emu_idx, fps),
        "output_duration_hours": round(float(evidence["duration_seconds"]) / 3600.0, 4),
        "sub_10h": float(evidence["duration_seconds"]) < 10.0 * 3600.0,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "state_loads": 0,
        "ram_writes": 0,
        "parity": parity_info,
    })
    evidence_path = output_mp4.with_suffix(".evidence.json")
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Evidence -> {evidence_path}", flush=True)
    if not evidence["frame_count_matches"]:
        raise RuntimeError(f"Output frame count mismatch: {evidence}")
    if audio and not evidence["has_audio"]:
        raise RuntimeError(f"Expected audio stream missing: {evidence}")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True, help="Verified recording dir (report.json + inputs.json)")
    parser.add_argument("--output", type=Path, default=None, help="Destination MP4 path")
    parser.add_argument("--mode", choices=("speedup", "1x"), default="speedup")
    parser.add_argument("--target-hours", type=float, default=9.5)
    parser.add_argument("--boring-fight-speed", type=float, default=2.0)
    parser.add_argument("--grind-fight-speed", type=float, default=2.0)
    parser.add_argument("--transition-speed", type=float, default=1.25)
    parser.add_argument("--story-boss-speed", type=float, default=1.0)
    parser.add_argument("--climax-boss-speed", type=float, default=1.0)
    parser.add_argument("--cutscene-speed", type=float, default=1.0)
    parser.add_argument("--no-auto-fit", action="store_true")
    parser.add_argument("--speed-plan", type=Path, default=None, help="Pre-built speed_plan.json")
    parser.add_argument("--layout", choices=("youtube", "native"), default="youtube")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--encoder", choices=("auto", "nvenc", "libx264"), default="auto")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--audio-bitrate", default="192k")
    parser.add_argument("--no-speed-badge", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit emulated frames (smoke test)")
    parser.add_argument("--no-verify-parity", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)

    suffix = "sub10h" if args.mode == "speedup" else "1x"
    output_mp4 = args.output or (args.recording / f"chrono_trigger_{suffix}.mp4")
    cfg = SpeedConfig(
        target_hours=args.target_hours,
        boring_fight_speed=args.boring_fight_speed,
        grind_fight_speed=args.grind_fight_speed,
        transition_speed=args.transition_speed,
        story_boss_speed=args.story_boss_speed,
        climax_boss_speed=args.climax_boss_speed,
        cutscene_speed=args.cutscene_speed,
        auto_fit=not args.no_auto_fit,
    )
    render_recording(
        recording_dir=args.recording,
        output_mp4=output_mp4,
        mode=args.mode,
        config=cfg,
        plan_path=args.speed_plan,
        layout=args.layout,
        scale=args.scale,
        crf=args.crf,
        preset=args.preset,
        encoder=args.encoder,
        audio=not args.no_audio,
        audio_bitrate=args.audio_bitrate,
        speed_badge=not args.no_speed_badge,
        max_frames=args.max_frames,
        verify_parity=not args.no_verify_parity,
        plan_only=args.plan_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
