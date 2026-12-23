"""Parallel multi-core renderer for verified Chrono Trigger full-game MP4s.

Splits an already-verified 0-load power-on run (``report.json`` + ``inputs.json`` +
its exact power-on milestone ``.state`` pins) into N balanced chunks, renders each
chunk in parallel across CPU cores (verifying start/end WRAM snapshot parity with
``report.json`` on every chunk and ``final.png`` SHA-256 on the final chunk),
losslessly stream-copy concatenates the H.264 video parts, encodes the continuous
sample-locked stereo PCM once to AAC (zero chunk-boundary clicks or A/V drift),
muxes the final MP4, and runs ``probe_video_evidence``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from retro_harness.env import read_state_bytes
from retro_harness.snes import buttons
from retro_harness.video import concat_videos, probe_video_evidence
from retro_harness.video_layout import YOUTUBE_HEIGHT, YOUTUBE_WIDTH
from snes.chrono_trigger.bot import GAME, ROM
from snes.chrono_trigger.ram import observe, read_wram
from snes.chrono_trigger.scripts.render_video import (
    AUDIO_CHUNK_EMU_FRAMES,
    _FastYouTubeCanvas,
)
from snes.chrono_trigger.scripts.video_speedup import (
    SpeedConfig,
    build_speed_plan,
    format_clock_hms,
    load_segments_from_plan,
    print_plan_summary,
    sample_schedule,
    stretch_pcm_s16le,
)


def _slice_rle_tape(tape_raw: list[dict[str, Any]], f0: int, f1: int) -> list[tuple[np.ndarray, int]]:
    """Extract RLE ``(button_vec, count)`` covering emulated frames ``[f0, f1)``."""
    out: list[tuple[np.ndarray, int]] = []
    pos = 0
    for entry in tape_raw:
        cnt = int(entry["frames"])
        e0, e1 = pos, pos + cnt
        pos = e1
        if e1 <= f0:
            continue
        if e0 >= f1:
            break
        ov = min(e1, f1) - max(e0, f0)
        if ov > 0:
            out.append((np.asarray(buttons(*entry.get("buttons", ())), dtype=np.int8), ov))
    return out


def _select_chunks(
    report: dict[str, Any],
    *,
    num_chunks: int,
    max_frames: int | None = None,
) -> list[dict[str, Any]]:
    """Select balanced chunk boundaries anchored on verified power-on pins."""
    total = min(int(report["frames"]), max_frames) if max_frames is not None else int(report["frames"])
    rows = report["rows"]
    row_by_end = {int(r["end_frame"]): r for r in rows}

    pins: list[tuple[int, str, dict[str, Any]]] = []
    for row in rows:
        ef = int(row["end_frame"])
        if ef <= 0 or ef >= total:
            continue
        rid = str(row["id"])
        pjson = GAME.states_dir / f"{rid}.provenance.json"
        sfile = GAME.states_dir / f"{rid}.state"
        if pjson.is_file() and sfile.is_file():
            prov = json.loads(pjson.read_text())
            if prov.get("start_state") is None and prov.get("state_loads") == 0 and prov.get("frames") == ef:
                pins.append((ef, rid, row["snapshot"]))
    pins.sort(key=lambda x: x[0])

    chosen: list[tuple[int, str | None, dict[str, Any] | None]] = [(0, None, None)]
    if num_chunks > 1 and pins:
        step = total / num_chunks
        min_gap = max(300, int(step * 0.25))
        for k in range(1, num_chunks):
            tgt = int(round(k * step))
            best = min(pins, key=lambda x: abs(x[0] - tgt))
            if best[0] >= chosen[-1][0] + min_gap and best[0] <= total - min_gap:
                chosen.append(best)

    chunks: list[dict[str, Any]] = []
    for i, (f0, pin, start_snap) in enumerate(chosen):
        f1 = chosen[i + 1][0] if i + 1 < len(chosen) else total
        end_snap = (
            chosen[i + 1][2]
            if i + 1 < len(chosen)
            else (report["final"] if f1 == int(report["frames"]) else row_by_end.get(f1, {}).get("snapshot"))
        )
        chunks.append({
            "index": i,
            "f0": f0,
            "f1": f1,
            "start_pin": pin,
            "start_snapshot": start_snap,
            "end_snapshot": end_snap,
            "is_final": f1 == int(report["frames"]),
        })
    return chunks


def _render_chunk_worker(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    idx = int(job["index"])
    f0 = int(job["f0"])
    f1 = int(job["f1"])
    start_pin: str | None = job["start_pin"]
    video_path = Path(job["video_path"])
    pcm_path = Path(job["pcm_path"])
    tape_path = Path(job["tape_path"])
    plan = job["plan"]
    fps = float(plan.get("fps", 60.0))
    crf = int(job["crf"])
    preset = str(job["preset"])
    threads = int(job["ffmpeg_threads"])
    speed_badge = bool(job["speed_badge"])
    audio = bool(job["audio"])
    chunk_sched: list[tuple[int, float, str]] = job["chunk_sched"]
    cum_out_before = int(job["cum_out_before"])

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg required")

    tape_raw = json.loads(tape_path.read_text())
    rle_slice = _slice_rle_tape(tape_raw, f0, f1)
    assert sum(c for _, c in rle_slice) == (f1 - f0), f"chunk {idx} slice length mismatch"

    segments = load_segments_from_plan(plan)
    seg_idx = 0
    while seg_idx + 1 < len(segments) and segments[seg_idx].end_frame <= f0:
        seg_idx += 1

    env = GAME.make_env(render_mode="rgb_array")
    obs, _ = env.reset()
    if start_pin is not None:
        env.em.set_state(read_state_bytes(GAME.state_path(start_pin)))
        env.data.update_ram()
        if job["start_snapshot"] is not None:
            got = json.loads(json.dumps(observe(read_wram(env)).record()))
            if got != job["start_snapshot"]:
                env.close()
                raise RuntimeError(f"chunk {idx} start pin {start_pin} snapshot mismatch!")

    src_h, src_w = obs.shape[:2]
    audio_rate = int(round(env.em.get_audio_rate()))
    yt_canvas = _FastYouTubeCanvas(src_w, src_h)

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
        f"{YOUTUBE_WIDTH}x{YOUTUBE_HEIGHT}",
        "-framerate",
        f"{fps:.6f}" if not fps.is_integer() else str(int(fps)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-threads",
        str(threads),
        "-g",
        str(int(round(fps * 2))),
        "-video_track_timescale",
        "60000",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    stderr_log = video_path.with_suffix(".ffmpeg.log")
    stderr_fh = stderr_log.open("wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_fh)
    assert proc.stdin is not None
    stdin = proc.stdin
    pcm_fh = pcm_path.open("wb") if audio else None

    base_samples = int(round(cum_out_before * audio_rate / fps))
    local_samples_written = 0
    local_frames_written = 0

    def flush_audio(chunks_pcm: list[bytes], spd: float) -> None:
        nonlocal local_samples_written
        if pcm_fh is None or not chunks_pcm:
            return
        desired_cum = int(round((cum_out_before + local_frames_written) * audio_rate / fps))
        need = max(0, (desired_cum - base_samples) - local_samples_written)
        if need > 0:
            stretched = stretch_pcm_s16le(
                b"".join(chunks_pcm),
                speed=spd,
                sample_rate=audio_rate,
                target_samples=need,
                channels=2,
            )
            pcm_fh.write(stretched)
            local_samples_written += need
        chunks_pcm.clear()

    t0 = time.monotonic()
    sched_pos = 0
    n_sched = len(chunk_sched)
    pcm_buf: list[bytes] = []
    chunk_emu_count = 0
    chunk_speed = segments[seg_idx].speed if segments else 1.0
    emu_idx = f0
    last_obs = obs

    try:
        for vec, repeat in rle_slice:
            for _ in range(repeat):
                while seg_idx + 1 < len(segments) and emu_idx >= segments[seg_idx].end_frame:
                    if audio and pcm_buf:
                        flush_audio(pcm_buf, chunk_speed)
                        chunk_emu_count = 0
                    seg_idx += 1
                    chunk_speed = segments[seg_idx].speed

                obs, _rew, term, trunc, _info = env.step(vec)
                last_obs = obs
                if audio:
                    pcm = env.em.get_audio()
                    if pcm is not None and len(pcm):
                        pcm_buf.append(np.ascontiguousarray(pcm, dtype=np.int16).tobytes())
                        chunk_emu_count += 1

                if sched_pos < n_sched and chunk_sched[sched_pos][0] == emu_idx:
                    _, spd, _cat = chunk_sched[sched_pos]
                    frame_rgb = yt_canvas.render(
                        obs,
                        action=vec,
                        emu_frame=emu_idx + 1,
                        fps=fps,
                        speed=spd,
                        speed_badge=speed_badge,
                    )
                    stdin.write(memoryview(frame_rgb))
                    local_frames_written += 1
                    sched_pos += 1

                if audio and chunk_emu_count >= AUDIO_CHUNK_EMU_FRAMES:
                    flush_audio(pcm_buf, chunk_speed)
                    chunk_emu_count = 0

                emu_idx += 1
                if term or trunc:
                    raise RuntimeError(f"chunk {idx} emulator ended early at frame {emu_idx}")

        if audio and pcm_buf:
            flush_audio(pcm_buf, chunk_speed)

        # Verify end-of-chunk snapshot parity!
        if job["end_snapshot"] is not None:
            got_end = json.loads(json.dumps(observe(read_wram(env)).record()))
            if got_end != job["end_snapshot"]:
                raise RuntimeError(f"chunk {idx} end snapshot mismatch at frame {f1}!")

        final_png_sha = None
        if job["is_final"]:
            import pygame
            tmp_png = video_path.with_suffix(".final.png")
            pygame.image.save(pygame.surfarray.make_surface(last_obs.swapaxes(0, 1)), str(tmp_png))
            final_png_sha = hashlib.sha256(tmp_png.read_bytes()).hexdigest()
            ref_png = Path(job["recording_dir"]) / "final.png"
            if ref_png.is_file():
                ref_sha = hashlib.sha256(ref_png.read_bytes()).hexdigest()
                if final_png_sha != ref_sha:
                    raise RuntimeError(f"final.png SHA mismatch: {final_png_sha} != {ref_sha}")
            tmp_png.unlink(missing_ok=True)

        stdin.close()
        rc = proc.wait()
        stderr_fh.close()
        if rc != 0:
            err = stderr_log.read_text().strip() if stderr_log.is_file() else ""
            raise RuntimeError(f"chunk {idx} ffmpeg exited {rc}: {err}")
        stderr_log.unlink(missing_ok=True)
    except Exception:
        try:
            stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=8)
        stderr_fh.close()
        raise
    finally:
        if pcm_fh is not None:
            pcm_fh.close()
        env.close()

    dt = time.monotonic() - t0
    return {
        "index": idx,
        "f0": f0,
        "f1": f1,
        "out_frames": local_frames_written,
        "expected_out_frames": n_sched,
        "audio_samples": local_samples_written,
        "audio_rate": audio_rate,
        "wall_seconds": round(dt, 2),
        "emu_fps": round((f1 - f0) / max(dt, 1e-6), 1),
        "final_png_sha256": final_png_sha,
    }


def render_parallel(
    *,
    recording_dir: Path,
    output_mp4: Path,
    mode: str = "speedup",
    config: SpeedConfig | None = None,
    workers: int = 16,
    crf: int = 19,
    preset: str = "veryfast",
    audio: bool = True,
    audio_bitrate: str = "192k",
    speed_badge: bool = True,
    max_frames: int | None = None,
) -> dict[str, Any]:
    if not ROM.is_file():
        raise FileNotFoundError(f"Missing ROM at {ROM}")
    report_path = recording_dir / "report.json"
    tape_path = recording_dir / "inputs.json"
    battles_path = recording_dir / "battles.json"
    report = json.loads(report_path.read_text())

    plan = build_speed_plan(
        report_path,
        battles_path=battles_path if battles_path.is_file() else None,
        config=config,
        mode=mode,
    )
    print_plan_summary(plan)
    saved_plan = output_mp4.with_suffix(".speed_plan.json")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    saved_plan.write_text(json.dumps(plan, indent=2) + "\n")

    total_emu = min(int(report["frames"]), max_frames) if max_frames is not None else int(report["frames"])
    segments = load_segments_from_plan(plan)
    global_sched = sample_schedule(segments, total_emu)
    expected_out_frames = len(global_sched)
    fps = float(plan.get("fps", 60.0))

    chunks = _select_chunks(report, num_chunks=workers, max_frames=max_frames)
    n_workers = min(workers, len(chunks))
    cpu_count = os.cpu_count() or 8
    ffmpeg_threads = max(1, cpu_count // n_workers)
    print(
        f"Parallel render: {len(chunks)} chunks across {n_workers} workers "
        f"(libx264 preset={preset} crf={crf} threads/worker={ffmpeg_threads})",
        flush=True,
    )

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(dir=output_mp4.parent, prefix=f".{output_mp4.stem}_parts_") as tmp:
        tmp_dir = Path(tmp)
        jobs: list[dict[str, Any]] = []
        sched_cursor = 0
        cum_out = 0
        for ch in chunks:
            f0, f1 = ch["f0"], ch["f1"]
            c_sched: list[tuple[int, float, str]] = []
            while sched_cursor < expected_out_frames and global_sched[sched_cursor][0] < f1:
                if global_sched[sched_cursor][0] >= f0:
                    c_sched.append(global_sched[sched_cursor])
                sched_cursor += 1
            jobs.append({
                **ch,
                "recording_dir": str(recording_dir.resolve()),
                "tape_path": str(tape_path.resolve()),
                "video_path": str(tmp_dir / f"part_{ch['index']:02d}.video.mp4"),
                "pcm_path": str(tmp_dir / f"part_{ch['index']:02d}.s16le"),
                "plan": plan,
                "crf": crf,
                "preset": preset,
                "ffmpeg_threads": ffmpeg_threads,
                "speed_badge": speed_badge,
                "audio": audio,
                "chunk_sched": c_sched,
                "cum_out_before": cum_out,
            })
            cum_out += len(c_sched)
        assert cum_out == expected_out_frames

        results: dict[int, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_render_chunk_worker, j): j["index"] for j in jobs}
            for fut in as_completed(futs):
                res = fut.result()
                results[res["index"]] = res
                print(
                    f"  chunk {res['index']:2d}/{len(chunks)-1:2d} done "
                    f"[{res['f0']:7,d}..{res['f1']:7,d}) "
                    f"out={res['out_frames']:7,d}f | {res['emu_fps']:5.1f} emu-fps | "
                    f"dt={res['wall_seconds']:6.1f}s (total elapsed {time.monotonic()-t0:6.1f}s)",
                    flush=True,
                )

        ordered = [results[i] for i in range(len(chunks))]
        video_parts = [tmp_dir / f"part_{i:02d}.video.mp4" for i in range(len(chunks))]
        pcm_parts = [tmp_dir / f"part_{i:02d}.s16le" for i in range(len(chunks))]
        audio_rate = ordered[0]["audio_rate"]

        print(f"Concatenating {len(video_parts)} video parts...", flush=True)
        master_video = tmp_dir / "master.video.mp4"
        if len(video_parts) == 1:
            shutil.move(str(video_parts[0]), str(master_video))
        else:
            concat_videos(video_parts, master_video, reencode=False)

        if audio:
            print("Concatenating continuous stereo PCM and muxing AAC...", flush=True)
            master_pcm = tmp_dir / "master.s16le"
            with master_pcm.open("wb") as out_fh:
                for p in pcm_parts:
                    with p.open("rb") as in_fh:
                        shutil.copyfileobj(in_fh, out_fh, length=8 * 1024 * 1024)
            ffmpeg = shutil.which("ffmpeg")
            assert ffmpeg is not None
            mux = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(master_video),
                    "-f",
                    "s16le",
                    "-ar",
                    str(audio_rate),
                    "-ac",
                    "2",
                    "-i",
                    str(master_pcm),
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    audio_bitrate,
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(output_mp4),
                ],
                capture_output=True,
                text=True,
            )
            if mux.returncode != 0:
                raise RuntimeError(f"ffmpeg mux failed: {mux.stderr.strip()}")
        else:
            shutil.move(str(master_video), str(output_mp4))

    print("Probing final MP4 evidence...", flush=True)
    evidence = probe_video_evidence(output_mp4, expected_frames=expected_out_frames)
    evidence.update({
        "mode": mode,
        "layout": "youtube",
        "source_recording": str(recording_dir.resolve()),
        "speed_plan": str(saved_plan.resolve()),
        "emulated_frames": total_emu,
        "emulated_final_timer": format_clock_hms(total_emu, fps),
        "output_duration_hours": round(float(evidence["duration_seconds"]) / 3600.0, 4),
        "sub_10h": float(evidence["duration_seconds"]) < 10.0 * 3600.0,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "workers": n_workers,
        "chunks": ordered,
        "final_png_sha256": ordered[-1]["final_png_sha256"],
        "source_state_loads": int(report.get("state_loads", 0)),
        "source_ram_writes": int(report.get("ram_writes", 0)),
    })
    ev_path = output_mp4.with_suffix(".evidence.json")
    ev_path.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"DONE -> {output_mp4} ({evidence['duration_seconds']:.1f}s / {evidence['output_duration_hours']:.2f}h)", flush=True)
    print(f"Evidence -> {ev_path}", flush=True)
    if not evidence["frame_count_matches"]:
        raise RuntimeError(f"Output frame count mismatch: {evidence}")
    if audio and not evidence["has_audio"]:
        raise RuntimeError(f"Audio missing: {evidence}")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("speedup", "1x"), default="speedup")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--crf", type=int, default=19)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument("--audio-bitrate", default="192k")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--no-speed-badge", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--target-hours", type=float, default=9.5)
    parser.add_argument("--boring-fight-speed", type=float, default=2.0)
    parser.add_argument("--grind-fight-speed", type=float, default=2.0)
    parser.add_argument("--transition-speed", type=float, default=1.25)
    args = parser.parse_args(argv)

    cfg = SpeedConfig(
        target_hours=args.target_hours,
        boring_fight_speed=args.boring_fight_speed,
        grind_fight_speed=args.grind_fight_speed,
        transition_speed=args.transition_speed,
    )
    render_parallel(
        recording_dir=args.recording,
        output_mp4=args.output,
        mode=args.mode,
        config=cfg,
        workers=args.workers,
        crf=args.crf,
        preset=args.preset,
        audio=not args.no_audio,
        audio_bitrate=args.audio_bitrate,
        speed_badge=not args.no_speed_badge,
        max_frames=args.max_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
