"""Timed end-to-end performance benchmark on the full 82-second 1080p sample video."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.hardware import check_hf_model_cached
from studio.media_engine import probe_video, render_media_with_progress, separate_stems
from studio.models import RenderSettings
from studio.project_manager import create_project, delete_project, ensure_project_folders, load_settings
from studio.speaker_engine import diarize_and_match_speakers
from studio.subtitle_engine import write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import transcribe_audio, unload_whisper_model
from studio.translation_engine import translate_segments
from studio.voice_engine import synthesize_all_segments, synthesize_segment_voice, unload_voxcpm2_model

VID = ROOT / "Only In Mandarin - Fresh Off The Boat - ABC (1080p, h264).mp4"
if not VID.exists():
    VID = ROOT / "temp_work" / "tmp_a8887717a5_input.mp4"


def main() -> None:
    settings = load_settings()
    proj = create_project("Perf_Benchmark_82s", "auto", "km", "large-v3-turbo", "movie_dubbing")
    try:
        folders = ensure_project_folders(Path(proj.project_dir))
        meta = probe_video(str(VID))

        t0 = time.time()
        stems = separate_stems(str(VID), folders["audio"], 24000, use_demucs=False)
        t_stems = time.time() - t0

        t0 = time.time()
        segs, det_lang, dev = transcribe_audio(stems["original_16k"], "auto", "large-v3-turbo", settings)
        t_transcribe = time.time() - t0

        t0 = time.time()
        segs, spks = diarize_and_match_speakers(stems["vocals"], segs, folders["voices"], "km", "edge_tts")
        t_diarize = time.time() - t0

        t0 = time.time()
        segs, tr_sum = translate_segments(
            segs, spks, det_lang, "km", "movie_dubbing", {}, settings, respect_user_edits=False, use_tm=False
        )
        t_translate = time.time() - t0

        t0 = time.time()
        segs, v_sum = synthesize_all_segments(segs, spks, "km", folders["voices"], settings, {})
        t_edge_all = time.time() - t0

        t0 = time.time()
        mixed_wav = folders["audio"] / "bench_mix.wav"
        _, sync_st = build_synchronized_mix(segs, stems, proj.audio_mix, mixed_wav, 24000)
        t_sync = time.time() - t0

        subs = write_project_subtitles(folders["subtitles"], segs, proj.subtitles, meta.width, meta.height)
        t0 = time.time()
        out_mp4 = folders["exports"] / "bench_nvenc.mp4"
        render_media_with_progress(
            str(VID),
            str(mixed_wav),
            out_mp4,
            RenderSettings(profile="balanced", export_format="mp4", video_codec="auto"),
            meta,
            subtitle_ass_path=subs["ass"],
            burn_subtitles=True,
        )
        t_render = time.time() - t0

        total_fast = t_stems + t_transcribe + t_diarize + t_translate + t_edge_all + t_sync + t_render
        stretched = sync_st["stretched_segments"]
        print("\n=== 82-SECOND FULL 1080p VIDEO BENCHMARK ===")
        print(f"1. Single-pass 5-stem audio prep : {t_stems:.2f}s")
        print(f"2. Batched Whisper large-v3-turbo: {t_transcribe:.2f}s ({len(segs)} segs, lang={det_lang}, dev={dev})")
        print(f"3. Parallel Speaker Diarization  : {t_diarize:.2f}s ({len(spks)} speakers)")
        print(f"4. Batched GTX Translate (KM)    : {t_translate:.2f}s (sample: {segs[0].translated_text[:50]})")
        print(f"5. Parallel Edge-TTS ({len(segs)} segs)  : {t_edge_all:.2f}s")
        print(f"6. Parallel Sync + 5-track Mix   : {t_sync:.2f}s (stretched={stretched})")
        print(f"7. NVENC 1080p Render + ASS Burn : {t_render:.2f}s ({out_mp4.stat().st_size // 1024} KB)")
        print(f"TOTAL END-TO-END (Fast Mode)     : {total_fast:.2f}s")

        # Live VoxCPM2 voice-cloning benchmark on RTX 4050!
        vox_c = check_hf_model_cached("openbmb/VoxCPM2")
        print(f"\nVoxCPM2 cache status             : {vox_c}")
        if vox_c["cached"]:
            unload_whisper_model()
            t0 = time.time()
            spk_v = spks[0].model_copy(update={"voice_engine": "voxcpm2", "voxcpm_mode": "clone"})
            _, w_d1, w_eng1 = synthesize_segment_voice(segs[0], spk_v, "km", folders["voices"], settings, None)
            t_vox_cold = time.time() - t0
            t0 = time.time()
            _, w_d2, w_eng2 = synthesize_segment_voice(segs[1], spk_v, "km", folders["voices"], settings, None)
            t_vox_warm = time.time() - t0
            print(f"8. VoxCPM2 Clone (cold load+seg1): {t_vox_cold:.2f}s (audio={w_d1}s, {w_eng1})")
            print(f"9. VoxCPM2 Clone (warm seg2)     : {t_vox_warm:.2f}s (audio={w_d2}s, {w_eng2})")
            unload_voxcpm2_model()
    finally:
        delete_project(proj.id)


if __name__ == "__main__":
    main()
