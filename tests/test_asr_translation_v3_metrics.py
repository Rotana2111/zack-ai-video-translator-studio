"""
Quantitative Benchmark & Automated Verification Suite (Scenarios A-H) for the
Advanced AI Transcription, Speaker Diarization & Gender/Context-Aware Translation Engine:
  A. Speaker Consistency (1 male speaker x 10 consecutive sentences with pauses & volume changes -> DER)
  B. Gender Consistency & Speaker-vs-Discussed-Person Khmer Pronoun Engine (6 critical cases -> Pronoun %)
  C. Multiple Characters (2 Male + 2 Female speakers in one scene -> DER & Gender Accuracy)
  D. Context-Aware Translation & Character Name/Pronoun Continuity Across Scenes
  E. Fast Speech Benchmark (+25% rate) Across Khmer (CER), English, German & Hindi (WER + Timestamp Error)
  F. Background Music Rejection (MIT AST + Silero VAD rejects pure music intro/outro)
  G. Smart Subtitle Segmentation (merges same-speaker mid-sentence fragments, strictly respects speaker boundaries)
  H. Long 30-Segment Context, Persistent Character Profile API & 9-Category Quality Audit API
"""

from __future__ import annotations

import asyncio
import itertools
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import edge_tts
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from studio.audio_event_engine import analyze_audio_event_timeline
from studio.khmer_localizer import check_khmer_pronoun_consistency, enforce_khmer_pronoun_consistency
from studio.models import CharacterProfile, Segment, SpeakerProfile
from studio.project_manager import delete_project, load_project, load_settings, save_project
from studio.server import app
from studio.speaker_engine import diarize_and_match_speakers
from studio.transcription_engine import smart_resegment_subtitles, transcribe_audio
from studio.translation_engine import (
    run_project_quality_audit,
    translate_segments,
    verify_and_repair_translations,
)


def _levenshtein(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[n]


def _norm_words(txt: str) -> list[str]:
    clean = re.sub(r"[^\w\u1780-\u17FF\u0900-\u097F\s]", " ", (txt or "").lower())
    return [w for w in clean.split() if w]


def _compute_wer(ref: str, hyp: str) -> float:
    r = _norm_words(ref)
    h = _norm_words(hyp)
    if not r:
        return 0.0
    return round((_levenshtein(r, h) / float(len(r))) * 100.0, 1)


def _compute_cer(ref: str, hyp: str) -> float:
    r = list(re.sub(r"[\s.,!?;:។៕\u200b-\u200d]+", "", (ref or "").lower()))
    h = list(re.sub(r"[\s.,!?;:។៕\u200b-\u200d]+", "", (hyp or "").lower()))
    if not r:
        return 0.0
    return round((_levenshtein(r, h) / float(len(r))) * 100.0, 1)


def _compute_der(true_labels: list[str], pred_labels: list[str]) -> float:
    """Optimal permutation-invariant Diarization Error Rate (%) across segments."""
    if not true_labels:
        return 0.0
    t_uniq = sorted(set(true_labels))
    p_uniq = sorted(set(pred_labels))
    # Map predicted labels to true labels via best assignment
    if len(p_uniq) <= 6 and len(t_uniq) <= 6:
        best_match = 0
        pad_t = t_uniq + [f"__extra_{i}" for i in range(max(0, len(p_uniq) - len(t_uniq)))]
        for perm in itertools.permutations(pad_t, len(p_uniq)):
            mp = dict(zip(p_uniq, perm))
            matches = sum(1 for t, p in zip(true_labels, pred_labels) if mp.get(p) == t)
            if matches > best_match:
                best_match = matches
        return round((1.0 - best_match / float(len(true_labels))) * 100.0, 1)
    # Greedy fallback
    matches = 0
    for t in t_uniq:
        counts: dict[str, int] = {}
        for tl, pl in zip(true_labels, pred_labels):
            if tl == t:
                counts[pl] = counts.get(pl, 0) + 1
        if counts:
            matches += max(counts.values())
    return round((1.0 - matches / float(len(true_labels))) * 100.0, 1)


def _synth_wav_16k(text: str, voice: str, out_wav: Path, rate: str = "+0%", gain: float = 1.0) -> tuple[np.ndarray, float]:
    mp3 = out_wav.with_suffix(".mp3")

    async def _go():
        await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3))

    asyncio.run(_go())
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-i", str(mp3), "-ar", "16000", "-ac", "1", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    mp3.unlink(missing_ok=True)
    y, sr = sf.read(str(out_wav), dtype="float32")
    if gain != 1.0:
        y = np.clip(y * gain, -0.98, 0.98).astype(np.float32)
        sf.write(str(out_wav), y, sr)
    return y, len(y) / float(sr)


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="zack_asr_tr_metrics_"))
    settings = load_settings()
    results: list[tuple[str, bool, str]] = []
    created_pids: list[str] = []

    def rec(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    try:
        # ------------------------------------------------------------------
        # SCENARIO A: Speaker Consistency (1 Male Speaker x 10 Sentences, varied volume & pauses)
        # ------------------------------------------------------------------
        try:
            ten_lines = [
                "Good morning everyone, today we start the new project.",
                "First, let us check the river water quality carefully.",
                "Yesterday evening the weather changed very quickly.",
                "We need to make sure every single boat is ready.",
                "Do not worry about the delay, everything is under control.",
                "Our team worked together for seven full months.",
                "Now the harvest season has finally arrived.",
                "Please call the warehouse manager before noon.",
                "I promise we will deliver every order on time.",
                "Thank you all for your hard work and support.",
            ]
            gains = [1.0, 0.70, 1.15, 0.65, 1.0, 0.80, 1.20, 0.72, 1.0, 0.85]
            pauses = [0.35, 0.90, 0.45, 1.20, 0.40, 0.80, 0.50, 1.00, 0.35, 0.40]
            chunks: list[np.ndarray] = []
            segs_a: list[Segment] = []
            cur_t = 0.25
            chunks.append(np.zeros(int(cur_t * 16000), dtype=np.float32))
            for idx, (txt, g, pause_s) in enumerate(zip(ten_lines, gains, pauses), start=1):
                y_i, d_i = _synth_wav_16k(txt, "en-US-GuyNeural", work / f"a_{idx}.wav", gain=g)
                segs_a.append(Segment(id=idx, start=round(cur_t, 2), end=round(cur_t + d_i, 2), original_text=txt))
                chunks.append(y_i)
                cur_t += d_i
                chunks.append(np.zeros(int(pause_s * 16000), dtype=np.float32))
                cur_t += pause_s

            wav_a = work / "scenario_a_10sent.wav"
            sf.write(str(wav_a), np.concatenate(chunks), 16000)
            vdir_a = work / "voices_a"
            vdir_a.mkdir(exist_ok=True)
            segs_a_out, spks_a = diarize_and_match_speakers(wav_a, segs_a, vdir_a, target_language="km", similarity_threshold=0.50, temporal_smoothing=True)
            pred_a = [s.speaker_id for s in segs_a_out]
            der_a = _compute_der(["M1"] * 10, pred_a)
            ok_a = len(spks_a) == 1 and der_a == 0.0 and spks_a[0].gender == "male"
            rec(
                "Scenario_A_SingleSpeaker_10Sentences_Consistency",
                ok_a,
                f"detected_speakers={len(spks_a)} (expected 1), DER={der_a}%, gender={spks_a[0].gender} ({int(spks_a[0].gender_confidence*100)}%)",
            )
        except Exception as exc:
            rec("Scenario_A_SingleSpeaker_10Sentences_Consistency", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO B: Gender Consistency & Speaker-vs-Discussed-Person Khmer Pronoun Engine
        # ------------------------------------------------------------------
        try:
            cases = [
                # (khmer_in, orig, spk_gender, pron_pref, prev_orig, expect_has, expect_not)
                ("នាងបានទៅទីនោះ។", "He went there yesterday.", "male", "male", "", "គាត់", "នាង"),
                ("នាងបានទៅក្រុមហ៊ុន។", "她昨天去公司了", "male", "male", "他今天很忙", "គាត់", "នាង"),
                ("នាងមកដល់មុនគេ។", "This person arrived first.", "uncertain", "auto", "", "គាត់", "នាង"),
                ("នាងបានទៅផ្សារជាមួយម៉ាក់។", "She went to the market with her mother.", "male", "male", "", "នាង", None),
                ("ចាស ខ្ញុំយល់ហើយ។", "Yes, I understand.", "male", "male", "", "បាទ", "ចាស"),
                ("បាទ ខ្ញុំយល់ហើយ។", "Yes, I understand.", "female", "female", "", "ចាស", "បាទ"),
            ]
            hits = 0
            for kh_in, orig, g, pref, prev_o, exp_has, exp_not in cases:
                fixed, _, _ = enforce_khmer_pronoun_consistency(kh_in, orig_text=orig, speaker_gender=g, pronoun_preference=pref, prev_orig_text=prev_o)
                ok_c = (exp_has in fixed) and (exp_not is None or exp_not not in fixed)
                if ok_c:
                    hits += 1
            pron_acc = round((hits / float(len(cases))) * 100.0, 1)
            rec(
                "Scenario_B_Gender_Pronoun_And_Referent_Consistency",
                hits == len(cases),
                f"passed={hits}/{len(cases)} ({pron_acc}%), preserves female referent when male speaks, defaults unknown->គាត់",
            )
        except Exception as exc:
            rec("Scenario_B_Gender_Pronoun_And_Referent_Consistency", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO C: Multiple Characters (2 Male + 2 Female Speakers in One Scene)
        # ------------------------------------------------------------------
        try:
            cast = [
                ("M1", "en-US-GuyNeural", "Hello team, welcome to the morning briefing."),
                ("F1", "en-US-JennyNeural", "Thanks! I have prepared the quarterly budget sheets."),
                ("M2", "en-GB-RyanNeural", "Brilliant, let me review the London shipping schedule."),
                ("F2", "en-GB-SoniaNeural", "I will confirm the final delivery dates this afternoon."),
                ("M1", "en-US-GuyNeural", "Great work everyone, let us check the next milestone."),
                ("F1", "en-US-JennyNeural", "All client contracts have already been approved today."),
                ("M2", "en-GB-RyanNeural", "Right then, I will send the updated invoice right away."),
                ("F2", "en-GB-SoniaNeural", "Perfect, please copy me on that email as well."),
            ]
            chunks_c: list[np.ndarray] = [np.zeros(int(0.25 * 16000), dtype=np.float32)]
            segs_c: list[Segment] = []
            true_c: list[str] = []
            cur_t = 0.25
            for idx, (lbl, voice, txt) in enumerate(cast, start=1):
                y_i, d_i = _synth_wav_16k(txt, voice, work / f"c_{idx}.wav")
                segs_c.append(Segment(id=idx, start=round(cur_t, 2), end=round(cur_t + d_i, 2), original_text=txt))
                true_c.append(lbl)
                chunks_c.append(y_i)
                cur_t += d_i
                chunks_c.append(np.zeros(int(0.45 * 16000), dtype=np.float32))
                cur_t += 0.45

            wav_c = work / "scenario_c_2m2f.wav"
            sf.write(str(wav_c), np.concatenate(chunks_c), 16000)
            vdir_c = work / "voices_c"
            vdir_c.mkdir(exist_ok=True)
            segs_c_out, spks_c = diarize_and_match_speakers(wav_c, segs_c, vdir_c, target_language="km", similarity_threshold=0.50, temporal_smoothing=True)
            pred_c = [s.speaker_id for s in segs_c_out]
            der_c = _compute_der(true_c, pred_c)
            n_m = sum(1 for s in spks_c if s.gender == "male")
            n_f = sum(1 for s in spks_c if s.gender == "female")
            ok_c = len(spks_c) == 4 and der_c <= 12.5 and n_m == 2 and n_f == 2
            rec(
                "Scenario_C_MultiCharacter_2Male_2Female",
                ok_c,
                f"speakers={len(spks_c)} (M={n_m}, F={n_f}), DER={der_c}%, assignments={[(s.speaker_id, s.gender) for s in spks_c]}",
            )
        except Exception as exc:
            rec("Scenario_C_MultiCharacter_2Male_2Female", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO D: Context-Aware Translation & Character Name/Pronoun Continuity Across Scenes
        # ------------------------------------------------------------------
        try:
            spks_d = [
                SpeakerProfile(speaker_id="SPEAKER_0001", display_name="Mr. Chen", gender="male", detected_gender="male", gender_confidence=0.96),
                SpeakerProfile(speaker_id="SPEAKER_0002", display_name="Sreymom", gender="female", detected_gender="female", gender_confidence=0.95),
            ]
            chars_d = [
                CharacterProfile(character_id="CHAR_01", display_name="Mr. Chen", primary_speaker_id="SPEAKER_0001", speaker_ids=["SPEAKER_0001"], gender="male", relationship="Boss", pronoun_preference="male"),
                CharacterProfile(character_id="CHAR_02", display_name="Sreymom", primary_speaker_id="SPEAKER_0002", speaker_ids=["SPEAKER_0002"], gender="female", relationship="Manager", pronoun_preference="female"),
            ]
            segs_d = [
                Segment(id=1, start=0.0, end=3.0, speaker_id="SPEAKER_0001", original_text="My name is Chen and I am the project director."),
                Segment(id=2, start=3.2, end=6.0, speaker_id="SPEAKER_0002", original_text="Yes, Mr. Chen, she already prepared the final report."),
                Segment(id=3, start=18.0, end=21.0, speaker_id="SPEAKER_0001", original_text="He told Chen that the shipment costs 1,000,000 dollars."),
                Segment(id=4, start=21.2, end=24.0, speaker_id="SPEAKER_0002", original_text="Yes, Sreymom will confirm with Chen tomorrow morning."),
            ]
            glossary_d = {"Chen": "ឆឹង", "Sreymom": "ស្រីមុំ"}
            segs_d, sum_d = translate_segments(
                segs_d, spks_d, "en", "km", "natural", glossary_d, settings, use_tm=False, characters=chars_d
            )
            vr_d = verify_and_repair_translations(segs_d, spks_d, "en", "km", "natural", glossary_d, settings)
            # Check consistent glossary name 'ឆឹង' across scenes 1..4 and '១ លាន' semantic number and no 'នាង' on male line #3
            chen_ok = all("ឆឹង" in segs_d[i].translated_text for i in (0, 1, 2, 3))
            srey_ok = "ស្រីមុំ" in segs_d[3].translated_text
            num_ok = "១ លាន" in segs_d[2].translated_text
            pron_ok = ("នាង" not in segs_d[2].translated_text) and ("នាង" in segs_d[1].translated_text or "គាត់" in segs_d[1].translated_text)
            ok_d = chen_ok and srey_ok and num_ok and pron_ok
            rec(
                "Scenario_D_ContextAware_Translation_Name_Pronoun_Continuity",
                ok_d,
                f"avg_qa={vr_d['avg_score_after']}, chen_4/4={chen_ok}, num_1M={num_ok}, male_pron_clean={'នាង' not in segs_d[2].translated_text}",
            )
        except Exception as exc:
            rec("Scenario_D_ContextAware_Translation_Name_Pronoun_Continuity", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO E: Fast Speech (+25% rate) Across KM (CER), EN, DE, HI (WER + Timestamp Error)
        # ------------------------------------------------------------------
        try:
            fast_cases = [
                ("en", "en-US-JennyNeural", "large-v3-turbo", "Good morning everyone, we must finish this video translation before five o'clock today."),
                ("de", "de-DE-KatjaNeural", "large-v3-turbo", "Guten Tag zusammen, wir müssen diese Übersetzung heute Nachmittag rechtzeitig fertigstellen."),
                ("hi", "hi-IN-SwaraNeural", "large-v3-turbo", "नमस्ते दोस्तों, आज हम इस वीडियो का अनुवाद बहुत तेजी से पूरा करेंगे।"),
                ("km", "km-KH-SreymomNeural", "whisper-khmer", "សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះយើងត្រូវបញ្ចប់ការបកប្រែវីដេអូនេះឱ្យបានលឿន។"),
            ]
            metrics_e: dict[str, dict[str, float]] = {}
            for lang, voice, mdl, ref_txt in fast_cases:
                y_f, dur_f = _synth_wav_16k(ref_txt, voice, work / f"fast_{lang}.wav", rate="+25%")
                pad_s = 0.50
                padded = np.concatenate([np.zeros(int(pad_s * 16000), dtype=np.float32), y_f, np.zeros(int(0.4 * 16000), dtype=np.float32)])
                p_wav = work / f"fast_{lang}_pad.wav"
                sf.write(str(p_wav), padded, 16000)
                segs_f, det_l, _ = transcribe_audio(p_wav, lang, mdl, settings, mode="balanced")
                hyp_txt = " ".join(s.original_text for s in segs_f).strip()
                wer = _compute_wer(ref_txt, hyp_txt)
                cer = _compute_cer(ref_txt, hyp_txt)
                ts_err_ms = round(abs((segs_f[0].start if segs_f else 0.0) - pad_s) * 1000.0, 0)
                metrics_e[lang] = {"wer": wer, "cer": cer, "ts_err_ms": ts_err_ms, "segs": len(segs_f)}

            ok_e = (
                metrics_e["en"]["wer"] <= 20.0
                and metrics_e["de"]["wer"] <= 25.0
                and metrics_e["hi"]["cer"] <= 30.0
                and metrics_e["km"]["cer"] <= 35.0
            )
            detail_e = " | ".join(
                f"{k.upper()}: WER={v['wer']}%, CER={v['cer']}%, ts_err={int(v['ts_err_ms'])}ms"
                for k, v in metrics_e.items()
            )
            rec("Scenario_E_FastSpeech_KM_EN_DE_HI_WER_CER_Timestamp", ok_e, detail_e)
        except Exception as exc:
            rec("Scenario_E_FastSpeech_KM_EN_DE_HI_WER_CER_Timestamp", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO F: Background Music Rejection (Music Intro + Speech + Music Outro)
        # ------------------------------------------------------------------
        try:
            sr = 16000
            t_m = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
            # Rich musical chord progression (C major arpeggio + bass)
            music = (
                0.18 * np.sin(2 * np.pi * 261.63 * t_m)
                + 0.14 * np.sin(2 * np.pi * 329.63 * t_m)
                + 0.12 * np.sin(2 * np.pi * 392.00 * t_m)
                + 0.10 * np.sin(2 * np.pi * 130.81 * t_m) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t_m))
            ).astype(np.float32)
            y_sp, d_sp = _synth_wav_16k("Welcome back to our documentary series on river farming.", "en-US-GuyNeural", work / "f_sp.wav")
            full_f = np.concatenate([music, y_sp, music[: int(2.5 * sr)]]).astype(np.float32)
            wav_f = work / "scenario_f_music_speech_music.wav"
            sf.write(str(wav_f), full_f, sr)
            evt = analyze_audio_event_timeline(wav_f)
            segs_f, _, _ = transcribe_audio(wav_f, "en", "large-v3-turbo", settings, mode="balanced")
            # Ensure NO hallucinated speech starts inside first 2.3s of pure music intro!
            intro_halluc = any(s.end < 2.5 for s in segs_f)
            has_real_speech = len(segs_f) >= 1 and any("river" in s.original_text.lower() or "documentary" in s.original_text.lower() or "welcome" in s.original_text.lower() for s in segs_f)
            ok_f = (not intro_halluc) and has_real_speech
            rec(
                "Scenario_F_BackgroundMusic_Rejection",
                ok_f,
                f"segs={len(segs_f)}, intro_hallucination={intro_halluc}, speech_captured={has_real_speech}, music_sec={evt.get('music_sec', 0)}s",
            )
        except Exception as exc:
            rec("Scenario_F_BackgroundMusic_Rejection", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO G: Smart Subtitle Segmentation (Merge Same-Speaker Fragments, Respect Speaker Change)
        # ------------------------------------------------------------------
        try:
            segs_g = [
                Segment(id=1, start=0.0, end=1.4, speaker_id="SPEAKER_0001", original_text="I told the manager"),
                Segment(id=2, start=1.6, end=3.1, speaker_id="SPEAKER_0001", original_text="to check the warehouse today."),
                Segment(id=3, start=3.6, end=5.4, speaker_id="SPEAKER_0001", original_text="Everything looks completely fine."),
                Segment(id=4, start=5.55, end=6.8, speaker_id="SPEAKER_0002", original_text="Wait a second"),
                Segment(id=5, start=7.0, end=8.5, speaker_id="SPEAKER_0002", original_text="did we verify the second truck?"),
            ]
            res_g = smart_resegment_subtitles(segs_g)
            # Expected: seg 1+2 merged (SPEAKER_0001), seg 3 kept separate (SPEAKER_0001), seg 4+5 merged (SPEAKER_0002) -> 3 clean boxes!
            ok_g = (
                len(res_g) == 3
                and res_g[0].speaker_id == "SPEAKER_0001" and "warehouse today" in res_g[0].original_text
                and res_g[1].speaker_id == "SPEAKER_0001" and "completely fine" in res_g[1].original_text
                and res_g[2].speaker_id == "SPEAKER_0002" and "Wait a second" in res_g[2].original_text and "second truck" in res_g[2].original_text
            )
            rec(
                "Scenario_G_SmartSubtitleSegmentation_SpeakerBoundary",
                ok_g,
                f"5 fragmented boxes -> {len(res_g)} coherent boxes, speakers={[s.speaker_id for s in res_g]}",
            )
        except Exception as exc:
            rec("Scenario_G_SmartSubtitleSegmentation_SpeakerBoundary", False, str(exc))

        # ------------------------------------------------------------------
        # SCENARIO H: Long 30-Segment Context, Persistent Character Profile API & 9-Category QC Audit API
        # ------------------------------------------------------------------
        try:
            client = TestClient(app)
            r_new = client.post("/api/projects", json={"name": "__V3_ASR_TR_Review_QA__"})
            assert r_new.status_code == 200
            pid = r_new.json()["id"]
            created_pids.append(pid)

            proj = load_project(pid)
            proj.target_language = "km"
            proj.speakers = [
                SpeakerProfile(speaker_id="SPEAKER_0001", display_name="Speaker 1", gender="male", detected_gender="male", gender_confidence=0.95),
                SpeakerProfile(speaker_id="SPEAKER_0002", display_name="Speaker 2", gender="female", detected_gender="female", gender_confidence=0.95),
            ]
            proj.characters = [
                CharacterProfile(character_id="CHAR_001", display_name="Speaker 1", primary_speaker_id="SPEAKER_0001", speaker_ids=["SPEAKER_0001"], gender="male"),
                CharacterProfile(character_id="CHAR_002", display_name="Speaker 2", primary_speaker_id="SPEAKER_0002", speaker_ids=["SPEAKER_0002"], gender="female"),
            ]
            # Build 30 segments spanning 120 seconds + inject 3 deliberate QC errors (pronoun mismatch, duplicate, bad timing)
            segs_h: list[Segment] = []
            for k in range(1, 31):
                sid = "SPEAKER_0001" if k % 2 == 1 else "SPEAKER_0002"
                s_t = (k - 1) * 4.0
                e_t = s_t + 3.2
                orig = f"He checked item number {k}." if sid == "SPEAKER_0001" else f"She confirmed order {k}."
                trans = f"គាត់បានពិនិត្យលេខ {k}។" if sid == "SPEAKER_0001" else f"នាងបានបញ្ជាក់លេខ {k}។"
                segs_h.append(Segment(id=k, start=s_t, end=e_t, speaker_id=sid, original_text=orig, translated_text=trans, confidence=0.92, status="translated"))

            # Inject 3 deliberate bugs to verify 9-Category QC Audit catches ALL of them!
            segs_h[4].translated_text = "នាងបានពិនិត្យលេខ 5។"  # Bug 1: female pronoun for male referent!
            segs_h[10].translated_text = segs_h[9].translated_text  # Bug 2: duplicate adjacent translation!
            segs_h[14].end = segs_h[14].start  # Bug 3: invalid timing end <= start!
            proj.segments = segs_h
            save_project(proj)

            # Update persistent CharacterProfile via new PUT /characters/{id} API
            r_ch = client.put(
                f"/api/projects/{pid}/characters/CHAR_001",
                json={"display_name": "Boss Sokha", "gender": "male", "relationship": "Protagonist", "pronoun_preference": "male", "notes": "Main male lead", "locked": True},
            )
            assert r_ch.status_code == 200 and r_ch.json()["character"]["pronoun_preference"] == "male"

            # Run 9-Category QC Audit API
            r_qa = client.get(f"/api/projects/{pid}/quality-audit")
            assert r_qa.status_code == 200
            qa_rep = r_qa.json()
            c_map = qa_rep["counts"]
            caught_all = (
                c_map["pronoun_inconsistency"] >= 1
                and c_map["duplicate_sentence"] >= 1
                and c_map["timing_error"] >= 1
            )

            # Now run Two-Pass Verify & Repair on seg #5 -> should automatically repair នាង -> គាត់!
            proj2 = load_project(pid)
            vr_h = verify_and_repair_translations(proj2.segments, proj2.speakers, "en", "km", "natural", {}, settings, segment_ids=[5])
            repaired_pron = "គាត់" in proj2.segments[4].translated_text and "នាង" not in proj2.segments[4].translated_text

            ok_h = caught_all and repaired_pron
            rec(
                "Scenario_H_Long30Seg_CharacterProfile_And_9Cat_QC_Audit",
                ok_h,
                f"caught=(pron:{c_map['pronoun_inconsistency']}, dup:{c_map['duplicate_sentence']}, time:{c_map['timing_error']}), pron_repaired={repaired_pron}, pron_pct_before={qa_rep['pronoun_consistency_pct']}%",
            )
        except Exception as exc:
            rec("Scenario_H_Long30Seg_CharacterProfile_And_9Cat_QC_Audit", False, str(exc))

    finally:
        for pid in created_pids:
            try:
                delete_project(pid)
            except Exception:
                pass
        shutil.rmtree(work, ignore_errors=True)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n=== ASR, DIARIZATION & TRANSLATION METRICS SUMMARY: {passed}/{total} PASSED ===", flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
