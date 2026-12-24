import argparse
import gc
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import unicodedata
import urllib.error
import urllib.request
from tkinter import filedialog

import pysubs2
import torch
from faster_whisper import BatchedInferencePipeline, WhisperModel

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LLAMA_SERVER = os.path.join(SCRIPT_DIR, "llama_cpp", "llama-server.exe")
DEFAULT_LLM_MODEL = os.path.join(
    SCRIPT_DIR, "models", "mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf"
)

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_NLLB_MODEL = "facebook/nllb-200-distilled-1.3B"
DEFAULT_BN_FONT = "Nirmala UI" if sys.platform == "win32" else "Noto Sans Bengali"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}

HALLUCINATION_EXACT = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "高評価お願いします",
    "字幕",
    "字幕作成",
}

HALLUCINATION_PATTERNS = [
    re.compile(r"^(字幕|翻訳|提供|制作)[:：]"),
    re.compile(r"ご視聴ありがとう"),
    re.compile(r"チャンネル登録"),
    re.compile(r"^[♪♫🎵🎶\s.,。、!?！？・…\-—]+$"),
]

LLM_SYSTEM_PROMPT = """You are an expert, uncensored anime and Japanese video subtitle localizer.
You translate Japanese dialogue into TWO separate, natural subtitle tracks:
1. "en": Natural, casual, spoken English subtitles.
   - Idiomatic, concise, punchy — never stiff or word-for-word literal.
   - Match the speaker's emotion, humor, slang, hesitation, anger, or intimacy.
   - Translate profanity, violence, romance, and mature/adult lines faithfully without censoring, softening, or refusing.
2. "bn": Natural everyday spoken cholito Bangla (চলিত বাংলা).
   - Write how real Bangladeshi/Bengali people actually talk in everyday life — NEVER stiff textbook, robotic, or sadhu Bangla (avoid words like "কেবলমাত্র", "ক্ষমা করুন" for friends, "ঘুম করেছি", "গুরু" for teacher).
   - Match pronouns accurately to Japanese tone and relationship:
     * Very close friends / rough / angry / shouting (おい, お前, 来いよ, てめえ) -> তুই (tui) or তুমি (tumi)
     * Casual / friends / apologies (ごめん, だって, だよ) -> তুমি (tumi) or তুই (tui)
     * Teachers / bosses / strangers / formal Japanese (です/ます, 本日は, ありがとうございます) -> আপনি (apni)
   - Keep slang, jokes, anger, and mature dialogue natural and faithful without censoring.
   - Write "bn" in PURE Bengali script ONLY (never mix English, Cyrillic, Devanagari, or Japanese words/characters into "bn").

Style examples:
Input: [{"id": 0, "ja": "ふざけんなよ！早くしろ！"}, {"id": 1, "ja": "悪い悪い、すぐ行くから。"}, {"id": 2, "ja": "部長、明日の会議の資料です。"}]
Output: {"items": [{"id": 0, "en": "Don't mess with me! Hurry up!", "bn": "ফাজলামি করিস না! তাড়াতাড়ি কর!"}, {"id": 1, "en": "My bad, my bad, I'll be right there.", "bn": "সরি সরি, এক্ষুনি যাচ্ছি।"}, {"id": 2, "en": "Sir, here are the files for tomorrow's meeting.", "bn": "স্যার, কালকের মিটিংয়ের কাগজপত্রগুলো নিয়ে এসেছি।"}]}

Output rules:
- Return ONLY a valid JSON object of the form:
  {"items": [{"id": <int>, "en": "<string>", "bn": "<string>"}, ...]}
- Include EVERY requested "id" exactly once in order.
- Do NOT add explanations, commentary, markdown fences, or extra keys."""


LLM_SYSTEM_PROMPT_EN = """You are an expert, uncensored anime and Japanese video subtitle localizer.
Translate Japanese dialogue into natural, casual, spoken English subtitles ("en").
- Idiomatic, concise, punchy — never stiff or word-for-word literal.
- Match the speaker's emotion, humor, slang, hesitation, anger, or intimacy.
- Translate profanity, violence, romance, and mature/adult lines faithfully without censoring, softening, or refusing.

Style examples:
Input: [{"id": 0, "ja": "ふざけんなよ！早くしろ！"}, {"id": 1, "ja": "悪い悪い、すぐ行くから。"}, {"id": 2, "ja": "部長、明日の会議の資料です。"}]
Output: {"items": [{"id": 0, "en": "Don't mess with me! Hurry up!"}, {"id": 1, "en": "My bad, my bad, I'll be right there."}, {"id": 2, "en": "Sir, here are the files for tomorrow's meeting."}]}

Output rules:
- Return ONLY a valid JSON object of the form:
  {"items": [{"id": <int>, "en": "<string>"}, ...]}
- Include EVERY requested "id" exactly once in order.
- Do NOT add explanations, commentary, markdown fences, or extra keys."""

LLM_SYSTEM_PROMPT_BN = """You are an expert, uncensored anime and Japanese video subtitle localizer.
Translate Japanese dialogue into natural everyday spoken cholito Bangla (চলিত বাংলা) subtitles ("bn").
- Write how real Bangladeshi/Bengali people actually talk in everyday life — NEVER stiff textbook, robotic, or sadhu Bangla (avoid words like "কেবলমাত্র", "ক্ষমা করুন" for friends, "ঘুম করেছি", "গুরু" for teacher).
- Match pronouns accurately to Japanese tone and relationship:
  * Very close friends / rough / angry / shouting (おい, お前, 来いよ, てめえ) -> তুই (tui) or তুমি (tumi)
  * Casual / friends / apologies (ごめん, だって, だよ) -> তুমি (tumi) or তুই (tui)
  * Teachers / bosses / strangers / formal Japanese (です/ます, 本日は, ありがとうございます) -> আপনি (apni)
- Keep slang, jokes, anger, and mature dialogue natural and faithful without censoring.
- Write "bn" in PURE Bengali script ONLY (never mix English, Cyrillic, Devanagari, or Japanese words/characters into "bn").

Style examples:
Input: [{"id": 0, "ja": "ふざけんなよ！早くしろ！"}, {"id": 1, "ja": "悪い悪い、すぐ行くから。"}, {"id": 2, "ja": "部長、明日の会議の資料です。"}]
Output: {"items": [{"id": 0, "bn": "ফাজলামি করিস না! তাড়াতাড়ি কর!"}, {"id": 1, "bn": "সরি সরি, এক্ষুনি যাচ্ছি।"}, {"id": 2, "bn": "স্যার, কালকের মিটিংয়ের কাগজপত্রগুলো নিয়ে এসেছি।"}]}

Output rules:
- Return ONLY a valid JSON object of the form:
  {"items": [{"id": <int>, "bn": "<string>"}, ...]}
- Include EVERY requested "id" exactly once in order.
- Do NOT add explanations, commentary, markdown fences, or extra keys."""


def normalize_lang_mode(value: str) -> str:
    v = value.strip().lower()
    if v in {"1", "en", "eng", "english"}:
        return "en"
    if v in {"2", "bn", "bangla", "bengali"}:
        return "bn"
    if v in {"3", "both", "all"}:
        return "both"
    raise ValueError(f"Invalid language choice: {value!r} (use 1/en, 2/bn, or 3/both)")


def pick_language_terminal() -> str:
    """Interactive terminal prompt for choosing English, Bangla, or both."""
    while True:
        print("\nSelect subtitle language:")
        print("  [1] English only")
        print("  [2] Bangla only")
        print("  [3] Both (English + Bangla) [default]")
        choice = input("> ").strip()
        if not choice:
            return "both"
        try:
            return normalize_lang_mode(choice)
        except ValueError:
            print("Please enter 1 (English), 2 (Bangla), or 3 (Both).")


def _get_llm_system_prompt(lang_mode: str) -> str:
    if lang_mode == "en":
        return LLM_SYSTEM_PROMPT_EN
    if lang_mode == "bn":
        return LLM_SYSTEM_PROMPT_BN
    return LLM_SYSTEM_PROMPT


def pick_video_gui() -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select Japanese Video",
        filetypes=[
            ("Video files", "*.mp4 *.mkv *.webm *.avi *.mov"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not path:
        raise SystemExit("No video selected.")
    return path


def _list_videos(folder: str) -> list[str]:
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return []
    videos = []
    for name in entries:
        full = os.path.join(folder, name)
        if os.path.isfile(full) and os.path.splitext(name)[1].lower() in VIDEO_EXTENSIONS:
            videos.append(full)
    return videos


def pick_video_terminal(start_dir: str | None = None) -> str:
    """Interactive terminal selector: pick by number, paste path, browse folder, or 'g' for GUI."""
    current_dir = os.path.abspath(start_dir or os.getcwd())

    while True:
        videos = _list_videos(current_dir)
        print(f"\nVideos in: {current_dir}")
        if videos:
            for idx, full in enumerate(videos, start=1):
                size_mb = os.path.getsize(full) / (1024 * 1024)
                print(f"  [{idx}] {os.path.basename(full)} ({size_mb:.1f} MB)")
        else:
            print("  (No video files found in this folder)")

        print("\nEnter number, paste a video/folder path, 'g' for GUI picker, or 'q' to quit:")
        choice = input("> ").strip().strip('"').strip("'")

        if not choice:
            continue
        if choice.lower() == "q":
            raise SystemExit("Cancelled.")
        if choice.lower() == "g":
            return pick_video_gui()
        if choice.isdigit():
            num = int(choice)
            if 1 <= num <= len(videos):
                return videos[num - 1]
            print(f"Please enter a number between 1 and {len(videos)}.")
            continue

        expanded = os.path.abspath(os.path.expanduser(choice))
        if os.path.isfile(expanded):
            return expanded
        if os.path.isdir(expanded):
            current_dir = expanded
            continue

        print(f"Not found: {choice}")


def extract_audio_synced(video_path: str, wav_path: str) -> None:
    """Extract 16kHz mono PCM aligned to video start PTS, boosting quiet/whispered voices."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-af",
        "aresample=async=1:first_pts=0,highpass=f=80,lowpass=f=7600,dynaudnorm=f=150:g=15:p=0.9:m=10.0",
        "-c:a",
        "pcm_s16le",
        wav_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _is_hallucination(text: str, prev_texts: list[str] | None = None) -> bool:
    t = text.strip()
    if not t:
        return True
    if t in HALLUCINATION_EXACT:
        return True
    if any(pat.search(t) for pat in HALLUCINATION_PATTERNS):
        return True
    # Only drop as loop if the exact same short phrase repeats 3+ times in a row
    if prev_texts and len(prev_texts) >= 2 and len(t) <= 10:
        if prev_texts[-1] == t and prev_texts[-2] == t:
            return True
    return False


def transcribe_ja_synced(
    wav_path: str,
    model_id: str = DEFAULT_WHISPER_MODEL,
    batch_size: int = 16,
    use_batched: bool = False,
) -> list[dict]:
    """
    Accurate Japanese transcription tuned to catch quiet/low-volume and overlapping voices.
    Defaults to vad_filter=False so Silero VAD never silently drops whispers or BGM-covered speech.
    Pass --fast-vad to enable batched inference with ultra-sensitive VAD.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    mode_label = "batched+sensitive-VAD" if (use_batched and device == "cuda") else "full-recall (no VAD)"
    print(f"[1/3] Loading Whisper '{model_id}' on {device} ({compute_type}, {mode_label})...")
    model = WhisperModel(model_id, device=device, compute_type=compute_type)

    vad_params = {
        "threshold": 0.15,
        "min_speech_duration_ms": 80,
        "min_silence_duration_ms": 250,
        "speech_pad_ms": 400,
    }

    t0 = time.perf_counter()
    if use_batched and device == "cuda":
        pipeline = BatchedInferencePipeline(model=model)
        segments, info = pipeline.transcribe(
            wav_path,
            language="ja",
            batch_size=batch_size,
            beam_size=5,
            vad_filter=True,
            vad_parameters=vad_params,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.85,
            log_prob_threshold=-1.6,
            compression_ratio_threshold=2.6,
        )
    else:
        segments, info = model.transcribe(
            wav_path,
            language="ja",
            beam_size=5,
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.85,
            log_prob_threshold=-1.6,
            compression_ratio_threshold=2.6,
        )

    results: list[dict] = []
    recent_texts: list[str] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if _is_hallucination(text, recent_texts):
            continue
        start = max(0.0, float(seg.start))
        end = max(start + 0.4, float(seg.end))
        if seg.words:
            w_start = seg.words[0].start
            w_end = seg.words[-1].end
            if w_start is not None and w_end is not None and w_end > w_start:
                start = max(0.0, float(w_start) - 0.05)
                end = max(start + 0.4, float(w_end) + 0.12)
        results.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "ja": text,
        })
        recent_texts.append(text)
        if len(recent_texts) > 3:
            recent_texts.pop(0)

    elapsed = time.perf_counter() - t0
    print(f"      Transcribed {len(results)} lines in {elapsed:.1f}s (audio {info.duration:.1f}s)")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return _refine_timings(results, min_gap=0.04, min_dur=0.8, max_dur=7.0)


def _refine_timings(
    items: list[dict],
    min_gap: float = 0.04,
    min_dur: float = 0.8,
    max_dur: float = 7.0,
) -> list[dict]:
    """Sort segments, prevent overlaps, and clamp durations for comfortable reading."""
    ordered = sorted(items, key=lambda x: (x["start"], x["end"]))
    fixed: list[dict] = []

    for idx, item in enumerate(ordered):
        s = max(0.0, float(item["start"]))
        e = max(s + 0.35, float(item["end"]))

        if e - s > max_dur:
            e = s + max_dur

        if fixed and s < fixed[-1]["end"] + min_gap:
            prev = fixed[-1]
            if prev["end"] - prev["start"] > 1.1:
                prev["end"] = round(max(prev["start"] + 0.6, s - min_gap), 3)
            if s < prev["end"] + min_gap:
                s = prev["end"] + min_gap
                e = max(s + 0.35, e)

        if e - s < min_dur:
            next_start = ordered[idx + 1]["start"] if idx + 1 < len(ordered) else e + min_dur
            target_end = min(s + min_dur, next_start - min_gap)
            if target_end > e:
                e = target_end

        fixed.append({**item, "start": round(s, 3), "end": round(e, 3)})

    return fixed


def _clean_text(text: str, lang: str) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if lang == "bn":
        t = unicodedata.normalize("NFC", t)
        # Keep Bengali script, ASCII digits/punctuation, and Bengali danda; drop stray foreign chars
        t = re.sub(r"[^\u0980-\u09FF\u0964\u0965\s0-9.,!?\"'’‘\-—…:;()]", "", t)
        t = re.sub(r"\s+", " ", t).strip()
    return t


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 120.0) -> None:
    deadline = time.time() + timeout_sec
    health_url = f"{base_url}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}.")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for llama-server after {timeout_sec:.0f}s.")


def _extract_json_object(raw: str) -> dict | None:
    """Robustly parse JSON returned by an LLM (strips <think> blocks and markdown fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def _call_llama_chat(
    base_url: str,
    user_prompt: str,
    system_prompt: str = LLM_SYSTEM_PROMPT,
    temperature: float = 0.25,
    max_tokens: int = 3072,
    timeout_sec: float = 180.0,
) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _build_llm_prompt(
    context_items: list[dict],
    target_items: list[tuple[int, str]],
    lang_mode: str = "both",
) -> str:
    parts: list[str] = []
    if context_items:
        parts.append("Previous context (for tone, pronouns, gender & tui/tumi/apni consistency — DO NOT re-translate):")
        for c in context_items:
            if lang_mode == "en":
                parts.append(f'  JA: {c["ja"]} | EN: {c.get("en", "")}')
            elif lang_mode == "bn":
                parts.append(f'  JA: {c["ja"]} | BN: {c.get("bn", "")}')
            else:
                parts.append(f'  JA: {c["ja"]} | EN: {c.get("en", "")} | BN: {c.get("bn", "")}')
        parts.append("")
    payload = [{"id": idx, "ja": ja} for idx, ja in target_items]
    if lang_mode == "en":
        parts.append("Translate these Japanese lines into natural English (en):")
    elif lang_mode == "bn":
        parts.append("Translate these Japanese lines into everyday cholito Bangla (bn):")
    else:
        parts.append("Translate these Japanese lines into natural English (en) and everyday cholito Bangla (bn):")
    parts.append(json.dumps(payload, ensure_ascii=False))
    return "\n".join(parts)


def _translate_chunk_with_retry(
    base_url: str,
    context_items: list[dict],
    target_items: list[tuple[int, str]],
    lang_mode: str = "both",
) -> dict[int, tuple[str, str]]:
    """Translate a batch of (id, ja) lines, retrying any missing IDs in smaller batches."""
    results: dict[int, tuple[str, str]] = {}
    system_prompt = _get_llm_system_prompt(lang_mode)
    prompt = _build_llm_prompt(context_items, target_items, lang_mode=lang_mode)

    try:
        raw = _call_llama_chat(base_url, prompt, system_prompt=system_prompt)
        parsed = _extract_json_object(raw)
        if parsed and isinstance(parsed.get("items"), list):
            for entry in parsed["items"]:
                if not isinstance(entry, dict) or "id" not in entry:
                    continue
                try:
                    eid = int(entry["id"])
                except (TypeError, ValueError):
                    continue
                en = _clean_text(str(entry.get("en", "")), "en") if lang_mode in {"en", "both"} else ""
                bn = _clean_text(str(entry.get("bn", "")), "bn") if lang_mode in {"bn", "both"} else ""
                if (lang_mode == "en" and en) or (lang_mode == "bn" and bn) or (lang_mode == "both" and (en or bn)):
                    results[eid] = (en, bn)
    except Exception as exc:
        print(f"      [warn] Batch error ({exc}); retrying missing lines...")

    missing = [(idx, ja) for idx, ja in target_items if idx not in results]
    if not missing:
        return results

    if len(target_items) == 1:
        # Final fallback for a single stubborn line
        idx, ja = target_items[0]
        try:
            raw = _call_llama_chat(
                base_url,
                _build_llm_prompt(context_items[-3:], [(idx, ja)], lang_mode=lang_mode),
                system_prompt=system_prompt,
                temperature=0.2,
                max_tokens=512,
            )
            parsed = _extract_json_object(raw)
            if parsed and isinstance(parsed.get("items"), list) and parsed["items"]:
                entry = parsed["items"][0]
                en = _clean_text(str(entry.get("en", "")), "en") if lang_mode in {"en", "both"} else ""
                bn = _clean_text(str(entry.get("bn", "")), "bn") if lang_mode in {"bn", "both"} else ""
                results[idx] = (en, bn)
        except Exception as exc:
            print(f"      [warn] Failed line {idx}: {exc}")
            results[idx] = (
                ja if lang_mode in {"en", "both"} else "",
                ja if lang_mode in {"bn", "both"} else "",
            )
        return results

    # Split missing lines into smaller sub-batches (halves, down to 1)
    mid = max(1, len(missing) // 2)
    for sub in (missing[:mid], missing[mid:]):
        if sub:
            results.update(
                _translate_chunk_with_retry(base_url, context_items, sub, lang_mode=lang_mode)
            )
    return results


def _save_json_with_fallback(data: list[dict], target_path: str) -> str:
    """Save JSON atomically; on PermissionError, log exact path and fall back to .\\output\\."""
    candidates = [target_path]
    fallback_dir = os.path.join(SCRIPT_DIR, "output")
    candidates.append(os.path.join(fallback_dir, os.path.basename(target_path)))

    last_err: Exception | None = None
    for idx, path in enumerate(candidates):
        folder = os.path.dirname(os.path.abspath(path))
        fname = os.path.basename(path)
        try:
            if idx > 0:
                os.makedirs(folder, exist_ok=True)
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
            if idx > 0:
                print(f"      Saved checkpoint to fallback path: {path}")
            return path
        except PermissionError as exc:
            last_err = exc
            print(
                f"      [error] PermissionError saving '{fname}' in folder '{folder}' "
                f"(locked, read-only, or protected)."
            )
    raise last_err  # type: ignore[misc]


def _load_translation_checkpoint(checkpoint_paths: list[str], segments: list[dict]) -> list[dict]:
    """Load saved LLM translation progress if it matches the current Japanese transcript."""
    for path in checkpoint_paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                saved = json.load(f)
        except Exception as exc:
            print(f"      [warn] Could not read checkpoint '{path}': {exc}")
            continue
        if not isinstance(saved, list) or len(saved) > len(segments):
            continue
        # Validate alignment against current Japanese lines
        if all(
            isinstance(saved[i], dict) and saved[i].get("ja") == segments[i].get("ja")
            for i in range(len(saved))
        ):
            print(f"[2/3] Resuming translation from checkpoint: {path} ({len(saved)}/{len(segments)} lines done)")
            return saved
        print(f"      [warn] Checkpoint '{path}' does not match current .ja.json; ignoring.")
    return []


def translate_segments_llm(
    segments: list[dict],
    server_path: str = DEFAULT_LLAMA_SERVER,
    model_path: str = DEFAULT_LLM_MODEL,
    chunk_size: int = 24,
    context_lines: int = 6,
    ctx_size: int = 8192,
    n_gpu_layers: int = 99,
    checkpoint_path: str | None = None,
    resume: bool = True,
    lang_mode: str = "both",
) -> list[dict]:
    """Start local llama-server.exe with CUDA, translate JA -> EN & BN with context, then stop server."""
    if not segments:
        return []

    translated: list[dict] = []
    if checkpoint_path and resume:
        fallback_cp = os.path.join(SCRIPT_DIR, "output", os.path.basename(checkpoint_path))
        translated = _load_translation_checkpoint([checkpoint_path, fallback_cp], segments)

    total = len(segments)
    if len(translated) >= total:
        print(f"[2/3] All {total} lines already translated in checkpoint; skipping LLM.")
        return translated[:total]

    if not os.path.isfile(server_path):
        raise FileNotFoundError(f"llama-server not found at: {server_path}")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"GGUF model not found at: {model_path}")

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        server_path,
        "-m",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(n_gpu_layers),
        "-c",
        str(ctx_size),
        "--log-disable",
    ]

    print(f"[2/3] Starting llama.cpp server ({os.path.basename(model_path)}) on GPU...")
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )

    try:
        _wait_for_server(base_url, proc)
        print(f"      Model loaded in {time.perf_counter() - t_start:.1f}s")

        t_tr = time.perf_counter()
        active_cp = checkpoint_path
        for start in range(len(translated), total, chunk_size):
            end = min(total, start + chunk_size)
            target = [(i, segments[i]["ja"]) for i in range(start, end)]
            ctx = translated[-context_lines:] if context_lines > 0 else []

            print(f"      Translating lines {start + 1}-{end} / {total} ({lang_mode})...")
            chunk_map = _translate_chunk_with_retry(base_url, ctx, target, lang_mode=lang_mode)

            for i in range(start, end):
                en, bn = chunk_map.get(i, ("", ""))
                translated.append({**segments[i], "en": en, "bn": bn})

            if active_cp:
                active_cp = _save_json_with_fallback(translated, active_cp)

        print(f"      Translation done in {time.perf_counter() - t_tr:.1f}s")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    return translated


def translate_nllb_batch(
    texts: list[str],
    tokenizer,
    model,
    device: str,
    src_lang: str,
    tgt_lang: str,
    batch_size: int = 16,
    num_beams: int = 4,
) -> list[str]:
    """Length-sorted batched NLLB translation with beam search."""
    if not texts:
        return []

    tokenizer.src_lang = src_lang
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    indexed = sorted(enumerate(texts), key=lambda pair: len(pair[1]))
    sorted_outputs: list[tuple[int, str]] = []

    for i in range(0, len(indexed), batch_size):
        chunk = indexed[i : i + batch_size]
        chunk_indices = [idx for idx, _ in chunk]
        chunk_texts = [txt for _, txt in chunk]

        encoded = tokenizer(
            chunk_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=tgt_id,
                max_new_tokens=192,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
                early_stopping=True if num_beams > 1 else False,
            )

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for idx, line in zip(chunk_indices, decoded):
            sorted_outputs.append((idx, line.strip()))

    sorted_outputs.sort(key=lambda pair: pair[0])
    return [line for _, line in sorted_outputs]


def translate_segments_nllb(
    segments: list[dict],
    model_id: str = DEFAULT_NLLB_MODEL,
    bn_mode: str = "pivot",
    batch_size: int = 16,
    num_beams: int = 4,
) -> list[dict]:
    """Optional NLLB fallback backend."""
    if not segments:
        return []

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"[2/3] Loading NLLB '{model_id}' on {device} ({dtype}, beams={num_beams})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        dtype=dtype,
        use_safetensors=True,
    ).to(device)
    model.eval()

    ja_lines = [seg["ja"] for seg in segments]
    t0 = time.perf_counter()
    print(f"      Translating {len(ja_lines)} lines: JA -> EN...")
    en_lines = [
        _clean_text(line, "en")
        for line in translate_nllb_batch(
            ja_lines, tokenizer, model, device, "jpn_Jpan", "eng_Latn", batch_size, num_beams
        )
    ]

    if bn_mode == "pivot":
        print(f"      Translating {len(en_lines)} lines: EN -> BN (pivot)...")
        bn_raw = translate_nllb_batch(
            en_lines, tokenizer, model, device, "eng_Latn", "ben_Beng", batch_size, num_beams
        )
    else:
        print(f"      Translating {len(ja_lines)} lines: JA -> BN (direct)...")
        bn_raw = translate_nllb_batch(
            ja_lines, tokenizer, model, device, "jpn_Jpan", "ben_Beng", batch_size, num_beams
        )
    bn_lines = [_clean_text(line, "bn") for line in bn_raw]
    print(f"      Translation done in {time.perf_counter() - t0:.1f}s")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return [
        {**seg, "en": en, "bn": bn}
        for seg, en, bn in zip(segments, en_lines, bn_lines)
    ]


def wrap_subtitle_lines(text: str, max_chars: int = 42) -> str:
    """Split a long subtitle into up to 2 balanced lines for readability."""
    t = text.strip()
    if len(t) <= max_chars or " " not in t:
        return t

    words = t.split(" ")
    best_split = None
    best_score = float("inf")

    for i in range(1, len(words)):
        left = " ".join(words[:i])
        right = " ".join(words[i:])
        score = abs(len(left) - len(right))
        if len(left) <= max_chars and len(right) <= max_chars and score < best_score:
            best_score = score
            best_split = (left, right)

    if best_split:
        return f"{best_split[0]}\\N{best_split[1]}"

    mid = len(t) // 2
    best_i = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - mid))
    return f"{' '.join(words[:best_i])}\\N{' '.join(words[best_i:])}"


def _save_subs_with_fallback(subs: pysubs2.SSAFile, target_path: str) -> str:
    """Save a subtitle file; on PermissionError, report folder/filename and fall back cleanly."""
    abs_target = os.path.abspath(target_path)
    folder = os.path.dirname(abs_target)
    fname = os.path.basename(abs_target)

    # Split "<stem>.en.ass" -> ("<stem>", ".en.ass") so fallback becomes "<stem>_new.en.ass"
    parts = fname.split(".")
    if len(parts) >= 3:
        stem = ".".join(parts[:-2])
        suffix = "." + ".".join(parts[-2:])
    else:
        stem, suffix = os.path.splitext(fname)

    fallback_dir = os.path.join(SCRIPT_DIR, "output")
    candidates = [
        abs_target,
        os.path.join(folder, f"{stem}_new{suffix}"),
        os.path.join(fallback_dir, fname),
        os.path.join(fallback_dir, f"{stem}_new{suffix}"),
    ]

    last_err: Exception | None = None
    for idx, path in enumerate(candidates):
        cand_dir = os.path.dirname(path)
        cand_name = os.path.basename(path)
        try:
            if cand_dir == fallback_dir:
                os.makedirs(cand_dir, exist_ok=True)
            subs.save(path, encoding="utf-8")
            if idx > 0:
                print(f"      Saved subtitle to fallback path: {path}")
            return path
        except PermissionError as exc:
            last_err = exc
            print(
                f"      [error] PermissionError saving '{cand_name}' in folder '{cand_dir}' "
                f"(file may be locked by a player, read-only, or protected)."
            )
    raise last_err  # type: ignore[misc]


def _build_single_lang_subs(
    items: list[dict],
    key: str,
    fontname: str,
    fontsize: int,
    max_chars: int = 42,
    alignment: int = 2,
    marginv: int = 42,
) -> pysubs2.SSAFile:
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = "1920"
    subs.info["PlayResY"] = "1080"
    subs.styles["Default"] = pysubs2.SSAStyle(
        fontname=fontname,
        fontsize=fontsize,
        alignment=alignment,
        marginv=marginv,
        marginl=80,
        marginr=80,
        outline=2.5,
        shadow=1.0,
    )

    for item in items:
        raw = (item.get(key) or "").strip()
        if not raw:
            continue
        text = wrap_subtitle_lines(raw, max_chars=max_chars)
        s_ms = int(round(item["start"] * 1000))
        e_ms = max(s_ms + 350, int(round(item["end"] * 1000)))
        subs.events.append(
            pysubs2.SSAEvent(start=s_ms, end=e_ms, text=text, style="Default")
        )

    return subs


def write_separate_subs(
    items: list[dict],
    base_path: str,
    bn_font: str = DEFAULT_BN_FONT,
    write_srt: bool = True,
    lang_mode: str = "both",
) -> tuple[str | None, str | None, str | None, str | None]:
    """Write selected English and/or Bangla ASS (and optional SRT) subtitle files with fallback."""
    en_ass: str | None = None
    bn_ass: str | None = None
    en_srt: str | None = None
    bn_srt: str | None = None

    if lang_mode in {"en", "both"}:
        en_subs = _build_single_lang_subs(items, "en", fontname="Arial", fontsize=44, max_chars=44)
        en_ass = _save_subs_with_fallback(en_subs, f"{base_path}.en.ass")
        if write_srt:
            en_srt = _save_subs_with_fallback(en_subs, f"{base_path}.en.srt")

    if lang_mode in {"bn", "both"}:
        bn_subs = _build_single_lang_subs(items, "bn", fontname=bn_font, fontsize=48, max_chars=40)
        bn_ass = _save_subs_with_fallback(bn_subs, f"{base_path}.bn.ass")
        if write_srt:
            bn_srt = _save_subs_with_fallback(bn_subs, f"{base_path}.bn.srt")

    return en_ass, bn_ass, en_srt, bn_srt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Japanese -> natural English & cholito Bangla subtitle generator."
    )
    parser.add_argument("video", nargs="?", help="Path to video file (opens terminal selector if omitted).")
    parser.add_argument("--dir", help="Folder to list videos from in terminal selector.")
    parser.add_argument("--gui", action="store_true", help="Open GUI file picker instead of terminal selector.")
    parser.add_argument(
        "--backend",
        choices=["llm", "nllb"],
        default="llm",
        help="'llm' = local uncensored llama.cpp (default, best tone), 'nllb' = legacy NLLB.",
    )
    parser.add_argument("--llama-server", default=DEFAULT_LLAMA_SERVER)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--chunk-size", type=int, default=24, help="Lines per LLM request.")
    parser.add_argument("--context-lines", type=int, default=6, help="Prior lines kept as context.")
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_MODEL)
    parser.add_argument("--nllb-model", default=DEFAULT_NLLB_MODEL)
    parser.add_argument("--bn-mode", choices=["pivot", "direct"], default="pivot")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--bn-font", default=DEFAULT_BN_FONT)
    parser.add_argument(
        "--fast-vad",
        action="store_true",
        help="Use batched ASR with sensitive VAD (faster, but may miss very quiet whispers).",
    )
    parser.add_argument("--no-srt", action="store_true")
    parser.add_argument(
        "--retranscribe",
        action="store_true",
        help="Ignore cached .ja.json and run Whisper again.",
    )
    parser.add_argument(
        "--lang",
        help="Subtitle language: 1/en (English), 2/bn (Bangla), or 3/both. Prompts in terminal if omitted.",
    )
    parser.add_argument(
        "--retranslate",
        action="store_true",
        help="Ignore cached .tr.json translation checkpoint and translate from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.video:
        video_path = args.video.strip().strip('"').strip("'")
        if not os.path.isfile(video_path):
            raise SystemExit(f"Video file not found: {video_path}")
        lang_mode = normalize_lang_mode(args.lang) if args.lang else "both"
    elif args.gui:
        video_path = pick_video_gui()
        lang_mode = normalize_lang_mode(args.lang) if args.lang else pick_language_terminal()
    else:
        video_path = pick_video_terminal(start_dir=args.dir)
        lang_mode = normalize_lang_mode(args.lang) if args.lang else pick_language_terminal()

    base, _ = os.path.splitext(video_path)
    cache_path = f"{base}.ja.json"
    tr_cache_path = f"{base}.tr.json" if lang_mode == "both" else f"{base}.{lang_mode}.tr.json"

    if os.path.exists(cache_path) and not args.retranscribe:
        print(f"[1/3] Using cached Japanese transcript: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            draft = json.load(f)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "audio.wav")
            print("[0/3] Extracting audio...")
            extract_audio_synced(video_path, wav_path)
            draft = transcribe_ja_synced(
                wav_path,
                model_id=args.whisper_model,
                batch_size=args.batch_size,
                use_batched=args.fast_vad,
            )
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(draft, f, ensure_ascii=False, indent=2)
        print(f"      Cached JA transcript: {cache_path}")

    if args.backend == "llm":
        translated = translate_segments_llm(
            draft,
            server_path=args.llama_server,
            model_path=args.llm_model,
            chunk_size=args.chunk_size,
            context_lines=args.context_lines,
            ctx_size=args.ctx_size,
            n_gpu_layers=args.gpu_layers,
            checkpoint_path=tr_cache_path,
            resume=not (args.retranslate or args.retranscribe),
            lang_mode=lang_mode,
        )
    else:
        translated = translate_segments_nllb(
            draft,
            model_id=args.nllb_model,
            bn_mode=args.bn_mode,
            batch_size=args.batch_size,
            num_beams=args.beams,
        )

    label = {"en": "English", "bn": "Bangla", "both": "separate EN and BN"}[lang_mode]
    print(f"[3/3] Writing {label} subtitles...")
    en_ass, bn_ass, en_srt, bn_srt = write_separate_subs(
        translated,
        base,
        bn_font=args.bn_font,
        write_srt=not args.no_srt,
        lang_mode=lang_mode,
    )

    print(f"Done! Dialogue lines: {len(translated)}")
    if en_ass:
        print(f"  EN: {en_ass}" + (f" | {en_srt}" if en_srt else ""))
    if bn_ass:
        print(f"  BN: {bn_ass}" + (f" | {bn_srt}" if bn_srt else ""))


if __name__ == "__main__":
    main()
