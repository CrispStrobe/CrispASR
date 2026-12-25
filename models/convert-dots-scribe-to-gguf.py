#!/usr/bin/env python3
"""
Convert dots-studio/dots.scribe-mini (HuggingFace safetensors) -> GGUF F16.

dots.scribe-mini is a Qwen3-ASR-1.7B fine-tune that writes a speaker-attributed,
timestamped transcript as one compact JSON object. The network is Qwen3-ASR's, so
this reuses models/convert-qwen3-asr-to-gguf.py; what differs is the contract
around it, which the GGUF records:

  general.architecture                 dots_scribe (tensors + qwen3asr.* keys unchanged)
  qwen3asr.audio.attn_window_mode = 1  8 s block-diagonal encoder attention
  dots_scribe.prompt_prefix_ids        system turn .. <|audio_start|>
  dots_scribe.prompt_suffix_ids        <|audio_end|> .. assistant turn
  dots_scribe.digit_ids                token ids of "0".."9" (the second markers)
  dots_scribe.marker_interval_s = 2    a bare integer second before every 2 s of audio
  dots_scribe.first_special_id         ids from here up never belong in transcript text

The prompts are stored as token ids because Qwen's pre-tokenizer splits on Unicode
punctuation, which the C++ one does not reproduce for Chinese text.

    python models/convert-dots-scribe-to-gguf.py --input dots.scribe-mini --output dots-scribe-mini-f16.gguf

The prompts below are dots.scribe's own (Apache-2.0, Dots Studio), verbatim.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

SYSTEM_PROMPT = "你是一个严格的多说话人语音转写器。你必须遵守输出 schema，并且只能输出合法 JSON。"

USER_PROMPT = """请对给定音频执行多说话人语音转写，并严格遵守以下规则：
1. 只输出一个合法 JSON 对象；禁止 Markdown、代码块、解释、前后缀或额外字段。
2. 按每位说话人在音频中的首次可辨识发声顺序编号为 speaker_0、speaker_1、speaker_2……；同一人的编号在整段音频中必须保持一致。
3. 输出对象只能包含 speaker_count 和 segments 两个顶层字段：
   - speaker_count：非负整数，必须等于 segments 中不同 speaker 标签的数量。
   - segments：按时间顺序排列的语音片段列表。列表中的每个元素只能包含 speaker、start_s、end_s、text 四个字段，不得增加 language、confidence、translation 等字段。
4. segments 中每个元素的字段定义：
   - speaker：字符串，格式必须为 speaker_0、speaker_1、speaker_2……。同一说话人在整个音频中始终使用同一个标签。
   - start_s：该片段开始时间，单位为秒，使用数值类型，四舍五入到小数点后两位。
   - end_s：该片段结束时间，单位为秒，使用数值类型，四舍五入到小数点后两位。
   - text：该片段中可辨识的原语言文本，必须为非空字符串。
5. segments 必须按 start_s 升序排列，并满足 0 <= start_s < end_s。不同说话人的同时发声应分别输出为两个元素，时间范围允许重叠；不得为了消除重叠而修改时间戳。
6. 连续出现的同一 speaker 可以保留为多个自然语义片段。不要把不同 speaker 合并到同一个元素，也不要输出空文本片段。
7. text 保留原语言，不翻译；不要猜测听不清的内容。忽略纯音乐、环境噪声、静音和无法辨识的非语音声源。
8. segments 为空时 speaker_count 必须为 0。

正确输出示例：
{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"你好，能听见吗？"},{"speaker":"speaker_1","start_s":2.05,"end_s":3.67,"text":"可以，听得见。"},{"speaker":"speaker_0","start_s":4.10,"end_s":5.32,"text":"那我们开始吧。"}]}
<no_think>"""

PROMPT_PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
PROMPT_SUFFIX = f"<|audio_end|>{USER_PROMPT}<|im_end|>\n<|im_start|>assistant\n"
MARKER_INTERVAL_S = 2


def load_qwen3_asr_converter():
    path = Path(__file__).resolve().parent / "convert-qwen3-asr-to-gguf.py"
    spec = importlib.util.spec_from_file_location("convert_qwen3_asr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompt_metadata(input_dir: Path) -> dict:
    """Token ids of everything around the audio span, from the model's own tokenizer.json."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(input_dir / "tokenizer.json"))

    def encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    digits = [encode(str(d)) for d in range(10)]
    if any(len(d) != 1 for d in digits) or encode("10") != digits[1] + digits[0]:
        sys.exit("unexpected tokenizer: decimal digits must be single tokens")
    return {
        "prefix": encode(PROMPT_PREFIX),
        "suffix": encode(PROMPT_SUFFIX),
        "digits": [d[0] for d in digits],
        "first_special": tok.token_to_id("<|endoftext|>"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Convert dots.scribe-mini safetensors -> GGUF F16")
    p.add_argument("--input", required=True, type=Path, help="HF model directory")
    p.add_argument("--output", required=True, type=Path, help="output GGUF path")
    args = p.parse_args()

    cfg = json.loads((args.input / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "qwen3_asr":
        sys.exit(f"unsupported model_type {cfg.get('model_type')!r}: only the Qwen3-ASR based "
                 "dots.scribe-mini converts here; the 30B dots.scribe is a Qwen3-Omni MoE")
    meta = prompt_metadata(args.input)
    print(f"  prompt: {len(meta['prefix'])} prefix ids, {len(meta['suffix'])} suffix ids")

    def add_metadata(writer, _tokens) -> None:
        writer.add_name("dots.scribe-mini")
        writer.add_license("apache-2.0")
        writer.add_array("dots_scribe.prompt_prefix_ids", meta["prefix"])
        writer.add_array("dots_scribe.prompt_suffix_ids", meta["suffix"])
        writer.add_array("dots_scribe.digit_ids", meta["digits"])
        writer.add_uint32("dots_scribe.marker_interval_s", MARKER_INTERVAL_S)
        writer.add_uint32("dots_scribe.first_special_id", meta["first_special"])

    load_qwen3_asr_converter().convert(args.input, args.output, arch="dots_scribe",
                                       windowed_attention=True, add_metadata=add_metadata)


if __name__ == "__main__":
    main()
