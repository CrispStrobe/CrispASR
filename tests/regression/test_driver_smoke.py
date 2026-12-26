"""Tier 0: dev-box smoke test for the regression driver.

No model downloads, no binary invocations, no network. Just:

  - manifest.json schema and shape (every backend has the required
    keys, types are right, no obvious typos).
  - parse_diff_stdout()       — feed it canned crispasr-diff output,
                                 assert it pulls cos_min for each stage.
  - evaluate_stage_thresholds() — the threshold-compare logic that
                                 decides per-stage PASS/FAIL/missing.

Runs in well under a second. Catches manifest typos and parser
regressions in PR CI without needing a built binary or HF auth.

Usage:

  python -m unittest tests/regression/test_driver_smoke.py

or via pytest if available:

  pytest tests/regression/test_driver_smoke.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so `import run_one` works

import run_one  # noqa: E402


# Sample crispasr-diff stdout — actual capture from the parakeet JA seed,
# with ANSI codes stripped. Tweak when crispasr-diff's output format
# changes.
SAMPLE_DIFF_STDOUT = """\
crispasr-diff: audio 224964 samples (14.06s), reference /path/ref.gguf, backend parakeet
[FAIL] mel_spectrogram        shape=[80,1407]        cos_min=0.951084  cos_mean=0.999388  max_abs=2.23e+00  rms=3.67e-02
[PASS] encoder_output         shape=[1024,176]       cos_min=0.999594  cos_mean=0.999975  max_abs=3.13e-02  rms=1.56e-03
[PASS] encoder_output_ref_mel shape=[1024,176]       cos_min=0.999807  cos_mean=0.999988  max_abs=2.28e-02  rms=1.08e-03

summary: 2 pass, 1 fail, 0 skip (cos threshold 0.999)
"""


class ManifestSchemaTests(unittest.TestCase):
    """The manifest is the source of truth — typos here corrupt every
    nightly run silently. Lock the shape.
    """

    @classmethod
    def setUpClass(cls):
        with (HERE / "manifest.json").open() as f:
            cls.manifest = json.load(f)

    def test_version_pinned(self):
        self.assertEqual(self.manifest.get("version"), 1)

    def test_fixtures_block_pinned(self):
        fx = self.manifest.get("fixtures", {})
        self.assertIsInstance(fx, dict)
        self.assertIn("repo", fx)
        self.assertIn("revision", fx)
        # "main" is technically valid but defeats the entire upstream-
        # safety guarantee. Block it explicitly so a sloppy revert
        # can't slip in.
        self.assertNotEqual(
            fx["revision"], "main",
            "fixtures.revision must be pinned to a commit SHA, not a branch name "
            "(see tests/regression/README.md for why).",
        )
        self.assertRegex(
            fx["revision"], r"^[0-9a-f]{7,40}$",
            "fixtures.revision should look like a git SHA (7-40 hex chars).",
        )

    def test_backends_present(self):
        self.assertIn("backends", self.manifest)
        self.assertIsInstance(self.manifest["backends"], list)
        self.assertGreater(len(self.manifest["backends"]), 0)

    def test_backend_entries_have_required_keys(self):
        # Keys required by every entry regardless of skip_diff.
        always_required = {"name", "backend_id", "gguf", "expected_transcript"}
        # Keys required only for full diff entries (skip_diff absent or false).
        diff_required = {"fixture_ref_path", "diff_thresholds"}
        gguf_required = {"repo", "revision", "file"}
        names_seen: set[str] = set()
        for entry in self.manifest["backends"]:
            run_one.validate_exact_diff_transcript(entry)
            missing = always_required - set(entry)
            self.assertEqual(missing, set(),
                f"backend missing keys: {missing} in {entry.get('name', '?')}")
            self.assertNotIn(entry["name"], names_seen,
                f"duplicate backend name: {entry['name']}")
            names_seen.add(entry["name"])
            self.assertEqual(
                gguf_required - set(entry["gguf"]), set(),
                f"{entry['name']}.gguf missing keys",
            )
            # Pinned revision must be a SHA, not a branch.
            rev = entry["gguf"]["revision"]
            self.assertRegex(
                rev, r"^[0-9a-f]{7,40}$",
                f"{entry['name']}.gguf.revision must be a SHA, got {rev!r}",
            )
            skip_diff = entry.get("skip_diff", False)
            if not skip_diff:
                # Full diff entry: fixture_ref_path + diff_thresholds required.
                missing_diff = diff_required - set(entry)
                self.assertEqual(missing_diff, set(),
                    f"{entry['name']}: diff entry missing keys {missing_diff} "
                    f"(set skip_diff=true if no ref dump exists yet)")
                self.assertIsInstance(entry["diff_thresholds"], dict)
                self.assertGreater(len(entry["diff_thresholds"]), 0,
                    f"{entry['name']} has empty diff_thresholds — at least one stage must be tracked")
                for stage, threshold in entry["diff_thresholds"].items():
                    self.assertIsInstance(threshold, (int, float),
                        f"{entry['name']}.{stage} threshold must be numeric")
                    self.assertTrue(
                        0.0 <= threshold <= 1.0,
                        f"{entry['name']}.{stage} threshold {threshold} out of [0,1]",
                    )
            else:
                # Transcript-only entry: diff_thresholds and fixture_ref_path
                # must NOT be present (forces the maintainer to graduate it
                # to a full diff entry once the ref dump is baked).
                self.assertNotIn("diff_thresholds", entry,
                    f"{entry['name']}: skip_diff=true but diff_thresholds is also set — "
                    f"remove skip_diff once the ref dump is in cstr/crispasr-regression-fixtures")
                self.assertNotIn("fixture_ref_path", entry,
                    f"{entry['name']}: skip_diff=true but fixture_ref_path is also set — "
                    f"remove skip_diff once the ref dump is in cstr/crispasr-regression-fixtures")

            others = entry.get("accepted_transcripts", [])
            self.assertIsInstance(others, list, entry["name"])
            for text in others:
                self.assertTrue(isinstance(text, str) and text.strip(), entry["name"])
                self.assertNotEqual(text, entry["expected_transcript"], entry["name"])
            # Optional transcript_tolerance block — opt-in WER/CER bar
            # for backends whose decoder ties on punctuation/case
            # boundaries (e.g. glm-asr-nano). Schema:
            #   { "cer_max": 0..1, "wer_max": 0..1 } both required when present.
            if "transcript_tolerance" in entry:
                tol = entry["transcript_tolerance"]
                self.assertIsInstance(tol, dict,
                    f"{entry['name']}: transcript_tolerance must be an object")
                required_tol = {"cer_max", "wer_max"}
                missing_tol = required_tol - set(tol)
                self.assertEqual(missing_tol, set(),
                    f"{entry['name']}.transcript_tolerance missing keys: {missing_tol}")
                for k in required_tol:
                    v = tol[k]
                    self.assertIsInstance(v, (int, float),
                        f"{entry['name']}.transcript_tolerance.{k} must be numeric")
                    self.assertTrue(
                        0.0 <= v <= 1.0,
                        f"{entry['name']}.transcript_tolerance.{k} = {v} out of [0,1]",
                    )

    def test_sample_source_declared(self):
        """Every backend must declare its sample source: either a
        repo-relative `sample` (in-tree, must exist) or a
        `fixture_sample_path` pulled from the fixtures HF repo at
        the pinned revision (the recommended path for new entries).
        """
        for entry in self.manifest["backends"]:
            has_in_repo = "sample" in entry
            has_hf = "fixture_sample_path" in entry or (
                "sample_hf" in entry and len(entry["sample_hf"].get("revision", "")) == 40)
            self.assertTrue(
                has_in_repo or has_hf,
                f"{entry['name']}: neither `sample` (in-repo) nor "
                f"`fixture_sample_path` (HF) declared",
            )
            if has_in_repo:
                sample = HERE.parent.parent / entry["sample"]
                self.assertTrue(
                    sample.exists(),
                    f"{entry['name']}: in-repo sample {sample} not "
                    f"present; either drop the field or check the WAV in",
                )


class MandatoryDiffGateTests(unittest.TestCase):
    def test_nightly_rejects_missing_declared_stages(self):
        entry = dict(name="probe", backend_id="probe", sample="samples/jfk.wav",
                     expected_transcript="correct words", fixture_ref_path="probe/ref.gguf",
                     gguf=dict(repo="unused/model", file="model.gguf", revision="1" * 40),
                     diff_thresholds={"encoder_output": 0.999, "ctc_logits": 0.999})
        manifest = dict(backends=[entry], fixtures=dict(repo="unused/fixtures", revision="2" * 40))
        for stages, expected_failures in [({"encoder_output": 1.0}, 1),
                                          ({"unrelated_stage": 1.0}, 2),
                                          ({"encoder_output": 1.0, "ctc_logits": 1.0}, 0)]:
            with self.subTest(stages=stages), \
                    mock.patch.object(run_one, "hf_download", return_value=Path("unused.gguf")), \
                    mock.patch.object(run_one, "run_transcript", return_value="correct words"), \
                    mock.patch.object(run_one, "run_diff", return_value=stages):
                self.assertEqual(run_one.regression_for("probe", manifest, HERE,
                                                       Path("unused-cli"), Path("unused-diff")), expected_failures)

    def test_quantized_allowance_requires_exact_full_precision_control(self):
        entry = next(b for b in json.loads((HERE / "manifest.json").read_text())["backends"]
                     if b["name"] == "data2vec-base")
        target = entry["expected_transcript"]
        one_error = target.replace("SO A MY", "SO MY")
        two_errors = target.replace("SO A MY", "SO")
        manifest = dict(backends=[entry], fixtures=dict(repo="unused/fixtures", revision="2" * 40))
        for quant, control, stages, failures in [
                (one_error, target, {"ctc_logits": 0.999138}, 0),
                (one_error, one_error, {"ctc_logits": 0.999138}, 1),
                (two_errors, target, {"ctc_logits": 0.999138}, 1),
                (one_error, target, {"ctc_logits": 0.998}, 1),
                (one_error, target, {}, 1)]:
            with self.subTest(quant=quant, control=control, stages=stages), \
                    mock.patch.object(run_one, "hf_download", return_value=Path("unused.gguf")), \
                    mock.patch.object(run_one, "verify_transcript_reference"), \
                    mock.patch.object(run_one, "run_transcript", side_effect=[quant, control]) as transcript, \
                    mock.patch.object(run_one, "run_diff", return_value=stages):
                self.assertEqual(run_one.regression_for(entry["name"], manifest, HERE,
                                                       Path("unused-cli"), Path("unused-diff")), failures)
                self.assertEqual(transcript.call_args.kwargs["label"], "transcript-f16")

    def test_retained_profile_outputs_pass_both_production_drivers(self):
        # Execute only the real Kaggle function AST: importing the notebook
        # would start installs/builds. No model execution or downloads here.
        import ast
        import time
        import types
        import tempfile
        root = HERE.parents[1]
        tree = ast.parse((root / "tools/kaggle/crispasr-regression.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_validate")
        entry = next(b for b in json.loads((HERE / "manifest.json").read_text())["backends"]
                     if b["name"] == "data2vec-base")
        receipt = json.loads((root / "docs/historical/data2vec-avx512-controls-2026-10-28.json").read_text())
        for profile, row in receipt["profiles"].items():
            for surface in ["raw_transcript", "fixed_language_pipeline", "nightly_invocation"]:
                q4 = row["models"]["q4"][surface].splitlines()[-1]
                f16 = row["models"]["f16"][surface].splitlines()[-1]
                for control, expected in [(f16, True), (q4, profile == "avx2")]:
                    with self.subTest(profile=profile, surface=surface, control=control), \
                            tempfile.TemporaryDirectory() as temp, \
                            mock.patch.dict(sys.modules, {"run_one": run_one,
                                "huggingface_hub": types.SimpleNamespace(hf_hub_download=lambda **kw: str(Path(temp) / kw["filename"]))}), \
                            mock.patch.object(run_one, "verify_transcript_reference"), \
                            mock.patch.object(run_one, "run_transcript", side_effect=[q4, control]), \
                            mock.patch.object(run_one, "run_diff", return_value=row["f16_stage"]["values"]):
                        env = dict(Path=Path, time=time, sys=SimpleNamespace(path=SimpleNamespace(insert=lambda *args: None)), BACKENDS=[entry], MANIFEST={"fixtures": {
                            "repo": "unused", "revision": "pin"}}, REPO=root, BUILD=Path(temp), HF_CACHE=Path(temp))
                        exec(compile(ast.Module(body=[function], type_ignores=[]), "kaggle-validation", "exec"), env)
                        result = env["run_validate"]()[0]
                        self.assertEqual(result.get("ok"), expected, result)
                        self.assertEqual(run_one.transcript_gate(entry, q4)[0]
                                         and run_one.exact_diff_transcript_gate(entry, control)[0], expected)

    def test_incomplete_exact_control_rejected_before_download(self):
        entry = next(b for b in json.loads((HERE / "manifest.json").read_text())["backends"]
                     if b["name"] == "data2vec-base")
        for changes in [{"skip_diff": True}, {"diff_gguf": None},
                        {"transcript_reference": None}, {"require_exact_diff_transcript": "true"}]:
            with self.subTest(changes=changes), mock.patch.object(run_one, "hf_download") as download:
                with self.assertRaises(ValueError):
                    run_one.regression_for(entry["name"], dict(backends=[dict(entry, **changes)]),
                                           HERE, Path("unused-cli"), Path("unused-diff"))
                download.assert_not_called()

    def test_index_echo_rejects_scale_failure_despite_perfect_cosine(self):
        # Cosine divides magnitude out: a uniformly wrong scale can emit only
        # PASS rows while the separate relative-L2 check makes the process fail.
        proc = SimpleNamespace(returncode=1, stderr='', stdout=
            '[PASS] mel_spectrogram shape=[128,100] cos_min=1.000000 cos_mean=1.000000\n'
            '       relative_l2=151.00000000\n')
        paths = [Path('unused')] * 4
        with mock.patch.object(run_one.subprocess, 'run', return_value=proc):
            with self.assertRaises(SystemExit):
                run_one.run_diff(paths[0], 'index-echo', *paths[1:])
            # Other backends keep their manifest-controlled cosine policy.
            self.assertEqual(run_one.run_diff(paths[0], 'parakeet', *paths[1:]),
                             {'mel_spectrogram': 1.0})


class BilingualTranscriptTests(unittest.TestCase):
    def test_srt_checks_all_cues_and_both_languages(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model.gguf"
            def emit(command, **kwargs):
                prefix = Path(command[command.index("-of") + 1])
                prefix.with_suffix(".srt").write_text(
                    "1\n00:00:00,430 --> 00:00:04,570\n原文一。\nTranslation one.\n\n"
                    "2\n00:00:05,230 --> 00:00:07,470\n原文二。\nTranslation two.\n")
                return SimpleNamespace(stdout="Translation two.", stderr="", returncode=0)
            with mock.patch.object(run_one.subprocess, "run", side_effect=emit):
                text = run_one.run_transcript(Path("cli"), model, Path("audio"), srt=True)
            self.assertEqual(text, "原文一。 Translation one. 原文二。 Translation two.")


class DiffParserTests(unittest.TestCase):
    """parse_diff_stdout() — given a captured crispasr-diff stdout,
    pull cos_min per stage. Don't care about [PASS]/[FAIL] verdict
    (we apply manifest thresholds separately).
    """

    def test_basic_capture(self):
        stages = run_one.parse_diff_stdout(SAMPLE_DIFF_STDOUT)
        self.assertEqual(
            set(stages),
            {"mel_spectrogram", "encoder_output", "encoder_output_ref_mel"},
        )
        # Spot-check values land where the line says they should.
        self.assertAlmostEqual(stages["mel_spectrogram"], 0.951084, places=6)
        self.assertAlmostEqual(stages["encoder_output"], 0.999594, places=6)
        self.assertAlmostEqual(stages["encoder_output_ref_mel"], 0.999807, places=6)

    def test_handles_empty_stdout(self):
        self.assertEqual(run_one.parse_diff_stdout(""), {})

    def test_handles_garbage_lines(self):
        """Output without `[PASS]/[FAIL]` lines must yield {}."""
        garbage = "loading model...\nstage A failed (oops)\nfinished\n"
        self.assertEqual(run_one.parse_diff_stdout(garbage), {})

    def test_scientific_notation(self):
        """The regex must accept scientific-notation cos_min values
        (rare but produced when stages are numerically degenerate).
        """
        line = "[FAIL] foo shape=[1] cos_min=1.0e-05 cos_mean=2.5e-05"
        stages = run_one.parse_diff_stdout(line)
        self.assertIn("foo", stages)
        self.assertAlmostEqual(stages["foo"], 1.0e-05, places=10)

    def test_negative_cos_min(self):
        """`cos_min` can be negative when the captured stage anti-
        correlates with the reference (a real failure mode worth
        catching). Regex must allow the sign.
        """
        line = "[FAIL] anti shape=[8,1] cos_min=-0.42 cos_mean=-0.3"
        stages = run_one.parse_diff_stdout(line)
        self.assertAlmostEqual(stages["anti"], -0.42, places=6)


class ThresholdEvaluationTests(unittest.TestCase):
    """evaluate_stage_thresholds() — partition cos_min map into
    pass / fail / missing / extras given the manifest's thresholds.
    """

    THRESHOLDS = {
        "encoder_output": 0.999,
        "encoder_output_ref_mel": 0.999,
        "mel_spectrogram": 0.95,
    }

    def test_all_pass(self):
        stages = {
            "encoder_output": 0.9999,
            "encoder_output_ref_mel": 0.9999,
            "mel_spectrogram": 0.96,
        }
        p, f, m, e = run_one.evaluate_stage_thresholds(stages, self.THRESHOLDS)
        self.assertEqual(len(p), 3)
        self.assertEqual(f, [])
        self.assertEqual(m, [])
        self.assertEqual(e, [])

    def test_threshold_strict_below_fails(self):
        """A stage at exactly `threshold` PASSES; below FAILS."""
        stages = {
            "encoder_output": 0.999,           # == threshold → PASS
            "encoder_output_ref_mel": 0.9989,  # < threshold → FAIL
            "mel_spectrogram": 0.95,           # == threshold → PASS
        }
        p, f, m, e = run_one.evaluate_stage_thresholds(stages, self.THRESHOLDS)
        passes = {x[0] for x in p}
        fails = {x[0] for x in f}
        self.assertIn("encoder_output", passes)
        self.assertIn("mel_spectrogram", passes)
        self.assertIn("encoder_output_ref_mel", fails)

    def test_missing_stage(self):
        """If the manifest asks for a stage the diff harness didn't
        emit, it shows up in `missing` (not silently in `passes`).
        """
        stages = {"encoder_output": 0.9999}
        p, f, m, e = run_one.evaluate_stage_thresholds(stages, self.THRESHOLDS)
        self.assertEqual(set(m), {"encoder_output_ref_mel", "mel_spectrogram"})
        self.assertEqual(len(p), 1)
        self.assertEqual(f, [])

    def test_extra_stage(self):
        """A stage in the diff output but not in thresholds should be
        flagged as an extra (so a maintainer can add it intentionally).
        """
        stages = {
            "encoder_output": 0.9999,
            "encoder_output_ref_mel": 0.9999,
            "mel_spectrogram": 0.96,
            "some_new_stage": 0.42,  # extra
        }
        p, f, m, e = run_one.evaluate_stage_thresholds(stages, self.THRESHOLDS)
        self.assertEqual(e, [("some_new_stage", 0.42)])

    def test_default_gates_unlisted_stages(self):
        """stage_threshold_default turns ungated extras into real gates; an
        advisory_stages prefix keeps a stage INFO-only."""
        stages = {
            "encoder_output": 0.9999,
            "encoder_output_ref_mel": 0.9999,
            "mel_spectrogram": 0.96,
            "encoder_layer_3": 0.9999,
            "encoder_layer_18": 0.2,   # drifted -> must FAIL under the default
            "pre_enc_c0": -0.16,       # advisory -> extra, not a failure
        }
        p, f, m, e = run_one.evaluate_stage_thresholds(
            stages, self.THRESHOLDS, default=0.998, advisory=("pre_enc_c",))
        self.assertEqual(f, [("encoder_layer_18", 0.2, 0.998)])
        self.assertIn(("encoder_layer_3", 0.9999, 0.998), p)
        self.assertEqual(e, [("pre_enc_c0", -0.16)])
        # Without a default the same drift is only an extra (old behaviour).
        p, f, m, e = run_one.evaluate_stage_thresholds(stages, self.THRESHOLDS)
        self.assertEqual(f, [])
        self.assertEqual(len(e), 3)

    def test_transcript_gate(self):
        """Shared by GH and the Kaggle suite: case/punctuation-only diffs pass
        at the default zero tolerance; a word error fails; CJK gates on CER."""
        e = {"expected_transcript": "And so, my fellow Americans, ask not."}
        self.assertTrue(run_one.transcript_gate(e, "and so my fellow americans ask not")[0])
        self.assertFalse(run_one.transcript_gate(e, "and so my fellow americas ask not")[0])
        self.assertTrue(run_one.transcript_gate(dict(e, transcript_tolerance={"wer_max": 0.25}),
                                                "and so my fellow americas ask not")[0])
        zh = {"expected_transcript": "我们都是好朋友"}
        self.assertFalse(run_one.transcript_gate(zh, "我们都是好朋")[0])

    def test_accepted_transcripts(self):
        """Only the listed sentence passes besides the expected one, word for word,
        and the full-precision control does not accept it."""
        e = {"expected_transcript": "Ask not, ask what you can do.",
             "accepted_transcripts": ["Ask not, but what you can do."]}
        for text, ok in (("ask not ask what you can do", True), ("ask not but what you can do", True),
                         ("ask not and what you can do", False), ("ask not but what you can", False)):
            self.assertEqual(run_one.transcript_gate(e, text)[0], ok, text)
        self.assertFalse(run_one.exact_diff_transcript_gate(e, "ask not but what you can do")[0])
        zh = {"expected_transcript": "我们都是好朋友", "accepted_transcripts": ["我们都是好朋"]}
        self.assertTrue(run_one.transcript_gate(zh, "我们都是好朋")[0])
        self.assertFalse(run_one.transcript_gate(zh, "我们是好朋")[0])

    def test_manifest_gate_kwargs(self):
        """Every stage_threshold_default in the manifest is a sane cosine, and
        stage_gate_kwargs reads it."""
        manifest = json.loads((Path(run_one.__file__).parent / "manifest.json").read_text())
        gated = [b for b in manifest["backends"] if "stage_threshold_default" in b]
        self.assertTrue(gated)
        for b in gated:
            kw = run_one.stage_gate_kwargs(b)
            self.assertTrue(0.9 <= kw["default"] <= 1.0, b["name"])
        self.assertEqual(run_one.stage_gate_kwargs({}), {"default": None, "advisory": ()})

    def test_end_to_end_against_canned_diff_output(self):
        """Wire parse_diff_stdout → evaluate_stage_thresholds against
        the canned sample; assert the partition matches what the
        seed backend (parakeet JA) actually produces.
        """
        stages = run_one.parse_diff_stdout(SAMPLE_DIFF_STDOUT)
        p, f, m, e = run_one.evaluate_stage_thresholds(stages, self.THRESHOLDS)
        passing = {x[0] for x in p}
        # All three stages clear their (lenient) thresholds. The diff
        # harness's own `[FAIL] mel_spectrogram` verdict is ignored
        # because manifest mel threshold is 0.95, not 0.999.
        self.assertEqual(
            passing,
            {"encoder_output", "encoder_output_ref_mel", "mel_spectrogram"},
        )
        self.assertEqual(f, [])
        self.assertEqual(m, [])


class StreamJsonVadRoutingTests(unittest.TestCase):
    """Pure-Python model of the stream JSON+VAD routing invariants
    introduced in PR #92 (perf: skip aggregate segs in JSON VAD path).

    The C++ logic is modelled here so regressions to the routing
    semantics are caught without needing a built binary or audio data.

    Three invariants locked in by PR #92
    -------------------------------------
    1. `json_vad_path` flag
         True  ⟺  stream_json=True AND vad_model is set
         False otherwise (stream_json=False, or no VAD, or both)

    2. `decoded_segments_this_step` flag
         Each decode branch sets it when the backend returns non-empty
         segments, regardless of which path runs:
           a) JSON+VAD   → sl_for_text non-empty
           b) Non-JSON VAD → slice_segs non-empty
           c) No-VAD       → segs non-empty

    3. `segs` invariant in JSON+VAD mode
         `segs` is intentionally left empty; aggregate post-processing
         (punc / truecase / pcs / strip-punc) is skipped via the
         `if !json_vad_path` guard. In non-JSON or no-VAD paths `segs`
         accumulates normally.

    `stream_monitor` silence-dot (`·`) now fires on
    `!decoded_segments_this_step` instead of `segs.empty()`, which
    was always True in JSON+VAD mode even when audio was transcribed.
    """

    # ------------------------------------------------------------------
    # Helper: Python model of the three-branch decode routing
    # ------------------------------------------------------------------

    @staticmethod
    def _simulate_step(
        stream_json: bool,
        vad_model: str,
        backend_returns: list[str],   # per-slice mock text; empty list = no VAD
    ) -> dict:
        """Return the state dict that C++ would have after one step.

        backend_returns:
          - If vad_model is set (VAD path): one entry per VAD slice.
            Each is the text that backend->transcribe() returns for
            that slice (empty string = backend returned nothing).
          - If vad_model is empty (no-VAD path): a single entry for
            the whole-window transcribe call.
        """
        json_vad_path   = stream_json and bool(vad_model)
        segs: list[str] = []
        decoded_segments_this_step = False

        if vad_model:
            # VAD branches
            for text in backend_returns:
                if stream_json:
                    # JSON+VAD: sl_for_text, segs stays empty
                    sl_for_text = [text] if text else []
                    if sl_for_text:
                        decoded_segments_this_step = True
                    # segs intentionally NOT updated here
                else:
                    # Non-JSON VAD: aggregate into segs
                    slice_segs = [text] if text else []
                    if slice_segs:
                        decoded_segments_this_step = True
                    segs.extend(slice_segs)
        else:
            # No-VAD path
            text = backend_returns[0] if backend_returns else ""
            segs = [text] if text else []
            if segs:
                decoded_segments_this_step = True

        # Post-loop guard: skip aggregate post-processing in JSON+VAD mode
        post_processed = not json_vad_path

        silence_dot = not decoded_segments_this_step

        return {
            "json_vad_path": json_vad_path,
            "segs": segs,
            "decoded_segments_this_step": decoded_segments_this_step,
            "post_processed": post_processed,
            "silence_dot": silence_dot,
        }

    # ------------------------------------------------------------------
    # 1. json_vad_path flag
    # ------------------------------------------------------------------

    def test_json_vad_path_true_when_both_set(self):
        r = self._simulate_step(stream_json=True, vad_model="firered_vad.gguf",
                                backend_returns=["hello"])
        self.assertTrue(r["json_vad_path"])

    def test_json_vad_path_false_stream_json_only(self):
        r = self._simulate_step(stream_json=True, vad_model="",
                                backend_returns=["hello"])
        self.assertFalse(r["json_vad_path"])

    def test_json_vad_path_false_vad_only(self):
        r = self._simulate_step(stream_json=False, vad_model="firered_vad.gguf",
                                backend_returns=["hello"])
        self.assertFalse(r["json_vad_path"])

    def test_json_vad_path_false_neither(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=["hello"])
        self.assertFalse(r["json_vad_path"])

    # ------------------------------------------------------------------
    # 2a. decoded_segments_this_step — JSON+VAD path
    # ------------------------------------------------------------------

    def test_decoded_flag_json_vad_set_when_backend_returns_text(self):
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=["hello world"])
        self.assertTrue(r["decoded_segments_this_step"])

    def test_decoded_flag_json_vad_clear_when_all_slices_empty(self):
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=["", ""])
        self.assertFalse(r["decoded_segments_this_step"])

    def test_decoded_flag_json_vad_set_when_any_slice_non_empty(self):
        """Even one non-empty slice among many empty ones is enough."""
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=["", "speech here", ""])
        self.assertTrue(r["decoded_segments_this_step"])

    # ------------------------------------------------------------------
    # 2b. decoded_segments_this_step — non-JSON VAD path
    # ------------------------------------------------------------------

    def test_decoded_flag_non_json_vad_set(self):
        r = self._simulate_step(stream_json=False, vad_model="vad.gguf",
                                backend_returns=["hello"])
        self.assertTrue(r["decoded_segments_this_step"])

    def test_decoded_flag_non_json_vad_clear_when_empty(self):
        r = self._simulate_step(stream_json=False, vad_model="vad.gguf",
                                backend_returns=[""])
        self.assertFalse(r["decoded_segments_this_step"])

    # ------------------------------------------------------------------
    # 2c. decoded_segments_this_step — no-VAD path
    # ------------------------------------------------------------------

    def test_decoded_flag_no_vad_set_when_backend_returns_text(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=["text"])
        self.assertTrue(r["decoded_segments_this_step"])

    def test_decoded_flag_no_vad_clear_when_silent(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=[""])
        self.assertFalse(r["decoded_segments_this_step"])

    # ------------------------------------------------------------------
    # 3. segs invariant
    # ------------------------------------------------------------------

    def test_segs_empty_in_json_vad_mode(self):
        """PR #92 core invariant: aggregate segs must stay empty in
        JSON+VAD mode regardless of what the backend returns.
        """
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=["word1", "word2", "word3"])
        self.assertEqual(r["segs"], [],
            "JSON+VAD mode must not populate aggregate segs")

    def test_segs_populated_in_non_json_vad_mode(self):
        r = self._simulate_step(stream_json=False, vad_model="vad.gguf",
                                backend_returns=["hello", "world"])
        self.assertEqual(r["segs"], ["hello", "world"])

    def test_segs_populated_in_no_vad_mode(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=["full text"])
        self.assertEqual(r["segs"], ["full text"])

    def test_post_processing_skipped_in_json_vad_mode(self):
        """punc/truecase/pcs must not run on the empty segs in JSON+VAD
        mode (the `if !json_vad_path` guard).
        """
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=["text"])
        self.assertFalse(r["post_processed"])

    def test_post_processing_runs_in_non_json_vad_mode(self):
        r = self._simulate_step(stream_json=False, vad_model="vad.gguf",
                                backend_returns=["text"])
        self.assertTrue(r["post_processed"])

    def test_post_processing_runs_in_no_vad_mode(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=["text"])
        self.assertTrue(r["post_processed"])

    # ------------------------------------------------------------------
    # 4. stream_monitor silence dot
    # ------------------------------------------------------------------

    def test_silence_dot_fires_when_no_decode_output_json_vad(self):
        """With old code segs.empty() was always True in JSON+VAD mode,
        so the silence dot always fired even when audio was transcribed.
        PR #92 fixes this; model the corrected behaviour.
        """
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=[""])
        self.assertTrue(r["silence_dot"],
            "silence dot should fire when no segments decoded")

    def test_silence_dot_suppressed_when_json_vad_has_output(self):
        r = self._simulate_step(stream_json=True, vad_model="vad.gguf",
                                backend_returns=["hello"])
        self.assertFalse(r["silence_dot"],
            "silence dot must NOT fire when backend returned segments")

    def test_silence_dot_fires_in_no_vad_silence(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=[""])
        self.assertTrue(r["silence_dot"])

    def test_silence_dot_suppressed_in_no_vad_speech(self):
        r = self._simulate_step(stream_json=False, vad_model="",
                                backend_returns=["speech"])
        self.assertFalse(r["silence_dot"])


class TtsBackendsSchemaTests(unittest.TestCase):
    """Schema checks for the optional `tts_backends` section of
    `manifest.json` introduced by PLAN #12 (TTS->ASR roundtrip nightly).

    The section is opt-in (omitted entirely on older manifests), so
    these checks short-circuit when absent. When present, every entry
    must declare a pinned TTS gguf, a pinned voice gguf, a phrase, a
    `roundtrip_asr_backend` referencing a real ASR entry, and a
    numeric `wer_max` in [0, 1].
    """

    @classmethod
    def setUpClass(cls):
        with (HERE / "manifest.json").open() as f:
            cls.manifest = json.load(f)

    def test_tts_backends_field_is_optional(self):
        # tts_backends should be either absent or a list. Tolerate
        # older manifests that haven't enabled the roundtrip path.
        section = self.manifest.get("tts_backends", [])
        self.assertIsInstance(section, list)

    def test_tts_entries_have_required_keys(self):
        # `voice` (block) and `voice_preset` (name string) are
        # mutually-exclusive — exactly one must be set. Verified after
        # the per-entry required-keys check below.
        required = {"name", "backend_id", "gguf",
                    "tts_phrase", "roundtrip_asr_backend", "wer_max"}
        pinned_required = {"repo", "revision", "file"}
        names_seen: set[str] = set()
        asr_names = {b["name"] for b in self.manifest["backends"]}

        for entry in self.manifest.get("tts_backends", []):
            missing = required - set(entry)
            self.assertEqual(missing, set(),
                f"tts backend missing keys: {missing} in {entry.get('name', '?')}")
            name = entry["name"]
            self.assertNotIn(name, names_seen,
                f"duplicate tts backend name: {name}")
            names_seen.add(name)

            # Exactly one of `voice` (block), `voice_preset` (string), or
            # `no_voice: true` (no-voice-clone model — synth with its baked
            # default speaker, pass no --voice; e.g. pocket-tts-english-novc).
            has_voice = "voice" in entry
            has_preset = "voice_preset" in entry
            has_no_voice = bool(entry.get("no_voice", False))
            self.assertEqual(
                int(has_voice) + int(has_preset) + int(has_no_voice), 1,
                f"{name}: must set exactly one of `voice` block, `voice_preset` "
                f"string, or `no_voice: true` (got voice={has_voice} "
                f"preset={has_preset} no_voice={has_no_voice})")
            if has_preset:
                self.assertIsInstance(entry["voice_preset"], str,
                    f"{name}.voice_preset must be a string")
                self.assertGreater(len(entry["voice_preset"].strip()), 0,
                    f"{name}.voice_preset must be non-empty")

            # Pinned revisions: SHA only, never a branch.
            pinned_blocks: list[tuple[str, dict]] = [("gguf", entry["gguf"])]
            if has_voice:
                pinned_blocks.append(("voice", entry["voice"]))
            if "codec" in entry:
                pinned_blocks.append(("codec", entry["codec"]))
            for label, block in pinned_blocks:
                self.assertEqual(pinned_required - set(block), set(),
                    f"{name}.{label} missing keys")
                self.assertRegex(
                    block["revision"], r"^[0-9a-f]{7,40}$",
                    f"{name}.{label}.revision must be a SHA, got {block['revision']!r}")

            # roundtrip_asr_backend must reference a real ASR entry.
            asr_ref = entry["roundtrip_asr_backend"]
            self.assertIn(asr_ref, asr_names,
                f"{name}.roundtrip_asr_backend={asr_ref!r} not in manifest.backends")

            # wer_max must be a numeric in [0, 1].
            wer_max = entry["wer_max"]
            self.assertIsInstance(wer_max, (int, float),
                f"{name}.wer_max must be numeric")
            self.assertTrue(0.0 <= wer_max <= 1.0,
                f"{name}.wer_max = {wer_max} out of [0,1]")

            # Extra seeds: whole numbers, none twice and none equal to the first.
            seeds = [int(entry.get("tts_seed", 1234))] + entry.get("tts_extra_seeds", [])
            self.assertTrue(all(type(x) is int for x in seeds), f"{name}.tts_extra_seeds")
            self.assertEqual(len(seeds), len(set(seeds)), f"{name}: a seed twice")

            # tts_phrase must be a non-empty string.
            self.assertIsInstance(entry["tts_phrase"], str,
                f"{name}.tts_phrase must be a string")
            self.assertGreater(len(entry["tts_phrase"].strip()), 0,
                f"{name}.tts_phrase must be non-empty")

    def test_extra_seeds_gate_the_mean(self):
        entry = {"name": "voice", "gguf": {"repo": "r", "file": "f", "revision": "0"},
                 "voice_preset": "eric", "tts_phrase": "one two three four five", "wer_max": 0.1,
                 "roundtrip_asr_backend": "asr", "tts_extra_seeds": [1, 2]}
        manifest = {"tts_backends": [entry],
                    "backends": [{"name": "asr", "backend_id": "asr", "gguf": entry["gguf"]}]}

        def run(heard):
            seeds = []

            def fake(cmd, check, timeout, label):
                if label == "tts-synth":
                    seeds.append(cmd[cmd.index("--seed") + 1])
                    Path(cmd[cmd.index("--tts-output") + 1]).write_bytes(b"x" * 2000)
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout=heard[len(seeds) - 1], stderr="")

            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(run_one, "hf_download", return_value=Path("f.gguf")), \
                    mock.patch.object(run_one, "_preserve_tts_wav"), \
                    mock.patch.object(run_one, "_run_captured", side_effect=fake):
                failed = run_one.tts_roundtrip_for("voice", manifest, Path(d), Path("crispasr"))
            self.assertEqual(seeds, ["1234", "1", "2"])
            return failed

        good, slip = "One two three four five.", "one two tree four five"
        self.assertEqual(run([good, good, good]), 0)
        self.assertEqual(run([slip, good, good]), 0)  # 1 of 15 words
        self.assertEqual(run([good, slip, slip]), 1)  # 2 of 15 words

    def test_tts_entries_name_is_unique_against_asr_entries(self):
        # `run_one.py main()` dispatches on name across both lists.
        # A duplicate name would collide ambiguously.
        asr_names = {b["name"] for b in self.manifest["backends"]}
        tts_names = {b["name"] for b in self.manifest.get("tts_backends", [])}
        overlap = asr_names & tts_names
        self.assertEqual(overlap, set(),
            f"tts_backends names collide with asr backend names: {overlap}")


class AlignBackendsTests(unittest.TestCase):
    """manifest.align_backends schema + the alignment comparator + align_for routing."""

    WORDS = [{"word": "And", "start": 0.32, "end": 0.56}, {"word": "so", "start": 0.64, "end": 0.96}]

    def test_manifest_align_entries_are_complete(self):
        manifest = json.loads((HERE / "manifest.json").read_text())
        entries = manifest.get("align_backends", [])
        self.assertGreaterEqual(len(entries), 3)
        names = [e["name"] for e in entries]
        self.assertEqual(len(names), len(set(names)))
        for e in entries:
            for key in ("name", "backend_id", "gguf", "sample", "ref_text", "expected_words",
                        "expected_source", "tolerance_s"):
                self.assertIn(key, e, f"{e.get('name')}: missing {key}")
            self.assertEqual(len(e["gguf"]["revision"]), 40, e["name"])
            self.assertTrue((HERE.parent.parent / e["sample"]).exists(), e["sample"])
            self.assertGreater(e["tolerance_s"], 0)
            self.assertLess(e["tolerance_s"], 0.2)
            ends = [w["end"] for w in e["expected_words"]]
            self.assertTrue(all(w["start"] <= w["end"] for w in e["expected_words"]), e["name"])
            self.assertEqual(ends, sorted(ends), e["name"])
            if e["backend_id"] == "qwen3-forced-aligner":
                # Filename-based dispatch: the pinned file must select the Qwen path.
                self.assertIn("forced-aligner", e["gguf"]["file"].lower())

    def test_compare_accepts_exact_and_within_tolerance(self):
        ok, _, stats = run_one.compare_alignment(self.WORDS, self.WORDS, 0.081)
        self.assertTrue(ok)
        self.assertEqual(stats["max_abs_s"], 0.0)
        shifted = [dict(w, start=w["start"] + 0.08) for w in self.WORDS]
        self.assertTrue(run_one.compare_alignment(self.WORDS, shifted, 0.081)[0])
        # Punctuation/case differences in the word text are normalized away.
        self.assertTrue(run_one.compare_alignment(self.WORDS, [dict(self.WORDS[0], word="and,"), self.WORDS[1]],
                                                  0.081)[0])

    def test_compare_rejects_drift_words_counts_and_bad_values(self):
        late = [dict(w, end=w["end"] + 0.2) for w in self.WORDS]
        self.assertFalse(run_one.compare_alignment(self.WORDS, late, 0.081)[0])
        self.assertFalse(run_one.compare_alignment(self.WORDS, self.WORDS[:1], 0.081)[0])
        self.assertFalse(run_one.compare_alignment(self.WORDS, [self.WORDS[0], dict(self.WORDS[1], word="no")],
                                                   0.081)[0])
        self.assertFalse(run_one.compare_alignment(self.WORDS, [self.WORDS[0], dict(self.WORDS[1], start=float("nan"))],
                                                   0.081)[0])
        self.assertFalse(run_one.compare_alignment(self.WORDS, [self.WORDS[0], {"word": "so"}], 0.081)[0])
        self.assertFalse(run_one.compare_alignment([], [], 0.081)[0])

    def test_align_for_runs_cli_and_gates_on_output(self):
        import tempfile
        entry = {"name": "probe-aligner", "backend_id": "qwen3-forced-aligner",
                 "gguf": {"repo": "r", "revision": "0" * 40, "file": "x-forced-aligner.gguf"},
                 "sample": "samples/jfk.wav", "ref_text": "And so", "expected_words": self.WORDS,
                 "expected_source": "unit", "tolerance_s": 0.081}
        manifest = {"backends": [], "align_backends": [entry]}
        for produced, expected_failures in ((self.WORDS, 0), ([dict(w, start=w["start"] + 1) for w in self.WORDS], 1)):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)

                def fake_run(argv, **_):
                    self.assertIn("--align-only", argv)
                    self.assertEqual(argv[argv.index("-am") + 1], "x-forced-aligner.gguf")
                    Path(argv[argv.index("--align-output") + 1]).write_text(json.dumps(produced))
                    return SimpleNamespace(returncode=0, stdout="", stderr="")

                with mock.patch.object(run_one, "hf_download", return_value=Path("x-forced-aligner.gguf")), \
                        mock.patch.object(run_one, "_run_captured", side_effect=fake_run):
                    self.assertEqual(run_one.align_for("probe-aligner", manifest, work, Path("crispasr")),
                                     expected_failures)

    def test_align_for_fails_when_cli_fails(self):
        import tempfile
        entry = {"name": "p", "gguf": {"repo": "r", "revision": "0" * 40, "file": "f.gguf"},
                 "sample": "samples/jfk.wav", "ref_text": "x", "expected_words": self.WORDS,
                 "expected_source": "unit", "tolerance_s": 0.081}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run_one, "hf_download", return_value=Path("f.gguf")), \
                mock.patch.object(run_one, "_run_captured",
                                  return_value=SimpleNamespace(returncode=3, stdout="", stderr="boom")):
            self.assertEqual(run_one.align_for("p", {"align_backends": [entry]}, Path(tmp), Path("crispasr")), 1)


class TranscriptToleranceTests(unittest.TestCase):
    """CER/WER metric for the optional transcript_tolerance field.

    The metric only kicks in when byte-equal fails AND the manifest
    entry opts in via ``transcript_tolerance``. Per-backend opt-in so
    backends with truly deterministic output keep the strict bar.
    """

    def test_levenshtein_empty(self):
        self.assertEqual(run_one._levenshtein([], []), 0)
        self.assertEqual(run_one._levenshtein(["a"], []), 1)
        self.assertEqual(run_one._levenshtein([], ["a", "b"]), 2)

    def test_levenshtein_identical(self):
        self.assertEqual(run_one._levenshtein(list("hello"), list("hello")), 0)

    def test_levenshtein_substitution(self):
        self.assertEqual(run_one._levenshtein(list("cat"), list("bat")), 1)

    def test_levenshtein_mixed_ops(self):
        # kitten -> sitting: substitute k->s, e->i, insert g => 3 ops
        self.assertEqual(run_one._levenshtein(list("kitten"), list("sitting")), 3)

    def test_metrics_identical_strings(self):
        cer, wer = run_one.compute_transcript_metrics("hello world", "hello world")
        self.assertEqual(cer, 0.0)
        self.assertEqual(wer, 0.0)

    def test_metrics_punctuation_only_diff(self):
        # The exact glm-asr-nano failure mode: 'you. Ask' vs 'you, ask'.
        # Two character substitutions ('.'→',' AND 'A'→'a'); zero word
        # edits after WER normalization (lowercase + strip punc).
        expected = "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country."
        actual = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
        cer, wer = run_one.compute_transcript_metrics(expected, actual)
        # 2 character diffs over 108 chars = ~0.0185 CER.
        self.assertAlmostEqual(cer, 2.0 / len(expected), places=4)
        # 'Ask' vs 'ask' is a case-only difference and the leading
        # punctuation diffs are stripped, so WER = 0.
        self.assertEqual(wer, 0.0)
        # The configured 2% CER / 5% WER tolerance covers it:
        self.assertLessEqual(cer, 0.02)
        self.assertLessEqual(wer, 0.05)

    def test_metrics_one_word_substitution(self):
        cer, wer = run_one.compute_transcript_metrics("hello world", "hello earth")
        # 'world' -> 'earth' is one word substitution after lowercase+split.
        self.assertEqual(wer, 0.5)  # 1 substitution / 2 expected words
        self.assertGreater(cer, 0.0)

    def test_metrics_inserted_word(self):
        cer, wer = run_one.compute_transcript_metrics("hello world", "hello there world")
        # 1 inserted word out of 2 expected words.
        self.assertEqual(wer, 0.5)

    def test_metrics_deleted_word(self):
        cer, wer = run_one.compute_transcript_metrics("hello there world", "hello world")
        # 1 deleted word out of 3 expected words.
        self.assertAlmostEqual(wer, 1.0 / 3, places=4)

    def test_metrics_empty_expected(self):
        cer, wer = run_one.compute_transcript_metrics("", "")
        self.assertEqual(cer, 0.0)
        self.assertEqual(wer, 0.0)
        # Non-empty actual against empty expected -> infinite (cannot divide).
        cer, wer = run_one.compute_transcript_metrics("", "something")
        self.assertEqual(cer, float("inf"))
        self.assertEqual(wer, float("inf"))

    def test_metrics_case_normalization(self):
        cer, wer = run_one.compute_transcript_metrics("Hello World", "hello world")
        # CER counts the case differences as substitutions; WER does not
        # (normalization lowercases first).
        self.assertGreater(cer, 0.0)
        self.assertEqual(wer, 0.0)

    def test_metrics_punctuation_normalization(self):
        cer, wer = run_one.compute_transcript_metrics(
            "hello, world!", "hello world"
        )
        # CER counts the dropped comma + exclamation; WER ignores them.
        self.assertGreater(cer, 0.0)
        self.assertEqual(wer, 0.0)


class AiDisclaimerStripTests(unittest.TestCase):
    PHRASE = "the quick brown fox jumps over the lazy dog"

    def test_disclosure_offset_uses_native_samples_and_gap(self):
        log = "unrelated log\ncrispasr: disclaimer synthesized (591360 samples @ 44100 Hz, 13.41s)\n"
        self.assertEqual(run_one.tts_disclosure_offset_ms(log, []), 13709)

    def test_disclosure_offset_requires_unambiguous_valid_timing(self):
        log = "crispasr: disclaimer synthesized (48000 samples @ 24000 Hz)\n"
        for stderr in ("", log + log, log.replace("24000", "0")):
            with self.subTest(stderr=stderr):
                self.assertEqual(run_one.tts_disclosure_offset_ms(stderr, []), 0)

    def test_disclosure_offset_falls_back_when_pcm_boundaries_change(self):
        log = "crispasr: disclaimer synthesized (48000 samples @ 24000 Hz)\n"
        for args in (["--tts-trim-silence"], ["--tts-pad-silence-ms", "500"]):
            with self.subTest(args=args):
                self.assertEqual(run_one.tts_disclosure_offset_ms(log, args), 0)

    def test_exact_disclaimer_stripped(self):
        t = "This audio was generated by artificial intelligence. The quick brown fox jumps over the lazy dog."
        self.assertEqual(run_one.strip_ai_disclaimer(t), self.PHRASE)

    def test_merged_first_words_stripped(self):
        # CI run 44732629120 (cosyvoice3-0.5b): ASR fused "This audio".
        t = "Saudio was generated by artificial intelligence. The quick brown fox jumps over the lazy dog."
        self.assertEqual(run_one.strip_ai_disclaimer(t), self.PHRASE)

    def test_split_word_stripped(self):
        t = "This audio was gener ated by artificial intelligence. The quick brown fox jumps over the lazy dog."
        self.assertEqual(run_one.strip_ai_disclaimer(t), self.PHRASE)

    def test_misheard_disclosure_requires_synthesis_evidence(self):
        # Runs 47023942208 and 47268672139 (vibevoice-1.5b-tts-q4_k).
        t = "The Silvio is generated by artificial intelligence. The quick brown fox jumps over the lazy dog."
        self.assertEqual(run_one.strip_ai_disclaimer(t, disclosure_emitted=True), self.PHRASE)
        self.assertEqual(run_one.strip_ai_disclaimer(t), t)

    def test_misheard_disclosure_preserves_unrelated_speech(self):
        t = "This audio. The quick brown fashion jumps over the lazy dog."
        self.assertEqual(run_one.strip_ai_disclaimer(t, disclosure_emitted=True), t)

    def test_no_disclaimer_untouched(self):
        t = "The quick brown fox jumps over the lazy dog."
        self.assertEqual(run_one.strip_ai_disclaimer(t), t)

    def test_short_transcript_untouched(self):
        self.assertEqual(run_one.strip_ai_disclaimer("Hello."), "Hello.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
