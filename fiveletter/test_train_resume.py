"""Tests for the training checkpoints of train_local.py: a run stopped part way
and started again with the same command ends exactly where a run never
stopped does, and a run never stopped trains exactly as it did before there
were checkpoints.

    python -I -m unittest discover -s fiveletter -p "test_train_resume.py"

The real train() and main() run on a tiny stand-in model on the CPU: an
embedding, a small pair of trainable matrices with dropout in front (the
LoRA's place), and a head. The base is never loaded and the GPU is never used
(CUDA_VISIBLE_DEVICES is empty, and the child checks CUDA was never started).

Those cases need torch, which this file cannot import in the suite's process:
the other test files check that torch is never imported, and -I hides the
user's site-packages, where some installs keep torch's own dependencies. So
they run in a child process, the same Python without -I, and one test here
checks that the child passes every case. It is skipped, with a message, only
when torch is not installed. The cases that need no torch run here.
"""

import argparse
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_local  # noqa: E402

CHILD = os.environ.get("FIVELETTER_TORCH_CHILD") == "1"


# In the suite's process: no torch.

if not CHILD:
    class Flags(unittest.TestCase):
        def test_refused_before_loading(self):
            for argv in (["--task", "referee", "--format", "spaced", "--checkpoint-minutes", "-1"],
                         ["--task", "referee", "--format", "spaced", "--checkpoint-minutes", "nan"],
                         ["--task", "referee", "--format", "spaced", "--checkpoint-minutes", "x"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    train_local.main(argv)
            self.assertNotIn("torch", sys.modules)

    class LogFile(unittest.TestCase):
        def test_new_or_appended(self):
            with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
                path = os.path.join(d, "log.txt")
                for append, line in ((False, "one"), (True, "two"), (False, "three"), (True, "four")):
                    log = train_local.Log(path, append=append)
                    log(line)
                    log.f.close()
                with open(path, encoding="utf-8", newline="") as f:
                    self.assertEqual(f.read(), "three\nfour\n")

    class Files(unittest.TestCase):
        def test_no_banned_names_and_lf(self):
            for name in ("train_local.py", "test_train_resume.py"):
                with open(os.path.join(HERE, name), "rb") as f:
                    data = f.read()
                self.assertNotIn(b"\r", data, name)
                text = data.decode("utf-8").lower()
                for bad in (w[::-1] for w in ("eldrow", "semit kroy wen", "edom drah")):
                    self.assertNotIn(bad, text, name)
                self.assertIsNone(re.search(r"\bn" + "yt\\b", text), name)

    class TorchCases(unittest.TestCase):
        def test_child_passes(self):
            env = dict(os.environ, FIVELETTER_TORCH_CHILD="1", CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
            probe = subprocess.run([sys.executable, "-c", "import torch"], cwd=HERE, env=env,
                                   capture_output=True, text=True, timeout=300)
            if probe.returncode and "No module named 'torch'" in probe.stderr:
                self.skipTest("torch is not installed: the checkpoint cases did not run")
            got = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_train_resume"], cwd=HERE, env=env,
                                 capture_output=True, text=True, encoding="utf-8", timeout=900)
            report = got.stdout + got.stderr
            self.assertEqual(got.returncode, 0, "the checkpoint cases failed in the child:\n" + report[-6000:])
            ran = re.search(r"^Ran (\d+) tests?", report, re.M)
            self.assertTrue(ran and int(ran.group(1)) >= 26, report[-3000:])
            self.assertNotIn("skipped", report.strip().splitlines()[-1], report[-3000:])


# In the child: torch, on the CPU only.

if CHILD:
    import torch

    V, D = 12, 8  # the stand-in's vocabulary and width
    LOSS = re.compile(r"step (\d+)/(\d+) loss (\S+) lr (\S+)")

    class Crash(Exception):
        """The power going off."""

    class Backbone(torch.nn.Module):
        """The decoder's place: an embedding (frozen), a trainable low-rank pair with dropout in
        front, and a running mean over the positions, so the mask and the order matter."""

        def __init__(self, crash_at=None):
            super().__init__()
            self.emb = torch.nn.Embedding(V, D)
            self.emb.weight.requires_grad_(False)
            self.drop = torch.nn.Dropout(0.2)
            self.lora_A = torch.nn.Linear(D, 4, bias=False)
            self.lora_B = torch.nn.Linear(4, D, bias=False)
            self.calls, self.crash_at = 0, crash_at

        def forward(self, input_ids, attention_mask, use_cache):
            self.calls += 1
            if self.calls == self.crash_at:
                raise Crash(f"power cut at forward pass {self.calls}")
            h = self.emb(input_ids)
            h = h + self.lora_B(self.lora_A(self.drop(h)))
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            h = torch.cumsum(h * m, dim=1) / torch.cumsum(m, dim=1).clamp(min=1)
            return types.SimpleNamespace(last_hidden_state=torch.tanh(h))

    class Base(torch.nn.Module):
        def __init__(self, crash_at=None):
            super().__init__()
            self.model = Backbone(crash_at)
            self.lm_head = torch.nn.Linear(D, V)
            for p in self.lm_head.parameters():
                p.requires_grad_(False)

        def activation_checkpointing_disable(self):
            pass

        def save_pretrained(self, path):
            os.makedirs(path, exist_ok=True)
            torch.save(trained(self), os.path.join(path, "adapter.pt"))

    class Tok:
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [3 + ord(c) % (V - 3) for c in text]}

    def make_lm(crash_at=None, seed=11, **more):
        """A stand-in for LocalModel after lora(): seeded, then built, as the real one is. more sets
        other attributes, such as the LoRA settings (public, targets)."""
        torch.manual_seed(seed)
        base = Base(crash_at)
        return types.SimpleNamespace(torch=torch, model=base, base=base, tok=Tok(), device="cpu", bf16=False,
                                     base_rev="rev1", **more)

    def lora_settings(r=4, alpha=8, dropout=0.2):
        return types.SimpleNamespace(r=r, lora_alpha=alpha, lora_dropout=dropout)

    class Ticks:
        """train_local's time module, but its time() moves on by step at each reading and keeps them all."""

        def __init__(self, step=1.0):
            self.step, self.now, self.read = step, 5000.0, []

        def time(self):
            self.now += self.step
            self.read.append(self.now)
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    # train() as it was before there were checkpoints (git 65a96f1's fiveletter/train_local.py, run on
    # this stand-in with the defaults of run_args): its loss lines, final loss, and for each trained
    # matrix the sum and the sum of absolute values of its weights. A run never stopped must still
    # give these, so Models trained after checkpoints came in compare with those trained before.
    BEFORE_LOSSES = {10: ("2.5185", "2.86e-02"), 20: ("2.4808", "4.76e-03"), 22: ("2.5804", "0.00e+00")}
    BEFORE_FINAL = 2.5804
    BEFORE_SUMS = {"model.lora_A.weight": (2.2768108621, 8.1225021109),
                   "model.lora_B.weight": (-0.2173537915, 9.0669065272)}

    def trained(model):
        return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def examples(n=170, seed=3, bump=False):
        r = random.Random(seed)
        out = [([r.randrange(1, V) for _ in range(r.randint(2, 6))], [r.randrange(1, V) for _ in range(r.randint(1, 3))])
               for _ in range(n)]
        if bump:  # the same count, one token changed
            out[5] = (out[5][0], [(out[5][1][0] % (V - 1)) + 1] + out[5][1][1:])
        return out

    def run_args(**kw):
        a = dict(task="referee", format="spaced", mix=None, rows=None, epochs=2, batch=2, lr=0.05,
                 grad_checkpoint=True)
        a.update(kw)
        return argparse.Namespace(**a)

    # 170 rows, 2 a pass, 8 passes a step: 85 passes and 11 steps an epoch, 22 steps in all.
    TOTAL, PASSES = 22, 85

    def every(seconds):
        """A clock that moves on by seconds at each reading. With 15 minutes between checkpoints,
        every(1000) saves at each step and every(400) at every third."""
        now = [0.0]

        def clock():
            now[0] += seconds
            return now[0]

        return clock

    def train(lm, lines, path=None, clock=None, minutes=15.0, resume=True, args=None, ex=None):
        def log(*parts):
            lines.append(" ".join(str(p) for p in parts))

        with mock.patch.object(train_local, "_clock", clock or every(1000)):
            return train_local.train(lm, ex or examples(), args or run_args(), log, checkpoint=path,
                                     minutes=minutes, resume=resume)

    def losses(*sessions):
        """{step: (loss, lr)} from the loss lines of one or more sessions; a step logged twice must agree."""
        out = {}
        for lines in sessions:
            for line in lines:
                m = LOSS.search(line)
                if m:
                    got = (m.group(3), m.group(4))
                    if out.setdefault(int(m.group(1)), got) != got:
                        raise AssertionError(f"step {m.group(1)} logged as {out[int(m.group(1))]} and {got}")
        return out

    def setUpModule():
        global REF, REF_LINES, REF_FACTS, REF2
        REF_LINES = []
        lm = make_lm()
        REF_FACTS = train(lm, REF_LINES)  # no checkpoint: as before this change
        REF = trained(lm.model)
        lm2 = make_lm()
        train(lm2, [], args=run_args(lr=0.02))
        REF2 = trained(lm2.model)

    def tearDownModule():
        if torch.cuda.is_initialized():
            raise AssertionError("CUDA was started")

    class Case(unittest.TestCase):
        def setUp(self):
            self.dir = tempfile.mkdtemp()
            self.path = os.path.join(self.dir, train_local.CHECKPOINT)

        def tearDown(self):
            import shutil
            shutil.rmtree(self.dir, ignore_errors=True)

        def assertSameWeights(self, got, want=None):
            want = REF if want is None else want
            self.assertEqual(sorted(got), sorted(want))
            for n in want:
                self.assertTrue(torch.equal(got[n], want[n]), f"{n} differs")

        def crash(self, crash_at, clock=None, args=None, ex=None):
            """A session that stops at forward pass crash_at; its log lines."""
            lines = []
            with self.assertRaises(Crash):
                train(make_lm(crash_at), lines, self.path, clock=clock, args=args, ex=ex)
            return lines

    class Train(Case):
        def test_stand_in_draws_from_torch(self):
            # Dropout draws from torch's generator, so a resume that did not restore it would show.
            lm = make_lm()
            torch.rand(1)
            train(lm, [])
            self.assertFalse(all(torch.equal(a, b) for a, b in zip(trained(lm.model).values(), REF.values())))
            self.assertEqual((REF_FACTS["steps"], REF_FACTS["resumed"]), (TOTAL, 0))
            self.assertEqual(sorted(losses(REF_LINES)), [10, 20, 22])

        def test_trains_as_before_checkpoints(self):
            # REF is the reference of every other case here; this ties it to the code before this change.
            self.assertEqual(losses(REF_LINES), BEFORE_LOSSES)
            self.assertEqual(REF_FACTS["final_loss"], BEFORE_FINAL)
            self.assertEqual(sorted(REF), sorted(BEFORE_SUMS))
            for n, (total, size) in BEFORE_SUMS.items():
                self.assertAlmostEqual(REF[n].double().sum().item(), total, places=6, msg=n)
                self.assertAlmostEqual(REF[n].double().abs().sum().item(), size, places=6, msg=n)

        def test_checkpoints_change_nothing(self):
            for clock in (every(1000), every(400), every(1)):
                lines, lm = [], make_lm()
                facts = train(lm, lines, self.path, clock=clock)
                self.assertSameWeights(trained(lm.model))
                self.assertEqual(losses(lines), losses(REF_LINES))
                self.assertEqual({k: v for k, v in facts.items() if "second" not in k},
                                 {k: v for k, v in REF_FACTS.items() if "second" not in k})
                self.assertTrue(os.path.exists(self.path))  # the one after the last step
                os.remove(self.path)  # else the next run resumes from it
            saves = [x for x in lines if x.startswith("checkpoint at step")]  # every(1): only after the last step
            self.assertEqual(len(saves), 1)
            self.assertTrue(saves[0].startswith(f"checkpoint at step {TOTAL}/{TOTAL} "))
            # Without checkpoints the log is what it was before them, rows/s aside.
            rate = re.compile(r"[\d.]+ rows/s|in [\d.]+ s")
            self.assertEqual([rate.sub("", x) for x in REF_LINES],
                             [rate.sub("", x) for x in [l for l in lines if not l.startswith("checkpoint at")]])

        def test_saves_every_step_or_every_third(self):
            lines = []
            train(make_lm(), lines, self.path, clock=every(1000))
            self.assertEqual(sum(x.startswith("checkpoint at step") for x in lines), TOTAL)
            os.remove(self.path)
            lines = []
            train(make_lm(), lines, self.path, clock=every(400))
            steps = [int(re.search(r"step (\d+)/", x).group(1)) for x in lines if x.startswith("checkpoint at")]
            self.assertEqual(steps, [3, 6, 9, 12, 15, 18, 21, 22])
            os.remove(self.path)
            lines = []
            train(make_lm(), lines, self.path, clock=every(1000), minutes=0)
            self.assertFalse(any("checkpoint" in x for x in lines))

        def check_resume(self, crash_at, want_step, clock=None):
            first = self.crash(crash_at, clock)
            lines, lm = [], make_lm()
            facts = train(lm, lines, self.path, clock=clock)
            self.assertIn(f"at step {want_step}/{TOTAL}", "\n".join(x for x in lines if x.startswith("resumed")))
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(losses(first, lines), losses(REF_LINES))
            self.assertEqual((facts["steps"], facts["final_loss"], facts["resumed"]),
                             (TOTAL, REF_FACTS["final_loss"], 1))
            self.assertIn("resumed 1 time", lines[-1])
            return lm

        def test_resume_in_the_middle_of_a_step(self):
            # 24 passes make 3 steps; the power goes at pass 30, in the middle of the 4th.
            lm = self.check_resume(30, 3)
            self.assertEqual(lm.model.model.calls, 2 * PASSES - 24)

        def test_resume_at_the_end_of_an_epoch(self):
            # Pass 85 ends the epoch and step 11; the power goes at the first pass of the second epoch.
            lm = self.check_resume(PASSES + 1, 11)
            self.assertEqual(lm.model.model.calls, PASSES)

        def test_resume_twice_with_saves_far_apart(self):
            # Saves at every third step: the power goes in the second epoch, 2 steps after the last save
            # (pass 125 would end step 16; the last save was at step 15), then again in the next session.
            first = self.crash(PASSES + 40, every(400))
            second = []
            with self.assertRaises(Crash):
                train(make_lm(crash_at=30), second, self.path, clock=every(400))
            self.assertIn(f"at step 15/{TOTAL}", "\n".join(second))
            lines, lm = [], make_lm()
            facts = train(lm, lines, self.path, clock=every(400))
            self.assertIn(f"at step 18/{TOTAL}", "\n".join(lines))
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(losses(first, second, lines), losses(REF_LINES))
            self.assertEqual((facts["steps"], facts["resumed"]), (TOTAL, 2))

        def test_resume_after_the_last_step(self):
            train(make_lm(), [], self.path)
            lines, lm = [], make_lm(crash_at=1)  # any training pass would crash
            facts = train(lm, lines, self.path)
            self.assertIn("no training left", "\n".join(lines))
            self.assertSameWeights(trained(lm.model))
            self.assertEqual((facts["steps"], facts["final_loss"], facts["resumed"]),
                             (TOTAL, REF_FACTS["final_loss"], 1))
            self.assertGreater(facts["train_seconds"], 0)

        def test_a_session_stopped_before_its_first_save_counts(self):
            first = self.crash(40)  # saved at step 4
            second = []
            with self.assertRaises(Crash):  # resumes, then stops at its first pass, long before a save is due
                train(make_lm(crash_at=1), second, self.path, clock=every(1))
            self.assertIn("resume 1", "\n".join(second))
            lines, lm = [], make_lm()
            facts = train(lm, lines, self.path)
            resumed = "\n".join(x for x in lines if x.startswith("resumed"))
            self.assertIn(f"at step 4/{TOTAL}", resumed)
            self.assertIn("resume 2", resumed)
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(losses(first, lines), losses(REF_LINES))
            self.assertEqual((facts["steps"], facts["resumed"]), (TOTAL, 2))

        def saved(self, key="train_seconds"):
            return torch.load(self.path, weights_only=True)["counters"][key]

        def test_train_seconds_add_up(self):
            # Every reading of the clock moves it on by a second, so each session's seconds are known.
            one, two, three = Ticks(), Ticks(), Ticks()
            with mock.patch.object(train_local, "time", one):
                self.crash(PASSES + 1)  # its last save, after step 11, read the clock twice before the stop
            saved1 = self.saved()
            self.assertEqual(saved1, one.read[-2] - one.read[0])
            with mock.patch.object(train_local, "time", two):
                self.crash(30)  # resumed at step 11, saved after steps 12, 13 and 14, stopped in the 15th
            saved2 = self.saved()
            self.assertEqual(self.saved("step"), 14)
            self.assertEqual(saved2, saved1 + (two.read[-2] - two.read[0]))
            lines = []
            with mock.patch.object(train_local, "time", three):
                facts = train(make_lm(), lines, self.path)
            took = saved2 + (three.read[-1] - three.read[0])
            self.assertEqual(facts["train_seconds"], round(took, 1))
            self.assertEqual(facts["train_rows_per_second"], round(2 * 170 / took, 2))
            self.assertIn(f"in {took:.1f} s", lines[-1])
            # The rows/s logged while training counts the earlier sessions' rows and seconds alike:
            # by step 20, 170 rows of the first epoch and 9 steps of 16 of the second.
            rate = re.search(r"step 20/22 .* ([\d.]+) rows/s", "\n".join(lines)).group(1)
            self.assertIn(rate, {f"{314 / (saved2 + (t - three.read[0])):.1f}" for t in three.read})

        def test_another_run_is_ignored(self):
            for kw, ex, differs in (({"lr": 0.02}, None, "lr"), ({}, examples(bump=True), "examples_sha256"),
                                    ({"epochs": 3}, None, "epochs"), ({"format": "plain"}, None, "format")):
                with self.subTest(differs=differs):
                    self.crash(40, args=run_args(**kw), ex=ex)
                    lines, lm = [], make_lm()
                    facts = train(lm, lines, self.path)
                    self.assertIn(f"differs in {differs}); ignored, training from the start", "\n".join(lines))
                    self.assertSameWeights(trained(lm.model))
                    self.assertEqual(facts["resumed"], 0)
            # And the other way: a checkpoint of the lr 0.05 run does not resume an lr 0.02 run.
            os.remove(self.path)
            self.crash(40)
            lm = make_lm()
            train(lm, [], self.path, args=run_args(lr=0.02))
            self.assertSameWeights(trained(lm.model), REF2)

        def test_another_recipe_is_another_run(self):
            # The same command after this file's recipe changed must not go on half with each recipe.
            for name, value, differs in (("EFFECTIVE_BATCH", 8, "effective_batch"),
                                         ("WARMUP_SHARE", 0.15, "warmup_share"),
                                         ("TRAIN_SEED", 8, "train_seed")):
                with self.subTest(differs=differs):
                    self.crash(40)
                    lines = []
                    with mock.patch.object(train_local, name, value):
                        facts = train(make_lm(), lines, self.path)
                    self.assertIn(f"differs in {differs}); ignored, training from the start", "\n".join(lines))
                    self.assertEqual(facts["resumed"], 0)
                    os.remove(self.path)
            for more, differs in (({"public": lora_settings(alpha=16)}, "lora_alpha"),
                                  ({"public": lora_settings(r=8)}, "lora_r"),
                                  ({"public": lora_settings(dropout=0.1)}, "lora_dropout"),
                                  ({"targets": ["lora_A"]}, "lora_targets")):
                with self.subTest(differs=differs):
                    with self.assertRaises(Crash):
                        train(make_lm(40, public=lora_settings(), targets=["lora_B", "lora_A"]), [], self.path)
                    lines, lm = [], make_lm(**dict({"public": lora_settings(), "targets": ["lora_A", "lora_B"]},
                                                   **more))
                    facts = train(lm, lines, self.path)
                    self.assertIn(f"differs in {differs}); ignored, training from the start", "\n".join(lines))
                    self.assertSameWeights(trained(lm.model))
                    self.assertEqual(facts["resumed"], 0)
                    os.remove(self.path)
            # The same settings, the targets in another order: the same run.
            with self.assertRaises(Crash):
                train(make_lm(40, public=lora_settings(), targets=["lora_B", "lora_A"]), [], self.path)
            lines, lm = [], make_lm(public=lora_settings(), targets=["lora_A", "lora_B"])
            facts = train(lm, lines, self.path)
            self.assertEqual(facts["resumed"], 1)
            self.assertSameWeights(trained(lm.model))

        def test_broken_counters_undo_the_shuffle_state(self):
            # A checkpoint in the second epoch holds the second epoch's shuffle state. When the counters
            # fail after that state was loaded, a fresh run must still shuffle the first epoch as before.
            self.crash(PASSES + 40)
            state = torch.load(self.path, weights_only=True)
            self.assertNotEqual(tuple(state["counters"]["epoch_rng"][1]),
                                random.Random(train_local.TRAIN_SEED).getstate()[1])
            state["counters"]["epoch"] = "a"
            torch.save(state, self.path)
            lines, lm = [], make_lm()
            facts = train(lm, lines, self.path)
            self.assertIn("cannot be used", "\n".join(x for x in lines if x.startswith("checkpoint")))
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(facts["resumed"], 0)

        def test_unreadable_or_torn_is_ignored(self):
            train(make_lm(), [], self.path)
            with open(self.path, "rb") as f:
                whole = f.read()
            for name, data, said in (("torn", whole[: len(whole) // 2], "cannot be read"),
                                     ("empty", b"", "cannot be read"),
                                     ("garbage", b"not a checkpoint at all", "cannot be read")):
                with self.subTest(name):
                    with open(self.path, "wb") as f:
                        f.write(data)
                    lines, lm = [], make_lm()
                    facts = train(lm, lines, self.path)
                    self.assertIn(f"checkpoint {self.path} {said}", "\n".join(lines))
                    self.assertSameWeights(trained(lm.model))
                    self.assertEqual(facts["resumed"], 0)

        def test_not_ours_or_broken_inside_is_ignored(self):
            self.crash(40)
            with open(self.path, "rb") as f:
                good = f.read()
            cases = (
                ("not ours", lambda s: s.clear() or s.update({"format": 1}), "is not one this script wrote"),
                ("other format", lambda s: s.update({"format": 99}), "is not one this script wrote"),
                ("no counter", lambda s: s["counters"].pop("seen"), "is not one this script wrote"),
                ("other weights", lambda s: s["weights"].pop(sorted(s["weights"])[0]), "cannot be used"),
                ("other shape", lambda s: s["weights"].update(
                    {k: torch.zeros(3) for k in s["weights"]}), "cannot be used"),
                ("bad optimizer", lambda s: s["optimizer"].update({"param_groups": []}), "cannot be used"),
                # Fails after the optimizer, scheduler and torch's generator were loaded: all of it must
                # be undone. (test_broken_counters_undo_the_shuffle_state fails later still.)
                ("bad shuffle state", lambda s: s["counters"].update({"epoch_rng": "x"}), "cannot be used"),
            )
            for name, fn, said in cases:
                with self.subTest(name):
                    state = torch.load(io.BytesIO(good), weights_only=True)
                    fn(state)
                    torch.save(state, self.path)
                    lines, lm = [], make_lm()
                    facts = train(lm, lines, self.path)
                    self.assertIn(said, "\n".join(x for x in lines if x.startswith("checkpoint")))
                    self.assertSameWeights(trained(lm.model))
                    self.assertEqual(facts["resumed"], 0)

        def test_a_failed_save_is_a_warning(self):
            os.makedirs(self.path + ".tmp")  # the file cannot be written: a folder is in its place
            lines, lm = [], make_lm()
            facts = train(lm, lines, self.path)
            self.assertEqual(sum(x.startswith("warning: checkpoint not saved") for x in lines), TOTAL)
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(facts["steps"], TOTAL)
            self.assertFalse(os.path.exists(self.path))
            os.rmdir(self.path + ".tmp")

            def disk_full(*a, **kw):
                raise OSError(28, "No space left on device")

            lines, lm = [], make_lm()
            with mock.patch.object(torch, "save", disk_full):
                facts = train(lm, lines, self.path)
            self.assertIn("No space left on device", lines[-2])
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(facts["steps"], TOTAL)
            self.assertEqual(os.listdir(self.dir), [])  # the half-written file is gone too

        def test_a_failed_rename_keeps_the_last_checkpoint(self):
            self.crash(40)
            before = torch.load(self.path, weights_only=True)["counters"]["step"]

            def locked(*a, **kw):
                raise PermissionError(13, "The process cannot access the file")

            lines = []
            with mock.patch.object(train_local.os, "replace", locked), self.assertRaises(Crash):
                train(make_lm(crash_at=60), lines, self.path)
            self.assertTrue(any(x.startswith("warning: checkpoint not saved") for x in lines))
            self.assertEqual(torch.load(self.path, weights_only=True)["counters"]["step"], before)
            self.assertFalse(os.path.exists(self.path + ".tmp"))
            lines, lm = [], make_lm()
            train(lm, lines, self.path)
            self.assertIn(f"at step {before}/{TOTAL}", "\n".join(lines))
            self.assertSameWeights(trained(lm.model))

        def test_no_resume(self):
            self.crash(40)
            lines, lm = [], make_lm()
            facts = train(lm, lines, self.path, resume=False)
            self.assertFalse(any(x.startswith("resumed") for x in lines))
            self.assertSameWeights(trained(lm.model))
            self.assertEqual(facts["resumed"], 0)
            self.assertEqual(torch.load(self.path, weights_only=True)["counters"]["step"], TOTAL)

        def test_saved_on_the_cpu_and_small(self):
            train(make_lm(), [], self.path)
            state = torch.load(self.path, weights_only=True)
            self.assertEqual(set(state), set(train_local.CHECKPOINT_KEYS))
            self.assertEqual(set(state["counters"]), set(train_local.COUNTER_KEYS))
            self.assertEqual(sorted(state["weights"]), sorted(REF))
            self.assertIsNone(state["cuda_rng"])
            self.assertEqual(state["fingerprint"]["rows"], 170)

    # main(), with the stand-in in place of LocalModel and a few made-up referee rows.

    class FakeLocalModel:
        crash_at = None  # the forward pass at which the next model built stops
        crash_scoring = False
        built = []

        def __init__(self, log=print, seed=None):
            if seed is not None:
                random.seed(seed)
                torch.manual_seed(seed)
            self.torch, self.log, self.device, self.bf16, self.base_rev = torch, log, "cpu", False, "rev1"
            self.tok, self.end_id = Tok(), 1
            self.base = self.model = Base(FakeLocalModel.crash_at)
            FakeLocalModel.built.append(self)

        def prompt_ids(self, system, user):
            return [2] + self.tok(user)["input_ids"]

        def answer_ids(self, output):
            return self.tok(output)["input_ids"] + [self.end_id]

        def lora(self, grad_checkpoint=True):
            return self.model

        def to_device(self):
            self.model.eval()

        def generate_all(self, key, prompts, eval_batch=32, eval_tokens=4096):
            if FakeLocalModel.crash_scoring:
                raise Crash("power cut while scoring")
            time.sleep(0.05)  # main divides by the scoring time
            return ["00000"] * len(prompts), 0

    R = random.Random(9)
    TRAIN_ROWS = [{"id": f"t{i}", "input": "".join(R.choice("abcdef") for _ in range(R.randint(2, 6))),
                   "output": "".join(R.choice("012") for _ in range(5))} for i in range(40)]
    EVAL_ROWS = [{"id": f"e{i}", "input": "abc", "output": "10000", "marks": "10000", "kind": "k"} for i in range(4)]
    MAIN_STEPS = 6  # 40 rows, 2 a pass, 8 passes a step: 3 steps an epoch

    def run_main(out, *extra, crash_at=None, crash_scoring=False):
        """Run main() into out; (score.json, log.txt, the trained weights)."""
        FakeLocalModel.crash_at, FakeLocalModel.crash_scoring = crash_at, crash_scoring
        argv = ["--task", "referee", "--format", "spaced", "--rows", "40", "--batch", "2", "--lr", "0.05",
                "--out", out, *extra]
        FakeLocalModel.built = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(train_local, "LocalModel", FakeLocalModel))
            stack.enter_context(mock.patch.object(train_local, "read_rows", lambda task, which: EVAL_ROWS))
            stack.enter_context(mock.patch.object(train_local, "train_rows_for",
                                                  lambda task, n, mix=None: TRAIN_ROWS[:n]))
            stack.enter_context(mock.patch.object(
                train_local, "upload_rows",
                lambda task, fmt, rows: [{"id": r["id"], "input": r["input"], "output": r["output"]} for r in rows]))
            stack.enter_context(mock.patch.object(train_local, "_clock", every(1000)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            try:
                train_local.main(argv)
            finally:
                for lm in FakeLocalModel.built:  # main never closes its log; Windows will not delete an open file
                    lm.log.f.close()
        with open(os.path.join(out, "score.json"), encoding="utf-8") as f:
            result = json.load(f)
        with open(os.path.join(out, "log.txt"), encoding="utf-8") as f:
            text = f.read()
        return result, text, trained(FakeLocalModel.built[-1].model)

    class Main(Case):
        @classmethod
        def setUpClass(cls):
            with tempfile.TemporaryDirectory() as d:
                cls.ref_score, cls.ref_log, cls.ref = run_main(d)
                cls.ref_files = sorted(os.listdir(d))

        def crashed(self, *extra, **kw):
            """A session of main() that stops part way; its log.txt."""
            with self.assertRaises(Crash):
                run_main(self.dir, *extra, **kw)
            self.assertFalse(os.path.exists(os.path.join(self.dir, "score.json")))
            with open(os.path.join(self.dir, "log.txt"), encoding="utf-8") as f:
                return f.read()

        def test_reference(self):
            run = self.ref_score["run"]
            self.assertEqual((run["steps"], run["resumed"]), (MAIN_STEPS, 0))
            self.assertEqual(self.ref_files, ["adapter", "log.txt", "predictions.jsonl", "score.json"])
            self.assertIn("removed ", self.ref_log)
            self.assertNotIn("started again", self.ref_log)

        def test_restart_while_training(self):
            first = self.crashed(crash_at=25)  # pass 25 is in the second epoch
            self.assertTrue(os.path.exists(self.path))
            result, text, got = run_main(self.dir)
            self.assertTrue(text.startswith(first))  # appended, not truncated
            self.assertEqual((first.count("args:"), text.count("args:")), (1, 2))
            self.assertIn("started again", text[len(first):])
            self.assertIn(f"resumed from {self.path} at step 3/{MAIN_STEPS}", text)
            self.assertSameWeights(got, self.ref)
            self.assertEqual(losses(text.splitlines()), losses(self.ref_log.splitlines()))
            run = result["run"]
            self.assertEqual((run["steps"], run["resumed"], run["final_loss"]),
                             (MAIN_STEPS, 1, self.ref_score["run"]["final_loss"]))
            self.assertFalse(os.path.exists(self.path))
            self.assertEqual(sorted(os.listdir(self.dir)), self.ref_files)

        def test_restart_while_scoring(self):
            self.crashed(crash_scoring=True)
            self.assertTrue(os.path.exists(self.path))
            result, text, got = run_main(self.dir, crash_at=1)  # any training pass would crash
            self.assertIn("no training left", text)
            self.assertSameWeights(got, self.ref)
            self.assertEqual((result["run"]["steps"], result["run"]["resumed"]), (MAIN_STEPS, 1))
            self.assertFalse(os.path.exists(self.path))

        def test_checkpoint_gone_only_after_score(self):
            calls = []
            real_remove = os.remove

            def remove(path):
                calls.append((os.path.basename(path), os.path.exists(os.path.join(self.dir, "score.json"))))
                return real_remove(path)

            with mock.patch.object(train_local.os, "remove", remove):
                run_main(self.dir)
            self.assertIn((train_local.CHECKPOINT, True), calls)
            self.assertTrue(all(score_there for _, score_there in calls))

        def test_score_whole_or_not_at_all(self):
            # The power goes while score.json is written: there is no score.json (the queue would skip
            # the run), and the checkpoint is still there, so the same command scores it again.
            real_replace = os.replace

            def cut(src, dst):
                if os.path.basename(dst) == "score.json":
                    raise Crash("power cut while writing score.json")
                return real_replace(src, dst)

            with mock.patch.object(train_local.os, "replace", cut):
                self.crashed()
            self.assertTrue(os.path.exists(self.path))
            self.assertFalse(os.path.exists(os.path.join(self.dir, "score.json.tmp")))
            result, text, got = run_main(self.dir, crash_at=1)  # any training pass would crash
            self.assertIn("no training left", text)
            self.assertSameWeights(got, self.ref)
            self.assertEqual(result["run"]["resumed"], 1)
            self.assertFalse(os.path.exists(self.path))
            self.assertEqual(sorted(os.listdir(self.dir)), self.ref_files)

        def test_no_resume(self):
            first = self.crashed(crash_at=25)
            result, text, got = run_main(self.dir, "--no-resume")
            self.assertEqual((first.count("args:"), text.count("args:")), (1, 1))  # a new log
            self.assertIn(f"--no-resume: {self.path} is not read", text)
            self.assertNotIn("resumed from", text)
            self.assertEqual(result["run"]["resumed"], 0)
            self.assertSameWeights(got, self.ref)
            self.assertFalse(os.path.exists(self.path))

        def test_no_checkpoints(self):
            first = self.crashed("--checkpoint-minutes", "0", crash_at=25)
            self.assertFalse(os.path.exists(self.path))
            result, text, got = run_main(self.dir, "--checkpoint-minutes", "0")
            self.assertNotIn("started again", text)
            self.assertEqual((first.count("args:"), text.count("args:")), (1, 1))  # a new log
            self.assertEqual(result["run"]["resumed"], 0)
            self.assertSameWeights(got, self.ref)


if __name__ == "__main__":
    unittest.main()
