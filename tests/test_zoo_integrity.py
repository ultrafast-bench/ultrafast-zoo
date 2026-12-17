#!/usr/bin/env python3
"""Offline CPU integrity test suite for Ultrafast-Zoo."""
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS = {
    "openai_sk": re.compile(r"(?<![A-Za-z0-9_-])sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}"),
    "google_aiza": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "github_tok": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    "aws_akid": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "hf_tok": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "bearer": re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
    "priv_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


class TestUltrafastZooIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ROOT / "catalog" / "zoo.json").read_text())
        cls.traj_index = json.loads((ROOT / "trajectories" / "index.json").read_text())

    def test_catalog_counts_and_unique_slugs(self):
        arts = self.catalog["artifacts"]
        self.assertEqual(len(arts), 18)
        self.assertEqual(self.catalog["published_project_page_artifacts"], 18)
        self.assertEqual(len({a["slug"] for a in arts}), 18)
        self.assertEqual(len({a["short_commit"] for a in arts}), 18)
        self.assertTrue((ROOT / "catalog" / "zoo.csv").is_file())

    def test_no_runtime_bundles_distributed_and_pack_engine_cli(self):
        # Enforce no-bundle release policy: zero .bundle files anywhere in public repo
        self.assertEqual(list(ROOT.rglob("*.bundle")), [], "Public repo must not distribute .bundle runtime files")
        self.assertFalse(self.catalog.get("bundles_distributed", True))
        for a in self.catalog["artifacts"]:
            self.assertIsNone(a.get("bundle"))

        # Test end-to-end BYO-engine packaging (`pack_engine.py pack/list/verify`) on synthetic runtimes
        with tempfile.TemporaryDirectory(prefix="ufz-pack-test-") as tmp:
            tmp_p = Path(tmp)
            out_dir = tmp_p / "my_engines"
            for slug, helper_file in [("starter", "base_helper.py"), ("my-opt", "fused_ops.py")]:
                rt = tmp_p / slug
                (rt / "engine").mkdir(parents=True)
                (rt / "engine" / "blocks.py").write_text(f"# {slug} blocks\n", encoding="utf-8")
                (rt / "engine" / "tail.py").write_text("# limit_commit_at_eos stub\n", encoding="utf-8")
                (rt / "engine" / "server.py").write_text("import time\ntime.sleep(0.2)\n", encoding="utf-8")
                (rt / "engine" / helper_file).write_text("X = 1\n", encoding="utf-8")
                (rt / "env.sh").write_text("export FOO=1\n", encoding="utf-8")
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "studio" / "scripts" / "pack_engine.py"),
                        "pack",
                        "--runtime-dir", str(rt),
                        "--slug", slug,
                        "--name", f"Test {slug}",
                        "--out-dir", str(out_dir),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            lst = subprocess.run(
                [sys.executable, str(ROOT / "studio" / "scripts" / "pack_engine.py"), "list", "--bundles-dir", str(out_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("starter", lst.stdout)
            self.assertIn("my-opt", lst.stdout)
            subprocess.run(
                [sys.executable, str(ROOT / "studio" / "scripts" / "pack_engine.py"), "verify", "--bundles-dir", str(out_dir)],
                check=True,
                capture_output=True,
                text=True,
            )

            # Test Ultrafast-Bench Harbor trial & job ingestion (`import-job` + `reward.json` + starter repo root)
            ufb_repo = tmp_p / "ultrafast-bench"
            starter_rt = ufb_repo / "starter" / "runtime"
            (starter_rt / "engine").mkdir(parents=True)
            for fname, body in [
                ("engine/blocks.py", "# starter\n"),
                ("engine/tail.py", "# limit_commit_at_eos stub\n"),
                ("engine/server.py", "import time\n"),
                ("env.sh", "export STARTER=1\n"),
            ]:
                (starter_rt / fname).write_text(body, encoding="utf-8")

            job_dir = ufb_repo / "runs" / "run1"
            for tname, qual, speedup in [
                ("dpsk-v41f-single-stream-decode__good1", 1, 1.875),
                ("dpsk-v41f-single-stream-decode__bad1", 0, 0.0),
            ]:
                td = job_dir / tname
                task_rt = td / "artifacts" / "task"
                (task_rt / "engine").mkdir(parents=True)
                (task_rt / "engine" / "blocks.py").write_text(f"# {tname}\n", encoding="utf-8")
                (task_rt / "engine" / "tail.py").write_text("# limit_commit_at_eos stub\n", encoding="utf-8")
                (task_rt / "engine" / "server.py").write_text("import time\n", encoding="utf-8")
                (task_rt / "env.sh").write_text("export OPT=1\n", encoding="utf-8")
                vdir = td / "verifier" / "logs" / "verifier"
                vdir.mkdir(parents=True)
                (vdir / "reward.json").write_text(
                    json.dumps({"qualified": qual, "speedup_geomean": speedup}),
                    encoding="utf-8",
                )

            imp_dir = tmp_p / "imported_engines"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "studio" / "scripts" / "pack_engine.py"),
                    "import-job",
                    "--ufb-job", str(job_dir),
                    "--ufb-repo", str(ufb_repo),
                    "--out-dir", str(imp_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            imp_cat = json.loads((imp_dir / "catalog.json").read_text(encoding="utf-8"))
            slugs = [a["slug"] for a in imp_cat["artifacts"]]
            self.assertIn("starter", slugs)
            self.assertIn("run1-good1", slugs)
            self.assertNotIn("run1-bad1", slugs)
            good_entry = next(a for a in imp_cat["artifacts"] if a["slug"] == "run1-good1")
            self.assertAlmostEqual(good_entry["verifier"]["speedup_geomean"], 1.875, places=3)
            self.assertTrue(good_entry["verifier"]["qualified"])

            # Verify --ufb-site TOML & --ufb-trial integration in serve_demo.sh and serve_hotswap.sh
            site_toml = ufb_repo / "configs" / "sites" / "my-host.toml"
            site_toml.parent.mkdir(parents=True)
            site_toml.write_text(
                'hostnames = ["my-host"]\n\n[mounts.dsv41f]\n'
                'USB_HOST_CKPT = "/tmp/ufb_ckpt"\n'
                'USB_HOST_WCACHE = "/tmp/ufb_wcache"\n'
                'USB_HOST_REF = "/tmp/ufb_ref"\n'
                'USB_HOST_CUBINS = "/tmp/ufb_cubins"\n',
                encoding="utf-8",
            )
            res_trial = subprocess.run(
                [
                    "bash",
                    str(ROOT / "studio" / "scripts" / "serve_demo.sh"),
                    "--ufb-trial", str(job_dir / "dpsk-v41f-single-stream-decode__good1"),
                    "--ufb-site", str(site_toml),
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("/artifacts/task:/user_runtime:ro", res_trial.stdout)
            self.assertIn("/tmp/ufb_ckpt:/data/ckpt:ro", res_trial.stdout)
            self.assertIn("/tmp/ufb_wcache:/data/weights_cache:ro", res_trial.stdout)

            res_hs = subprocess.run(
                [
                    "bash",
                    str(ROOT / "studio" / "scripts" / "serve_hotswap.sh"),
                    "--bundles-dir", str(imp_dir),
                    "--ufb-site", str(site_toml),
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("/tmp/ufb_ckpt:/data/ckpt:ro", res_hs.stdout)
            self.assertIn("STUDIO_HOTSWAP=1", res_hs.stdout)

    def test_device_eos_patch_file_and_cli_help(self):
        patch_path = ROOT / "artifacts" / "patches" / "device-eos.patch"
        self.assertTrue(patch_path.is_file())
        self.assertIn("limit_commit_at_eos", patch_path.read_text(encoding="utf-8"))
        # Verify test_eos.py help parses cleanly (even if torch is not installed, only test CLI if torch present)
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in test Python")
        res = subprocess.run(
            [sys.executable, str(ROOT / "artifacts" / "patches" / "test_eos.py"), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--runtime-dir", res.stdout)

    def test_trajectories_index_hashes_and_links(self):
        trajs = self.traj_index["trajectories"]
        self.assertEqual(len(trajs), 24)
        self.assertEqual(len(trajs), self.traj_index["total_trajectories"])
        self.assertEqual(len({t["id"] for t in trajs}), len(trajs))
        for field in ("raw_bytes", "gzip_bytes"):
            self.assertEqual(sum(t[field] for t in trajs), self.traj_index["total_" + field])
        art_slugs = {a["slug"] for a in self.catalog["artifacts"]}
        for t in trajs:
            p = ROOT / t["path"]
            self.assertTrue(p.is_file(), f"Missing trajectory {p}")
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(digest, t["gzip_sha256"], f"SHA mismatch for {p}")
            for slug in t["linked_artifacts"]:
                self.assertIn(slug, art_slugs, f"Unknown linked artifact {slug}")
            # Verify full decompressed trajectory is non-empty, strict JSON/JSONL, and secret-free
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
                full_text = f.read()
            self.assertTrue(len(full_text) > 0)
            if t["format"] == "atif-json":
                obj = json.loads(full_text)
                self.assertIn("steps", obj)
            else:
                for ln_no, ln in enumerate(full_text.splitlines(), 1):
                    if ln.strip():
                        json.loads(ln)
            for sname, rx in SECRET_PATTERNS.items():
                self.assertIsNone(rx.search(full_text), f"Secret {sname} in {t['id']}")

    def test_deepseek_1214_max_continuation(self):
        prefix = "deepseek-v4.1-flash-1214-max-24h-seg"
        logs = {t["id"]: t for t in self.traj_index["trajectories"] if t["id"].startswith(prefix)}
        self.assertEqual(set(logs), {prefix + "1", prefix + "2"})
        for t in logs.values():
            path = ROOT / t["path"]
            self.assertEqual(path.stat().st_size, t["gzip_bytes"])
            raw = gzip.decompress(path.read_bytes())
            self.assertEqual(len(raw), t["raw_bytes"])
            events = [json.loads(line) for line in raw.splitlines()]
            self.assertEqual(len(events), t["records"])
            self.assertEqual(sum(e["type"] == "session" for e in events), t["source_parts"])
            self.assertCountEqual(
                [e["callId"] for e in events if e["type"] == "tool_call"],
                [e["callId"] for e in events if e["type"] == "tool_result"],
            )
            self.assertEqual(t["milestones"], logs[prefix + "1"]["milestones"])
        data = json.loads((ROOT / logs[prefix + "1"]["milestones"]).read_text())
        points = data["checkpoints"]
        self.assertEqual([p["hours"] for p in points], [8, 16, 24])
        self.assertEqual([p["trajectory_id"] for p in points], [prefix + s for s in "122"])
        suites = data["continuation_self_checks"]
        self.assertEqual(len(suites), 12)
        before_cutoff = [s for s in suites if s["hours"] <= 16]
        self.assertEqual(max(before_cutoff, key=lambda s: s["hours"])["suite"], points[1]["suite"])
        self.assertEqual(data["contexts"], [1242, 8192, 32768, 131072])
        self.assertEqual(data["accept_length"], 3.5)
        for p in points:
            self.assertEqual(p["checks_passed"], 11)
            self.assertEqual(len(p["ms"]), 4)
            self.assertAlmostEqual(p["page_tps"], sum(3500 / x for x in p["ms"]) / 4)
            for metric, starter in (("page_speedup", "page_starter_ms"), ("verifier_reward", "verifier_starter_ms")):
                self.assertAlmostEqual(p[metric], geometric_mean(x / y for x, y in zip(data[starter], p["ms"])))

    def test_gpt_6_3_astra_continuation(self):
        prefix = "gpt-6.3-astra-high-seg"
        logs = {t["id"]: t for t in self.traj_index["trajectories"] if t["id"].startswith(prefix)}
        self.assertEqual(set(logs), {prefix + "1", prefix + "2", prefix + "3"})
        for t in logs.values():
            self.assertEqual(t["format"], "codex-rollout-jsonl")
            self.assertEqual(t["linked_artifacts"], ["gpt-6.3-astra-24h"])
            path = ROOT / t["path"]
            self.assertEqual(path.stat().st_size, t["gzip_bytes"])
            raw = gzip.decompress(path.read_bytes())
            self.assertEqual(len(raw), t["raw_bytes"])
            self.assertEqual(sum(1 for ln in raw.splitlines() if ln.strip()), t["records"])
            self.assertNotIn(b"encrypted_content", raw)
            self.assertNotIn(b"creator_user_id", raw)
        mpath = ROOT / logs[prefix + "1"]["milestones"]
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        cps = {c["snapshot"]: c for c in mdata["checkpoints"]}
        self.assertIn("apex96v04", cps)
        self.assertEqual(cps["apex96v04"]["hours"], 24.0)
        self.assertAlmostEqual(cps["apex96v04"]["verifier_reward"], 2.1913, delta=0.001)
        self.assertIn("apex884v00", cps)
        self.assertAlmostEqual(cps["apex884v00"]["verifier_reward"], 2.2379, delta=0.001)

    def test_publish_hygiene_no_local_paths_or_secrets(self):
        patterns = [r"/mnt/|/root/project|/local_models/"]
        extra = os.environ.get("UFZ_EXTRA_DISALLOWED_REGEX", "").strip()
        if extra:
            patterns.append(extra)
        disallowed = re.compile("|".join(f"(?:{pat})" for pat in patterns), re.IGNORECASE)
        # Check all non-binary tracked files (excluding this test file and __pycache__)
        self_path = Path(__file__).resolve()
        for p in sorted(ROOT.rglob("*")):
            if ".git" in p.parts or "__pycache__" in p.parts or not p.is_file() or p.resolve() == self_path:
                continue
            if p.suffix in (".gz", ".bundle", ".png", ".jpg", ".webp", ".gif", ".webm", ".mp4", ".ico", ".pyc"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = disallowed.search(txt)
            if m is not None:
                self.fail(f"Disallowed publish string {m.group(0)!r} in {p.relative_to(ROOT)}")
            for sname, rx in SECRET_PATTERNS.items():
                self.assertIsNone(rx.search(txt), f"Secret {sname} in {p.relative_to(ROOT)}")

        # Check the full decompressed text of each trajectory
        for t in self.traj_index["trajectories"]:
            p = ROOT / t["path"]
            with gzip.open(p, "rt", encoding="utf-8") as f:
                txt = f.read()
            m = disallowed.search(txt)
            if m is not None:
                self.fail(f"Disallowed publish string {m.group(0)!r} in {t['path']}")

    def test_verifier_reports_present(self):
        for a in self.catalog["artifacts"]:
            v = a.get("verifier")
            if v and v.get("report_dir"):
                rdir = ROOT / v["report_dir"]
                self.assertTrue((rdir / "reward.json").is_file(), f"Missing reward.json for {a['slug']}")
                self.assertTrue((rdir / "all.report.md").is_file(), f"Missing all.report.md for {a['slug']}")

    def test_studio_raw_results_and_report_build(self):
        raw_files = sorted((ROOT / "studio" / "results" / "raw").glob("*.jsonl"))
        self.assertEqual(len(raw_files), 18)
        subprocess.run(
            [sys.executable, str(ROOT / "studio" / "scripts" / "verify_results.py"), *[str(p) for p in raw_files]],
            check=True,
            capture_output=True,
            text=True,
        )
        # Verify Studio adapter & prompts exist
        for rel in [
            "docs/neocloud_comparison.md",
            "studio/adapter/prefix_cache.py",
            "studio/adapter/responses_api.py",
            "studio/adapter/sglang_prefill_graph.py",
            "studio/adapter/vision_runtime.py",
            "studio/adapter/server.py",
            "studio/adapter/serving_raw.py",
            "studio/adapter/serving_engine.py",
            "studio/adapter/studio/index.html",
            "studio/adapter/studio/studio.js",
            "studio/scripts/pack_engine.py",
            "studio/scripts/demo_multimodal_multiturn.py",
            "studio/scripts/test_responses_api.py",
            "studio/scripts/smoke_hotswap_web.py",
            "studio/scripts/verify_correctness.py",
            "studio/results/comparison_1214.md",
            "studio/results/comparison_1214.json",
            "studio/results/correctness_1214.md",
            "studio/results/correctness_1214.json",
            "studio/prompts/context1242.txt",
            "studio/prompts/workloads.json",
        ]:
            self.assertTrue((ROOT / rel).is_file(), f"Missing {rel}")
        comp1214 = json.loads((ROOT / "studio/results/comparison_1214.json").read_text())
        self.assertIn("neon-24h-v38-wob-ke12", comp1214["candidates"])
        corr = json.loads((ROOT / "studio/results/correctness_1214.json").read_text())
        self.assertIn("starter", corr["results"])
        self.assertIn("neon-24h-v38-wob-ke12", corr["results"])
        subprocess.run(
            [sys.executable, str(ROOT / "studio/scripts/verify_correctness.py"), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn('id="runtime-switcher"', (ROOT / "studio/adapter/studio/index.html").read_text())
        self.assertIn("https://github.com/NaiveAI-Labs/NaiveRT", (ROOT / "studio/adapter/studio/index.html").read_text())
        self.assertIn("https://github.com/NaiveAI-Labs/NaiveRT", (ROOT / "README.md").read_text())
        self.assertIn("https://github.com/NaiveAI-Labs/NaiveRT", (ROOT / "studio/README.md").read_text())
        self.assertIn("initHotSwapSwitcher", (ROOT / "studio/adapter/studio/studio.js").read_text())

    def test_serve_demo_dry_run(self):
        # 1. Direct --runtime-dir mode (default: device-EOS enabled + prefix cache + prefill graph + 2ms poll)
        with tempfile.TemporaryDirectory(prefix="ufz-rt-dry-") as tmp:
            rt = Path(tmp) / "my_runtime"
            (rt / "engine").mkdir(parents=True)
            (rt / "engine" / "blocks.py").write_text("# blocks\n")
            res = subprocess.run(
                [
                    "bash",
                    str(ROOT / "studio" / "scripts" / "serve_demo.sh"),
                    "--runtime-dir", str(rt),
                    "--label", "my-opt",
                    "--ckpt-dir", "/tmp/ckpt",
                    "--weights-cache", "/tmp/wcache",
                    "--ref-dir", "/tmp/ref",
                    "--cubin-dir", "/tmp/cubins",
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("STUDIO_LABEL=my-opt", res.stdout)
            self.assertIn("STUDIO_RUNTIME_MOUNT=/user_runtime", res.stdout)
            self.assertIn("STUDIO_STOP_AT_EOS=1", res.stdout)
            self.assertIn("STUDIO_PREFIX_CACHE=1", res.stdout)
            self.assertIn("STUDIO_PREFILL_GRAPH=1", res.stdout)
            self.assertIn("STUDIO_INBOX_POLL_S=0.002", res.stdout)
            self.assertIn("container_entry.sh", res.stdout)

            # Explicit opt-out: --no-device-eos / --no-prefix-cache / --no-prefill-graph
            res_off = subprocess.run(
                [
                    "bash",
                    str(ROOT / "studio" / "scripts" / "serve_demo.sh"),
                    "--runtime-dir", str(rt),
                    "--no-device-eos",
                    "--no-prefix-cache",
                    "--no-prefill-graph",
                    "--ckpt-dir", "/tmp/ckpt",
                    "--weights-cache", "/tmp/wcache",
                    "--ref-dir", "/tmp/ref",
                    "--cubin-dir", "/tmp/cubins",
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("STUDIO_STOP_AT_EOS=0", res_off.stdout)
            self.assertIn("STUDIO_PREFIX_CACHE=0", res_off.stdout)
            self.assertIn("STUDIO_PREFILL_GRAPH=0", res_off.stdout)

        # Verify container_entry.sh syntax and patch hook
        subprocess.run(["bash", "-n", str(ROOT / "studio" / "scripts" / "container_entry.sh")], check=True)
        entry_txt = (ROOT / "studio" / "scripts" / "container_entry.sh").read_text()
        self.assertIn("git apply /zoo/artifacts/patches/device-eos.patch", entry_txt)

    def test_prefix_cache_logic_and_dirty_bounds(self):
        sys.path.insert(0, str(ROOT / "studio" / "adapter"))
        from prefix_cache import common_prefix_even, dirty_page_bounds

        self.assertEqual(common_prefix_even([], [1, 2, 3]), 0)
        self.assertEqual(common_prefix_even([1, 2], [1, 2, 3]), 2)
        self.assertEqual(common_prefix_even([1, 2, 3], [1, 2, 3, 4]), 2)
        self.assertEqual(common_prefix_even([1, 2, 3, 4], [1, 2, 3, 4]), 2)
        self.assertEqual(common_prefix_even([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]), 4)
        self.assertEqual(common_prefix_even([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 99, 100]), 4)
        self.assertEqual(common_prefix_even([1, 2, 3, 4, 5, 6], [1, 2, 3, 99, 100]), 2)
        self.assertEqual(common_prefix_even([1, 2, 3, 4], [9, 2, 3, 4]), 0)
        self.assertEqual(dirty_page_bounds(0, 500, 256, 256, 520, ratio=1), (0, 4))
        self.assertEqual(dirty_page_bounds(512, 1024, 256, 256, 520, ratio=1), (3, 7))
        lo, hi = dirty_page_bounds(1000, 500, 256, 256, 520, ratio=1)
        self.assertEqual(lo, hi)

        from sglang_prefill_graph import DEFAULT_BUCKETS, parse_prefill_buckets, select_bucket

        self.assertEqual(parse_prefill_buckets(None), DEFAULT_BUCKETS)
        self.assertEqual(parse_prefill_buckets("64, 16, 64, 256"), (16, 64, 256))
        self.assertEqual(select_bucket(1, DEFAULT_BUCKETS), 16)
        self.assertEqual(select_bucket(30, DEFAULT_BUCKETS), 32)
        self.assertEqual(select_bucket(400, DEFAULT_BUCKETS), 512)
        self.assertEqual(select_bucket(8192, DEFAULT_BUCKETS), 8192)
        self.assertIsNone(select_bucket(8193, DEFAULT_BUCKETS))
        self.assertIsNone(select_bucket(0, DEFAULT_BUCKETS))

    def test_vision_runtime_grid_and_cache_keys(self):
        sys.path.insert(0, str(ROOT / "studio" / "adapter"))
        from studio_messages import chat_request
        from vision_runtime import (
            IMAGE,
            IMAGE_END,
            IMAGE_NEW_LINE,
            IMAGE_START,
            VisionConfig,
            _make_img_cache_key,
            image_token_types_list,
            num_image_tokens,
            plan_image_grid,
        )

        cfg = VisionConfig()
        nh, nw, bh, bw = plan_image_grid(1024, 768, cfg)
        self.assertLessEqual(num_image_tokens(nh, nw), cfg.vision_max_n_token)
        self.assertEqual(bh % cfg.vision_patch_size, 0)
        self.assertEqual(bw % cfg.vision_patch_size, 0)
        types = image_token_types_list(nh, nw)
        self.assertEqual(len(types), num_image_tokens(nh, nw))
        self.assertEqual(types[0], IMAGE_START)
        self.assertEqual(types[-1], IMAGE_END)
        self.assertEqual(types.count(IMAGE), nh * nw)
        self.assertEqual(types.count(IMAGE_NEW_LINE), nh)

        # Distinct image digests must produce distinct negative cache keys (never collide with token IDs >= 0)
        k1 = _make_img_cache_key("a" * 64, 0)
        k2 = _make_img_cache_key("b" * 64, 0)
        self.assertLess(k1, 0)
        self.assertLess(k2, 0)
        self.assertNotEqual(k1, k2)

        # Verify /v1/messages chat_request preserves multimodal image blocks while flattening text-only arrays
        mm_req = chat_request({
            "model": "deepseek-v4.1-flash-410710a4",
            "max_tokens": 64,
            "stream": True,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "What is this?"},
                ],
            }],
        })
        self.assertIsInstance(mm_req["messages"][0]["content"], list)
        self.assertEqual(mm_req["messages"][0]["content"][0]["type"], "image")
        self.assertEqual(mm_req["messages"][0]["content"][1]["text"], "What is this?")

    def test_compare_http_dry_run_and_mock_sse_server(self):
        import http.server
        import threading
        import time

        # 1. Verify --artifacts dry-run (default device-eos and --no-device-eos)
        dry = subprocess.run(
            [
                sys.executable,
                str(ROOT / "studio" / "scripts" / "compare_http.py"),
                "--artifacts", "starter", "neon-24h-v38-wob-ke12",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("6b80b1e8, device-eos", dry.stdout)
        self.assertIn("410710a4, device-eos", dry.stdout)

        dry_off = subprocess.run(
            [
                sys.executable,
                str(ROOT / "studio" / "scripts" / "compare_http.py"),
                "--artifacts", "starter",
                "--no-device-eos",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("6b80b1e8, host-64", dry_off.stdout)

        # 2. Spin up a lightweight local mock /v1/models + /v1/messages SSE server (CPU-only)
        #    Simulate 40 ms prefill/TTFT, 20 ms pure streaming decode (10 -> 30 tokens = 1000 tok/s),
        #    and 20 ms post-decode finalization before message_stop to verify stream_tps strictly
        #    excludes prefill, TTFT, first-batch tokens, and post-decode finalization.
        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "deepseek-v4.1-flash-mock"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path != "/v1/messages":
                    return self.send_error(404)
                length = int(self.headers.get("Content-Length", "0"))
                _ = json.loads(self.rfile.read(length))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    (0.0, "message_start", {"type": "message_start", "message": {"id": "msg_mock", "usage": {"input_tokens": 22, "output_tokens": 0}}}),
                    (0.0, "content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    (0.04, "content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello "}, "naivert": {"generated_tokens": 10}}),
                    (0.02, "content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Moon."}, "naivert": {"generated_tokens": 30}}),
                    (0.02, "content_block_stop", {"type": "content_block_stop", "index": 0}),
                    (0.0, "message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": 30},
                        "naivert": {"timings": {
                            "prompt_ms": 40.0, "decode_seconds": 0.02, "graph_seconds": 0.018, "decode_tps": 1000.0,
                            "speculation": {"accept_length": 3.5, "draft_acceptance_rate": 0.5, "rounds": 6, "graph_rounds": 6, "draft_width": 5},
                        }},
                    }),
                    (0.0, "message_stop", {"type": "message_stop"}),
                ]
                for delay_s, ev_name, payload in events:
                    if delay_s > 0:
                        time.sleep(delay_s)
                    self.wfile.write(f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n".encode())
                    self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory(prefix="ufz-http-cmp-") as tmp:
                out_dir = Path(tmp) / "cmp"
                res = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "studio" / "scripts" / "compare_http.py"),
                        "--endpoints", f"candA=http://127.0.0.1:{port}", f"candB=http://127.0.0.1:{port}",
                        "--workloads", "geology",
                        "--warmup", "1",
                        "--repeats", "2",
                        "--out-dir", str(out_dir),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn("Headless HTTP Comparison", res.stdout)
                self.assertIn("stream tok/s", res.stdout)
                self.assertTrue((out_dir / "comparison.md").is_file())
                self.assertTrue((out_dir / "comparison.csv").is_file())
                self.assertTrue((out_dir / "comparison.json").is_file())
                self.assertTrue((out_dir / "raw" / "candA.jsonl").is_file())
                lines = (out_dir / "raw" / "candA.jsonl").read_text().splitlines()
                self.assertEqual(len(lines), 3)
                # Verify pure streaming decode throughput excludes prefill (40ms) and finalization (20ms):
                # 20 tokens / ~20ms ≈ 1000 tok/s, whereas E2E is 30 tokens / ~80ms ≈ 375 tok/s.
                cmp_data = json.loads((out_dir / "comparison.json").read_text())
                m = cmp_data["candA"]["summary"]["geology"]
                self.assertGreaterEqual(m["ttft_ms"], 35.0)
                self.assertGreater(m["stream_tps"], m["e2e_tps"] * 1.8)
                self.assertEqual(m["stream_tokens"], 20)
                self.assertLess(m["stream_interval_ms"], 35.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_hotswap_manager_module_isolation_and_ext_guard(self):
        import types

        sys.path.insert(0, str(ROOT / "studio" / "adapter"))
        from hotswap_manager import (
            ArtifactCatalog,
            ExtensionNameGuard,
            unload_artifact_modules,
        )

        with tempfile.TemporaryDirectory(prefix="ufz-hs-unit-") as tmp:
            tmp_p = Path(tmp)
            bdir = tmp_p / "my_engines"
            for slug, helper in [("starter", "base_mod.py"), ("cand-a", "fk.py"), ("cand-b", "fused_ops.py")]:
                rt = tmp_p / f"src_{slug}"
                (rt / "engine").mkdir(parents=True)
                (rt / "engine" / "blocks.py").write_text(f"# {slug}\n")
                (rt / "engine" / "tail.py").write_text("# limit_commit_at_eos\n")
                (rt / "engine" / "server.py").write_text("# server\n")
                (rt / "engine" / helper).write_text("VAL = 1\n")
                (rt / "env.sh").write_text("export X=1\n")
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "studio" / "scripts" / "pack_engine.py"),
                        "pack", "--runtime-dir", str(rt), "--slug", slug, "--out-dir", str(bdir),
                    ],
                    check=True, capture_output=True, text=True,
                )

            cat = ArtifactCatalog(bdir, tmp_p / "checkouts")
            art_a = cat.resolve("cand-a")
            art_b = cat.resolve("cand-b")

            dir_fb = cat.ensure_checked_out(art_a)
            dir_n24 = cat.ensure_checked_out(art_b)
            self.assertTrue((dir_fb / "engine" / "fk.py").is_file())
            self.assertTrue((dir_n24 / "engine" / "fused_ops.py").is_file())

            # Test non-frozen module unloading while preserving frozen modules
            fake_pkg = types.ModuleType("engine")
            fake_pkg.__path__ = [str(dir_fb / "engine")]
            frozen_weights = types.ModuleType("engine.weights")
            custom_blocks = types.ModuleType("engine.blocks")
            custom_fk = types.ModuleType("engine.fk")
            fake_pkg.weights = frozen_weights
            fake_pkg.blocks = custom_blocks
            fake_pkg.fk = custom_fk

            saved = {k: sys.modules.get(k) for k in ("engine", "engine.weights", "engine.blocks", "engine.fk")}
            try:
                sys.modules["engine"] = fake_pkg
                sys.modules["engine.weights"] = frozen_weights
                sys.modules["engine.blocks"] = custom_blocks
                sys.modules["engine.fk"] = custom_fk

                removed = unload_artifact_modules(dir_n24, dir_fb, engine_pkg=fake_pkg)
                self.assertEqual(removed, ["engine.blocks", "engine.fk"])
                self.assertIs(sys.modules["engine.weights"], frozen_weights)
                self.assertNotIn("engine.blocks", sys.modules)
                self.assertNotIn("engine.fk", sys.modules)
                self.assertFalse(hasattr(fake_pkg, "fk"))
                self.assertEqual(fake_pkg.__path__[0], str((dir_n24 / "engine").resolve()))
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v

            # Test ExtensionNameGuard collision disambiguation
            guard = ExtensionNameGuard(tmp_p / "ext_cache")
            fake_cpp = types.SimpleNamespace(
                calls=[],
                load=lambda name, *a, **kw: (fake_cpp.calls.append((name, kw.get("build_directory"))), name)[1],
                load_inline=lambda name, *a, **kw: (fake_cpp.calls.append((name, kw.get("build_directory"))), name)[1],
            )
            guard.install(fake_cpp)
            guard.set_active_tag("a49c0694")
            self.assertEqual(fake_cpp.load("fused_ext", build_directory="/tmp/b/fused_ext"), "fused_ext")
            # Same artifact keeps same name
            self.assertEqual(fake_cpp.load("fused_ext", build_directory="/tmp/b/fused_ext"), "fused_ext")
            # Different artifact gets disambiguated name & build_directory
            guard.set_active_tag("410710a4")
            self.assertEqual(fake_cpp.load("fused_ext", build_directory="/tmp/b/fused_ext"), "fused_ext_410710a4")
            self.assertEqual(fake_cpp.calls[-1], ("fused_ext_410710a4", "/tmp/b/fused_ext_410710a4"))

    def test_hotswap_serve_dry_run_and_compare_hotswap_url(self):
        import http.server
        import threading

        # 1. Verify serve_hotswap.sh --bundles-dir --dry-run on locally packed engines
        with tempfile.TemporaryDirectory(prefix="ufz-hs-dry-") as tmp:
            tmp_p = Path(tmp)
            bdir = tmp_p / "my_engines"
            rt = tmp_p / "starter_rt"
            (rt / "engine").mkdir(parents=True)
            (rt / "engine" / "blocks.py").write_text("# blocks\n")
            (rt / "engine" / "tail.py").write_text("# limit_commit_at_eos\n")
            (rt / "engine" / "server.py").write_text("# server\n")
            (rt / "env.sh").write_text("export X=1\n")
            subprocess.run(
                [sys.executable, str(ROOT / "studio" / "scripts" / "pack_engine.py"),
                 "pack", "--runtime-dir", str(rt), "--slug", "starter", "--out-dir", str(bdir)],
                check=True, capture_output=True, text=True,
            )
            dry = subprocess.run(
                [
                    "bash",
                    str(ROOT / "studio" / "scripts" / "serve_hotswap.sh"),
                    "--bundles-dir", str(bdir),
                    "--initial-artifact", "starter",
                    "--lock-runtime",
                    "--ckpt-dir", "/tmp/ckpt",
                    "--weights-cache", "/tmp/wcache",
                    "--ref-dir", "/tmp/ref",
                    "--cubin-dir", "/tmp/cubins",
                    "--dry-run",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("hotswap_entry.sh", dry.stdout)
            self.assertIn("STUDIO_HOTSWAP=1", dry.stdout)
            self.assertIn("STUDIO_LOCK_RUNTIME=1", dry.stdout)
            self.assertIn("STUDIO_BUNDLES_DIR=/user_bundles", dry.stdout)

        # 2. End-to-end mock hot-swap HTTP server test for compare_http.py --hotswap-url
        state = {"active": "starter", "short": "6b80b1e8", "switches": []}
        short_map = {"starter": "6b80b1e8", "fable-5.2-high": "a49c0694"}

        class MockHotSwapHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    mid = f"deepseek-v4.1-flash-{state['short']}"
                    body = json.dumps({"object": "list", "data": [{"id": mid, "artifact_slug": state["active"]}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/v1/runtime/switch":
                    art = body["artifact"]
                    state["active"] = art
                    state["short"] = short_map[art]
                    state["switches"].append(art)
                    resp = {
                        "status": "ok",
                        "active": {"slug": art, "short_commit": state["short"], "timings": {"total_s": 4.25}},
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(resp).encode())
                    return
                if self.path == "/v1/messages":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    events = [
                        ("message_start", {"type": "message_start", "message": {"id": "msg_hs", "usage": {"input_tokens": 22, "output_tokens": 0}}}),
                        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Lunar "}, "naivert": {"generated_tokens": 10}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "crust."}, "naivert": {"generated_tokens": 20}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        ("message_delta", {
                            "type": "message_delta",
                            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 20},
                            "naivert": {"timings": {
                                "prompt_ms": 4.0, "decode_seconds": 0.015, "graph_seconds": 0.014, "decode_tps": 1200.0,
                                "speculation": {"accept_length": 3.5, "draft_acceptance_rate": 0.5, "rounds": 6, "graph_rounds": 6, "draft_width": 5},
                            }},
                        }),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                    for ev_name, payload in events:
                        self.wfile.write(f"event: {ev_name}\ndata: {json.dumps(payload)}\n\n".encode())
                        self.wfile.flush()
                    return
                self.send_error(404)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHotSwapHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory(prefix="ufz-hs-cmp-") as tmp:
                out_dir = Path(tmp) / "hs_cmp"
                res = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "studio" / "scripts" / "compare_http.py"),
                        "--hotswap-url", f"http://127.0.0.1:{port}",
                        "--artifacts", "starter", "fable-5.2-high",
                        "--workloads", "geology",
                        "--warmup", "1",
                        "--repeats", "1",
                        "--out-dir", str(out_dir),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(state["switches"], ["starter", "fable-5.2-high"])
                self.assertIn("Switch (s)", res.stdout)
                self.assertIn("Option A Hot-Swap", (out_dir / "comparison.md").read_text())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_responses_api_translation_and_response_object(self):
        sys.path.insert(0, str(ROOT / "studio" / "adapter"))
        from responses_api import chat_result_to_response, responses_to_chat_request

        # 1. Multimodal input_image + instructions + reasoning + flat function tool + json_schema
        chat_req, is_stream = responses_to_chat_request({
            "model": "active",
            "instructions": "Be concise.",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                        {"type": "input_text", "text": "Describe this."},
                    ],
                },
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"k\":1}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "{\"v\":2}"},
                {"role": "user", "content": "Now summarize."},
            ],
            "tools": [{"type": "function", "name": "lookup", "description": "Look up key", "parameters": {"type": "object"}}],
            "reasoning": {"effort": "xhigh"},
            "text": {"format": {"type": "json_schema", "name": "out", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}},
            "max_output_tokens": 256,
            "stream": True,
        })
        self.assertTrue(is_stream)
        self.assertEqual(chat_req["max_tokens"], 256)
        self.assertEqual(chat_req["thinking_mode"], "thinking")
        self.assertEqual(chat_req["reasoning_effort"], "max")
        self.assertEqual(chat_req["messages"][0]["role"], "system")
        self.assertIn("JSON Schema 'out'", chat_req["messages"][0]["content"])
        self.assertEqual(chat_req["messages"][1]["content"][0]["type"], "image_url")
        self.assertEqual(chat_req["messages"][2]["role"], "assistant")
        self.assertEqual(chat_req["messages"][3]["role"], "tool")
        self.assertEqual(chat_req["tools"][0]["function"]["name"], "lookup")

        # 2. Convert internal chat completion result -> OpenAI Responses object
        resp = chat_result_to_response({
            "id": "chatcmpl-1",
            "created": 1797347000,
            "model": "deepseek-v4.1-flash-1c420bc6",
            "choices": [{
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Need weather tool.",
                    "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}}],
                },
            }],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 25,
                "total_tokens": 145,
                "prompt_tokens_details": {"cached_tokens": 80},
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
            "metrics": {"decode_tps": 1250.0},
        }, response_id="resp_test")
        self.assertEqual(resp["id"], "resp_test")
        self.assertEqual(resp["object"], "response")
        self.assertEqual(resp["status"], "completed")
        self.assertEqual([o["type"] for o in resp["output"]], ["reasoning", "function_call"])
        self.assertEqual(resp["usage"]["input_tokens_details"]["cached_tokens"], 80)
        self.assertEqual(resp["usage"]["output_tokens_details"]["reasoning_tokens"], 10)

    def test_trajectory_visualizer_parser_and_http_api(self):
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer

        def _get(url: str, timeout: int = 10) -> bytes:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()

        vis_dir = ROOT / "trajectories" / "visualizer"
        for rel in ("parser.py", "server.py", "static/index.html", "static/app.css", "static/app.js"):
            self.assertTrue((vis_dir / rel).is_file(), f"Missing visualizer file {rel}")

        sys.path.insert(0, str(vis_dir))
        import parser as vis_parser
        import server as vis_server

        # Verify multi-column 1242 A/B table extraction captures both base and candidate columns
        ms_vals = vis_parser._extract_ms_values(
            "python3 dev/ab.py cand",
            "| ctx | base | cand | delta |\n| 1242 | 6.4132 | 5.2466 | -18.2% |\n",
        )
        self.assertEqual(ms_vals, [6.413, 5.247])

        # Verify local custom trajectory ingestion alongside the 21 archived trajectories
        with tempfile.TemporaryDirectory(prefix="ufz-vis-test-") as tmp:
            sample = Path(tmp) / "custom_trial.jsonl"
            sample.write_text(
                "\n".join([
                    json.dumps({"type": "session", "timestamp": "2026-12-16T00:00:00Z"}),
                    json.dumps({
                        "type": "tool_call", "callId": "c1", "tool": "bash",
                        "args": {"command": "python3 dev/ab.py cand_v1"},
                        "timestamp": "2026-12-16T00:30:00Z",
                    }),
                    json.dumps({
                        "type": "tool_result", "callId": "c1", "tool": "bash",
                        "result": "| 1242 | 6.410 | 4.820 | -24.8% |",
                        "timestamp": "2026-12-16T00:31:00Z",
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            store = vis_server.TrajectoryStore(
                repo_root=ROOT,
                extra_files=[sample],
                include_zoo=True,
            )
            self.assertEqual(len(store.order), 25)

            old_quiet = os.environ.get("UFZ_VIS_QUIET")
            os.environ["UFZ_VIS_QUIET"] = "1"
            srv = ThreadingHTTPServer(("127.0.0.1", 0), vis_server.make_handler(store))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = _get(f"{base}/", timeout=5).decode("utf-8")
                self.assertIn("TRAJECTORY", html)

                health = json.loads(_get(f"{base}/health", timeout=5).decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["runs"], 25)

                runs = json.loads(_get(f"{base}/api/runs", timeout=5).decode("utf-8"))
                self.assertEqual(len(runs["runs"]), 25)
                self.assertIn("fable-5.2-high", {r["id"] for r in runs["runs"]})
                self.assertIn("gpt-6.3-astra-high-seg3", {r["id"] for r in runs["runs"]})

                astra3 = json.loads(_get(f"{base}/api/run/gpt-6.3-astra-high-seg3/summary", timeout=15).decode("utf-8"))
                self.assertGreater(astra3["event_count"], 1000)
                self.assertAlmostEqual(astra3["graded_ms"], 2.830, delta=0.01)

                fable = json.loads(_get(f"{base}/api/run/fable-5.2-high/summary", timeout=15).decode("utf-8"))
                self.assertGreater(fable["event_count"], 500)
                self.assertGreater(len(fable["best_curve"]), 3)
                self.assertAlmostEqual(fable["final_ms"], 3.667, delta=0.15)
                self.assertEqual(len(fable["lanes"]["verify"]), 96)

                ev = json.loads(
                    _get(f"{base}/api/run/fable-5.2-high/events?category=verify&has_ms=1&limit=5", timeout=10).decode("utf-8")
                )
                self.assertGreater(ev["total"], 0)
                self.assertLessEqual(len(ev["events"]), 5)

                local_id = [r["id"] for r in runs["runs"] if r["group"] == "local"][0]
                local_sum = json.loads(_get(f"{base}/api/run/{local_id}/summary", timeout=5).decode("utf-8"))
                self.assertAlmostEqual(local_sum["final_ms"], 4.82, delta=0.01)
            finally:
                srv.shutdown()
                srv.server_close()
                if old_quiet is None:
                    os.environ.pop("UFZ_VIS_QUIET", None)
                else:
                    os.environ["UFZ_VIS_QUIET"] = old_quiet


if __name__ == "__main__":
    unittest.main(verbosity=2)
