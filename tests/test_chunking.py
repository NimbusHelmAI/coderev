#!/usr/bin/env python3
"""Tests for diff chunking, the PR index, the review prompt, request options and
the verdict (COD-10). Run from the repo root: python3 -m unittest tests.test_chunking -v
"""
import importlib.util
import os
import re
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("bot", os.path.join(ROOT, "auto_pr_reviewer.py"))
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "snapshot-sync-pr15-part.diff")


def file_diff(path, body_lines, new=False):
    head = f"diff --git a/{path} b/{path}\n"
    if new:
        head += "new file mode 100644\nindex 0000000..1111111\n--- /dev/null\n"
    else:
        head += "index 1111111..2222222 100644\n--- a/" + path + "\n"
    head += f"+++ b/{path}\n@@ -0,0 +1,{len(body_lines)} @@\n"
    return head + "".join(f"+{l}\n" for l in body_lines)


def big_file(path, hunks, lines_per_hunk):
    out = f"diff --git a/{path} b/{path}\nindex 1..2 100644\n--- a/{path}\n+++ b/{path}\n"
    for h in range(hunks):
        out += f"@@ -{h * 100},3 +{h * 100},{lines_per_hunk} @@ def f{h}():\n"
        out += "".join(f"+    line_{h}_{i} = {i}\n" for i in range(lines_per_hunk))
    return out


def headers_ok(chunks):
    """Every chunk starts with a file header, and no header is left without its changes."""
    for c in chunks:
        if not c.startswith("diff --git "):
            return False, "chunk does not start with a file header"
        for piece in bot.split_file_diffs(c):
            # Changes: added, removed or context lines after the header (not ---/+++).
            changes = [l for l in piece.splitlines()[1:]
                       if l[:1] in "+- " and not l.startswith(("+++ ", "--- "))]
            if not changes:
                return False, f"header without changes: {piece.splitlines()[0]}"
    return True, ""


class Chunking(unittest.TestCase):
    def test_small_diff_is_one_chunk(self):
        d = file_diff("a.py", ["x = 1"])
        self.assertEqual(bot.chunk_diff(d, 15000), [d])

    def test_header_stays_with_its_changes(self):
        # The old splitter put b.ts's header at the end of chunk 1 and its body in chunk 2.
        d = file_diff("a.css", ["." + "x" * 60 + " {}"] * 120) + file_diff("b.ts", ["export const B = 1;"] * 200, new=True)
        chunks = bot.chunk_diff(d, 9000)
        ok, why = headers_ok(chunks)
        self.assertTrue(ok, why)
        self.assertEqual("".join(chunks), d)  # nothing lost, nothing added, for files that fit

    def test_large_file_is_split_between_hunks_with_its_header(self):
        d = big_file("big.py", hunks=12, lines_per_hunk=40)
        chunks = bot.chunk_diff(d, 6000)
        self.assertGreater(len(chunks), 1)
        ok, why = headers_ok(chunks)
        self.assertTrue(ok, why)
        for c in chunks:
            self.assertIn("diff --git a/big.py b/big.py", c)
            self.assertRegex(c, r"# \(part \d+ of \d+ of this file's changes\)")
            self.assertLess(len(c), 6000 + 400)
        # every hunk appears exactly once
        self.assertEqual(sum(c.count("@@ -") for c in chunks), 12)

    def test_huge_hunk_is_cut_between_lines(self):
        d = big_file("huge.py", hunks=1, lines_per_hunk=900)
        chunks = bot.chunk_diff(d, 5000)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.startswith("diff --git a/huge.py") for c in chunks))
        body = "".join(re.sub(r"^(diff --git.*\n|index.*\n|--- .*\n|\+\+\+ .*\n|# \(part.*\n)", "", c, flags=re.M) for c in chunks)
        self.assertEqual(body.count("+    line_0_"), 900)

    @unittest.skipUnless(os.path.exists(FIXTURE), "fixture missing")
    def test_real_pr15_diff(self):
        with open(FIXTURE, encoding="utf-8") as f:
            diff = f.read()
        old = OldChunker.chunk(diff, 15000)
        self.assertFalse(headers_ok(old)[0], "the fixture should reproduce the old bug")
        chunks = bot.chunk_diff(diff, 15000)
        ok, why = headers_ok(chunks)
        self.assertTrue(ok, why)
        # SyncDialog.tsx: header and its 431 lines in the same chunk
        sd = [c for c in chunks if "b/frontend/src/components/SyncDialog.tsx" in c]
        self.assertTrue(sd and all("export const SyncDialog" in c or "# (part" in c for c in sd))


class OldChunker:
    """The chunker before COD-10, kept to show the fixture reproduces its bug."""
    @staticmethod
    def chunk(diff, max_chunk_size):
        if len(diff) <= max_chunk_size:
            return [diff]
        chunks, current = [], ""
        for part in re.split(r'(diff --git [^\n]+\n)', diff):
            if not part.strip():
                continue
            if len(current) + len(part) > max_chunk_size and current:
                chunks.append(current)
                current = part
            else:
                current += part
        if current.strip():
            chunks.append(current)
        return chunks


class Index(unittest.TestCase):
    def test_index_lists_files_status_counts_and_symbols(self):
        d = (file_diff("src/server.ts", ["const SYNC_REPORT_RE = /x/;", "app.get('/api/sync-requests/current', h);",
                                         "export async function loadSyncReport() {}"])
             + file_diff("scripts/w.py", ["EXPECTED_FS_UUID = 'x'", "def run_request(req):", "    pass"], new=True)
             + file_diff("s.sh", ["stop() { echo x; }"]))
        idx = bot.build_pr_index(d)
        self.assertIn("- src/server.ts (modified, +3 -0): SYNC_REPORT_RE, /api/sync-requests/current, loadSyncReport", idx)
        self.assertIn("- scripts/w.py (new, +3 -0): EXPECTED_FS_UUID, run_request", idx)
        self.assertIn("- s.sh (modified, +1 -0): stop", idx)

    def test_index_is_capped(self):
        d = "".join(file_diff(f"f{i}.py", [f"def fn_{i}_{j}():" for j in range(40)]) for i in range(60))
        idx = bot.build_pr_index(d, max_chars=3000)
        self.assertLessEqual(len(idx), 3000 + 40)
        self.assertTrue(idx.endswith("(index truncated)"))

    @unittest.skipUnless(os.path.exists(FIXTURE), "fixture missing")
    def test_real_index_mentions_what_the_reviews_called_missing(self):
        with open(FIXTURE, encoding="utf-8") as f:
            idx = bot.build_pr_index(f.read())
        self.assertIn("SYNC_REPORT_RE", idx)
        self.assertRegex(idx, r"SyncDialog\.tsx \(new, \+4\d\d -0\): .*SyncDialog")
        self.assertLess(len(idx), 6100)


class Prompt(unittest.TestCase):
    def test_chunk_prompt_carries_index_and_rules(self):
        p = bot.build_review_prompt("DIFF", "o/r", 1, "t", chunk_idx=2, total_chunks=5, pr_index="- a.py (new, +1 -0): f")
        self.assertIn("part 2 of 5", p)
        self.assertIn("- a.py (new, +1 -0): f", p)
        self.assertIn("Do not report something as missing", p)
        self.assertIn("/dev/null is a new file", p)

    def test_overall_prompt_uses_findings_and_index(self):
        r1 = "## Issues Found\n1. X is unused\n\n## Verdict\nREQUEST_CHANGES\n"
        r2 = "## Issues Found\nNone\n\n## Verdict\nCOMMENT\n"
        p = bot.build_overall_prompt([r1, r2], "o/r", 1, "t", "- a.py (new, +1 -0): X")
        self.assertIn("## Part 1", p)
        self.assertIn("X is unused", p)
        self.assertIn("- a.py (new, +1 -0): X", p)
        self.assertIn("## Overall Verdict", p)


class Request(unittest.TestCase):
    def test_options_are_sent_under_options(self):
        fake = mock.Mock(status_code=200)
        fake.json.return_value = {"response": "ok"}
        with mock.patch.object(bot.requests, "post", return_value=fake) as post, \
             mock.patch.object(bot.os.path, "exists", return_value=False):
            self.assertEqual(bot.send_prompt_to_ollama("hello", "m", 10), "ok")
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["options"], {"temperature": 0.2, "num_ctx": 16384})

    def test_chunks_fit_the_context(self):
        d = big_file("big.py", hunks=40, lines_per_hunk=60)
        idx = bot.build_pr_index(d)
        for i, c in enumerate(bot.chunk_diff(d, 15000)):
            p = bot.build_review_prompt(c, "o/r", 1, "t", chunk_idx=i + 1, total_chunks=9, pr_index=idx)
            self.assertLess(bot.estimate_tokens(p), bot.DEFAULT_NUM_CTX - 1500)


class Verdict(unittest.TestCase):
    def test_overall_verdict_decides(self):
        text = ("## Overall Issues\nNone\n\n## Overall Verdict\nCOMMENT\n\n"
                "<details>\n## Verdict\nREQUEST_CHANGES\n</details>")
        self.assertEqual(bot.determine_verdict(text), "COMMENT")

    def test_one_part_out_of_many_does_not_block(self):
        parts = ["## Verdict\nREQUEST_CHANGES"] + ["## Verdict\nCOMMENT"] * 5
        self.assertEqual(bot.determine_verdict("\n\n".join(parts)), "COMMENT")

    def test_half_the_parts_do_block(self):
        parts = ["## Verdict\nREQUEST_CHANGES"] * 3 + ["## Verdict\nCOMMENT"] * 3
        self.assertEqual(bot.determine_verdict("\n\n".join(parts)), "REQUEST_CHANGES")

    def test_single_review_request_changes(self):
        self.assertEqual(bot.determine_verdict("## Verdict\nREQUEST_CHANGES"), "REQUEST_CHANGES")

    def test_all_approve(self):
        self.assertEqual(bot.determine_verdict("## Verdict\nAPPROVE\n\n## Verdict\nAPPROVE"), "APPROVE")


if __name__ == "__main__":
    unittest.main()
