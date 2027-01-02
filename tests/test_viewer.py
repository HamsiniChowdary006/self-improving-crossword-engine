import json
import pathlib
import tempfile
import unittest

from src.viewer import main, render

PUZZLE = {
    "puzzle_id": "2026-12-30-v6", "news_date": "2026-12-30",
    "grid": ["CAT######"] + ["#########"] * 8,
    "words": [{"id": "1A", "direction": "across", "row": 1, "col": 1,
               "answer": "CAT", "clue": "Pet </script><b>x</b>",
               "topic": "other",
               "source": {"title": "t", "url": "https://example.com",
                          "published_date": "2026-12-30"}}],
    "plays": [{"persona": "sports_fan", "attempts": [],
               "gave_up": False, "words_solved": 1}],
}


class ViewerTests(unittest.TestCase):
    def test_render_embeds_puzzle_and_escapes_script_close(self):
        page = render([PUZZLE])
        self.assertIn("2026-12-30", page)
        self.assertNotIn("</script><b>", page)
        self.assertIn("\\u003c/script>", page)
        self.assertIn("esc(w.clue)", page)
        self.assertIn("esc(nums", page)
        hostile = dict(PUZZLE, words=[dict(PUZZLE["words"][0],
                                           clue="<!--<script>")])
        self.assertNotIn("<!--<script>", render([hostile]))

    def test_render_refuses_empty(self):
        with self.assertRaises(ValueError):
            render([])

    def test_main_writes_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "p.json"
            out = pathlib.Path(tmp) / "v.html"
            src.write_text(json.dumps(PUZZLE), encoding="utf-8")
            self.assertEqual(main([str(src), "--out", str(out)]), 0)
            self.assertIn("News Crossword", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
