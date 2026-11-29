"""Phase 3 regression test: move_file uses shutil.move (cross-drive safe)."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis.skills import files
from jarvis.skills.registry import ToolRegistry


class MoveFileTest(unittest.TestCase):
    def test_move_file_uses_shutil_move(self):
        reg = ToolRegistry()
        files.register(None, reg)
        tool = reg.get("move_file")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "a.txt"
            dst = Path(tmp) / "b.txt"
            src.write_text("x", encoding="utf-8")

            with mock.patch("jarvis.skills.files.shutil.move") as move:
                move.side_effect = lambda s, d: Path(s).rename(d)
                content, speech, _meta = asyncio.run(
                    tool.execute(source=str(src), destination=str(dst)))

            move.assert_called_once_with(str(src), str(dst))
            self.assertTrue(dst.exists())
            self.assertIn("Moved", speech or content)


if __name__ == "__main__":
    unittest.main()
