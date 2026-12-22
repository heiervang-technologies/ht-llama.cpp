import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from compare import compare


class Comparison(unittest.TestCase):
    def test_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("a", "b"))

            def fixture(path, revision, driver="580", duration=3600, complete=True):
                with path.open("w") as stream:
                    def emit(**data):
                        print(json.dumps(data), file=stream)
                    emit(device="P5200 " + driver, revision=revision, profile="vision", preset="abc")
                    for i in range(12):
                        emit(index=i, model="qwen4", image=bool(i % 2), ttft_s=1,
                             elapsed_s=4, peak_mib=20, used_mib=18,
                             timings=dict(prompt_per_second=100, predicted_per_second=25))
                    if complete:
                        emit(complete=12, duration=duration)

            fixture(a, "845648f8a")
            fixture(b, "01cc81061")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                compare(a, b)
            self.assertIn("'samples': 5", out.getvalue())
            for bad in [dict(driver="581"), dict(duration=300), dict(complete=False)]:
                fixture(b, "01cc81061", **bad)
                with self.assertRaises(ValueError):
                    compare(a, b)


if __name__ == "__main__":
    unittest.main()
