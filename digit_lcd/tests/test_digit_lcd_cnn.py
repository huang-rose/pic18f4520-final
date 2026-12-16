"""Host C verification of physical LCD 16x16 2-Layer LeNet-Tiny CNN (ink_map.c + img_prep.c + cnn_run.c)."""
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FW_DIR = ROOT / "firmware"
DATA_PATH = ROOT / "dataset" / "handwritten_data.jsonl"


class ImgBBox(ctypes.Structure):
    _fields_ = [
        ("xmin", ctypes.c_uint8),
        ("ymin", ctypes.c_uint8),
        ("xmax", ctypes.c_uint8),
        ("ymax", ctypes.c_uint8),
    ]


def build_fw_lib(tmp_dir: Path) -> ctypes.CDLL:
    c_harness = tmp_dir / "lcd_cnn_harness.c"
    c_harness.write_text(
        '#include <stdint.h>\n'
        '#include <string.h>\n'
        '#include "ink_map.h"\n'
        '#include "img_prep.h"\n'
        '#include "cnn_run.h"\n'
        'extern uint8_t ink[];\n'
        'void set_ink_bytes(const uint8_t src[512]) { memcpy((void *)Ink_Raw(), src, 512); }\n'
        'uint8_t run_lcd_cnn(int32_t scores[10], uint8_t bmp16[64], Img_BBox *bbox) {\n'
        '    if (!Img_FindBBox(bbox)) return 255;\n'
        '    Img_Resample16x16_2bit(bmp16, bbox, 4u, 1u);\n'
        '    return CNN_Scores(bmp16, bbox, scores);\n'
        '}\n'
    )
    so_path = tmp_dir / "liblcd_cnn.so"
    subprocess.run(
        [
            "cc", "-O2", "-shared", "-fPIC",
            f"-I{FW_DIR}",
            str(c_harness),
            str(FW_DIR / "ink_map.c"),
            str(FW_DIR / "img_prep.c"),
            str(FW_DIR / "cnn_run.c"),
            "-o", str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.set_ink_bytes.argtypes = [ctypes.c_void_p]
    lib.run_lcd_cnn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ImgBBox)]
    lib.run_lcd_cnn.restype = ctypes.c_uint8
    return lib


def main():
    assert DATA_PATH.exists(), f"Missing dataset: {DATA_PATH}"
    rows = [json.loads(line) for line in DATA_PATH.read_text().splitlines() if line.strip()]
    assert len(rows) == 50, f"Expected 50 samples, found {len(rows)}"

    with tempfile.TemporaryDirectory() as td:
        lib = build_fw_lib(Path(td))
        ok = 0
        errs = []
        min_gap = 1 << 30
        for idx, row in enumerate(rows):
            bm = bytes.fromhex(row["bitmap_hex"])
            buf = (ctypes.c_uint8 * 512).from_buffer_copy(bm)
            scores = (ctypes.c_int32 * 10)()
            bmp16 = (ctypes.c_uint8 * 64)()
            bbox = ImgBBox()
            lib.set_ink_bytes(buf)
            pred = int(lib.run_lcd_cnn(scores, bmp16, ctypes.byref(bbox)))
            sc_list = [int(scores[i]) for i in range(10)]
            assert pred == sc_list.index(max(sc_list)), f"argmax mismatch at #{idx}"
            s_sorted = sorted(sc_list, reverse=True)
            gap = s_sorted[0] - s_sorted[1]
            assert gap > 0, f"zero gap at #{idx}: {sc_list}"
            if gap < min_gap:
                min_gap = gap
            if pred == int(row["label"]):
                ok += 1
            else:
                errs.append((idx, int(row["label"]), pred))

    print(f"Real PIC N={len(rows)} Physical LCD 16x16 CNN: {ok}/{len(rows)} ({100.0 * ok / len(rows):.1f}%), min_gap={min_gap}, errs={errs}")
    assert ok == len(rows), f"Expected 50/50 (100.0%), got {ok}/{len(rows)}: {errs}"
    print("PASS test_digit_lcd_cnn (50/50 = 100.0% exact C verification)!")


if __name__ == "__main__":
    main()
