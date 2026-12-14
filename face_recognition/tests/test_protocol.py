"""Exercise v22 Dual 512d+ResMLP (5x5 d=2 CW 256d + Bit-LBP 3x3 256d -> 24 -> 24) + 20x bit-exact checks."""
from pathlib import Path
from unittest.mock import Mock
import ctypes as C
import re
import subprocess
import sys
import tempfile
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pc"))

from test_face_uart import (
    pic18_pipeline_stages, PIC18FaceApp, VirtualPIC18Port,
    TRAIN48_V12, PREDICT48_V12, CMD_SCORES,
)
from export_v19 import extract_focus_48, pic18_embed
from retrain_v11 import load_olivetti, DATASET_DIR

PIC = REPO_ROOT / "firmware" / "face.X"
s = (PIC / "main.c").read_text()
s = "#include <stdio.h>\nstatic unsigned char TMR0L,TMR0H;\n" + s[s.index("#include <stdint.h>"):]
s = s[:s.index("static void uart_init")] + """
static unsigned char ee[256];
static uint8_t eeprom_rd(uint8_t a){return ee[a];}
static void eeprom_wr(uint8_t a,uint8_t b){ee[a]=b;}
static uint8_t uart_rx(void){return getchar();}
static void uart_tx(uint8_t x){putchar(x);}
""" + s[s.index("static uint8_t ee_get_count"):]
s = s[:s.index("void main(void)")] + "int main(void){\n" + s[s.index("    max_slots ="):]
s = s.replace("while (1) {", "for (int k=0;k<7;k++) {")

# Load Focus 512d + ResMLP Layer-2 weights from f.h for Python bit-exact verification against export_v19
fh_txt = (PIC / "f.h").read_text()
_bf = np.array([int(x) for x in re.findall(r"-?\d+", re.search(r"B_EMB\[24\]\s*=\s*\{([^}]*)\}", fh_txt).group(1))], dtype=np.int64)
_wf = np.array([int(x) for x in re.findall(r"-?\d+", re.search(r"W_EMB_T\[512\]\[24\]\s*=\s*\{(.*?)\};", fh_txt, re.S).group(1))], dtype=np.int64).reshape(512, 24)
_w2_skip = int(re.search(r"#define\s+W2_SKIP\s+(-?\d+)", fh_txt).group(1))
_b2 = np.array([int(x) for x in re.findall(r"-?\d+", re.search(r"B2_EMB\[24\]\s*=\s*\{([^}]*)\}", fh_txt).group(1))], dtype=np.int64)
_w2 = np.array([int(x) for x in re.findall(r"-?\d+", re.search(r"W2_EMB\[24\]\[24\]\s*=\s*\{(.*?)\};", fh_txt, re.S).group(1))], dtype=np.int64).reshape(24, 24)

mat_p = DATASET_DIR / "olivettifaces.mat"
if mat_p.exists():
    oliv = load_olivetti(mat_p)
    im = oliv["olivetti_00"][0]
    y48 = cv2.resize(im, (48, 48), interpolation=cv2.INTER_NEAREST)
else:
    rng_pat = np.random.default_rng(4520)
    y48 = np.full((48, 48), 200, dtype=np.uint8)
    cv2.ellipse(y48, (24, 24), (15, 19), 0, 0, 360, 140, -1)
    cv2.circle(y48, (17, 19), 3, 30, -1)
    cv2.circle(y48, (31, 19), 3, 30, -1)
    cv2.rectangle(y48, (18, 33), (30, 36), 50, -1)
    y48 = np.clip(y48.astype(np.int16) + rng_pat.integers(-12, 13, y48.shape), 0, 255).astype(np.uint8)
flat_wall = np.full((48, 48), 120, dtype=np.uint8)

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "uart_v22"
    subprocess.run(["cc", "-O2", "-I", str(PIC), "-x", "c", "-", "-o", str(exe)], input=s, text=True, check=True)
    # 7 cmds: TRAIN48, PREDICT48(face), CMD_SCORES, PREDICT48(flat wall), PROFILE, PING, RESET
    pkt = (
        bytes([TRAIN48_V12, 0]) + y48.tobytes()
        + bytes([PREDICT48_V12]) + y48.tobytes()
        + bytes([CMD_SCORES])
        + bytes([PREDICT48_V12]) + flat_wall.tobytes()
        + b"\xa5\xa0\xa3"
    )
    r = subprocess.check_output([str(exe)], input=pkt)
    # TRAIN48(53B) + PREDICT48(54B) + CMD_SCORES(10B) + PREDICT48(54B) + PROFILE(24B) + 'P' + 'K' = 197B
    assert len(r) == 197, f"unexpected len {len(r)}"
    t_seg = r[0:53]
    assert t_seg[:49] == b"R" * 48 + b"A" and t_seg[52] == ((1 << 5) | 9)
    p_face = r[53:107]
    assert p_face[:49] == b"R" * 48 + b"A" and p_face[52] == ord("0") and p_face[53] >= 95
    sc_seg = r[107:117]
    assert sc_seg[0] >= 95 and all(b == 255 for b in sc_seg[1:]), f"CMD_SCORES bad: {list(sc_seg)}"
    p_wall = r[117:171]
    assert p_wall[:49] == b"R" * 48 + b"A" and p_wall[51] == 0 and p_wall[52] == ord("?")
    assert r[171:173] == b"V\x16" and r[-2:] == b"PK", f"PROFILE/PING/RESET bad: {r[171:]!r}"

    # Bit-exact C vs VirtualPIC18Port byte-stream parity check (all 7 UART commands)
    vport = VirtualPIC18Port(max_slots=10)
    vport.write(pkt)
    sim_r = vport.read(len(pkt) + 512)
    assert len(sim_r) == len(r) == 197, f"VirtualPIC18Port len mismatch: {len(sim_r)} vs {len(r)}"
    assert sim_r[:171] == r[:171], "VirtualPIC18Port differs from compiled main.c in TRAIN/PREDICT/SCORES bytes!"
    assert sim_r[171:173] == b"V\x16" and sim_r[189] == 10 and sim_r[-2:] == b"PK", f"VirtualPIC18Port PROFILE/PING/RESET bad: {sim_r[171:]!r}"

    # Bit-exact C vs Python embedding check on 20 random 48x48 frames (both test_face_uart & export_v19)
    s_emb = (PIC / "main.c").read_text()
    s_emb = "#include <stdio.h>\nstatic unsigned char TMR0L,TMR0H;\n" + s_emb[s_emb.index("#include <stdint.h>"):]
    s_emb = s_emb[:s_emb.index("static void uart_init")] + """
static unsigned char ee[256];
static uint8_t eeprom_rd(uint8_t a){return ee[a];}
static void eeprom_wr(uint8_t a,uint8_t b){ee[a]=b;}
static const uint8_t *rx_ptr;
static uint8_t uart_rx(void){return *rx_ptr++;}
static void uart_tx(uint8_t x){(void)x;}
""" + s_emb[s_emb.index("static uint8_t ee_get_count"):s_emb.index("void main(void)")]
    s_emb += """
void run_focus(const uint8_t *img, int8_t *out){
    rx_ptr = img;
    stream_rx_and_extract_48();
    for(int i=0;i<24;i++) out[i]=emb[i];
}
"""
    lib_p = Path(tmp) / "v22.dylib"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-I", str(PIC), "-x", "c", "-", "-o", str(lib_p)], input=s_emb, text=True, check=True)
    lib = C.CDLL(str(lib_p))
    rng = np.random.default_rng(22)
    c_out = np.empty(24, dtype=np.int8)
    for _ in range(20):
        im_f = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        _, _, _, _, py_emb_uart = pic18_pipeline_stages(im_f)
        py_emb_exp = pic18_embed(extract_focus_48(im_f), _wf, _bf, _w2, _b2, _w2_skip)
        lib.run_focus(C.c_void_p(im_f.ctypes.data), C.c_void_p(c_out.ctypes.data))
        assert np.array_equal(c_out, py_emb_uart), f"test_face_uart mismatch:\nC ={c_out}\nPY={py_emb_uart}"
        assert np.array_equal(c_out, py_emb_exp), f"export_v19 mismatch:\nC ={c_out}\nPY={py_emb_exp}"

# Headless v22 PC guide-mask _predict verification
class MockV22Port:
    def __init__(self):
        self.writes = []
        self.row = 0

    def reset_input_buffer(self):
        self.row = 0

    def write(self, data):
        self.writes.append(data)
        self._last = data

    def read(self, n):
        if len(self._last) == 1 and self._last[0] == PREDICT48_V12:
            self.row = 0
            return b"R"
        if len(self._last) == 1 and self._last[0] == CMD_SCORES:
            assert n == 10, f"Unexpected CMD_SCORES read({n})"
            return bytes([12, 34, 91] + [255] * 7)
        if len(self._last) == 48 and n == 1:
            self.row += 1
            return b"A" if self.row == 48 else b"R"
        assert n == 5, f"Unexpected read({n}) on v22!"
        return bytes([0, 0, 24, ord("2"), 91])

app = PIC18FaceApp.__new__(PIC18FaceApp)
app.root = Mock()
app.closing = False
app.fw_ver = 22
app._prev_loc_box = None
app.last_scores_text = ""
app.ser = MockV22Port()
name_v22, score_v22, _ = app._predict(y48, full=False)
assert name_v22 == "人 2" and score_v22 == 91, f"Expected direct v22 Focus, got {(name_v22, score_v22)}"
assert "人2 91%" in app.last_scores_text and "人0 12%" in app.last_scores_text, f"Missing scores text: {app.last_scores_text}"
assert app.ser.writes[0] == bytes([PREDICT48_V12]), "v22 must invoke PREDICT48_V12 directly!"

print(f"PASS v22 Dual 512d+ResMLP (FOCUS sim={p_face[53]}%, PROFILE=V22) + 20 bit-exact C/UART/Export checks + PC headless test!")
