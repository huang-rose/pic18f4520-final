"""Headless check with actual worker thread, no camera or hardware writes (48x48 UART live scheduler)."""
from pathlib import Path
import sys
from unittest.mock import Mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pc"))

from test_face_uart import PIC18FaceApp, PREDICT48, TRAIN48, SENSOR_N, np, tk
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import time

class Port:
    def __init__(self):
        self.writes = []
        self.fail = False

    def reset_input_buffer(self): pass
    def write(self, data): self.writes.append(data)
    def read(self, n):
        if self.fail: return b""
        if n == 1: return b"A"
        if n == 4: return bytes([1, 1, 22, 25])
        assert n == 5
        return bytes([1, 1, 22, ord("3"), 91])

def run():
    t = tk.Tcl()
    app = PIC18FaceApp.__new__(PIC18FaceApp)
    app.root = Mock()
    app.executor = ThreadPoolExecutor(max_workers=1)
    app.live = tk.BooleanVar(t, True)
    app.full = tk.BooleanVar(t, False)
    app.cls_var = tk.IntVar(t, 3)
    app.status_var = tk.StringVar(t)
    app.result = tk.StringVar(t)
    app.metrics = tk.StringVar(t)
    app.completed = deque(maxlen=12)
    app.epoch = 0
    app.ser = Port()
    app.fw_ver = 13
    app.fast = True
    app.legacy = app.use_imported = app.closing = False
    app.job = app.pending = None
    nbytes = SENSOR_N * SENSOR_N

    def frame(v):
        app.last_roi_bgr = np.full((SENSOR_N, SENSOR_N, 3), v, np.uint8)
        y48 = np.full((SENSOR_N, SENSOR_N), v, np.uint8)
        app.last_sensor_y = y48
        app.latest = y48
        app._dispatch()

    def poll():
        deadline = time.monotonic() + 2
        while not app.job[2].done():
            assert time.monotonic() < deadline
            time.sleep(0.001)
        app._poll()

    try:
        for i in range(10): frame(i)
        poll(); poll()
        assert [p[0] for p in app.ser.writes if len(p) == nbytes] == [0, 9]
        assert "人 3" in app.result.get() and "次／秒" in app.metrics.get()
        frame(11); app.on_train(); frame(12)
        poll(); poll(); poll()
        assert app.ser.writes[-4:] == [bytes([TRAIN48, 3]), bytes([11]) * nbytes, bytes([PREDICT48]), bytes([12]) * nbytes]
        frame(13); app.live.set(False); app._toggle(); poll()
        assert app.result.get() == "已暫停" and not app.job
        app.live.set(True); frame(14); app.use_imported = True; app._invalidate(); frame(15); poll()
        assert not app.job and "人 3" not in app.result.get()
        app.on_live_cam(); frame(16); app.on_predict(); poll(); poll()
        assert not app.live.get() and "人 3" in app.result.get()
        app.ser.fail = True; app.live.set(True); frame(17); poll()
        assert not app.live.get() and "重新連線" in app.status_var.get()
    finally:
        app.executor.shutdown()
    print("PASS 48x48 UART live scheduler: latest frame, rate, train priority, pause, image switch, single shot, serial failure")

if __name__ == "__main__":
    run()
