# PIC18F4520 嵌入式邊緣 AI 專題倉庫（TinyML × 8-bit MCU）

本倉庫收錄兩套在 **Microchip PIC18F4520**（32 KB Flash、1.5 KB SRAM、256 B EEPROM、無 FPU / NPU）上實作的純整數邊緣辨識專題，依任務分別整理於兩個獨立子目錄：

---

## 子專案目錄

| 資料夾 | 專題內容 | 硬體 / 架構特色 | 說明文件 |
|---|---|---|---|
| **[`digit_lcd/`](digit_lcd/)** | **手寫數字辨識（實體 LCD `8×8`）＋ 手寫算式計算機（`16×16` 2L CNN ＋ 硬體模擬面板）** | 含 `huang-rose/LCD-Integration`（`8×8` 單數字 MLP）與整合後的 **`16×16` 2-bit 2-Layer LeNet-Tiny CNN** 手寫四則算式計算機（`256×141` 畫布分字、`220→18` 類、`calc_main.c`＋PC 硬體全擬真 GUI `calc_uart.py`，支援 `--sim` 與實機 UART） | [digit_lcd/README.md](digit_lcd/README.md) |
| **[`face_recognition/`](face_recognition/)** | **即時開集人臉身分辨識（v22 Dual-512d + ResMLP）** | 5-Line 環狀串流雙分支 (`5×5 d=2` 空洞邊緣 + 0 乘法 `3×3 Bit-LBP`) → 兩層 INT8 `ResMLP (512→24→24)` + 雙 EEPROM（20 格）+ OLED + UART `CMD_SCORES` + Bit-Exact 本機模擬 (`--sim`) | [face_recognition/README.md](face_recognition/README.md) |

---

## 快速切換與啟動

### 1. 手寫數字與算式辨識（`digit_lcd/`）
* **手寫算式計算機（黑底 TFT＋OLED＋七段顯示器＋紅黑按鈕模擬）**：
  ```bash
  cd digit_lcd
  pip install -r pc_client/requirements.txt
  python3 pc_client/calc_uart.py --sim   # 免接 PIC18 本機全硬體模擬
  python3 tests/test_calc_protocol.py    # 6 組算式 + 增量快取 + OLED 渲染驗證（需 opencv-python）
  ```
* **實體 LCD 單數字整合版**：請參閱 [digit_lcd/README.md](digit_lcd/README.md)（MPLAB X 編譯 `digit_lcd/firmware/main.c`）。

### 2. 人臉身分辨識（v22）
```bash
cd face_recognition
pip install -r requirements.txt

# 免硬體本機模擬（與實機 100% 位元級一致）
python3 pc/test_face_uart.py --sim

# 自動化位元級與介面測試
python3 tests/test_protocol.py
python3 tests/verify_live.py
python3 pc/self_verify_v20.py --self-test
```
完整架構說明、開發踩坑紀錄與消融實驗數據請參閱：
* [face_recognition/docs/ARCHITECTURE_AND_DESIGN.md](face_recognition/docs/ARCHITECTURE_AND_DESIGN.md)
* [face_recognition/docs/DEVELOPMENT_JOURNEY.md](face_recognition/docs/DEVELOPMENT_JOURNEY.md)
* [face_recognition/docs/BENCHMARKS_AND_ABLATIONS.md](face_recognition/docs/BENCHMARKS_AND_ABLATIONS.md)
