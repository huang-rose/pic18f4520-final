# PIC18F4520 嵌入式邊緣 AI 專題倉庫（TinyML × 8-bit MCU）

本倉庫收錄兩套在 **Microchip PIC18F4520**（32 KB Flash、1.5 KB SRAM、256 B EEPROM、無 FPU / NPU）上實作的純整數邊緣辨識專題，依任務分別整理於兩個獨立子目錄：

---

## 子專案目錄

| 資料夾 | 專題內容 | 硬體 / 架構特色 | 說明文件 |
|---|---|---|---|
| **[`digit_lcd/`](digit_lcd/)** | **實體觸控 LCD 手寫數字辨識（純 10 類 `16×16` 2L CNN 整合版）＋ 算式模擬計算機** | 基於組員 `exact-resample-smooth-score-fusion`（RB1/RB2 中斷、Timer2 計時、ILI9341+XPT2046+七段顯示器），將**純 10 類（`0–9`）`16×16` 2-bit 2-Layer LeNet-Tiny INT8 CNN**（`digit_model.h`，`16×` 無除法重採樣 + 4-row 串流緩衝）直接整合進 `main.c`（MNIST `98.51%`、實機 50 筆由 70% → 88% → **100.0% 50/50**，XC8 Flash **49.8%** / RAM **67.4%**），並保留算式版與 `--sim` 硬體模擬 GUI | [digit_lcd/README.md](digit_lcd/README.md) |
| **[`face_recognition/`](face_recognition/)** | **即時開集人臉身分辨識（v22 Dual-512d + ResMLP）** | 5-Line 環狀串流雙分支 (`5×5 d=2` 空洞邊緣 + 0 乘法 `3×3 Bit-LBP`) → 兩層 INT8 `ResMLP (512→24→24)` + 雙 EEPROM（20 格）+ OLED + UART `CMD_SCORES` + Bit-Exact 本機模擬 (`--sim`) | [face_recognition/README.md](face_recognition/README.md) |

---

## 快速切換與啟動

### 1. 手寫數字與算式辨識（`digit_lcd/`）
* **有實體觸控 LCD 板組員（直接燒錄）**：開啟 MPLAB X IPE（Device `PIC18F4520` / Tool `PICkit 4`）直接燒錄 [`digit_lcd/firmware/digit_lcd_cnn.production.hex`](digit_lcd/firmware/digit_lcd_cnn.production.hex)，100% 相容原本 `LCD-Integration` / `exact` 接線，免改腳位（詳見 [digit_lcd/README.md](digit_lcd/README.md)）。
* **本機測試與模擬（免接硬體）**：
  ```bash
  cd digit_lcd
  pip install -r pc_client/requirements.txt
  python3 pc_client/digit_lcd_sim.py         # 實體單數字觸控 LCD 本機模擬器（ILI9341+七段+RB1/RB2+16x16 CNN）
  python3 pc_client/digit_lcd_sim.py --self-test
  python3 tests/test_digit_lcd_cnn.py         # 驗證實機 N=50 手寫資料 C 實測 50/50 (100.0%)
  python3 pc_client/calc_uart.py --sim       # 啟動算式計算機全硬體模擬（黑底 TFT+OLED+七段+紅黑按鈕）
  python3 tests/test_calc_protocol.py        # 6 組算式 + 增量快取 + OLED 渲染驗證（需 opencv-python）
  ```
  完整消融實驗、敏感度與 `sklearn` 對照數據請參閱 [digit_lcd/ABLATION_AND_BENCHMARKS.md](digit_lcd/ABLATION_AND_BENCHMARKS.md)。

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
