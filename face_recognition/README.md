# PIC18F4520 即時人臉身分辨識系統（v22 Dual-512d + ResMLP）

在只有 **32 KB Flash、1,536 B RAM、256 B 內部 EEPROM、8 MIPS（32 MHz INTIO+PLL）** 且**沒有硬體浮點與任何神經網路加速器**的 8-bit MCU（**PIC18F4520**）上，實作可斷電保存多人的即時開集（Open-Set）人臉身分辨識。

本專案採用「**PC 端固定尺度視覺對齊取樣 → PIC18 晶片端純整數 5-Line 串流雙分支特徵 ＋ 兩層 ResMLP 推論**」架構，所有特徵擷取、雙層神經網路推論、L2 正規化與 EEPROM 模板比對皆在 **PIC18F4520 本地以純整數運算完成**，並經主機端 `cc` 位元級測試驗證 C 與 Python 輸出 100% 完全一致。

---

## 硬體與系統規格

| 項目 | 規格 |
|---|---|
| MCU | Microchip **PIC18F4520**（INTIO 8 MHz + 4x PLL = 32 MHz / 8 MIPS） |
| 編譯器與設定 | MPLAB XC8 v4.00 (`-O2`) |
| 程式空間 (Flash) | **28,314 / 32,768 B (86.4%)** |
| 記憶體 (SRAM) | **1,401 / 1,536 B (91.2%)** |
| 模板儲存 (EEPROM) | 內建 256 B（10 格）＋ 外接 I2C **AT24C02**（共 **20 格**，`EE_MAGIC = 0xB0`） |
| 顯示模組 | 1.3" I2C OLED（2×2 Bayer 抖動人臉＋預測 ID／相似度／剩餘格數） |
| 通訊介面 | UART 115200 bps (`8N1`) |

---

## 系統架構（v22）

```mermaid
flowchart LR
    PC["PC 端取像\n半透明遮罩對齊 + 縮放/拖曳\nINTER_NEAREST 48x48 (Y 通道)"] -->|"UART 115200 bps\n逐列串流"| RING["PIC18 5-Line 環狀緩衝\n240 B (同步存 24x24 OLED 縮圖)"]
    RING -->|"Branch A"| BA["5x5 d=2 空洞 8 方向邊緣\nCReLU(16ch) -> 4x4 CellNorm\n中央 2x2 五官 x2 加權 (256d)"]
    RING -->|"Branch B (0 乘法)"| BB["3x3 Bit-LBP (16ch)\n-> 4x4 CellNorm (256d)"]
    BA -->|"每 11 列即時 MAC"| L1["Layer 1: 512 -> 24\nINT8 W_EMB_T (12.3 KB)"]
    BB -->|"每 11 列即時 MAC"| L1
    L1 -->|"union 共用 rcells (+0B RAM)"| L2["Layer 2 ResMLP: 24 -> 24\nz1*W2_SKIP + ReLU(z1)*W2 + B2"]
    L2 --> NORM["整數 L2 正規化\n24 維 INT8 Embedding"]
    NORM --> EE["雙 EEPROM 餘弦比對 (20 格)\nPREDICT48 (0xAC) / CMD_SCORES (0xAE)"]
```

---

## Quickstart（快速開始）

### 1. 安裝 Python 相依套件
建議 Python 3.10+：
```bash
git clone https://github.com/ouo314/pic18f4520-final.git
cd pic18f4520-final/face_recognition
pip install -r requirements.txt
```

### 2. 免接硬體：本機模擬（與實機 100% 位元級一致）
直接在本機以 `VirtualPIC18Port` 完整執行跟燒錄上 PIC18F4520 **一模一樣的 UART 介面、狀態機、EEPROM 規則與門檻**（不需接板子也能體驗完整 UI、6 階段視覺化、OLED 預覽與即時各類分數）：
```bash
python3 pc/test_face_uart.py --sim
# 若要模擬只有內建 10 格 EEPROM（無 AT24C02）：
python3 pc/test_face_uart.py --sim --slots 10
```

若偏好輕量純 OpenCV 終端視窗（支援匯入資料夾、目標/陌生人自動計數與自訂門檻 `--open-th`），可使用：
```bash
python3 pc/self_verify_v20.py
# 若要先載入自己的照片資料夾（檔名格式 <id>_label.png，如 0_alice.png）：
python3 pc/self_verify_v20.py --load-dir ./samples --open-th 45
```
* `self_verify_v20.py` **操作按鍵**：`[0-9]` 切換目標 ID、`[r]` 1-Shot 註冊、`[4]` 4 視角合成註冊、`[t]` 測目標命中、`[u]` 測陌生人、`[+]/[-]` 調整鏡頭縮放、`[c]` 清除所有模板、`[q]` 離開。

### 3. 接上 PIC18F4520 實機執行 UART 即時介面
1. 使用 MPLAB X / IPE 將預先編譯好的韌體燒錄進 PIC18F4520：
   `firmware/face.X/dist/default/production/face.X.production.hex`
   （如需自行重編：`make -C firmware/face.X -f nbproject/Makefile-default.mk CONF=default build`）
2. 確認 USB-TTL 序列埠裝置路徑（macOS 例如 `/dev/cu.usbserial-1130`、Linux `/dev/ttyUSB0`、Windows `COM3`），啟動 GUI：
   ```bash
   python3 pc/test_face_uart.py --port /dev/cu.usbserial-1130
   # 或透過環境變數指定：PIC18_PORT=/dev/ttyUSB0 python3 pc/test_face_uart.py
   ```
3. 介面提供即時鏡頭／匯入參考圖、滾輪縮放＋拖曳對準半透明遮罩、1-Shot / 4 視角註冊，並在下方即時顯示 **各類相似度 (`各類相似度: 人0 xx%  人1 yy% ...`)** 與晶片內部 6 階段視覺化。

### 4. 執行自動化測試（免硬體、免資料集即可通過）
```bash
python3 tests/test_protocol.py         # 主機編譯 main.c + 20 筆隨機影像位元級比對 + UART/CMD_SCORES 協定驗證
python3 tests/verify_live.py           # 執行緒調度、只傳最新影格與斷線復原驗證
python3 pc/self_verify_v20.py --self-test
```

### 5. 選用：重訓權重或重跑完整消融實驗
若自行下載公開資料集（SCUT-FBP5500 `scut_asian/`、`olivettifaces.mat`、`lfw-funneled.tgz`、`yaleb/`）並放入 `dataset/`（或設定 `FACE_DATASET_DIR`）：
```bash
FACE_DATASET_DIR=./dataset python3 pc/export_v19.py          # 無 YuNet 重訓並輸出 firmware/face.X/f.h
FACE_DATASET_DIR=./dataset python3 pc/ablation_v22_honest.py # 重現純 INTER_NEAREST 消融與捷徑壓力測試
```

---

## 核心成果與消融實驗摘要（無 YuNet、純 `INTER_NEAREST`）

下表來自 [pc/ablation_v22_honest.py](pc/ablation_v22_honest.py) 在公開資料集上的嚴格對照（完全不使用任何 PC 端神經網路對齊器）：

| 消融階段 | 維度 | `SCUT-20` Top1 (AUC) | `OlivEP` Top1 (AUC) | `OlivCB` Top1 (AUC) |
|---|---:|---:|---:|---:|
| 純像素基線 (`Raw 48×48 → LDA-24`) | 2,304 | 35.0% (0.795) | 62.2% (0.858) | 30.7% (0.687) |
| `5×5 d=2` 邊緣（無遮罩／無正規化） | 256 | 56.7% (0.888) | 77.8% (0.938) | 16.0% (0.624) |
| `+ OVAL_XLO[44]` 橢圓遮罩 | 256 | 65.0% (0.923) | 77.0% (0.919) | 17.3% (0.768) |
| **`+ CellNorm (eps=16)`** | 256 | 68.3% (0.932) | 75.6% (0.922) | **48.0% (0.855)** |
| `+ 中央 2×2 ×2 加權` (Branch A) | 256 | 68.3% (0.940) | **77.8%** (0.918) | **48.0% (0.861)** |
| `+ Branch B (3×3 Bit-LBP)` | 512 | **86.7% (0.975)** | 77.0% (0.920) | 32.0% (0.819) |
| **v22 `ResMLP` (Float32 / PIC18 INT8)** | 512→24→24 | 78.3% / 75.0% (0.975) | 69.6% / 69.6% (0.924) | **44.0% / 42.7%** (0.786) |

* **跨相機實測（1 張證件照 → 10 張跨時間／眼鏡 Webcam 實拍，匿名統計）**：移除訓練端與推論端的 YuNet 採樣落差、統一為 `INTER_NEAREST` 後，在 `OPENSET_TH = 45%` 下可達 **1-Shot `9/10` 命中（SCUT-70 陌生人 `FAR = 0/70`）**、**4-View `10/10` 命中（`FAR = 2/70`）**；但同時也透過外框遮蔽測試驗證了亮背景／深色頭髮輪廓造成的構圖捷徑風險。

---

## 深入技術文件

* **[架構設計與「為什麼選擇 xxx」](docs/ARCHITECTURE_AND_DESIGN.md)**：逐項拆解 5-Line 緩衝區、空洞卷積、橢圓遮罩、CellNorm、Bit-LBP、ResMLP + `union` RAM 零成本技巧，以及為何拿掉片上 Haar 與禁止 YuNet。
* **[開發歷程與踩坑紀錄（v5 → v22）](docs/DEVELOPMENT_JOURNEY.md)**：完整版本演進史與 5 個關鍵工程問題（RAM 碎片化、Haar 漂移、UART 死鎖、YuNet 偏差、背景捷徑）。
* **[完整基準數據與消融分析](docs/BENCHMARKS_AND_ABLATIONS.md)**：消融表、INT8 量化誤差分析、背景捷徑壓力測試與記憶體／速度剖面。
