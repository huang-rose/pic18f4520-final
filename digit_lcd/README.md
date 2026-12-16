# PIC18F4520 TinyML Handwritten Digit & Math Expression Recognition

本目錄整合了團隊的**實體單數字（0–9）觸控 LCD 硬體系統**與**`16×16` 兩層 LeNet-Tiny INT8 CNN**（並保留算式擴充版），實機上共包含兩套可切換／各自獨立燒錄的韌體：
1. **實體 LCD 單數字辨識整合版（`firmware/main.c`，預編譯 `firmware/digit_lcd_cnn.production.hex`）**：
   * 基於組員最新 `exact-resample-smooth-score-fusion`（RB1/RB2 中斷、Timer2 計時、ILI9341 TFT + XPT2046 Touch + 共陽極七段顯示器），**透過 `#define USE_CNN_16X16 1` 直接將純 10 類（`0–9`）`16×16` 2-Layer LeNet-Tiny INT8 CNN（`digit_model.h`, `216→10`, `4,044 B`）整合進實體單數字觸控 LCD 主程式**（若將 `USE_CNN_16X16` 設為 `0` 即切回組員 `8×8` 多尺度分數融合 MLP）。
   * 關鍵工程整合：`Img_Resample16x16_2bit()` 採 `16×` 子像素無除法面積積分＋`6×` 細筆畫增益、180° 實機方向旋轉、以及 4-row 環狀串流 Pool1 緩衝區（`cnn_run.c`，較全緩衝節省 208 B RAM，成功通過 XC8 `bssBIGRAM` 限制）。
   * 實測成效：真實 MNIST 測試集（`N=10,000`）達到 **98.51%**（9,851/10,000），組員實機資料集（`dataset/handwritten_data.jsonl`, `N=50`）由原始 `LCD-Integration` 的 **70.0%（35/50）** → `exact` 分支 `8×8` MLP 的 **88.0%（44/50）** → **純 10 類 `16×16` 2L CNN 達到 100.0%（50/50，`errs=[]`）**，且 XC8 `-O2` 僅佔 Flash `16,306 / 32,768 B (49.8%)`、RAM `1,035 / 1,536 B (67.4%)`。
2. **手寫算式計算機 ＋ PC 硬體全擬真虛擬觸控板（`firmware/calc_main.c` + `pc_client/calc_uart.py`）**：
   * 完整模擬整組實體硬體介面與操作邏輯：**純黑底白筆跡 `ILI9341` TFT + `XPT2046` 電阻觸控（3 點中值去抖＋抬筆 320 ms 自動送出）**、**100% 移植 `calc_main.c` 字型與 2× 放大器之 `1.3" I2C OLED (128×64)` 點陣顯示**、**共陽極七段顯示器（`RD4..7 / RB3..5`）**，以及**紅色 `PREDICT (RB2)`／黑色 `CLEAR (RB1)` 實體微動按鈕**（取消勾選「抬筆即時辨識」即 100% 等效板端按鍵流程）。
   * 支援**連接實機 PIC18（UART 115200 bps）**或**純本機 C 模擬（免接硬體）**。
   * 擴充 `256×141` 多字元連寫畫布、逐字增量快取（Incremental Cache，新增筆畫只重算變動字元）與非遞迴 Shunting-Yard 數學解析器（`0–9 + - * / ( ) . =` 18 類；XC8 `-O2`：Flash `18,308 / 32,768 B = 55.9%`、RAM `1,504 / 1,536 B = 97.9%`）。

### 實體單數字觸控 LCD 三版本實測比較（Real PIC `N=50`）

| 比較版本（皆為單數字 `0–9` 實體 LCD） | `LCD-Integration` (`ff1edf1`) | `exact-resample-smooth-score-fusion` (`2ef33dd`) | **整合版 `16×16` CNN（本分支 `USE_CNN_16X16=1`）** |
|---|---|---|---|
| 輸入擷取與前處理 | 整數 `cell*8` 裁切 → `8×8` | `8×` 子像素面積積分 + 5-tap 增益 + 3 尺度 gap 加權融合 → `8×8` | **`16×` 子像素無除法面積積分 (`6×` 增益) → `16×16` 2-bit** |
| PIC18 推論模型 | `8×8` INT8 MLP（`64→16→10`） | 同上凍結 `8×8` INT8 MLP（稀疏 `MULWF` 加速） | **純 10 類 2-Layer LeNet-Tiny INT8 CNN**（`Conv1 1→8` + `Conv2 8→24` = `216→10`） |
| **實機手寫資料準確率（`N=50`）** | `35/50`（**70.0%**） | `44/50`（**88.0%**） | **`50/50`（100.0%，`errs=[]`）** |
| **真實 MNIST 測試集（`N=10,000`）** | — | — | **`98.51%`（`9,851/10,000`）** |
| **XC8 v3.10 `-O2` Flash** | `11,318 / 32,768 B`（`34.5%`） | `13,284 / 32,768 B`（`40.5%`） | `16,306 / 32,768 B`（**`49.8%`**） |
| **XC8 v3.10 `-O2` RAM** | `808 / 1,536 B`（`52.6%`） | `988 / 1,536 B`（`64.3%`） | `1,035 / 1,536 B`（**`67.4%`**） |
| 預編譯燒錄檔 | — | — | [`firmware/digit_lcd_cnn.production.hex`](firmware/digit_lcd_cnn.production.hex) |

### Quickstart：實體觸控 LCD 組員快速燒錄指引

#### 方式 A：最快 — 免編譯直接燒錄 `.hex`（100% 相容原本 `LCD-Integration` / `exact` 接線）
1. **硬體接線免改**：沿用原本 PIC18F4520 + 2.4" ILI9341 LCD + XPT2046 Touch + 七段顯示器 + 紅黑按鈕接線（詳見下方「硬體接線」）。
2. **開啟 MPLAB X IPE**（或 MPLAB X IDE → `Import Hex`）：
   - `Device`: **`PIC18F4520`**
   - `Tool`: **`PICkit 4`**（確認已連接 `MCLR / VDD / VSS / PGD / PGC`）
   - `Hex File`: 選擇 **[`firmware/digit_lcd_cnn.production.hex`](firmware/digit_lcd_cnn.production.hex)**
3. 按 **`Program`** 燒錄完成即可上機測試：
   - 觸控 LCD 手寫數字 → 按 **紅色按鈕（RB2 / Predict）** → 七段顯示器立即顯示 `0–9` 結果（UART `9600 bps` 同步輸出 16×16 ASCII 預覽、預測數字與耗時 `ms`）。
   - 按 **黑色按鈕（RB1 / Clear）** → 清除 LCD、Bitmap 與七段顯示器。

#### 方式 B：MPLAB X IDE 自行編譯（或一鍵切回 `8×8` MLP）
1. 建立 XC8（C99，建議最佳化 **`-O2`**）專案，加入以下檔案（⚠️ **不要將 `calc_main.c` 一起加入同一個專案**，兩者皆含 `main()`）：
   - 必要檔案：`firmware/main.c`、`firmware/ink_map.c` / `.h`、`firmware/img_prep.c` / `.h`、`firmware/cnn_run.c` / `.h`、`firmware/digit_model.h`
2. 切換模型只需修改 `firmware/main.c` 第 7 行：
   - `#define USE_CNN_16X16 1`（預設）：啟用 **`16×16` 2-Layer LeNet-Tiny INT8 CNN**（實機 `N=50` **100.0%**）。
   - `#define USE_CNN_16X16 0`：退回組員 `exact` 分支 `8×8` 多尺度分數融合 MLP（需改將 `firmware/mlp_run.c` / `.h`、`firmware/weights.h` 加入專案）。

#### 方式 C：無硬體本機驗證 & 算式虛擬觸控板
```bash
cd digit_lcd

# 1. 免接實體硬體：啟動「實體單數字觸控 LCD 本機模擬器」（2.4" ILI9341 畫布 + 七段 + RB1/RB2 + 16x16 CNN vs 8x8 MLP）
pip install -r pc_client/requirements.txt
python3 pc_client/digit_lcd_sim.py

# 2. 無介面驗證本機模擬器 & 實體 LCD 16x16 CNN C 核心（應輸出 CNN=50/50, MLP=44/50）
python3 pc_client/digit_lcd_sim.py --self-test
python3 tests/test_digit_lcd_cnn.py

# 3. 免接 PIC18 硬體：啟動算式計算機完整硬體模擬面板（TFT 畫布 + OLED + 七段顯示器 + 紅黑實體按鈕）
python3 pc_client/calc_uart.py --sim

# 3. 沒有實體 LCD／觸控板時：用 PC 虛擬觸控板透過 UART 控制實機 PIC18（先燒錄 firmware/calc.production.hex）
python3 pc_client/calc_uart.py --port /dev/cu.usbserial-1130

# 4. 算式計算機自動化端對端驗證（需另裝 opencv-python；驗證 6 組算式 + 增量快取 + OLED 點陣渲染）
pip install opencv-python
python3 tests/test_calc_protocol.py

# 5. 重現無資料洩漏消融實驗（詳細數據見 ABLATION_AND_BENCHMARKS.md）
MNIST_PATH=/path/to/mnist.npz python3 tests/ablation_digit_lcd.py --prod-only
```

---

## 目錄結構（含實體 LCD 16×16 CNN 整合版與計算機模組）

```text
digit_lcd/
├── firmware/
│   ├── main.c                      # [整合] 實體 LCD+Touch 單數字主程式（預設 USE_CNN_16X16=1，設 0 退回 8x8 MLP）
│   ├── ink_map.c / .h              # Bitmap 筆跡記錄 (64x64 1-bit + Ink_Raw())
│   ├── img_prep.c / .h             # [整合] 含組員 exact 8x8 重採樣與新增 Img_Resample16x16_2bit()
│   ├── cnn_run.c / .h              # [整合] 4-row 串流環狀緩衝 純 10 類 2-Layer LeNet-Tiny INT8 CNN 推論
│   ├── digit_model.h               # [整合] 純 10 類 (0-9) 2L LeNet-Tiny CNN INT8 權重（4,044 B Flash）
│   ├── digit_lcd_cnn.production.hex# [整合] 實體觸控 LCD + 純 10 類 16x16 CNN XC8 -O2 預編譯燒錄檔
│   ├── mlp_run.c / .h              # 組員 exact 分支稀疏硬體乘法 8x8 MLP 推論（USE_CNN_16X16=0 使用）
│   ├── weights.h                   # 組員 8x8 MLP INT8 權重
│   ├── calc_main.c                 # 手寫算式計算機 UART 版韌體（2L CNN + 增量快取 + 四則運算 + OLED）
│   ├── calc_model.h                # 算式計算機 18 符號 (0-9 + - * / ( ) . =) 2L CNN INT8 權重
│   └── calc.production.hex         # 算式計算機 XC8 -O2 預編譯燒錄檔
├── pc_client/
│   ├── digit_lcd_sim.py            # [整合] 實體單數字觸控 LCD 本機模擬器（ILI9341+七段+RB1/RB2，直跑真實 C 韌體）
│   ├── calc_uart.py                # ILI9341+XPT2046 虛擬觸控板 + OLED + 七段 + 紅黑按鈕 GUI（支援 --sim 與 UART）
│   ├── pc_demo.py                  # 原始 Python Tkinter 單數字 UART 介面
│   └── requirements.txt
├── training/
│   ├── train_digit_cnn.py          # [整合] 純 10 類 (0-9) 2L LeNet-Tiny CNN 訓練與 digit_model.h 匯出
│   ├── train_calc_model.py         # 算式計算機 18 類 2L LeNet-Tiny CNN 訓練與 calc_model.h 匯出
│   └── train_export.py             # 原始 8x8 MLP 訓練與 INT8 量化
├── tests/
│   ├── test_digit_lcd_cnn.py       # [整合] 實體 LCD 16x16 CNN C 實測驗證（Real PIC N=50 -> 50/50 = 100.0%）
│   ├── ablation_digit_lcd.py       # [整合] 無資料洩漏消融實驗（MNIST 50k/10k/10k + 實機 OOD + 位移/旋轉敏感度）
│   └── test_calc_protocol.py       # 6 組算式 + 增量快取 + OLED 點陣渲染自動化測試
├── data_collection/
│   ├── data_collect.py             # UART 手寫資料蒐集工具（含 schema v2 支援）
│   └── requirements.txt
├── dataset/
│   └── handwritten_data.jsonl      # 50 筆實際 PIC 觸控 LCD 手寫資料
├── image.png                       # 原始 UART Demo 接線圖
├── ABLATION_AND_BENCHMARKS.md      # [整合] 消融實驗、sklearn 原場/跨場對照與幾何敏感度完整報告
├── .gitignore
└── README.md
```

`pc_client/pc_demo.py` 與 `training/train_export.py` 保留原始 `master` UART 單數字版本；`pc_client/calc_uart.py` 與 `training/train_calc_model.py` 為整合後之手寫算式計算機與硬體全擬真模擬前端。

目前 `LCD-Integration` 版本使用 `data_collection/data_collect.py` 蒐集資料，不使用 `pc_demo.py` 傳送影像，若需要執行原本的 UART Demo，請切換至 `master` 分支。

## 硬體規格

| 項目 | 規格 |
| :--- | :--- |
| MCU | PIC18F4520 |
| Clock | 8 MHz Internal Oscillator |
| Flash | 32 KB |
| SRAM | 1.5 KB |
| LCD | 2.4 吋 TFT LCD |
| LCD Controller | ILI9341 |
| LCD Resolution | 240 × 320 |
| Touch Controller | XPT2046 |
| SPI | Software SPI |
| Timer / Interrupt | Timer2，1 ms 中斷週期 |
| UART | 9600 bps、8N1 |
| Seven Segment Display | 共陽極 |
| 紅色按鈕 | Predict |
| 黑色按鈕 | Clear |
| Programmer | PICkit 4 |

## 硬體接線（PIC18F4520 40-pin PDIP）

### 1. LCD 與 Touch

LCD 與 Touch 共用 SPI 訊號，透過不同的 CS 控制通訊。

| 外部裝置 | 裝置腳位 | PIC18F4520 腳位 |
| :--- | :--- | :--- |
| LCD | CS | Pin 19（RD0） |
| LCD | RESET | Pin 20（RD1） |
| LCD | DC | Pin 21（RD2） |
| LCD | SCK | Pin 18（RC3） |
| LCD | MOSI / SDI | Pin 24（RC5） |
| Touch | T_CS | Pin 22（RD3） |
| Touch | T_CLK | Pin 18（RC3） |
| Touch | T_DIN | Pin 24（RC5） |
| Touch | T_DO | Pin 23（RC4） |
| Touch | T_IRQ | Pin 33（RB0） |
| LCD / Touch | GND | GND |

PIC18F4520 使用 5V 邏輯，LCD 與 Touch 使用 3.3V 邏輯訊號。

目前 PIC 輸出至 LCD / Touch 的訊號使用 1 kΩ 與 2 kΩ 電阻分壓，Touch 回傳訊號使用 HCT245 進行電位轉換。

實際供電電壓需依 LCD 模組規格確認，不能將 5V 邏輯訊號直接接入不支援 5V 的訊號腳位。

### 2. 實體按鈕

| 按鈕 | PIC18F4520 腳位 | 功能 |
| :--- | :--- | :--- |
| 黑色按鈕 | Pin 34（RB1） | Clear |
| 紅色按鈕 | Pin 35（RB2） | Predict |

按鈕使用 PORTB Internal Pull-up，按下時接地（Active Low），透過 Polling 及 20 ms Debounce 偵測按鈕狀態。

### 3. 七段顯示器

使用共陽極七段顯示器，輸出 Low 時點亮對應 Segment。

| Segment | PIC18F4520 腳位 |
| :--- | :--- |
| a | Pin 27（RD4） |
| b | Pin 28（RD5） |
| c | Pin 29（RD6） |
| d | Pin 30（RD7） |
| e | Pin 36（RB3） |
| f | Pin 37（RB4） |
| g | Pin 38（RB5） |

各 Segment 應串接適當的限流電阻。

### 4. USB-to-TTL

| 裝置腳位 | PIC18F4520 腳位 | 說明 |
| :--- | :--- | :--- |
| RXD | Pin 25（RC6 / TX） | 接收 PIC 輸出 |
| TXD | Pin 26（RC7 / RX） | UART 接收腳位，目前手動清除版本不使用 PC 清除指令 |
| GND | Pin 12 / 31（VSS） | 共地 |

### 5. PICkit 4

| PICkit 4 腳位 | PIC18F4520 腳位 |
| :--- | :--- |
| Pin 1（MCLR / VPP） | Pin 1（MCLR / VPP） |
| Pin 2（VDD） | Pin 11 / 32（VDD） |
| Pin 3（VSS） | Pin 12 / 31（VSS） |
| Pin 4（PGD） | Pin 40（RB7） |
| Pin 5（PGC） | Pin 39（RB6） |


## 系統架構

```mermaid
flowchart TD
    A[Touch Input] --> B[LCD Drawing]
    B --> C[64x64 Bitmap]
    C --> D[Bounding Box]
    D --> E[Crop and Center]
    E --> F1[Margin 1/8]
    E --> F2[Margin 1/16]
    E --> F3[No Margin]
    F1 --> G[8x8 Grayscale]
    F2 --> G
    F3 --> G
    G --> H[Rotate 180]
    H --> I[INT8 MLP]
    I --> J[Score and Gap]
    J --> K[Select Maximum Gap]
    K --> L[Seven Segment Display]
    K --> M[UART / PuTTY]
    K --> N[UART Dataset Export]
    N --> O[Python Data Collection]
    O --> P[JSONL Dataset]
```

## 影像前處理（Image Preprocessing）

### 1. Bitmap

LCD 解析度為 240×320，若直接儲存完整影像，將超過 PIC18F4520 的 SRAM 容量。

因此將手寫筆跡同步記錄至 64×64 的 1-bit Bitmap。

```text
64 × 64 = 4096 bits
4096 / 8 = 512 Bytes
```

- `0`：背景
- `1`：筆跡

LCD 使用 5×5 筆刷，透過 Bresenham Algorithm 連接觸控座標，減少快速移動觸控筆時的筆跡中斷。

清除畫面時只清除曾經繪製的區域（Dirty Rectangle），縮短 LCD 清除時間。

### 2. Bounding Box

掃描 Bitmap，找出筆跡的最小外接矩形：

- X min
- X max
- Y min
- Y max

根據 Bounding Box 的寬度與高度，建立正方形裁切範圍，保留原始數字長寬比例。

### 3. Margin

目前使用三種留白比例：

| Mode | Margin |
| :--- | :--- |
| 0 | 最長邊的 1/8 |
| 1 | 最長邊的 1/16 |
| 2 | No Margin |

No Margin 代表不額外增加留白，仍可能因正方形裁切及邊長對齊而保留部分空白。

### 4. Area Averaging

將裁切後的影像分為 8×8 個區域，根據各區域內的筆跡像素比例計算灰階值。

```text
Grayscale = Ink Pixels / Total Pixels × 16
```

實際程式使用整數運算。

輸出影像包含 64 個像素，每個像素的灰階範圍為 `0–16`。

### 5. Rotate 180

目前將 8×8 影像旋轉 180° 後再輸入 MLP。

此設定為先前影像方向測試後採用的版本。

目前未使用灰階正規化、影像膨脹或筆跡空隙修補。

## 神經網路模型（MLP）

目前沿用原始版本訓練完成的模型。

| 項目 | 規格 |
| :--- | :--- |
| Dataset | scikit-learn digits |
| Dataset Size | 1797 |
| Test Samples | 450 |
| Input Layer | 64 neurons |
| Hidden Layer | 16 neurons |
| Output Layer | 10 neurons |
| Activation Function | ReLU |
| Quantization | INT8 |
| L1_SHIFT | 7 |
| FP32 Test Accuracy | 98.22% |
| INT8 Test Accuracy | 98.22% |

### 模型架構

```text
8x8 Grayscale Image
        |
        v
Input Layer (64)
        |
        v
Hidden Layer (16)
        |
       ReLU
        |
        v
Output Layer (10)
        |
        v
Prediction (0-9)
```

模型使用 INT8 權重及整數乘加運算，輸出 0–9 各數字的 Score，並找出分數最高的數字。

## 多尺度辨識（Multi-scale Inference）

不同手寫數字在不同 Margin 下可能有不同的辨識結果，因此目前不固定使用單一 Margin。

每次按下 Predict 按鈕時，使用同一張 Bitmap 分別執行：

```c
Img_PrepareMargin(img, 8);
Img_PrepareMargin(img, 16);
Img_PrepareMargin(img, 0);
```

以上為三種模式的呼叫方式示意，實際程式會逐次進行影像旋轉及 MLP 推論。

每次推論取得 10 個 Score，計算第一名與第二名的分差：

```text
Gap = Best Score - Second Score
```

最後選擇 Gap 最大的模式，將該模式的辨識結果顯示於七段顯示器，並透過 UART 輸出對應的 8×8 影像。

Gap 為 MLP 原始輸出分數的差距，並非辨識機率。

目前已建立 50 筆實際 LCD 手寫資料作為初步測試基準。Maximum Gap 的結果為 70%，但尚未證明其優於其他選擇策略。

## 實驗結果

### 1. 影像方向

曾測試以下影像轉換：

- Original
- Flip X
- Flip Y
- Rotate 90
- Rotate 180
- Rotate 270
- Transpose
- Anti-transpose

目前保留 Rotate 180。

### 2. 灰階正規化（Normalization）

曾嘗試將影像最大灰階值等比例放大至 16。

| Mode | Correct | Accuracy |
| :--- | :---: | :---: |
| Original | 8/10 | 80% |
| Normalized | 7/10 | 70% |

灰階正規化未改善本輪辨識結果，因此目前已取消。

### 3. Margin 比較

| 手寫數字 | Margin 1/8 | Margin 1/16 | No Margin |
| :---: | :---: | :---: | :---: |
| 0 | 4 | 0 | 0 |
| 1 | 1 | 1 | 3 |
| 2 | 2 | 2 | 2 |
| 3 | 5 | 3 | 3 |
| 4 | 4 | 4 | 4 |
| 5 | 5 | 5 | 5 |
| 6 | 0 | 0 | 6 |
| 7 | 7 | 0 | 5 |
| 8 | 4 | 8 | 8 |
| 9 | 9 | 9 | 9 |
| Correct | 6/10 | 8/10 | 8/10 |
| Accuracy | 60% | 80% | 80% |

不同 Margin 對不同數字有不同的辨識效果。

例如：

- 數字 6 在 No Margin 下辨識正確。
- 數字 7 在 Margin 1/8 下辨識正確。
- 數字 8 在減少 Margin 後辨識正確。

因此後續採用 Multi-scale Inference，透過 Gap 選擇最終辨識結果。



### 4. 實際 LCD 手寫資料測試（Baseline）

使用原始 INT8 模型與 Maximum Gap 策略，測試 W01 的 50 筆實際 LCD 手寫樣本，每個數字各 5 筆。

| 實際數字 | 五次辨識結果 | Correct | Accuracy |
| :---: | :--- | :---: | ---: |
| 0 | 0、0、0、0、0 | 5/5 | 100% |
| 1 | 4、3、4、1、1 | 2/5 | 40% |
| 2 | 2、2、0、4、2 | 3/5 | 60% |
| 3 | 3、9、3、7、3 | 3/5 | 60% |
| 4 | 4、4、4、4、4 | 5/5 | 100% |
| 5 | 5、5、5、5、5 | 5/5 | 100% |
| 6 | 6、0、6、6、6 | 4/5 | 80% |
| 7 | 0、7、5、5、9 | 1/5 | 20% |
| 8 | 9、4、8、8、8 | 3/5 | 60% |
| 9 | 9、4、9、9、9 | 4/5 | 80% |
| Total | — | 35/50 | 70% |

使用同一批資料比較三種單一 Margin 與目前的選擇策略：

| Strategy | Correct | Accuracy |
| :--- | ---: | ---: |
| Margin 1/8 | 30/50 | 60% |
| Margin 1/16 | 32/50 | 64% |
| No Margin | 34/50 | 68% |
| Maximum Gap | 35/50 | 70% |

數字 1 與 7 的辨識效果較差。保留誤判樣本，以便分析前處理、資料分布及分數選擇策略。

## 記憶體使用量

Step 17.1 整合版本的歷史編譯紀錄如下（尚非 Step 19 最新編譯結果）：

| Memory | Used | Available | Usage |
| :--- | ---: | ---: | ---: |
| Flash | 10886 Bytes | 32768 Bytes | 33.2% |
| SRAM | 755 Bytes | 1536 Bytes | 49.2% |

主要資料緩衝區：

| 項目 | Size |
| :--- | ---: |
| 64×64 Bitmap | 512 Bytes |
| 8×8 Grayscale Image | 64 Bytes |
| Hidden Layer | 16 Bytes |
| MLP Score Array | 40 Bytes |

上述記憶體使用量來自 Step 17.1 的既有 XC8 編譯紀錄，重新編譯後應以最新 Memory Summary 為準。

## UART 通訊設定

- Baud Rate：`9600 bps`
- Data Bits：`8`
- Stop Bits：`1`
- Parity：`None`
- Flow Control：`None`
- Clock：`8 MHz`
- BRGH：`1`
- SPBRG：`51`

本版本 UART 用於輸出系統狀態、8×8 灰階矩陣、辨識結果及手寫資料集，不再使用原始 UART Demo 的影像接收協定。

## Timer2 與 Interrupt（Step 18）

Timer2 在辨識運算期間啟用，透過中斷累計毫秒數，辨識運算完成後停止計時。目前尚未在 PuTTY 或 LCD 顯示計時結果，亦尚無正式效能比較數據。

| Parameter | Value |
| :--- | :--- |
| Fosc | 8 MHz |
| Instruction Clock | Fosc / 4 = 2 MHz |
| Prescaler | 1:16 |
| Postscaler | 1:1 |
| PR2 | 124 |
| Interrupt Period | 1 ms |

```text
T = (PR2 + 1) × (4 / Fosc) × Prescaler × Postscaler
  = 125 × 0.5 us × 16 × 1 = 1000 us
```

計時涵蓋多尺度辨識運算，不包含後續 UART 資料集傳輸。若需量測完整使用者等待時間，應另外定義量測起訖點。

## 快速開始

### 1. 燒錄韌體（MPLAB X + XC8）

1. 在 MPLAB X 建立 PIC18F4520 專案。
2. 選擇 XC8 Compiler。
3. 將 `firmware/` 內的所有 `.c` 加入 Source Files。
4. 將 `firmware/` 內的所有 `.h` 加入 Header Files。
5. 選擇 PICkit 4。
6. 執行 Clean and Build。
7. 將程式燒錄至 PIC18F4520。

### 2. 開啟 PuTTY

確認 USB-to-TTL 對應的 COM Port，並使用以下設定：

```text
Connection Type : Serial
Serial Line     : COMx
Speed           : 9600
Data Bits       : 8
Stop Bits       : 1
Parity          : None
Flow Control    : None
```

開機後顯示：

```text
================================
 Handwritten Digit Recognition
================================
 MCU   : PIC18F4520
 Model : INT8 MLP
 Input : 8x8 Grayscale

 Red Button   : Predict
 Black Button : Clear
================================
Initializing...
System Ready
```

### 3. 手寫數字辨識

1. 使用觸控筆在 LCD 上書寫 0–9。
2. 按下紅色按鈕執行辨識。
3. 七段顯示器顯示辨識數字。
4. PuTTY 顯示 8×8 灰階矩陣及 Prediction。

輸出格式範例：

```text
IMAGE 8x8
 0  0  0  0  0  0  0  0
 0  0  3  6  4  0  0  0
 0  0  7  0  0  0  0  0
 0  0  8  6  5  0  0  0
 0  0  7  0  0  7  0  0
 0  0  6  0  0  8  0  0
 0  0  2  7  6  3  0  0
 0  0  0  0  0  0  0  0
Prediction = 6
```

### 4. 清除畫面

按下黑色按鈕後：

- 清除 LCD 筆跡。
- 清除 Bitmap。
- 熄滅七段顯示器。
- 清除 PuTTY 上一筆辨識畫面。
- 重新顯示專題標題及系統狀態。

```text
Clearing...
Ready
```

清除完成後即可書寫下一個數字。


## 手寫資料集蒐集（Step 19）

### 1. Firmware Configuration

目前採用手動清除版本：

```c
#define DATASET_EXPORT 1
#define DATASET_AUTO_CLEAR 0
```

`DATASET_EXPORT` 控制額外資料集輸出；`DATASET_AUTO_CLEAR` 控制 UART 清除指令功能。目前停用自動清除，使用黑色實體按鈕清除。一般展示可關閉 `DATASET_EXPORT` 以減少額外 UART 輸出，修改後需重新編譯及燒錄。

### 2. Python 資料蒐集

在專案根目錄執行（Windows PowerShell）：

```powershell
py -m pip install -r .\data_collection\requirements.txt
py -m serial.tools.list_ports
py .\data_collection\data_collect.py --port COM5 --writer W01 --count 5 --output .\dataset\handwritten_data.jsonl
```

COM5 為實際測試範例，應依電腦的 COM Port 調整。執行前關閉 PuTTY，以免序列埠被占用。

1. 按黑色按鈕清除畫面。
2. 書寫終端機指定的數字。
3. 按紅色按鈕辨識，等待資料傳輸完成。
4. 確認終端機筆跡預覽與實際標籤相符。
5. 按 Enter 儲存；若自己寫錯數字，輸入 `r` 重寫；輸入 `q` 離開。

同一數字集滿 `--count` 指定的數量才切換下一個數字。相同 Writer ID 與輸出檔可接續蒐集。PIC 誤判但書寫標籤正確的樣本應保留。若要擴充資料，建議另存新檔或先備份 Baseline，不要覆蓋原始 50 筆資料。

### 3. 資料格式（JSONL）

每行為一筆 JSON 樣本。原始 Bitmap 為 64×64、1-bit、row-major，512 Bytes，以 1024 個十六進位字元儲存；每 Byte 的 bit 0 對應該組最左側像素。

| Field | Description |
| :--- | :--- |
| schema_version | 格式版本 |
| bitmap_hex | 原始 Bitmap 的十六進位表示 |
| modes | 三種 Margin 的推論紀錄 |
| modes[].divisor | 8、16、0，對應三種 Margin |
| modes[].image | 64 個灰階值，範圍 0–16 |
| modes[].scores | 10 個整數輸出分數 |
| modes[].gap | 最高與次高分數差 |
| modes[].prediction | 該模式的預測數字 |
| selected_mode | 0、1、2，對應 Margin 1/8、1/16、No Margin |
| prediction | PIC 最終辨識結果 |
| label | 實際書寫數字 |
| writer_id | 書寫者編號 |
| session_id | 蒐集階段識別碼 |
| sample_id | 樣本識別碼 |
| timestamp | 蒐集時間 |

### 4. UART 資料封包

```text
DATASET_BEGIN 1
BITMAP <1024 hex characters>
MODE <divisor> <prediction> <gap>
IMAGE <128 hex characters>
SCORES <10 integer scores>
... (repeat MODE / IMAGE / SCORES for all three margins)
RESULT <selected_mode> <prediction>
DATASET_END
```

以上為封包結構示意，非可直接送入解析器的完整樣本。Python 將封包轉成 JSONL 並加入標籤等資訊。

## 期末專題要求達成情況

依《2026 微算機期末專題規則》，基本單元至少完成 2–3 項並在正式文件詳述；創新性及技術性占 70%，系統文件完整性占 30%。

### 1. 基本單元

| Module | 狀態 | 實作內容 |
| :--- | :--- | :--- |
| Interrupt | 已實作 | Timer2 ISR |
| Timer | 已實作 | Timer2 1 ms 計時 |
| PWM | 未使用 | 無目前功能需求 |
| UART | 已實作 | 除錯及資料集傳輸 |
| ADC | 未使用 | 未使用 PIC 內建 ADC；觸控轉換由 XPT2046 執行 |
| SPI | 已實作 | Software SPI 控制 LCD 與 Touch |

目前已有四類技術應用。

### 2. 進階加分與技術成果

| 評估方向 | 目前成果 | 尚待改善 |
| :--- | :--- | :--- |
| 外部周邊 | LCD、Touch、七段顯示器 | 完整 LCD 介面 |
| 特殊演算法 | INT8 MLP、多尺度辨識 | 前處理及分數融合 |
| 記憶體效率 | 1-bit Bitmap、INT8 權重 | 最新編譯數據及比較 |
| 運算效率 | 整數運算、Dirty Rectangle | 量測各階段時間 |
| 低功耗 | 尚未正式驗證 | Idle/Sleep 與耗電量測（選做） |
| 系統整合 | 獨立辨識、UART 資料蒐集 | 連續操作及展示穩定性 |
| 使用者體驗 | 觸控及實體按鈕 | LCD 結果、預覽與狀態顯示 |




## 後續開發方向

目前主要功能已完成整合，後續以辨識正確率、系統效能、使用者體驗及展示穩定性為主。

### 1. 蒐集實際 LCD 手寫資料

目前模型使用 scikit-learn digits 訓練，資料集影像與實際 LCD 手寫影像可能存在筆跡形狀、灰階分布及留白比例的差異。

建議：

- 每個數字至少蒐集 30–50 張實際手寫影像。
- 由不同組員書寫，增加筆跡多樣性。
- 儲存原始 64×64 Bitmap 及實際數字標籤。
- 同時儲存三種 Margin 的 8×8 灰階影像。
- 建立 Training、Validation 及 Test Dataset。
- 避免將同一筆筆跡的不同 Margin 版本分散至不同資料集。

相關檔案：

- `main.c`
- `ink_map.c`
- `img_prep.c`

Python 資料蒐集工具已完成初步實機測試，目前已有 50 筆 Baseline 資料，後續可使用既有工具擴充。

### 2. 重新訓練 MLP

將實際 LCD 手寫資料加入原始訓練資料，改善模型對實際輸入影像的適應能力。

建議先維持原本的模型架構：

```text
64 → 16 → 10
```

確認重新訓練是否能提升辨識率，再考慮增加 Hidden Layer 的 neurons。

相關檔案：

- `training/train_export.py`
- `firmware/weights.h`
- `firmware/mlp_run.c`
- `firmware/mlp_run.h`

重新訓練後需確認 INT8 量化參數、Bias、Shift 及整數推論方式是否一致，並比較 Python 與 PIC 的推論結果。

### 3. Data Augmentation

透過資料增強增加模型對不同手寫方式的適應能力。

可嘗試：

- 小幅度平移
- 小角度旋轉
- 等比例縮放
- 不同留白比例
- 輕微傾斜
- 合理的灰階變化

應盡量模擬實際 LCD 手寫影像的特徵。

不建議任意翻轉或旋轉 180°，避免改變數字本身的意義，例如 6 與 9。

### 4. 改善 Image Preprocessing

目前影像前處理仍有最佳化空間，可比較：

- Bounding Box 裁切方式
- Margin 比例
- 幾何中心置中
- 灰階重心置中
- Area Averaging
- 非整數比例縮放
- 正方形裁切範圍及邊長對齊方式

主要修改檔案：

- `img_prep.c`
- `img_prep.h`

應保留原始筆跡形狀及數字長寬比例。

不要任意修補筆跡空隙或填補空洞，因為空白區域也是數字辨識的重要特徵。

### 5. 改善 Multi-scale Inference

目前採用 Maximum Gap 選擇辨識結果，但 Gap 最大不一定代表辨識正確。

後續可比較：

- Average Score。
- Weighted Score。
- Score Fusion。
- Voting。
- Confidence Threshold。
- Low-confidence Rejection。

主要修改檔案：

- `main.c`
- `mlp_run.c`
- `mlp_run.h`

建議使用同一批實際手寫資料比較各種方法，並透過 Validation Dataset 決定權重及判斷門檻。

### 6. 增加模型容量

Step 17.1 編譯紀錄顯示仍有部分空間；應先確認 Step 19 最新記憶體使用量，再評估增加 Hidden Layer 的 neurons。

| Model | INT8 Weights | MACs / Inference |
| :--- | ---: | ---: |
| 64 → 16 → 10 | 1184 Bytes | 1184 |
| 64 → 24 → 10 | 1776 Bytes | 1776 |
| 64 → 32 → 10 | 2368 Bytes | 2368 |
| 64 → 64 → 10 | 4736 Bytes | 4736 |

以上僅計算權重及主要乘加次數，不包含 Bias、其他變數與程式空間。

增加模型大小後需確認：

- Flash Usage。
- SRAM Usage。
- Inference Time。
- Quantization Error。
- Integer Overflow。
- 實際硬體運作穩定性。

建議先改善訓練資料及影像前處理，再考慮增加模型容量。

### 7. 建立正式正確率測試

建議由不同書寫者，每人書寫每個數字多次以建立樣本。

記錄：

- Actual Digit。
- Predicted Digit。
- 各 Margin 的 Prediction。
- 各 Margin 的 Gap。
- Selected Mode。
- Inference Time。

根據測試結果計算：

- Overall Accuracy。
- Per-class Accuracy。
- Confusion Matrix。
- Average Inference Time。

保留目前版本作為 Baseline，後續所有最佳化方法應使用相同測試資料進行比較。

### 8. LCD 操作介面與系統效率

- 在 LCD 直接顯示辨識結果、選定的 8×8 灰階影像及辨識時間。
- 改善書寫、清除及辨識的狀態提示，保持足夠書寫區域。
- 使用 Timer2 分別量測前處理、MLP、多尺度辨識與清除時間，並區分 UART 傳輸時間。
- 評估 Software SPI 傳輸、Dirty Rectangle 及筆跡繪製效率，保留穩定版本作為比較基準。
- Hardware SPI 可作為選做方向；先前切換曾遇到顯示或觸控異常，不應在未驗證前替換現行版本。
- 重新編譯並記錄 Flash、SRAM 用量；若有時間再評估低功耗模式並實測耗電。

### 9. 系統穩定性與展示驗證

- 測試重複書寫、清除、辨識及開機流程，記錄測試次數與異常率。
- 測試空白畫面、長按按鈕、快速書寫及連續操作。
- 確認獨立辨識不依賴 PC 的推論或資料接收。
- 比較最佳化前後的正確率、運算時間、清除時間與記憶體使用量。
- 補充實際電路圖、問題排除紀錄及操作影片，準備正式系統文件。

### 10. 建議改善優先順序

| Priority | 改善方向 |
| :--- | :--- |
| P0 | 實機穩定性、辨識正確率、正式文件與 Demo 影片 |
| P1 | LCD 顯示結果、8×8 預覽、效能量測及資料集擴充 |
| P2 | SPI 加速、模型容量調整、低功耗設計 |

優先保留可正常展示的版本，再進行個別最佳化與整合測試。

## 開發注意事項

目前 LCD、Touch、Bitmap、MLP、按鈕、七段顯示器及 UART 已完成程式整合。

後續改善辨識率時，建議優先修改：

- `img_prep.c`
- `mlp_run.c`
- `weights.h`
- `training/train_export.py`
- `main.c` 中的 Predict_Task

除非有明確必要，請保留目前已整合的硬體控制及操作流程。

建議建立新的 Git Branch 進行最佳化，保留 LCD-Integration 作為比較基準。
