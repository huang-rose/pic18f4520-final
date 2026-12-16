# PIC18F4520 手寫數字辨識 更新說明（硬體端與系統效能最佳化）

本次更新基於 [bf4b2559819a14c5cbc7cdcdefd127076d333977](https://github.com/huang-rose/pic18f4520-final/commit/bf4b2559819a14c5cbc7cdcdefd127076d333977)。

本文件說明本次針對 [`digit_lcd/firmware/main.c`](digit_lcd/firmware/main.c)（目標 MCU：**PIC18F4520**，編譯器：**MPLAB XC8**）進行的硬體端與系統效能最佳化內容，以及編譯記憶體實測數據、驗證結果與實機測試檢核表。

---

## 一、修改邊界與相容性保證

1. **單一檔案修改**：本次僅更新 [`digit_lcd/firmware/main.c`](digit_lcd/firmware/main.c) 與本說明文件 [`README_update.md`](README_update.md)。
2. **純淨 LCD 畫布**：LCD 畫面僅保留手寫筆跡；辨識數字、灰階矩陣（`IMAGE 16x16` / `IMAGE 8x8`）及各階段計時全部輸出至 PuTTY（UART 9600 bps）。
3. **雙模型架構完整保留**：保留 `#define USE_CNN_16X16` 切換機制（`1` = `16×16` 2-Layer LeNet-Tiny INT8 CNN；`0` = `8×8` Multi-Scale INT8 MLP），兩個分支皆通過 XC8 `-O2` 零警告編譯並支援分階段計時輸出。
4. **資料集協定相容**：保留 `DATASET_EXPORT`（`DATASET_BEGIN 2` / `BITMAP` / `MODE` / `IMAGE` / `SCORES` / `RESULT` / `DATASET_END`）與 `Canvas Empty`、`CLEAR_OK` 格式，確保 [`digit_lcd/data_collection/data_collect.py`](digit_lcd/data_collection/data_collect.py) 與 [`digit_lcd/tests/test_digit_lcd_cnn.py`](digit_lcd/tests/test_digit_lcd_cnn.py) 相容性。

---

## 二、本次更新內容與原理說明

### 優先 1：Timer2 分階段效能量測（8 µs 解析度）與 PuTTY 輸出

- **8 µs 高解析度時間戳記（`Timer_StampNow` / `Timer_ElapsedUs`）**：
  - 維持 `Timer2_Init()` 原本的 1 ms 中斷週期（`8 MHz` Fosc、`Fosc/4 = 2 MHz`、Prescaler `1:16`、`PR2 = 124`，每個 `TMR2` tick 為 `8 µs`）。
  - 量測時暫關 `GIE` 原子讀取 `(system_ticks_ms, TMR2)`，並檢查 `PIR1bits.TMR2IF` 處理剛溢位尚未進 ISR 的邊界，以 `X.XXX ms` 格式輸出至 PuTTY。
- **四階段精準拆解**：
  1. **`Prep Time`（影像前處理時間）**：
     - `USE_CNN_16X16 = 1`：`Img_FindBBox()` + `Img_Resample16x16_2bit()`。
     - `USE_CNN_16X16 = 0`：`Img_FindBBox()` + 迴圈內每次實際重採樣之 `Img_ResampleExactBBox()`、`Img_SmoothGain5Tap()`、`Rotate_Image()`，以及 `best_side != prev_side` 時的最終影像重建。
  2. **`Inference Time`（模型推論時間）**：`CNN_Scores()`（或 `USE_CNN_16X16 = 0` 時所有 `MLP_Scores()` + `Score_Gap()` 累加）。
  3. **`Total Time`（整體辨識時間）**：從 `Img_FindBBox()` 開始至 `SevenSeg_Show(best_digit)` 前（不含後續 UART 輸出與資料集封包傳送）。
  4. **`Clear Time`（清除畫面時間）**：在 `Canvas_Clear()` 內專測 `LCD_ClearDirty()` 耗時，並保留於 `last_clear_us`，於清除完成與下一次辨識結果同時顯示。

**PuTTY 輸出範例（`USE_CNN_16X16 = 1`）：**

```text
IMAGE 16x16
...
Prediction     = 5
Prep Time      = X.XXX ms
Inference Time = X.XXX ms
Total Time     = X.XXX ms
Clear Time     = X.XXX ms
```

---

### 優先 2：LCD 清除加速、清除順序重排與觸控防飛線

1. **統一快速純色填滿（`LCD_FillSolidFast(x, y, w, h, bit_val)`）**
   - 原本 `LCD_ClearDirty()` 與 `LCD_DrawPoint()` 呼叫通用的 `LCD_FillRect()`，每像素皆須跑兩次 `SPI_Write()`（8 次迴圈移位＋`__delay_us(1)`）。
   - 新版統一在 `LCD_SetWindow()` 後固定 `SPI_MOSI` 為 `1`（白色 `0xFFFF`）或 `0`（黑色 `0x0000`），透過展開的 16-bit 時脈巨集 `LCD_SPI_CLK_16BITS()` 連續打入 `SCK` 脈衝，套用於 `LCD_Clear()`、`LCD_ClearDirty()` 與 `LCD_DrawPoint()`。
   - 新增 `#define LCD_FAST_PULSE_NOP 1`（預設保留 `NOP()` 維持約 `500 kHz` SCK，相容 `1 kΩ / 2 kΩ` 分壓；設 `0` 可測試高速無 `NOP()` 脈衝）。
2. **消除按黑鍵清除延遲（`Canvas_Clear()` 順序調整）**
   - 改為：**先清七段顯示器（`SevenSeg_Clear()`）→ 清 Bitmap（`Ink_Clear()`）→ 清除 LCD 髒矩形（`LCD_ClearDirty()`）→ 最後再輸出 `Terminal_Clear()` 與 `Terminal_Banner()`**。
   - 徹底消除 9600 bps UART（每字元約 `1.04 ms`）阻塞導致畫面慢半拍才清除的問題。
3. **觸控採樣最佳化與防飛線保護**
   - **Q16 定點乘法取代除法（`Touch_Convert()`）**：編譯期預計算 `TOUCH_X_SCALE_Q16` 與 `TOUCH_Y_SCALE_Q16`，執行期改為無號夾限差值搭配 `(uint32_t)d * scale + 32768UL >> 16`，消除 `int32_t` 軟體除法（全範圍 `0..4095` 實測最大誤差 `≤ 1 px`）。
   - **雙樣本跳點過濾（`Touch_Task()`）**：設定 `#define TOUCH_MAX_JUMP_PX 36`（Chebyshev 距離門檻）。若新座標與 `(last_x, last_y)` 距離超過門檻，**不呼叫 `LCD_DrawLine()` 拉出誤觸斜線**，先暫存於 `(jump_x, jump_y, jump_pending)`；單點電阻彈跳雜訊將被直接過濾，連續兩點落於新位置附近才視為新筆畫起點。

---

### 優先 3：系統穩定性與邊界防護

- **貼邊筆刷與髒矩形裁切**：`LCD_DrawPoint()` 與 `LCD_ClearDirty()` 皆先檢查座標範圍並將 `x0..x1`、`y0..y1` 裁切至 `[0, LCD_WIDTH - 1]` 與 `[0, LCD_HEIGHT - 1]`，再寫入 `dirty_*`、`Ink_Rect()` 與 `LCD_FillSolidFast()`，避免寫出螢幕邊界或負寬高異常。
- **空白畫布與單點觸控**：空白畫布按下 Predict 時，`Img_FindBBox()` 回傳 `0` 後直接印出 `Canvas Empty` 並返回，不更新七段顯示器、不鎖定 `recognition_complete`；單點觸控為 `5×5` 實心方塊，可正常產生有效 `bbox`。
- **按鈕 / UART 清除競態防護**：
  - 主迴圈於按鈕按下、Debounce 或 `recognition_complete == 1` 期間同步重置 `pen_down = 0; jump_pending = 0;`，避免離開忙碌狀態後誤與舊座標連線。
  - `Dataset_Command_Task()` 執行期間加入 `action_busy = 1 / 0` 旗標保護，避免與紅色 Predict 按鈕衝突。
  - 補齊 `SevenSeg_Show()` 位元遮罩轉型，使 `main.c` 達到 **0 編譯警告**。

---

### 優先 4：移除 `printf()` 節省記憶體與 SPI 風險評估

- **移除 `<stdio.h>` / `printf()`**：實作共用 `pow10[9]` 減法迴圈之輕量無除法 UART 函式（`UART_PutChar`、`UART_Print`、`UART_PrintU32`、`UART_PrintI32`、`UART_PrintU8Pad2`、`Print_TimeMs`），完全免除 `printf` 格式化與 32-bit 除法連結器開銷。
- **`USE_HARDWARE_SPI` 風險評估與實驗選項**：
  - 實機透過 `1 kΩ / 2 kΩ` 分壓驅動 LCD、Touch 回傳經 HCT245。若切至 `USE_HARDWARE_SPI = 1` 且再開啟 `FAST_CLEAR_SPI_MODE = 0x20`（`Fosc/4 = 2 MHz` SCK），在杜邦線較長或分壓 RC 上升緣較慢時可能導致 SPI 訊號誤判。
  - 因此預設維持穩定的 **Software SPI 最佳化版（`USE_HARDWARE_SPI = 0`、`LCD_FAST_PULSE_NOP = 1`）**；另在 `LCD_FillSolidFast()` 補齊 `SSPSTATbits.BF` 清空與 `WCOL` 清除，並將快速時脈切換獨立為 `#define USE_HARDWARE_SPI_FAST_CLEAR 0` 實驗選項。

---

## 三、組態開關速查（`digit_lcd/firmware/main.c`）

| 巨集名稱                        | 預設值 | 說明                                                                        |
| :------------------------------ | :----: | :-------------------------------------------------------------------------- |
| `USE_CNN_16X16`               | `1` | `1` = 16×16 2-Layer INT8 CNN；`0` = 8×8 Multi-Scale INT8 MLP          |
| `LCD_FAST_PULSE_NOP`          | `1` | `1` = SCK 脈衝含 `NOP()`（~500 kHz）；`0` = 實驗性高速脈衝（~1 MHz）  |
| `TOUCH_MAX_JUMP_PX`           | `36` | 觸控防飛線跳變門檻（像素）                                                  |
| `USE_HARDWARE_SPI`            | `0` | `0` = Software SPI（預設穩定版）；`1` = Hardware SPI（實驗選項）        |
| `USE_HARDWARE_SPI_FAST_CLEAR` | `0` | `USE_HARDWARE_SPI=1` 時是否在填滿暫切 `FAST_CLEAR_SPI_MODE`（實驗選項） |
| `DATASET_EXPORT`              | `1` | `1` = 輸出 `DATASET_BEGIN 2`..`DATASET_END`；`0` = 僅輸出辨識與計時 |
| `DATASET_AUTO_CLEAR`          | `0` | `0` = 僅使用黑色按鈕清除；`1` = 啟用 UART `'C'` 指令清除              |
| `UART_DEBUG`                  | `0` | `1` = 啟用觸控座標即時 UART 除錯輸出                                      |

---

## 四、XC8 記憶體比較與驗證結果

### 1. MPLAB XC8 v4.00（`-mcpu=18F4520 -O2 -std=c99`）Memory Summary

| 版本階段                                            | 模式 (`USE_CNN_16X16`) |      Flash（`/ 32,768 B`）      |       SRAM（`/ 1,536 B`）       | `main.c` 警告數 |
| :-------------------------------------------------- | :----------------------: | :--------------------------------: | :-------------------------------: | :---------------: |
| 修改前 Baseline                                     |    `1` (16×16 CNN)    |      `16,290 B` (`49.7%`)      |      `1,035 B` (`67.4%`)      |         5         |
| Stage A（優先 1–3，含 `printf`）                 |    `1` (16×16 CNN)    |      `18,846 B` (`57.5%`)      |      `1,068 B` (`69.5%`)      |         0         |
| **Stage B（優先 4 移除 `printf`，最終版）** |    `1` (16×16 CNN)    | **`16,276 B` (`49.7%`)** | **`1,031 B` (`67.1%`)** |    **0**    |
| 修改前 Baseline                                     |     `0` (8×8 MLP)     |      `13,260 B` (`40.5%`)      |       `988 B` (`64.3%`)       |         5         |
| Stage A（優先 1–3，含 `printf`）                 |     `0` (8×8 MLP)     |      `15,464 B` (`47.2%`)      |      `1,021 B` (`66.5%`)      |         0         |
| **Stage B（優先 4 移除 `printf`，最終版）** |     `0` (8×8 MLP)     | **`12,926 B` (`39.4%`)** |  **`984 B` (`64.1%`)**  |    **0**    |

> 相較於 Stage A，移除 `printf()` 改用輕量無除法 UART 輸出後：**CNN 模式節省 2,570 B Flash / 37 B SRAM**，**MLP 模式節省 2,538 B Flash / 37 B SRAM**，最終容量較修改前 Baseline 更為精簡。同時已驗證 `USE_HARDWARE_SPI = 1`（`FAST_CLEAR = 0 / 1`）與 `DATASET_EXPORT = 0, DATASET_AUTO_CLEAR = 1, UART_DEBUG = 1` 皆可正常編譯。

### 2. 本機演算法與協定驗證

- **16×16 CNN 核心驗證（MinGW `gcc -O2`，`digit_lcd/dataset/handwritten_data.jsonl`，N=50）**：`50 / 50`（**100.0%**）完全一致通過。
- **UART 資料集封包驗證**：透過 `data_collection/data_collect.py` 之 `parse_frame(..., schema_version=2)` 驗證 Schema v2 封包格式通過。
- **核心單元測試**：`Touch_Convert` Q16 全域（`0..4095`）單調無越界且最大誤差 `≤ 1 px`；`Timer_ElapsedUs` 進位/溢位及 `UART_Print*` 格式化測試全數通過。

---

## 五、燒錄注意事項與期末專題對應

### 1. MPLAB X + PICkit 4 燒錄注意

- 請點選 **Make and Program Device Main Project**（正式燒錄），勿使用 **Debug Main Project**（本專案設定 `OSC = INTIO67` 且 `MCLRE = OFF`，Debug 易與 Vpp/外設衝突）。
- 因系統同時驅動 2.4" TFT LCD 背光與七段顯示器，建議使用**外部穩定 5V 電源**供電，勿單獨依賴 PICkit 4 供電，以免拉低 VDD 導致 `Target Device ID (0x0)` 或 USB `endpoint 129` 通訊中斷。

### 2. 對照《2026 微算機期末專題規則》達成項目

- **基本單元（已完成 4 項）**：**Interrupt**（RB1/RB2 外部中斷＋Timer2 中斷去抖）、**Timer**（Timer2 1 ms 時基＋`TMR2` 8 µs 解析度計時）、**UART**（9600 bps 無除法輕量輸出與資料集協定）、**SPI**（ILI9341 LCD＋XPT2046 觸控）。
- **進階加分項目**：外部周邊與類比濾波（TFT LCD、電阻觸控 `Median3`＋雙樣本防飛線濾波、共陽七段顯示器）、純整數邊緣 AI 演算法（`16×16` 2L INT8 CNN / `8×8` 多尺度 MLP）、軟硬體效率與記憶體最佳化（`LCD_FillSolidFast`、非阻塞清除順序、Q16 定點化、無 `printf` UART）。

### 3. 期末報告實測數據對照表模板（燒錄實機後填入）

| 比較項目                          | 修改前 Baseline (`USE_CNN_16X16=1`) | 最佳化版 (`USE_CNN_16X16=1`) | 最佳化版 (`USE_CNN_16X16=0`) |
| :-------------------------------- | :-----------------------------------: | :----------------------------: | :----------------------------: |
| Flash 使用量                      |       `16,290 B` (`49.7%`)       |    `16,276 B` (`49.7%`)    |    `12,926 B` (`39.4%`)    |
| SRAM 使用量                       |        `1,035 B` (`67.4%`)        |    `1,031 B` (`67.1%`)    |     `984 B` (`64.1%`)     |
| `Prep Time` (`prep_ms`)       |                  —                  |         `100.287 ms`         |          `_____ ms`          |
| `Inference Time` (`infer_ms`) |                  —                  |        `2,107.151 ms`        |          `_____ ms`          |
| `Total Time` (`total_ms`)     |             `_____ ms`             |        `2,208.064 ms`        |          `_____ ms`          |
| `Clear Time` (`clear_ms`)     |             `_____ ms`             |         `364.027 ms`         |          `_____ ms`          |
| 實機手寫準確率（N=30/40）         |              `_____ %`              |     `95.0%` (`38/40`)     |          `_____ %`          |
| 40 輪連續壓測飛線異常次數         |             `_____ 次`             |            `5 次`            |          `_____ 次`          |
