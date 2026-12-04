# ime-core

拉風輸入法的跨平台推論核心，以 C++23 靜態函式庫形式提供。

給定前文與注音序列，ime-core 會回傳每個位置的候選字及其分數，而且只會輸出符合該讀音的字。
模型載入、斷詞、候選字遮蔽與推論都在這裡完成；IPC、程序管理、設定檔與平台相關的路徑都交給
呼叫端處理，因此 Windows、macOS 與 Linux 版的輸入法共用同一份核心。

## 職責範圍

| 由 ime-core 負責 | 由呼叫端負責 |
| --- | --- |
| 載入 GGUF 模型、選擇推論裝置 | 決定模型、字表與快取放在哪裡 |
| Tokenizer與注音候選字表 | 讀寫應用程式設定 |
| 依讀音遮蔽候選字並排序 | IPC、程序生命週期 |
| 管理每位用戶端的推論 session | 記錄的傳輸、排隊與顯示 |

## 使用方式

標頭檔位於 `include/ime-core/`，所有型別都在 `llavon::ime::core` 命名空間下。

```cpp
#include <ime-core/core.hpp>

namespace core = llavon::ime::core;

core::Core engine{core::CoreConfig{
    .model_path = "llavon-ime-v2-250m-Q4_K_M.gguf",
    .tables_dir = "share/ime-core/tables",
    .logger = std::make_shared<MyLogger>(),  // 必填，實作 core::Logger
}};

auto session = engine.create_session();
session->ready();  // 閒置時預熱，可省略
session->prefill(context);  // 開始組字時先填入前文，可省略
auto predictions = session->predict(context, padding);
```

- **`Core`**：持有已載入的模型。建構時就會載入模型；設定無效或載入失敗時拋出例外。
- **`Session`**：由 `Core::create_session()` 建立，每位用戶端各一個，保有該用戶端的推論 context。
  `predict()` 回傳的 `Prediction` 與 `padding` 一一對應，每個位置都是一串 `(字, 分數)`。
  `prefill()` 只處理前文：選定前文窗口並寫入 KV cache，讓後續同一段前文的 `predict()`
  只需處理組字區。前文最多保留 1024 個 Unicode scalar；超過時，從最後 1024 字的
  起點附近第一個標點之後開始，沒有標點則保留最後 1024 字。換行照原文編碼。
  推論時還會依 session 的實際 token 容量，為 BOS、組字 prompt 與答案解碼預留空間，
  只保留能容納的最近前文 token。若組字 prompt 與必要答案已超過容量，會在解碼前拋出
  `std::length_error`。
- **`PaddingEntry`**：表示一個待預測的位置，內含該位置的注音；若使用者已手動選字，
  則設定 `chosen` 與 `chosen_char`。英文、數字、符號也以 `chosen` 傳入原始字元；
  核心會把連續 literal 整段做 BPE 編碼。顯示與提交仍由呼叫端保留原始大小寫。
- **`EncodingTables`**（`encoding_tables.hpp`）：不載入模型，只提供與推論相同的斷詞與候選字表，
  給離線建置資料集的工具使用（例如 LoRA 訓練資料轉換）。

### `CoreConfig`

| 欄位 | 說明 |
| --- | --- |
| `model_path` | GGUF 模型路徑（必填） |
| `tables_dir` | 字表目錄（必填）；安裝後位於 `share/ime-core/tables` |
| `inference_provider` | 推論引擎；macOS 預設為 MLX，其他平台為 llama.cpp |
| `inference_device` | 推論後端與裝置 ID；預設為 `automatic` |
| `gpu_layers` | 要放到 GPU 的層數；`-2` 或 `-1` 表示全部，`0` 表示只用 CPU |
| `context_length` | 每個 session 的 token 容量；`0` 表示使用 GGUF 的訓練長度 |
| `sessions_per_context` | llama.cpp 每個 context 容納的 session 數，同一 context 的 session 以不同 sequence 共用 compute buffer；預設為 1 |
| `threads` | CPU 推論執行緒數，預設為 8 |
| `vulkan_pipeline_cache_dir` | Vulkan pipeline 快取目錄；留空則不使用持久快取 |
| `logger` | 記錄器（必填），詳見下方「記錄」 |

`enumerate_inference_devices()` 不需載入模型即可列出可用的推論裝置，適合用來製作設定介面。
模型載入後，可透過 `Core::inference_runtime_info()` 查詢實際使用的裝置、是否有 GPU offload，
以及是否退回 CPU。

## 記錄

ime-core 本身沒有記錄用的執行緒、佇列或傳輸通道，只透過 `CoreConfig::logger` 呼叫呼叫端提供的
`Logger`（`logger.hpp`）實作。`logger` 為必填，未提供時 `Core` 建構會拋出例外；不需要記錄時，
可傳入一個直接丟棄訊息的實作。

- `log(std::string)`：傳入已組好的訊息。
- `log(MessageFactory)`：傳入延後組字串的函式，避免在推論路徑上做昂貴的格式化。
- 兩者都有帶 `LogInformation`（`general`、`context`、`debug`）分類的多載。

實作必須遵守：不阻塞呼叫端、不拋出例外，且不得在呼叫端的執行緒上執行 `MessageFactory`。
如果記錄已停用或訊息被拒絕，`MessageFactory` 完全不能被執行；被接受的 `MessageFactory`
最多只能在記錄器的工作執行緒上執行一次。

## Vulkan 預熱與快取

使用 Vulkan 時，核心會在模型載入階段一次建好推論所需的 pipeline，涵蓋小 batch 與已有內容的
KV 快取，完成後清除這些合成狀態，並把預熱好的 context 交給第一個 session。這樣能避免最初幾次
按鍵時才建立 pipeline 而卡頓，代價是模型載入時間變長；閒置時不會定期執行任何 GPU 工作。

若有設定 `vulkan_pipeline_cache_dir`，核心會在載入模型前把快取目錄交給 Vulkan 後端，
並在預熱完成後立即儲存，之後啟動即可重複使用。後端不支援這項選用擴充時，核心仍可正常運作，
只是沒有快取。固定使用的 ggml fork 請參考 [vcpkg-ports/README.md](vcpkg-ports/README.md)。

## 詞表與推論格式

字表目錄包含 `tokenizer-v2.json` 與 `bopomofo_char.json`。詞表格式版本為 2，
policy 為 `ime-atomic-char-bytelevel-bpe-v2`；候選字、音節、byte 與 BPE merge
使用獨立 ID 區段。載入時檢查區段、控制 token、byte 表及 merge 的 ID 與 bytes。
舊 token 表已移除，舊模型的 vocabulary size 不符合時會拒絕載入。

Prompt 為 `<BOS> 前文 <BPMF_START> 組字區 <SEP_xy>`。國字使用原子 token；
英文及其他文字採 byte-level BPE，ASCII 大寫轉小寫，數字逐位，標點與空白不跨字合併。
音節一聲不加標記，輸入端原有的一聲尾端空白會移除，前置輕聲會改成尾端輕聲。
答案按組字區位置生成；literal 強制餵入其完整 BPE tokens，手動國字強制餵入原子 token。

`Session::predict(context, padding, WordBoundary)` 可選 `unrestricted`、`right`、
`left` 或 `both`，依序對應 `<SEP_00>`、`<SEP_01>`、`<SEP_10>`、`<SEP_11>`。
預設為 `right`。模型層數、GQA、RoPE 與 tied embedding 由 GGUF/backend 決定，
不依測試教師模型的尺寸寫死。長前文超過 backend 的 batch 容量時分批 prefill。

## 草稿批次驗證

草稿按原子國字槽位保存。每個讀音或手動選定的候選國字固定對應一個 slot；
連續 literal 是另一種區段，BPE token 數可以改變。區段保留原始輸入的半開區間，
因此回傳候選仍能對應到原始 `PaddingEntry`。

英文插入、刪除或改字後，重新編碼整段 literal，國字 slot 序列不受其 token 數影響。
國字 slot 本身也有編輯時，使用 Myers 最短編輯腳本建立 slot 映射；相同路徑固定優先刪除，
重複音節的結果也具確定性。對區段答案長度做前綴和 `A[j]`：國字為 1，literal 為
實際 BPE token 數。本輪驗證從區段 `s` 開始時，區段 `j` 的答案 token offset 精確為
`A[j] - A[s]`。草稿中所有 literal 均由本輪區段重建，沒有沿用舊 BPE offset。

KV 僅保留重新編碼後仍完全相同的 prompt token 前綴；變動之後的狀態會撤銷。
映射後的國字草稿只提供待驗證 token，仍會在本輪完整 prompt 下逐位置重新評分。

每個 session 會保留上一輪的 top-1 token 作為下一輪草稿。草稿仍在本輪候選集合內時，
核心會將尚未快取的 prompt 尾段、SEP 和草稿合成一次 decode，並從左到右重新計算每個位置的
完整候選機率。不一致的位置保留本輪預測並丟棄其後的草稿 KV，再把這個預測和其後仍有效的草稿
合成下一次批次驗證。每次批次的第一列都建立在正確前綴上，因此 decode 次數不會超過逐字 AR；
沒有可用草稿時採逐字 AR。手動選字保持固定，沒有詞表內候選的讀音回傳空候選。

此流程在精確算術下與逐字 AR 等價；實際 backend 的批次與單 token kernel 可能產生數值差異。
候選機率相同時，以 token ID 遞增排序。decode 失敗會清除草稿與 KV，rewind 不支援時則重建
已接受的前綴。此功能不需要額外的草稿模型。

`[TIME] predict_ms=...` 記錄另外包含 `draft_tokens`（實際餵入的預測國字草稿數）、
`accepted_tokens`（接受的國字草稿數）、`verify_batches`（批次驗證的 decode 次數）
和 `ar_predictions`（逐字 AR 計算的位置數）。
批次最後一行產生的額外預測不計入草稿接受數。加速幅度取決於草稿接受率、輸入長度與 backend，
應以實際的 `predict_ms` 比較。

## 輸出計算

模型的輸入詞表大小會在建立推論 context 與 Vulkan 預熱之前核對。不相容時拋出
`ModelVocabularyMismatch`，其中保留模型與 tokenizer 的 token 數，呼叫端可據此處理模型升級。

LM head 只投影詞表 `output_chars` 到 `output_reserved` 結束的連續區段，範圍由詞表讀取，
不綁定測試模型尺寸。輸入 embedding 與 token ID 仍使用完整詞表；候選評分會扣除輸出起始 ID，
對應到縮小後的 logits 欄位。llama.cpp 的量化權重直接取 row view，LoRA 使用原始權重查找 adapter
後，再切取相同的輸出列。MLX 在載入時建立輸出權重切片。

草稿驗證只要求「下一個輸出是待預測國字」的 logits 列。固定英文 BPE、手動選字與 context
prefill 只更新所需 KV，不要求其輸出分數。例如答案 token 為 `你 | iph | one | 好`，只需要
SEP 預測「你」及 `one` 預測「好」的列；其餘列不做輸出投影。這使用 llama.cpp 已有的
`batch.logits` 選擇能力。後端回傳緊密排列的列，草稿驗證另保留原始答案 token offset 做 KV 回退，
因此略過 logits 不會改變 BPE 對齊。MLX 同樣先挑選 hidden rows，再做輸出投影。

公開 core API 與 service IPC 格式不變。更新核心時必須使用本專案的 llama-cpp overlay 並重新建置，
其中鎖定的 llama.cpp fork 提供連續投影與縮小後的輸出 stride；不能搭配舊版 llama DLL。

## 建置

需要 CMake 3.24 以上、支援 C++23 的編譯器，以及 vcpkg（相依套件列於 `vcpkg.json`）。
請由呼叫端傳入 vcpkg 工具鏈，`<preset>` 依平台填入 `windows`、`linux` 或 `macos`：

```sh
cmake --preset <preset> -DCMAKE_TOOLCHAIN_FILE="$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build --preset <preset>
cmake --install build/<preset> --config Release
```

安裝後會匯出 CMake 套件，以 `find_package(ime-core CONFIG)` 引入，並連結靜態 target
`ime-core::ime-core`。若以子模組方式引入，也可以直接 `add_subdirectory`，不需要另外安裝。

### 建置選項

| 選項 | 說明 |
| --- | --- |
| `IME_CORE_BUILD_TESTS` | 建置單元測試，之後以 `ctest` 執行 |
| `IME_CORE_BUILD_TOOLS` | 建置需要實際模型的手動診斷工具 `ime-core-latency-check` |
| `IME_CORE_TEST_MODEL` | 指定 GGUF 模型，額外執行 llama.cpp 的逐行 logits、KV 回退及草稿驗證測試；有 MLX 時也會執行跨後端一致性測試 |

指定模型後，也可手動執行 `ime-core-llama-backend-tests MODEL_PATH --gpu`，確認 GPU 後端的
批次 logits 與逐字推論結果。測試會檢查不同 session 的 logits 隔離、稀疏列、KV-only prefill，
以及 rewind 後的修正輸入與獨立重建的前綴是否一致；
一般推論邏輯測試另使用前綴相關的假模型，要求完整候選排序與機率和逐字 AR 完全相同。
量化 llama.cpp 後端以有效 prompt 的國字答案列比對完整與縮小詞表的分布，total variation 上限為 1%；
每個候選機率另以絕對誤差 0.025 檢查。這些界限涵蓋批次與單步 kernel 的數值差異，
與假模型要求完全相等的槽位及 row 對齊驗證分開。
連續投影另以相同輸入及列選擇，逐欄對照完整投影的對應區段，誤差上限為 0.0001。

分詞器使用訓練端 reference Encoder 產生的固定向量驗證 bytes、合併 rank、Unicode
切段、大小寫、emoji 與 span 長度邊界。另有 BPE token 增減、多處中間編輯、重複國字槽位、
手動選字、SEP 切換及草稿拒絕的回歸測試。Unicode 分類表已納入原始碼，正常建置不需要 Rust；
`tools/generate_unicode_segmentation.ps1` 與 `tools/generate_tokenizer_fixtures.ps1`
提供重新產生分類表與測試向量的方式。

需要對照目前的訓練原始碼時，在已載入 Rust/MSVC 的終端執行
`tools/check_tokenizer_training.ps1`，傳入 `-TrainingDirectory`、訓練端原始詞表
`-Model`、暫存輸出目錄 `-OutputDirectory` 及測試執行檔 `-TokenizerTests`。
工具將目前的 `model.rs`、`segment.rs` 及 IME 樣本函式複製到暫存目錄，離線編譯 reference，
記錄來源 SHA-256，再對照所有字元、可還原文字的 merge、混合文字、全部兩 byte 組合、
UTF-8 邊界與完整 `Vocab::sample`／`context_start` 樣本。訓練目錄不會被修改。
一般 CMake 測試不需要 Rust；非法 bytes 的最小回歸案例保留於 `tests/data/decoder_cases.json`。

對照範圍為提供詞表的確定性推論編碼，等同訓練端 `Encoder::encode` 或 dropout 為 0。
推論端另有讀音記法轉換、輸出候選區段限制及固定 IME 控制 token 要求；沒有移植訓練用
BPE-dropout 或通用詞表編輯功能。Decoder 對不完整或非法 bytes 採與 Rust 相同的替換邊界。

### 延遲檢查工具

```text
ime-core-latency-check MODEL_PATH TABLES_DIRECTORY VULKAN_DEVICE_ID [--cache-dir DIRECTORY] [--load-only]
```

- `VULKAN_DEVICE_ID`：例如 `Vulkan0`。
- `--cache-dir`：啟用持久 pipeline 快取。
- `--load-only`：只量測模型載入與快取，請在新的程序中執行。

此工具會測試兩個全新的 session、不同長度的前文、間隔 250 ms 的連續請求，以及閒置 2.3 秒後
恢復輸入的情況。每個請求（包含第一個）都會輸出延遲與候選字，方便比較修改前後的效能與正確性。
