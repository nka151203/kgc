Dự án CDC - Conflict Detection and Classification trong 2 bản revison của Wikipedia

## Cấu trúc

```
CDC/
├── .env                      # cấu hình LLM + embedding (không commit)
├── dataset/
│   └── data/                 # bản copy đầy đủ HKGC dataset_synth (65 bài, dùng toàn bộ để eval)
├── common/
│   ├── config.py             # cài đặt dùng chung cho mọi phương pháp (THINKING = "off")
│   ├── llm.py                # client LLM/embedding dùng chung + đếm request/token
│   ├── evaluate.py           # chấm điểm chuẩn theo annotation HKGC (mọi phương pháp)
│   ├── parse.py              # chia đoạn đúng như HKGC (+ bảng, infobox)
│   ├── sections.py           # ghép section (fetch + linker strict / WikiSTAR gốc) + chiếu nhãn xuống đoạn
│   ├── data.py               # đọc annotation, các đơn vị của bài gốc
│   ├── length_analysis.py    # điểm theo độ dài section, cho mọi phương pháp
│   ├── diff.py               # diff mức câu: hunk + từ bị đổi (diff+LLM và KGC dùng chung)
│   ├── labels.py             # định nghĩa nhãn gửi LLM (lấy từ taxonomy của WikiSTAR + PARAPHRASE)
│   └── llm_json.py           # đọc JSON từ output LLM
├── kgc/                      # KGC (v0 vs vk, cùng đầu vào/đầu ra với WikiSTAR)
│   ├── run.py                # pipeline + CLI
│   ├── config.py             # hyperparameter (tune ở đây, hoặc --config bản copy)
│   ├── chunking.py           # cắt chunk theo token như MiniRAG (1200, chồng lấn 100)
│   ├── facts.py              # trích fact (định dạng KGC cũ) -> node + cạnh của đồ thị
│   ├── joint.py              # trích câu bị sửa: mỗi bên 1 request (split, mặc định) hoặc chung 1 request (joint)
│   ├── minirag.py            # đồ thị thực thể–section (gộp theo tên); record MiniRAG cho --extract records
│   ├── paraphrase.py         # ablation: cổng paraphrase chạy trước (chỉ hai đồ thị, không SLM), mặc định tắt
│   ├── confirm.py            # xác nhận sau luật: SLM trả lời A giống / B mâu thuẫn / C mất cho từng phát hiện, chỉ giữ B
│   ├── graphdiff.py          # so hai đồ thị của chỗ sửa: node theo tên chuẩn hóa, gióng node, gộp cạnh, thay thế -> các phát hiện
│   ├── values.py             # so giá trị ngày / khoảng thời gian / số đã chuẩn hóa
│   └── ...                   # graph.py, compare.py, extract.py, verify.py: cho --label llm
├── baseline/
│   ├── wikistar/
│   │   ├── run.py            # baseline WikiSTAR
│   │   ├── taxonomy/         # taxonomy nhãn HKGC theo định dạng CSV của WikiSTAR
│   │   └── wikistar_src/     # prompt + parser copy nguyên văn từ WikiSTAR (MIT)
│   └── diff_llm/
│       └── run.py            # baseline đối chứng: diff câu + LLM, không KG
└── result/
    └── <phương pháp>/<model>/   # kết quả từng lần chạy
```

## Cài đặt

Cần `requests` và `tiktoken` (KGC cắt chunk bằng tokenizer gpt-4o giống MiniRAG; baseline không cần `tiktoken`). Prompt và parser của WikiSTAR đã được copy nguyên văn vào `baseline/wikistar/wikistar_src/` (kèm LICENSE và sha256 trong README của thư mục đó), nên CDC chạy độc lập, không cần repo WikiSTAR.

```bash
pip install requests tiktoken
```

Điền `CDC/.env`. Endpoint phải tương thích OpenAI. `*_URL_BASE` là phần URL đứng trước `/chat/completions` hoặc `/embeddings`, thường kết thúc bằng `/v1`. Script tự nối thêm đuôi này:

```
LLM_URL_BASE=https://api.openai.com/v1
LLM_MODEL_NAME=gpt-5-mini
LLM_API_KEY=sk-...

EMBEDDING_URL_BASE=https://api.openai.com/v1
EMBEDDING_MODEL_NAME=text-embedding-3-small
EMBEDDING_API_KEY=sk-...
```

**Thinking mặc định tắt** cho mọi phương pháp (WikiSTAR, diff_llm, KGC): cả ba gọi LLM qua `ChatLLM` trong `common/llm.py`, và đọc cùng một giá trị `THINKING` trong **`common/config.py`** (file config dùng chung; hyperparameter riêng của KGC vẫn ở `kgc/config.py`):

| `THINKING` | Request gửi đi |
|---|---|
| `"off"` (mặc định) | thêm `"chat_template_kwargs": {"enable_thinking": false}`: cách tắt thinking của vLLM / SGLang cho model kiểu Qwen3 |
| `"on"` | cùng trường đó, giá trị `true` |
| `"server"` | không gửi trường nào, dùng mặc định của server; dùng cho API từ chối trường này (ví dụ API của OpenAI) |

Giá trị này nằm trong khoá cache, nên câu trả lời tạo với cài đặt khác không bị dùng lại. Nó được ghi vào `metrics.json` (`llm_usage.thinking`) và in ở dòng `--- LLM usage ---`.

**Mặc định một nhãn mỗi section** cho mọi phương pháp (`MULTI_LABEL = False` trong `common/config.py`), để đúng với gold của HKGC: cả 538 section có thay đổi đều chứa đúng 1 đoạn bị sửa, và mỗi đoạn có đúng 1 `error_type`, nên gold của mỗi cặp section luôn chỉ có 1 nhãn. Đoán nhiều nhãn chỉ có thể làm tăng false positive. Mỗi phương pháp chọn nhãn của mình như sau, **prompt không đổi**:

| Phương pháp | Nhãn được giữ |
|---|---|
| WikiSTAR | nhãn đầu tiên model viết (parser của WikiSTAR sắp xếp nhãn theo số, nên thứ tự được đọc lại từ câu trả lời) |
| diff_llm | nhãn đầu tiên trong danh sách `labels` của câu trả lời |
| KGC (`--label kg`) | nhãn được nhiều phát hiện cho nhất; hòa thì lấy nhãn ở hunk sớm nhất trong văn bản, rồi phát hiện đầu tiên. Không ưu tiên luật hay nhãn nào |
| KGC (`--label llm`) | nhãn xếp hạng cao nhất |

`--multi-label` (cả ba phương pháp) giữ mọi nhãn, đúng như cài đặt gốc của WikiSTAR (prompt của nó cho chọn "one or more tags"). Kết quả ghi riêng: `<model>/multi_label/` cho WikiSTAR và diff_llm, thư mục chạy có hậu tố `_multi` cho KGC. Cache LLM dùng chung nên chạy chế độ kia không tốn request. `metrics.json` ghi `run.single_label`.

## Baseline WikiSTAR

Chạy pipeline WikiSTAR (fetch → linking → prompt → LLM) trên từng cặp `(v0, vk)`, mặc định `vk ∈ {v1, v2, v3}`. Prompt, parser và logic giữ nguyên WikiSTAR; nhãn dùng của HKGC. Riêng bước ghép section mặc định dùng linker cải tiến chung cho mọi phương pháp (`--linker wikistar` để dùng linker gốc). Chi tiết những gì giữ nguyên và những gì phải đổi nằm ở docstring đầu file `baseline/wikistar/run.py`.

Chạy từ thư mục cha của `CDC/` (hoặc đổi đường dẫn cho phù hợp):

```bash
# 1. Kiểm tra nhanh: chỉ dựng prompt, không gọi LLM (embedding không bắt buộc)
python CDC/baseline/wikistar/run.py --dry-run

# 2. Chạy thử trên 2 bài
python CDC/baseline/wikistar/run.py --limit-docs 2

# 3. Chạy đầy đủ trên cả 65 bài
python CDC/baseline/wikistar/run.py
```

Các tuỳ chọn hay dùng:

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--data` | `CDC/dataset/data` | thư mục dữ liệu (`*_annotations.jsonl` + `revisions/`) |
| `--versions` | `v1 v2 v3` | các version so với `v0` |
| `--out` | `CDC/result/wikistar` | thư mục kết quả; mỗi model một thư mục con |
| `--workers` | `4` | số request LLM song song |
| `--limit-docs N` | — | chỉ chạy N bài đầu |
| `--dry-run` | tắt | dựng prompt, ghi `prompts.jsonl`, không gọi LLM |
| `--multi-label` | tắt | giữ mọi nhãn model trả về (cài đặt gốc của WikiSTAR); mặc định chỉ giữ nhãn đầu tiên model viết, prompt không đổi. Kết quả ghi vào `<model>/multi_label/` |
| `--lenient-parse` | tắt | parse lại theo khối `{...}` cuối nếu parser WikiSTAR thất bại (**lệch khỏi WikiSTAR**, chỉ dùng để so sánh) |
| `--title-threshold` / `--content-threshold` / `--lookback` | `0.8` / `0.99` / `1000` | ngưỡng linking của WikiSTAR |
| `--linker` | `strict` | `strict`: linker cải tiến, dùng chung cho mọi phương pháp; `wikistar`: `FlexibleRevisionLinker` đúng như WikiSTAR (xem *Ghép section*) |

Response của LLM được cache trong `llm_cache.jsonl`. Chạy lại cùng model sẽ không gọi lại LLM (embedding thì vẫn gọi).

### Kết quả

Trong `CDC/result/wikistar/<model>/`:

| File | Nội dung |
|---|---|
| `predictions.jsonl` | mỗi section có thay đổi một dòng: kiểu match của linking, section được ghép làm bản trước, response gốc, nhãn đã parse, `Pred_Names` |
| `paragraph_predictions.jsonl` | dự đoán đã chiếu xuống từng đoạn văn HKGC (đơn vị chấm điểm) |
| `metrics.json` | toàn bộ chỉ số đánh giá + thông tin lần chạy |
| `llm_cache.jsonl` | cache response |
| `prompts.jsonl` | chỉ có khi `--dry-run` |

### In kết quả đánh giá

Báo cáo được in ra ở cuối mỗi lần chạy. Để in lại từ một lần chạy đã xong (không gọi API):

```bash
python CDC/baseline/wikistar/run.py --eval-only CDC/result/wikistar/<model>/metrics.json
```

Báo cáo gồm phần **chấm chuẩn theo annotation HKGC** (mục *Chấm điểm chuẩn* bên dưới), thông tin lần chạy và **LLM usage**.

### Cách WikiSTAR được chấm

WikiSTAR gán nhãn cho cả section, còn HKGC gán nhãn từng đoạn văn. Nhãn của section được chiếu xuống các đoạn văn của nó (`project_to_paragraphs` trong `common/sections.py`, dùng chung cho mọi phương pháp):

| Đoạn văn | Dự đoán |
|---|---|
| giống hệt nhau ở `v0` và `vk` | `NONE` |
| có thay đổi, section được gán nhãn conflict | tập nhãn của section |
| có thay đổi, section được gán nhãn 11 (sửa nhưng không thay đổi nội dung) | `PARAPHRASE` |
| có thay đổi nhưng section không được gửi cho LLM (ví dụ section trùng tên bị ghi đè) | `NONE` |

Mọi đoạn có thay đổi trong cùng section nhận chung tập nhãn của section: đó là độ chi tiết của WikiSTAR, và bộ chấm tính FP cho mỗi nhãn sai. Response không parse được tính là nhãn 11.

Trần điểm của WikiSTAR khi LLM trả lời đúng hoàn toàn ở mức section (kiểm tra bằng oracle): accuracy 0.991, micro-F1 conflict 0.973 trên v1–v3. Phần thiếu đến từ 12 dòng có nhãn conflict nhưng văn bản không đổi và 2 đoạn thuộc section trùng tên.

### Lưu ý về dữ liệu

Bài toán training-free nên **toàn bộ 65 bài đều dùng để đánh giá**; trường `split` trong annotation bị bỏ qua.

HKGC có 13 dòng gán nhãn conflict nhưng `text_old == text_new` (12 dòng thuộc v1–v3). Các dòng này **được giữ nguyên trong gold** như annotation; số lượng được báo trong `metrics.json` → `data_notes`.

## Ghép section (dùng chung cho mọi phương pháp)

Cả ba phương pháp (WikiSTAR, diff + LLM, KGC) xử lý **cùng các cặp section**, do cùng một đoạn code tạo ra: `common/sections.py`, bản port bước *fetch* và `FlexibleRevisionLinker` của WikiSTAR, cộng một linker cải tiến. Cờ `--linker` (cùng giá trị cho mọi phương pháp) chọn linker.

- **Fetch:** tách v0 và vk thành section theo heading. Chỉ giữ section của vk có nội dung khác v0, hoặc có tên mới.
- **Linking:** với mỗi section của vk, tìm section trước đó theo tên (Levenshtein ≥ 0.8) **hoặc** nội dung (cosine embedding ≥ 0.99). Bước này **không dùng LLM**; nó chỉ cần model embedding (`EMBEDDING_*`), và lượt gọi embedding không tính vào chi phí LLM.
  - `--linker wikistar`: đúng như WikiSTAR. Duyệt ngược các section trước đó, **lấy section đầu tiên vượt một trong hai ngưỡng**. Với lịch sử thật nhiều revision, section đầu tiên gặp thường là bản gần nhất của chính nó. Với lịch sử chỉ gồm `[v0, vk]`, mọi section v0 cùng một thời điểm, nên section đầu tiên gặp là section **gần cuối bài nhất**: 29/538 section có thay đổi của HKGC bị ghép nhầm sang section khác tên, dù HKGC không đổi tên section nào ("Đợt 3" → "Đợt 4", vì 1 − 1/5 = 0,8; "Ngày 18" → "Ngày 28"; "Quân Giải phóng miền Nam Việt Nam" → "Phía Quân Giải phóng miền Nam Việt Nam"). Cặp ghép nhầm có 100% số câu nằm trong diff.
  - `--linker strict` (**mặc định**, `StrictRevisionLinker`): cùng hai ngưỡng của WikiSTAR, thêm bốn luật: (1) section trước có **tên trùng hoàn toàn** được lấy trước; (2) section trước mà tên của nó **vẫn còn trong vk** thuộc về section cùng tên đó, không ghép cho section khác; (3) hai tên có **số khác nhau** không được ghép theo tên; (4) trong các ứng viên vượt ngưỡng, lấy **ứng viên tốt nhất** (cả hai > nội dung > tên, rồi độ giống cao hơn) thay vì ứng viên đầu tiên. Section bị đổi tên vẫn ghép được theo tên gần giống (≥ 0,8) hoặc theo nội dung giữ nguyên (≥ 0,99).

  | Linker | Ghép đúng (bên cũ chứa đúng đoạn v0) | Ghép sang section khác tên |
  |---|---|---|
  | `wikistar` | 509/538 | 29 |
  | `strict` | **538/538** | **0** |

  Với WikiSTAR, chỉ đúng 29 prompt đó thay đổi; mọi prompt khác giữ nguyên từng byte. Prompt, parser và taxonomy của WikiSTAR không đổi. Cache LLM dùng chung, nên chạy lại với `--linker wikistar` để có lại kết quả cũ không tốn request mới (thư mục kết quả giống nhau, nên lần chạy sau ghi đè lần trước; `metrics.json` ghi `linker`).
- Section không tìm được section trước → `NO_CHANGE`. WikiSTAR cũng chỉ có thể ra nhãn này, vì taxonomy cho section mới là rỗng.
- **Chiếu nhãn xuống đoạn** (`project_to_paragraphs`, giống nhau cho cả ba): đoạn không đổi → `NONE`; đoạn có đổi → nhãn conflict của section, hoặc `PARAPHRASE` nếu section là `NO_CHANGE`.

Vì cùng bước ghép và cùng cách chiếu nhãn, **trần điểm khi LLM đúng hoàn toàn ở mức section là như nhau** cho cả ba phương pháp (micro-F1 conflict 0.973, xem *Cách WikiSTAR được chấm*). Muốn cải thiện bước ghép thì sửa `common/sections.py`, cả ba phương pháp sẽ đổi theo. Còn 3 đoạn gold không đặt được vào section nào: văn bản của chúng trong annotation đã được HKGC chuẩn hoá (bỏ định dạng markdown), nên không khớp nguyên văn với section; lỗi này ở bước chiếu nhãn, như nhau cho mọi phương pháp.

## Baseline đối chứng: diff + LLM (không KG)

`baseline/diff_llm/run.py` là bản đối chứng cho KGC: cùng cặp section, cùng hunk diff, cùng định nghĩa nhãn, nhưng **không có fact và KG**. Khoảng cách giữa hai phương pháp là phần mà fact và KG đóng góp.

Cho mỗi section có thay đổi của mỗi cặp `(v0, vk)`:
1. diff câu giữa section cũ và section mới (`common/diff.py`); không còn hunk → `NO_CHANGE`;
2. 1 request: hunk (câu cũ, câu mới, từ bị đổi) và định nghĩa nhãn (`common/labels.py`: các định nghĩa trong taxonomy của WikiSTAR, cộng `PARAPHRASE`), trả về tập nhãn của section;
3. chiếu xuống đoạn như WikiSTAR.

```bash
python CDC/baseline/diff_llm/run.py --dry-run
python CDC/baseline/diff_llm/run.py --limit-docs 2
python CDC/baseline/diff_llm/run.py
python CDC/baseline/diff_llm/run.py --multi-label    # mọi nhãn, ghi vào <model>/multi_label/ (mặc định: một nhãn)
python CDC/baseline/diff_llm/run.py --eval-only CDC/result/diff_llm/<model>/metrics.json
```

Toàn bộ dữ liệu: 538 section có thay đổi, 535 request (3 section không còn hunk). Kết quả: `CDC/result/diff_llm/<model>/` (`predictions.jsonl` theo section, `paragraph_predictions.jsonl`, `metrics.json`, `llm_cache.jsonl`).

## KGC: SLM chỉ trích xuất và trả lời có/không, đồ thị quyết định nhãn

Mục tiêu là chạy được với **SLM**. WikiSTAR đưa nguyên section cũ và section mới vào một prompt, rồi bắt model vừa đọc vừa phân loại. Section càng dài thì việc này càng khó với model nhỏ. KGC chia việc ra:
- SLM **trích fact** từ những đoạn ngắn, và trả lời **câu hỏi có/không** về một cặp câu;
- **nhãn do phép so hai đồ thị quyết định**, không có lần gọi LLM nào để chọn nhãn.

`kgc/run.py` nhận cùng đầu vào với WikiSTAR (`v0` và `vk`), dùng cùng bước ghép section, dự đoán đa nhãn như WikiSTAR, và được chấm bằng cùng bộ chấm. Cache LLM nằm ở `CDC/result/kgc/<model>/llm_cache.jsonl`, dùng chung cho mọi cấu hình. Kết quả nằm ở `CDC/result/kgc/<model>/kg_split/` (mặc định), hoặc `kg[_joint|_hunks][_records]/` cho các ablation (`kg/` là thiết kế trích cả section trước đây).

**Pipeline** (`--label kg`, mặc định), cho mỗi cặp `(v0, vk)`:

1. **Ghép section** (`common/sections.py`, `--linker strict` mặc định, giống mọi phương pháp): cho ra các section có thay đổi của vk kèm section trước đó.
2. **Diff câu** (`common/diff.py`): các *hunk* (câu cũ, câu mới). Không còn hunk → `NO_CHANGE`.
3. **Hai đồ thị nhỏ cho mỗi chỗ sửa**: chỉ dựng đồ thị cho **các câu bị sửa của hai section có diff**, không dựng KG cho cả bài v0.
   - **Trích riêng từng bên** (`kgc/joint.py`, `--edit-scope split`, mặc định): các chỗ sửa của một section được gom nhóm (tối đa `--chunk-tokens` (1200) token văn bản cũ + mới mỗi nhóm), rồi **mỗi bên của mỗi nhóm có 1 request riêng** (`SIDE_EXTRACT_PROMPT`). Request của bản cũ chỉ thấy các câu bị sửa của bản cũ, `--context-sentences` (1) câu không đổi trước và sau lấy *từ bản cũ*; request của bản mới tương tự với vk. **Không request nào thấy revision kia**, nên SLM không thể chép thông tin từ bên này sang bên kia (rò rỉ thông tin), cũng không thể ngầm so sánh hai bên. Không trích fact từ câu ngữ cảnh. Nếu một bên trống (chỉ thêm hoặc chỉ xoá) thì bên đó không có request. Một chỗ sửa lớn hơn ngân sách được cắt thành các mảnh như MiniRAG (`kgc/chunking.py`), mảnh thứ i của bản cũ đi cùng nhóm với mảnh thứ i của bản mới.
     ```
     {"facts": [facts của đoạn văn]}          (một request cho bản cũ, một request cho bản mới)
     ```
   - Ablation `--edit-scope joint`: **1 request thấy cả hai bên** (ORIGINAL và REVISED) và được yêu cầu dùng cùng một tên cho cùng một thực thể (`JOINT_EXTRACT_PROMPT`, trả về `{"old": [...], "new": [...]}`). Cách này giữ được nhiều node chung hơn, nhưng **có rủi ro rò rỉ**: SLM thấy bản kia nên có thể chép fact hoặc tên từ bên này sang bên kia, và việc "viết giống nhau phần không đổi" đã là một dạng so sánh do SLM làm.
   - **Không đưa infobox vào prompt**: trước đây infobox của revision được chèn làm ngữ cảnh (để gọi tên đầy đủ), nhưng nó chiếm khoảng 37% token đầu vào, và SLM nhỏ có thể chép tên / số từ infobox đè lên câu bị sửa (che mất đúng chi tiết cần so) hoặc trích fact từ chính infobox. Giờ prompt chỉ có các câu bị sửa và câu ngữ cảnh của chính bên đó.
   - Ablation khác, cũng trích riêng từng bên, cắt chunk MiniRAG `--chunk-tokens`/`--chunk-overlap`: `--edit-scope section` (cả section cũ / mới: thiết kế trước, thư mục `kg/`) và `--edit-scope hunks` (chỉ các câu bị sửa, không có câu ngữ cảnh).
   - **Định dạng fact** (`kgc/facts.py`) là của KGC cũ (`kgc/prompts.py`, `EXTRACT_PROMPT`; `SIDE_EXTRACT_PROMPT` và `JOINT_EXTRACT_PROMPT` dùng cùng luật):
     ```
     {"facts": [{"subject", "subject_type", "relation", "object", "object_type", "time", "location"}]}
     ```
     **Ngôn ngữ:** `subject` và `object` giữ nguyên ngôn ngữ của văn bản (chép nguyên văn tên, số, ngày); **`relation` viết bằng tiếng Anh** (cụm động từ ngắn: `attacked`, `commanded by`, `did not capture`), giữ nguyên phủ định và chiều. Luật này là dòng đầu tiên của `FIELD_RULES`, có ví dụ Việt → Anh ("tấn công" → `attacked`, "không thể chiếm" → `could not capture`), và mẫu JSON ghi `"relation": "English verb phrase"`: lần chạy 4 bài ngày 30/12, khi luật còn là một dòng cuối không có ví dụ, 42% relation (825/1.956) vẫn là tiếng Việt. Lý do: relation là thứ duy nhất được so bằng embedding (gộp cạnh, luật thay thế) và đưa vào câu hỏi có/không; mô hình embedding và SLM chủ yếu học trên tiếng Anh, và hai bên viết cùng một cụm tiếng Anh thì gộp được ngay bằng chuẩn hoá. Relation không bao giờ được so với văn bản (xác định chỗ sửa dùng tên node).
     **Không có trường `evidence`** (cả `--label llm`): SLM không phải chép lại câu, nên ít token output hơn. **Mỗi fact mang nguồn gốc**: code ghi lại fact (và các node của nó) được trích từ những hunk nào (`origins` trong `kgc/minirag.py`; với `split`: các hunk của nhóm thay đổi trong prompt đó). Khi cần câu gốc cho câu hỏi có/không, code lấy câu của **chính các hunk đó** có nhiều từ chung với tên nhất. Một node hay một cạnh được tính là **nằm trong chỗ sửa** khi nó được trích từ một hunk có từ bị đổi ở bên của nó; không cần tên của nó xuất hiện nguyên văn trong câu. (Với `--edit-scope section` không có nguồn gốc theo hunk, nên dùng cách cũ: tên có trong hunk có từ bị đổi.)
     **Fact 7 trường, trường không có thì `X`**: `subject | subject_type | relation | object | object_type | time | location`. `subject_type`, `object_type` là `TIME/PERSON/LOCATION/QUANTITY/EVENT/OTHER` ("thực thể có loại T khi một T_CONFLICT sẽ thay đổi nó", định nghĩa lấy từ taxonomy, cắt bỏ vế so sánh hai bản "in the current revision so that it contradicts..." vì lời gọi trích xuất chỉ thấy một bản). Luật các trường dùng chung cho mọi prompt trích xuất (`FIELD_RULES`, `FACT_JSON` trong `kgc/prompts.py`). **`subject`, `object` là thực thể** (tên hoặc cụm danh từ), không bao giờ là hành động, mục đích hay mệnh đề: động từ vào `relation`, cái nó tác động là `object`, mỗi hành động một fact ("Sư đoàn 5 tuyên bố tiêu diệt 1.200 quân" → (`Sư đoàn 5`, `claimed to kill`, `1200|quân`), không phải object `tiêu diệt 1.200 quân`); object không lặp lại relation; trạng thái không có thực thể khác ("căn cứ thất thủ") → relation `had outcome`, object `thất thủ`, loại OTHER. Code bỏ fact có subject hoặc object chỉ là chỗ giữ chỗ (`X`, `-`, `TRUE`, `FALSE`, `unknown`). Không có `value`, `evidence`: code tự tìm giá trị và câu gốc. Code đổi mỗi fact thành phần tử của đồ thị: `subject`, `object` → node theo loại; `relation` → cạnh, giữ chiều; `time` → node TIME, `location` → node LOCATION, cả hai **gắn vào chính câu khẳng định đó** làm metadata (`quals` trong `kgc/minirag.py`). Loại của node là loại được gán nhiều nhất; node có giá trị ngày luôn là TIME, giá trị số luôn là QUANTITY.
     - **Metadata của quan hệ: chỉ `time` và `location`** (`QUALIFIER_RULE`): lúc nào, ở đâu hành động của quan hệ diễn ra, khi câu nêu nó như hoàn cảnh. "Đêm 15/5/1972, Sư đoàn 5 tấn công An Lộc" → (Sư đoàn 5, attacked, An Lộc, time=`1972-05-15-X:X X NIGHT X`); "Việt Minh tấn công Pháp ở Hà Nội" → (Việt Minh, attacked, Pháp, location=Hà Nội). **Phép thử**: bỏ ngày / nơi đi mà phần còn lại vẫn là fact trọn vẹn → metadata; không thì là object ("sinh ngày", "diễn ra ngày", "đóng quân ở", "chiếm" một nơi). Lý do: S-R-O thuần không biết ngày / nơi nào thuộc hành động nào, nên khi hai ngày hay hai nơi đổi chỗ thì không thấy gì đổi. **Sự kiện không tên** (một trận tấn công) là chính quan hệ có metadata; loại EVENT chỉ cho sự kiện có tên riêng.
     - **Ngày: một mẫu cho cả object lẫn `time`**, `YYYY-MM-DD-hh:mm MÙA BUỔI MỨC` (8 ô), **ô nào văn bản không nói thì `X`**: `1907-X-X-X:X X X X` (1907), `1907-12-12-17:20 X X X`, `1972-12-18-X:X X NIGHT X` (đêm 18/12/1972), `1967-X-X-X:X X X LATE` (cuối năm 1967). **MÙA**: `SPRING SUMMER AUTUMN WINTER DRY RAINY`, giao mùa nối `-` **theo chiều thời gian** (`WINTER-SPRING` cho "đông xuân", `AUTUMN-WINTER` cho "thu đông"; code tự xếp lại nếu SLM viết ngược; hai mùa không liền nhau → `X`). **BUỔI**: `MORNING NOON AFTERNOON EVENING NIGHT`. **MỨC**: `EARLY MID LATE` (đầu/giữa/cuối, thượng/trung/hạ tuần). **Khoảng**: `ĐIỂM/ĐIỂM` ("đông xuân 1967 – 1968" → `1967-X-X-X:X WINTER X X/1968-X-X-X:X SPRING X X`; "5 - 15 tháng 7 năm 1968" → `1968-07-05-X:X X X X/1968-07-15-X:X X X X`). **Chỉ ghi những gì có trên mặt chữ** (không suy mùa từ tháng, buổi từ giờ), riêng năm viết tắt thì viết đủ ("1946–47" → 1947; code cũng tự đọc đủ năm 2 chữ số ở đầu cuối của khoảng). Code đưa mọi cách viết về một dạng (`kgc/values.py`, `canonical_date`), nên cùng một ngày là cùng một node.
     - **So hai ngày** (`decide`, cùng một hàm cho object và `time`): ô nào cả hai cùng biết thì phải bằng nhau, ô một bên thiếu thì không so. Mùa khớp với chính nó và giao mùa chứa nó (`WINTER` / `WINTER-SPRING`), khác mùa khác cùng chu kỳ (4 mùa và khô/mưa không so với nhau). Buổi chỉ khớp chính nó. MỨC khác nhau là khác khi cùng mức chi tiết ("đầu 1967" / "cuối 1967"); một bên không có MỨC là khớp. **Tháng ↔ mùa** (luật, không hỏi SLM; theo chiều bản cũ → bản mới, `time_shift`): tháng → mùa chứa tháng đó là **đồng nghĩa**, không nhãn ("tháng 12/1974" → "mùa khô 1974"), tháng → mùa không chứa nó là **TIME_CONFLICT** ("tháng 12/1974" → "mùa mưa 1974"); tháng của mỗi mùa: khô 11–4, mưa 5–10, xuân 1–3, hạ 4–7, thu 8–10, đông 11–12, giao mùa lấy cả hai. Mùa → tháng là **INFO_LOSS** ("mùa khô" → "tháng 11": tháng không có căn cứ trong bản cũ; luật `time_season_to_month` / `qualifier_season_to_month`). Năm vẫn phải khớp: khác năm là TIME_CONFLICT. Không so buổi với giờ. **Khoảng / khoảng**: đầu so đầu, cuối so cuối ("5 - 15/7" → "5 - 15/8": TIME_CONFLICT). **Điểm / khoảng**: khớp một đầu hoặc nằm trong là khớp, nằm ngoài là khác; thiếu năm thì code không quyết.
     - **Số lượng: `SỐ|ĐƠN VỊ`** (`QUANTITY_RULE`). ĐƠN VỊ là phần chữ còn lại (vật được đếm / đo, cả "khoảng", "hơn"). **Đơn vị đếm từng cái, không chia nhỏ hơn 1** (người, lính, vũ khí, xe, tàu, máy bay, làng): SỐ là số nguyên viết liền, số viết bằng chữ / "vạn" đổi ra chữ số ("1.200 quân" → `1200|quân`, "hai vạn quân" → `20000|quân`). **Đơn vị đo** (km, tấn, %, thời lượng): SLM chép SỐ đúng như văn bản ("2,5 km" → `2,5|km`, "1.886 tấn" → `1.886|tấn`). **Khoảng**: `THẤP/CAO|ĐƠN VỊ` ("~600-1,400 quân" → `600/1400|quân`). Tên có số (Sư đoàn 304, Đồi 300) không phải số lượng. Code đọc SỐ theo một luật (`plain_number`: dấu `.`/`,` theo sau đúng từng nhóm 3 chữ số là phân cách hàng nghìn, còn lại là thập phân; đúng với mọi số trong 65 bài), nên `1.886|tấn` và `1886|tấn` là một giá trị. **Số đọc được hai cách** (đúng một dấu, theo sau 3 chữ số: "1,500 km") giữ cả cách đọc kia (`1500~1.5|km`). Khóa node là số + đơn vị (`1200 QUÂN`), không tính cách đọc kia. SLM không viết theo mẫu thì code tự tách số từ chữ (`number_value`).
     - **So hai số lượng** (`decide`): khác đơn vị → code không quyết, hỏi SLM "cùng thực thể?". Cùng đơn vị: số / số bằng nhau, khoảng / khoảng cùng hai đầu, số / khoảng nằm trong. Bằng nhau theo cách đọc thường → giống; khác theo mọi cách đọc → QUANTITY_CONFLICT; chỉ bằng nhau theo cách đọc kia (`1,500|km` / `1.5|km`) → hỏi SLM.
   - `--max-tokens` (8192) giới hạn mỗi câu trả lời. JSON bị cắt dở vẫn giữ các fact đã viết xong (với trích chung: fact trước khoá `"new"` thuộc bản cũ, sau đó thuộc bản mới), fact lặp lại chỉ tính một lần. Ablation `--extract records` (chỉ khi trích riêng từng bên): định dạng record của MiniRAG (`kgc/minirag.py`).
   - Node thực thể **nối với node section** nhắc đến nó. Mỗi node mang **tên chuẩn hóa** (`kgc/minirag.py`, `canon_name`): chuẩn hóa Unicode, bỏ dấu câu và ký tự đặc biệt, gộp dấu cách, viết hoa toàn bộ. Dấu tiếng Việt được giữ ("Hà" khác "Hạ"). Cùng tên chuẩn hóa là cùng node. **Riêng thực thể QUANTITY có số thì khoá node là giá trị của nó** (số + chữ đơn vị), để một số viết nhiều cách là một node: "1.200 quân", "1,200 quân", "1200 quân" → `1200 QUÂN` (chỉ chuẩn hóa tên thì dấu chấm thành dấu cách: `1 200 QUÂN` khác `1200 QUÂN`). Chữ đơn vị không được diễn giải: "1.200 lính" là node `1200 LÍNH`, khác node; nếu nó thay chỗ "1200 quân" thì code không tự quyết (khác đơn vị) mà hỏi SLM "cùng thực thể?" kèm hai câu.
4. **Cổng paraphrase: ablation, mặc định tắt** (`kgc/paraphrase.py`; `--paraphrase-gate`). Đã được thay bằng bước xác nhận (bước 6): ở lần chạy thật, cổng cho micro-F1 conflict 0,359 (không có cổng: 0,405), chỉ 7/30 section paraphrase đúng. Phần dưới mô tả cổng khi bật. Paraphrase là nhãn khó nhất ở các lần chạy thật, nên **được quyết trước**: section là `PARAPHRASE` thì nhận nhãn đó và **không luật conflict nào được hỏi**; section `NOT_PARAPHRASE` mới đi tiếp vào bước 5. **Cổng chỉ đọc hai đồ thị**: không đọc văn bản, không gọi SLM. Kế thừa EmbPairSim (*Measuring Graph-to-Graph Semantic Similarity in Knowledge Graphs*, 2026): mỗi thực thể của một đồ thị tìm thực thể khớp nhất ở đồ thị kia, điểm là tỷ lệ thực thể được khớp.

   Ý tưởng: paraphrase **đổi cách viết nhưng giữ các đơn vị nội dung**; conflict **giữ cách viết nhưng đổi một đơn vị**. Điều chỉnh so với EmbPairSim:
   - **chiều cũ → mới** (định nghĩa PARAPHRASE: mọi fact cũ còn, thêm chi tiết vẫn được); EmbPairSim đi từ đồ thị nhỏ sang đồ thị lớn;
   - **đơn vị** = các node **có loại** của đồ thị cũ (PERSON, LOCATION, EVENT, ngày, số lượng); node OTHER và relation là cách diễn đạt, bị bỏ (EmbPairSim cũng thấy relation thêm nhiễu);
   - **ngày, số lượng khớp theo giá trị đã chuẩn hóa** (`kgc/values.py`; tháng → mùa chứa nó là giống); chỉ có giá trị cùng loại không tương thích → **bị đổi** (một conflict);
   - **tên khớp** khi cùng tên chuẩn hóa, hoặc có node mới cùng loại với cosine tên > `NODE_ASK_THRESHOLD` (0,75), fuzzy > `NODE_FUZZY_THRESHOLD` (0,5) **và cùng các con số trong tên** (`Sư đoàn 304` không khớp `Sư đoàn 308`); không có embedder thì chỉ fuzzy và con số. Không ghép 1–1 (như EmbPairSim). Không train KGE (training-free): dùng embedding văn bản của tên node.
   - *Điểm*: S = (tỷ lệ đơn vị được khớp) · (0 nếu có giá trị bị đổi, ngược lại 1). S ≥ `--paraphrase-tau` (0,8) → `PARAPHRASE`. Không có đơn vị nào → S = 1. Các ngưỡng cố định, không tune trên gold.
   - *Giới hạn đã biết*: (a) thay đổi chỉ nằm ở relation ("chiếm được An Lộc" → "không chiếm được An Lộc") qua cổng thành PARAPHRASE; (b) đồ thị không chứa dấu `[^N]`, nên section chỉ mất chú thích cũng thành PARAPHRASE (luật citation của bước 5 không chạy cho section đó); (c) câu bị xóa chỉ có node OTHER không làm giảm S.

   Section `NOT_PARAPHRASE` mà các luật ở bước 5 không tìm thấy gì thì **lấy nhãn từ cổng** (`fallback_finding`): giá trị bị đổi → `TIME_CONFLICT` / `QUANTITY_CONFLICT` (luật `paraphrase_value`); còn lại → `INFO_LOSS` (node cũ không còn; luật `paraphrase_lost`).

   `metrics.json` ghi `paraphrase_gate`: số section qua cổng, ROC-AUC và PR-AUC của S (không phụ thuộc τ), precision / recall / F1 của PARAPHRASE tại τ. `predictions.jsonl` ghi kết quả của cổng cho từng section (`paraphrase`: S, tỷ lệ đơn vị khớp, giá trị bị đổi, đơn vị không còn, cặp khớp gần). `--no-paraphrase-gate` cho lại đúng pipeline cũ (chỉ các luật).
5. **So hai đồ thị** (`kgc/graphdiff.py`; khi bật cổng ở bước 4 thì chỉ với section `NOT_PARAPHRASE`). Mỗi nhãn ở đây là một **nghi vấn**, được xác nhận ở bước 6. **Không luật mặt chữ nào tự kết luận nhãn**: code chỉ tự quyết khi so được giá trị đã chuẩn hóa (ngày, số cùng đơn vị); mọi trường hợp khác là câu hỏi có/không cho SLM, kèm câu gốc của bản cũ và bản mới.
   - **Node** (trong một đồ thị và giữa hai đồ thị): chỉ hai tên chuẩn hóa **giống hệt** mới là một node. Không có fuzzy score, không so số trong tên: `Sư đoàn 304` / `Sư đoàn 308`, `1.200 quân` / `1200 lính` đều là hai node, và chuyện chúng có cùng nghĩa hay không là do SLM trả lời ở các bước sau.
   - **Gióng node** (graph alignment, `--node-ask-threshold` 0,75, `--node-fuzzy-threshold` 0,5, `--node-ask-top-k` 2): sau bước trên, một node chỉ có ở bản cũ và một node chỉ có ở bản mới có thể vẫn là cùng một thực thể, chỉ viết khác ("Chiến tranh Đông Dương" / "cuộc Chiến tranh Đông Dương", độ giống ký tự 0,898; "lực lượng VNDCCH" / "quân đội VNDCCH", 0,781). Code chọn ứng viên: không phải node TIME (ngày được so bằng giá trị), loại tương thích, cosine embedding của hai tên `> 0,75` **và** fuzzy score của hai tên chuẩn hóa (`canon_name`, tỉ lệ giống ký tự của difflib, 0–1) `> 0,5`, tối đa 2 ứng viên tốt nhất cho mỗi node cũ. Cổng fuzzy cần vì cosine cao vẫn ghép hai thực thể khác nhau cùng loại: "Hải Phòng" / "Đông Hà" có cosine 0,82 nhưng fuzzy 0,25. Mỗi ứng viên là **1 câu hỏi có/không** cho SLM (`SAME_ENTITY_PROMPT`), **kèm câu gốc của bản cũ và câu của bản mới** chứa hai tên (code tìm trong các hunk mà node được trích ra) và lời nhắc chung cho mọi câu hỏi: "khác số, ngày, địa điểm hoặc người là khác nghĩa, dù chỉ khác một chữ số hay một cái tên; cùng một số viết cách khác, hoặc từ đồng nghĩa, là cùng nghĩa". Các cặp "có" được ghép 1–1 theo cosine cao nhất trước rồi gộp; sau đó toàn bộ đồ thị được tính lại (node chung, chỗ sửa, thay thế, ghép cặp). SLM chỉ trả lời có/không, không gán nhãn.
   - **Gộp cạnh**: giữa hai node có ở cả hai bản, hai câu **cùng chiều** có cosine của hai cụm quan hệ `> EDGE_MERGE_THRESHOLD` (0,95) (giống hệt sau chuẩn hóa thì tính là 1) được gộp luôn, không hỏi SLM.
   - **Đọc thay đổi**, chỉ ở những chỗ diff đổi chữ. **Nguyên tắc: một nhãn chỉ được ra khi đã có quyết định**, do code (so giá trị đã chuẩn hóa) hoặc do một câu trả lời "không" của SLM; **cosine thấp không bao giờ tự ra nhãn**, cosine chỉ dùng để chọn cặp nào đáng hỏi.
     - **thay thế**: một node chỉ có ở bản cũ (T) và một node chỉ có ở bản mới (U) cùng nối với **một node giữ nguyên, bằng cùng quan hệ** (cùng chiều, cosine > `EDGE_MERGE_THRESHOLD`). Nghĩa là U đã thay chỗ T; **Node thời gian và số lượng không làm neo** (là giá trị, không phải thực thể: hai nơi bị đánh cùng tháng không phải một nơi);
     - **ghép trong câu bị sửa** (luật `pairing`, khi không có node neo): một câu đổi cả hai đầu của cùng một fact ("Sư đoàn 304 có 1.200 quân" → "Sư đoàn 308 có 1.500 quân"). Trong cùng một hunk, node chỉ có ở bản cũ và node chỉ có ở bản mới **cùng loại**, chưa được luật nào giải thích, là cùng một chi tiết bị đổi: mỗi loại có đúng một cũ và một mới thì ghép luôn; nhiều hơn thì ghép theo câu giống nhất (cùng vai, cosine > `EDGE_MERGE_THRESHOLD`);
     - **quyết định một cặp thay thế / ghép** (`decided_by` trong `findings`), theo thứ tự:
       1. `value`: cả hai có giá trị cùng loại thì code so. Ngày: mọi ô cả hai cùng có phải bằng nhau. **Số lượng** theo mẫu `SỐ|ĐƠN VỊ` ("khoảng 1.200 quân" → `1200|khoảng quân`; "80%" → `80|%`). Cùng đơn vị thì so số (`1200|quân` → `1500|quân`: QUANTITY_CONFLICT). **Khác đơn vị thì code không tự quyết** (`3|ngày` / `3|tháng`, `1200|quân` / `1200|lính`), chuyển xuống bước 2. Code không hiểu đơn vị, chỉ so cách viết đã chuẩn hóa;
       2. `slm_align` / `slm`: còn lại thì hỏi SLM "cùng thực thể?" (`SAME_ENTITY_PROMPT`, kèm hai câu). Số trong tên không được code so: `Sư đoàn 304` → `Sư đoàn 308` là SLM trả lời "không" (→ PERSON_CONFLICT), `1.200 quân` → `1200 lính`, `đợt 2 năm 1968` → `đợt 2`, `Trung đoàn 201 thiết giáp (thiếu 1 tiểu đoàn)` → `Trung đoàn 201 thiết giáp` cũng do SLM trả lời. Nếu cặp đã được hỏi ở bước gióng node thì dùng lại câu trả lời, không hỏi lại. "Không" → conflict theo loại; "có" → chỉ là viết lại; không có câu trả lời → không ra nhãn. Cặp **LOCATION** được hỏi "cùng nơi không?" (`SAME_PLACE_PROMPT`): **nơi này nằm trong nơi kia** (Khe Sanh / Quảng Trị) tính là cùng nơi; câu trả lời "không cùng thực thể" ở bước gióng node không được dùng lại cho cặp địa điểm. Cặp mà cả hai node là `OTHER` không có nhãn và không được hỏi (`substitution_untyped`);
     - **hai câu giữa cùng hai node giữ nguyên**: một câu cũ vẫn tách sau khi gộp cạnh và **được trích từ câu bị sửa** (theo nguồn gốc của fact) được hỏi SLM cùng câu mới gần nhất (cả hai chiều, cosine `> EDGE_ASK_THRESHOLD` 0,5): "hai câu có thể cùng đúng không?" (`SAME_RELATION_PROMPT`, kèm câu gốc của mỗi bên). Chỉ câu trả lời **"không"** → `EVENT_CONFLICT`; "có" → gộp; cosine ≤ 0,5 → coi là hai câu không liên quan, không hỏi, không nhãn. (Thiết kế trước tự ra EVENT khi cosine ≤ 0,75; luật đó chỉ đúng 7/365 lần ở lần chạy qwen36 trước nên đã bỏ.);
     - **metadata của cùng một câu khẳng định** (`qualifier_prompts`): câu khẳng định giữa hai node giữ nguyên, được code gộp (cùng chiều, cùng quan hệ hoặc cosine > `EDGE_MERGE_THRESHOLD`), có metadata ở cả hai bản. Metadata khớp nhau (thời gian khớp hoặc một bên thiếu, cùng nơi hoặc một bên thiếu) được ghép trước; phần còn lại: mỗi bên còn một thì ghép, nhiều hơn thì ghép theo cùng thời gian (so nơi) hoặc cùng nơi (so thời gian). Thời gian khác giá trị → `TIME_CONFLICT` (luật `qualifier_time`); hai nơi khác tên → hỏi "cùng nơi không?", "không" → `LOCATION_CONFLICT` (`qualifier_location`). Metadata chỉ có ở một bên thì không kết luận conflict (luật xóa có thể hỏi; câu hỏi xóa hiện cả metadata của câu). Ví dụ "ngày 19/12 đánh Pháp ở Hà Nội, ngày 20/12 ở Nam Định" → đổi chỗ hai nơi: hai câu hỏi cùng nơi, "không" → LOCATION_CONFLICT. Cặp đã được luật thay thế / ghép so thì không so lại;
     - **xóa**: node chỉ có ở bản cũ, không bị thay hay ghép, được trích từ câu bị sửa. **Không tự gán INFO_LOSS chỉ vì không tìm thấy chữ**: SLM được hỏi "bản mới còn nêu ý này không?" (`STILL_STATED_PROMPT`: các fact cũ của node, câu gốc, và phần bản mới của **chính các hunk đó**; hunk bị xóa hết thì ghi là câu đã bị xóa). Chỉ câu trả lời **"không"** → `INFO_LOSS`; "có" hoặc không có câu trả lời → không nhãn. Node mà giá trị hoặc tên vẫn còn trong section mới thì không được hỏi: lối tắt này chỉ bớt câu hỏi, không bao giờ tự ra nhãn;
     - **chú thích**: dấu `[^N]` của câu cũ bị sửa không còn trong section mới → `INFO_LOSS`.

   | Kết quả so | Nhãn |
   |---|---|
   | thay thế hoặc ghép trong câu bị sửa, được quyết là khác (giá trị đã chuẩn hóa, hoặc SLM "không cùng thực thể") | `{TIME, PERSON, LOCATION, QUANTITY, EVENT}_CONFLICT` theo loại của node |
   | metadata của cùng một câu khẳng định: thời gian khác giá trị, hoặc SLM nói hai nơi "không cùng nơi" | `TIME_CONFLICT` / `LOCATION_CONFLICT` |
   | câu cũ giữa hai node giữ nguyên, SLM nói "không thể cùng đúng" với câu mới gần nhất | `EVENT_CONFLICT` |
   | node cũ không bị thay, SLM nói bản mới "không còn nêu"; hoặc mất dấu `[^N]`; hoặc thời gian từ mùa thành tháng | `INFO_LOSS` |
   | không có gì ở trên, hoặc bước 6 bác mọi nghi vấn | `NO_CHANGE` → `PARAPHRASE` |

   Mặc định section chỉ giữ một nhãn: nhãn được nhiều phát hiện cho nhất, hòa thì lấy nhãn ở hunk sớm nhất (`section_labels`, xem *Mặc định một nhãn mỗi section*). `--multi-label` giữ mọi nhãn.

   Câu hỏi có/không gửi cho SLM sau bước trích: "cùng thực thể?" (gióng node, rồi các cặp thay thế code chưa quyết), "hai câu có thể cùng đúng?" và "bản mới còn nêu ý này không?". Mỗi câu hỏi chỉ kèm câu bị sửa của hai bên, không kèm cả section. Câu trả lời không có "yes"/"no" được đếm (`unanswered`) và không ra nhãn.

   **Chẩn đoán trích xuất** (không phải nhãn): mỗi section có con số bị sửa trong hunk mà không node nào của bên đó viết ra (SLM không trích fact đó, hoặc viết ngày thiếu năm) được đếm ở dòng `extraction gaps`, chi tiết qua `SectionDiff.unexplained_numbers()`.
6. **Xác nhận các nghi vấn** (`kgc/confirm.py`, `CONFIRM_PROMPT`; `--confirm`, mặc định bật). Luật của bước 5 bắt được phần lớn lỗi thật nhưng cũng báo nhầm nhiều ở section chỉ viết lại. Vì vậy **mỗi phát hiện có nhãn** (trừ mất chú thích, là luật mặt chữ chắc chắn) được đưa lại cho SLM, **1 câu hỏi cho mỗi phát hiện**, kèm câu cũ bị sửa (câu trong hunk của phát hiện có nhiều từ chung nhất với chi tiết cũ) và phần bản mới của chính hunk đó (dài quá 1200 ký tự thì lấy 4 câu giống nhất). Câu hỏi nêu nghi vấn ("X became Y" hoặc "X is missing"), báo trước rằng nghi vấn hay sai, và yêu cầu chọn một chữ cái:
   - **A** giống: viết lại, đổi thứ tự, đồng nghĩa, tên ngắn / đầy đủ, số hay ngày viết cách khác, hoặc thêm chi tiết;
   - **B** mâu thuẫn: bản mới đặt người, nơi, ngày, số khác hoặc hành động ngược lại vào chỗ chi tiết cũ;
   - **C** mất: bản mới không còn nói chi tiết đó, dưới bất kỳ cách viết nào.

   **Chỉ B giữ lại phát hiện.** A và C bỏ phát hiện. Câu trả lời không đọc được (không có A/B/C) thì giữ, như khi không có bước này. Section không còn phát hiện nào → `PARAPHRASE`. SLM không gán nhãn: loại conflict vẫn do luật ở bước 5 quyết. Câu hỏi dùng `--check-temperature` (0) và `--check-max-tokens` (16); câu trả lời được đọc bằng `parse_choice` (bỏ phần think, lấy chữ cái A/B/C đứng riêng).
   - *Giới hạn đã biết*: (a) C cũng bỏ phát hiện xóa, nên `INFO_LOSS` gần như chỉ còn đến từ mất chú thích; (b) cách hỏi này được chọn trong khoảng 10 biến thể thử trên 5 bài đầu, nên số liệu trên các bài đó có thể lạc quan: cần chạy lại trên các bài còn lại; (c) số câu hỏi tăng thêm đúng bằng số phát hiện có nhãn.

   `metrics.json` ghi `confirm`: số câu hỏi, số A / B / C / không đọc được, và theo từng luật (`by_rule`, ví dụ `substitution:A`). Mỗi phát hiện trong `predictions.jsonl` có trường `confirm`. `--no-confirm` cho lại đúng pipeline chỉ có luật.
7. **Nhãn của section**: một nhãn (hoặc mọi nhãn với `--multi-label`), rồi chiếu xuống đoạn như WikiSTAR.

Tri thức về nhãn chỉ gồm ánh xạ của taxonomy. Không có luật riêng cho ngôn ngữ, lĩnh vực hay dataset, và không có ví dụ lấy từ dataset trong prompt.

**Ablation**
- `--edit-scope section`: trích riêng từng bên, cả section (thiết kế trước). Cùng với `--edit-scope hunks` (trích riêng từng bên, chỉ câu bị sửa), đo phần đóng góp của việc trích chung.
- `--context-sentences 0`: trích chung, không có câu ngữ cảnh quanh chỗ sửa.
- `--extract records`: record MiniRAG thay cho fact. Đo ảnh hưởng của cách biểu diễn.
- `--label llm`: thiết kế trước đó. Trích cặp fact, rồi 1 request/section để LLM xác minh và gán loại, với KG của cả bài làm ngữ cảnh (`--context`). Đo hiệu quả khi để LLM phân loại.
- Baseline `diff_llm`: diff câu rồi LLM phân loại, không có KG.

```bash
python CDC/kgc/run.py --dry-run                  # đếm request trích xuất, không gọi API
python CDC/kgc/run.py --limit-docs 2             # chạy thử
python CDC/kgc/run.py                            # 65 bài, v1 v2 v3 (một nhãn mỗi section)
python CDC/kgc/run.py --multi-label              # mọi nhãn, ghi vào kg_split_multi/
python CDC/kgc/run.py --edit-scope joint         # ablation: 1 request thấy cả hai bên (rủi ro rò rỉ)
python CDC/kgc/run.py --edit-scope section       # ablation: trích riêng từng bên, cả section (thiết kế trước)
python CDC/kgc/run.py --edit-scope hunks         # ablation: trích riêng từng bên, chỉ câu bị sửa, không ngữ cảnh
python CDC/kgc/run.py --edit-scope section --extract records  # ablation: record MiniRAG thay cho fact
python CDC/kgc/run.py --label llm                # ablation: LLM phân loại
python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_split/metrics.json
```

**Hyperparameter nằm trong `kgc/config.py`**, gom một chỗ để tune. Thứ tự ưu tiên: cờ dòng lệnh > file `--config` > `kgc/config.py`. Để thử một cấu hình, copy file, sửa các tên cần đổi (các tên khác giữ giá trị mặc định), rồi chạy:
```bash
cp CDC/kgc/config.py my_config.py      # sửa vài dòng trong bản copy
python CDC/kgc/run.py --config my_config.py
```
Tên không có trong `kgc/config.py` sẽ bị báo lỗi, để tránh gõ sai. `metrics.json` ghi file config (`run.config`) và mọi giá trị đã dùng (`run.params`). Linker (`--linker`) và ba ngưỡng của nó (`--title-threshold`, `--content-threshold`, `--lookback`) **không** nằm trong config: chúng phải giống nhau cho mọi phương pháp để tất cả cùng phân loại một tập cặp section.

Tuỳ chọn: `--edit-scope` (`split`/`joint`/`section`/`hunks`), `--extract` (`facts`/`records`). Siêu tham số (tên trong `kgc/config.py` viết hoa, cờ tương ứng viết thường có gạch ngang):
- trích xuất: `--max-tokens` (8192; 0 = mặc định của server), `--extract-temperature` (0: cùng văn bản cho cùng fact; `server` = không gửi, dùng mặc định của server), `--chunk-tokens` (1200: chunk MiniRAG, và với trích chung là số token văn bản tối đa của một request), `--chunk-overlap` (100), `--context-sentences` (1, trích chung);
- gióng node: `--node-ask-threshold` (0,75, cosine của hai tên để hỏi SLM "cùng thực thể?"), `--node-fuzzy-threshold` (0,5, fuzzy score của hai tên chuẩn hóa, cũng phải vượt để hỏi), `--node-ask-top-k` (2, số ứng viên hỏi cho mỗi node cũ);
- xác nhận: `--confirm` / `--no-confirm` (bật);
- cổng paraphrase (ablation): `--paraphrase-gate` / `--no-paraphrase-gate` (tắt), `--paraphrase-tau` (0,8, cố định); cổng dùng lại `--node-ask-threshold` và `--node-fuzzy-threshold`;
- cạnh và câu hỏi: `--edge-merge-threshold` (0,95, gộp luôn), `--edge-ask-threshold` (0,5, câu cũ còn tách và câu mới gần nhất trên ngưỡng này thì hỏi SLM; dưới ngưỡng là không liên quan), `--check-max-tokens` (16, trần của mỗi câu trả lời có/không), `--check-temperature` (0: cùng câu hỏi cho cùng câu trả lời; `server` = không gửi);
- linker (giống mọi phương pháp): `--linker` (`strict`/`wikistar`), `--title-threshold`, `--content-threshold`, `--lookback`.

Chỉ dùng cho `--label llm`: `--context`, `--alias-threshold`, `--top-k`, `--max-candidates`, `--sim-threshold`.

**Số request trích xuất** trên toàn bộ dữ liệu (v1–v3), đo bằng dry-run (tokenizer o200k; số thật phụ thuộc tokenizer của model):

| Thiết kế | Request from scratch | Thực tế (prompt trùng gửi 1 lần) | Token input (from scratch) | Token / request: trung bình | p50 | p90 | max |
|---|---|---|---|---|---|---|---|
| **KGC: trích riêng từng bên, câu bị sửa (mặc định, `split`)** | **1.475** | **1.436** | **2,25 triệu** | 1.525 | 1.486 | 1.797 | 2.855 |
| KGC trích chung (`--edit-scope joint`, rủi ro rò rỉ) | 746 | 744 | 1,48 triệu | 1.988 | 1.907 | 2.527 | 3.678 |
| KGC trích riêng cả section (`--edit-scope section`) | 1.508 | 1.243 | 2,74 triệu | 1.817 | 1.770 | 2.319 | 2.442 |
| WikiSTAR (cả section cũ + mới) | 538 request phân loại | 538 | – | 2.833 | 2.275 | 5.072 | **15.254** |

Khoảng 1.100 token mỗi request là phần hướng dẫn cố định (luật ngày khoảng 320, metadata 240, luật các trường và định nghĩa loại 230, số lượng 200, phần còn lại là nhiệm vụ và mẫu JSON; đếm bằng cl100k), nằm ở đầu prompt, nên server bật prefix caching thì chỉ xử lý một lần. **Mỗi request ngắn và bị chặn trên** (≤ 1200 token văn bản), khác WikiSTAR (tối đa 15.254): đây là điều quyết định với SLM.

Thêm vào đó là các **câu hỏi có/không về hai câu**, mỗi câu khoảng 150–400 token input, output tối đa `--check-max-tokens` (16) token. Số câu hỏi chỉ biết sau khi trích, và được in ở báo cáo (`yes/no questions to the SLM`).

Khi chạy thật, `metrics.json` → `llm_usage.prompt_tokens_per_request` ghi phân bố này theo token của API, và `completion_tokens_per_request` ghi phân bố token output.

So token output giữa fact và record MiniRAG trên cùng các chunk, cùng trần token:
```bash
python CDC/kgc/run.py --limit-docs 10                    # fact (mặc định)
python CDC/kgc/run.py --limit-docs 10 --extract records  # record MiniRAG
```
So `output tokens per request` và `answers_at_max_tokens` của hai lần chạy (in ở cuối, hoặc dùng `--eval-only` với hai file `metrics.json`).

**Đánh giá**: dùng bộ chấm chuẩn giống WikiSTAR. Phần chẩn đoán (`kgc/evaluate.py`) in ra:
- số node của hai bên, số node có ở cả hai bên, số cặp node gióng bằng SLM; số thay thế (và số thay thế cùng giá trị); số câu hỏi có/không theo loại (cùng thực thể, cùng đúng, còn nêu), số câu trả lời không có yes/no, số cặp node còn nhiều câu sau khi gộp cạnh;
- mỗi luật (`substitution`, `pairing`, `substitution_untyped`, `relation` (tách vì cosine thấp hoặc khác chiều), `relation_slm` (SLM nói "không"), `removal`, `citation`) cho ra bao nhiêu phát hiện, bao nhiêu nhãn trong đó là nhãn gold của section, và phân bố nhãn;
- với đoạn contradiction và INFO_LOSS: section có được gửi không, có phát hiện không, có đúng nhãn không;
- số đoạn PARAPHRASE mà section không có phát hiện nào;
- xác nhận: số câu hỏi, số A / B / C / không đọc được;
- cổng paraphrase (khi bật): số section qua cổng, ROC-AUC / PR-AUC của S và P / R / F1 tại τ.

Kết quả: `predictions.jsonl` (mỗi section: nhãn, hunk, thống kê hai đồ thị, các phát hiện kèm luật), `paragraph_predictions.jsonl`, `metrics.json`.

## Điểm theo độ dài section (mọi phương pháp)

`common/length_analysis.py` trả lời câu hỏi: **khi section dài ra, phương pháp nào bị giảm điểm?**
- Độ dài của một đoạn = số từ của section chứa nó trong vk + section cùng tên trong v0, tức đúng lượng văn bản WikiSTAR đưa vào một prompt.
- Chấm trên các đoạn có văn bản đổi và các đoạn gold là conflict.
- Chia nhóm theo phân vị (`--bins`, mặc định 4), nên ngưỡng lấy từ dữ liệu chứ không chọn tay.

```bash
python CDC/common/length_analysis.py \
    wikistar=CDC/result/wikistar/<model> \
    diff_llm=CDC/result/diff_llm/<model> \
    kgc=CDC/result/kgc/<model>/kg \
    --out CDC/result/length_<model>.json
```

Script in micro-F1 (conflict) và F1 có/không conflict theo từng nhóm độ dài cho mỗi phương pháp, kèm phân bố số token input mỗi request. Chạy cho từng kích thước model để có đường "điểm theo độ dài" cho paper.

## Đo chi phí LLM (áp dụng cho mọi phương pháp)

Mọi phương pháp (các baseline và `kgc/run.py`) gọi LLM qua `common/llm.py`, để chi phí được đo cùng một cách:

```python
from common.llm import ChatLLM, load_env, print_llm_usage

llm = ChatLLM(out_dir / "llm_cache.jsonl")
text, usage = llm.complete(prompt)              # hoặc llm.chat(messages, **params)
...
report["llm_usage"] = llm.usage.to_dict()       # ghi vào metrics.json
print_llm_usage(report["llm_usage"])
```

Các trường trong `metrics.json` → `llm_usage` (**không tính request embedding**):

| Trường | Ý nghĩa |
|---|---|
| `llm_requests` | số lần gọi LLM mà phương pháp cần (tính cả lần lấy từ cache) |
| `api_calls_this_run` | số request thực sự gửi lên API trong lần chạy này |
| `cache_hits` | số lần lấy từ cache |
| `failed_requests` | số request vẫn lỗi sau khi thử lại (không có token) |
| `prompt_tokens` | tổng token đầu vào |
| `completion_tokens` | tổng token đầu ra (gồm cả reasoning token nếu API tính vào đây) |
| `reasoning_tokens` | phần reasoning trong `completion_tokens`, nếu API có báo |
| `total_tokens` | `prompt_tokens + completion_tokens` |
| `requests_without_usage` | số response API không trả `usage`; khác 0 nghĩa là tổng token bị thiếu |
| `prompt_tokens_per_request` | phân bố token input của từng request (`mean`, `p50`, `p90`, `p99`, `max`): request có vừa context của SLM không |
| `completion_tokens_per_request` | phân bố token output của từng request: thời gian sinh, và model có bị lặp tới trần token không |

Token lấy từ trường `usage` mà API trả về, được lưu kèm trong cache. Vì vậy chạy lại (lấy từ cache) vẫn báo đúng chi phí của phương pháp, còn `api_calls_this_run` cho biết lần đó thực sự tốn bao nhiêu request. Token của từng request cũng có trong `predictions.jsonl` (trường `Usage`).

## Chấm điểm chuẩn (áp dụng cho mọi phương pháp)

`common/evaluate.py` chấm **đúng theo annotation HKGC**, không gộp và không bỏ đơn vị hay nhãn nào:

- **Đơn vị**: mỗi dòng annotation = `(doc_key, rev_new_id, paragraph_idx)`; mặc định v1–v3 của 65 bài, tức 1632 đơn vị.
- **Gold**: `error_type` (8 nhãn: `NONE`, `PARAPHRASE`, `TIME/PERSON/EVENT/QUANTITY/LOCATION_CONFLICT`, `INFO_LOSS`) và `semantic_transition` (`NO_CHANGE`, `CONTRADICTION`, `DELETE`) lấy nguyên từ dữ liệu.
- **Dự đoán**: mỗi phương pháp trả về một tập nhãn `error_type` cho mỗi đơn vị; đơn vị không có dự đoán tính là `NONE`. Chấm theo tập so với nhãn gold duy nhất: mỗi nhãn dự đoán sai bị tính một FP, `accuracy` yêu cầu tập dự đoán đúng bằng `{gold}`.
- **Chỉ số**: P/R/F1 từng nhãn, accuracy, macro-F1 (8 nhãn), macro-F1 và micro-F1 trên 6 nhãn conflict, conflict detection (có nhãn conflict hay không), cùng các chỉ số đó cho `semantic_transition` và theo từng version.

Một phương pháp mới chỉ cần tạo `preds = {(doc_key, rev_new_id, paragraph_idx): {nhãn, ...}}` rồi gọi:

```python
from common.evaluate import evaluate, gold_units, print_standard_report
report = evaluate(gold_units(annotations), preds)
```
