# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Đặng Thùy Dung · **MSSV:** 2A202604116 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-6.2-sol`, `MODEL_FAST=gpt-6-luna` · giá (USD / 1M token vào / ra): strong 2 / 10, fast 0.10 / 0.50

## 0. Đọc repo (mục 0.1)

1. **Tính công bằng & luồng song song:** Mọi hệ thống đều dùng chung một hàm `generate()` với cùng system prompt, nên khác biệt chủ yếu nằm ở ngữ cảnh truy xuất được; cache trả lại cả token và latency gốc để lần chạy lại không bị méo do cache hit tức thì. Khi chạy song song qua `imap` (`kb/llm.py`), mỗi thread con có bộ đếm token/chi phí riêng và khi kết thúc sẽ được cộng dồn vào bộ đếm của luồng đã gọi (`_merge` dưới `_lock`).
2. **Metadata của trang:** `prev`/`next` và `links` mô tả mạch điều hướng và liên kết chéo giữa các trang (dùng trong Part 3 `follow_links` để đi theo liên kết và Part 5 lớp deterministic để tạo cạnh `NEXT`, `LINKS_TO`); `symbols` liệt kê các ký hiệu API/tên phương thức trên trang (dùng để nối `MENTIONS` và tách tên object/class cho `MEMBER_OF` trong lớp deterministic).
3. **Dự đoán trước khi chạy:** Flat RAG dễ thua ở **conflict**, **cross_component** và **multi_hop** (cùng một phần của **aggregation**), vì top-k chunk theo từ khóa thường gom các đoạn rời rạc hoặc thiên về một trang có mật độ từ khóa cao, thiếu khả năng nối quan hệ đa bước hoặc đối chiếu hai nguồn mâu thuẫn nhau.

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
| --- | --- | --- | --- |
| timeline-js | 24 | best-practices | 7 |
| timeline-react | 21 | integrations | 6 |
| examples | 13 | about | 5 |
| features | 12 | graph-nexus | 3 |
| installing | 10 | site | 1 |
| basics | 8 | **tổng** | **110** (443 612 ký tự) |

Dài nhất: `graph-nexus-timeline-js-api` (41 246 ký tự) · ngắn nhất: `examples-teammessages` (105 ký tự) · **16 cặp gần trùng** (Jaccard shingle-5 ≥ 0.5, khác section), tất cả `timeline-react-*` → `timeline-js-*` · 76/110 trang không có symbol nào · top symbol (số trang): `Chart.load` 12, `Chart.layout` 10, `Chart.foreground` 8, `Graph.neighbours` 6, `Chart.setProperties` 6, `Chart.options` 6.

Sự trùng lặp lớn giữa `timeline-react-*` và `timeline-js-*` (16 cặp gần trùng) dễ làm các kết quả truy xuất bị lấn bởi các trang tương đồng ngữ nghĩa nhưng khác nền tảng hoặc khác ngữ cảnh triển khai. Với những câu hỏi cần ghép nhiều khái niệm rải ở các trang khác nhau (như `multi_hop` hay `cross_component`), một vài chunk top-k khó bao phủ đủ toàn bộ mạch thông tin. Riêng ở trường hợp PDF/Leaflet (`about-security`, `features-pdf-export`, `integrations-third-party-libraries`), thông tin nằm rải rác và có điểm đối nghịch/bổ sung giữa các trang nên chunk-level retrieval dễ chỉ lấy được một mảnh ghép.

## 2. Chunking, BM25, flat RAG

`fixed`: 499 chunk, trung vị 1200 ký tự · `heading`: 808 chunk, trung vị 386 ký tự, dài nhất 3577 (một khối code liền không có dòng trống). Đo trên 23 câu có gold page, BM25, không gọi LLM (`gold tìm được / tổng gold`):

| Câu | Loại | Gold page | `fixed` top-6 | `heading` top-6 | `fixed` top-3 | `heading` top-3 |
| --- | --- | --- | --- | --- | --- | --- |
| q01 | single_hop | integrations-webgl | 1/1 | 1/1 | 1/1 | 1/1 |
| q09 | cross_component | basics-combos, basics-map-mode | 1/2 | 1/2 | 1/2 | 1/2 |
| q11 | conflict | about-security, features-pdf-export, integrations-third-party-libraries | 2/3 | 3/3 | 2/3 | 2/3 |
| q17 | multi_hop | about-alpha-beta-features, features-aggregate-links | 2/2 | 2/2 | 1/2 | 2/2 |
| q18 | multi_hop | about-deprecation-process, installing-upgrading | 1/2 | 1/2 | 1/2 | 0/2 |
| q23 | multi_hop | about-performance, basics-combos, basics-layout-basics | 3/3 | 3/3 | 2/3 | 3/3 |
| **23 câu** |  | recall trung bình | **0.92** | **0.93** | **0.88** | **0.90** |

`heading` nhỉnh hơn nhẹ ở cả top-6 (`0.93` so với `0.92`) và top-3 (`0.90` so với `0.88`), nhưng chênh lệch không lớn; đổi lại `heading` gọn hơn đáng kể về kích thước ngữ cảnh (top-6 `heading` chỉ khoảng 2300 ký tự so với ~7200 ký tự của `fixed`, giúp ít loãng ngữ cảnh hơn). Breadcrumb giữ ngữ cảnh phân cấp (title/section/heading) giúp phân biệt các mục con trùng tên ở các trang khác nhau (như ở `q11` khi đối chiếu các trang bảo mật, xuất PDF và thư viện bên thứ ba), còn tách `camelCase` giúp khớp các tên hàm/thuộc tính/API đặc thù (như `webGLSupport` ở `q01`) khi người dùng viết tách từ hoặc viết thường.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
| --- | --- | --- | --- |
| q01 (dừng ngay bước 1) | 1 | `answer` | judge: đủ ngữ cảnh |
| (phải `follow_links`) | – | **không câu nào trong 25 câu dùng `follow_links` hay `open_page`** | – |
| q24 (unanswerable) | 4 | `search` ×4 (license / pricing, mỗi lần +1–2 chunk) | hết `max_steps`, `sufficient=False` → trả lời "does not cover" (điểm 1.0) |
| q07 (aggregation) | 4 | `search` ×4 (centrality, mỗi lần +2–4 chunk) | hết `max_steps` (điểm 1.0, flat 0.5) |
| q11 (conflict) | 1 | `answer` | judge cho là đủ sau lần search đầu → thiếu `features-pdf-export` (recall 0.67, điểm 0.5) |

21/25 câu dừng ở bước 1; q13 cần 1 search thêm; q07, q24, q25 chạy hết 4 bước. Trung bình **2.4 lời gọi LLM/câu** (flat 1.0), token vào 2154 so với 999, chi phí/câu $0.0025 so với $0.0026.

Agentic tốn trung bình thêm **1.4 lời gọi LLM/câu** (2.4 so với 1.0) và 2154 token vào so với 999 của flat, nhưng chi phí/câu vẫn xấp xỉ flat ($0.0025 so với $0.0026) vì phần đánh giá/điều phối bước dùng model `fast` (`gpt-6-luna`), đồng thời ngữ cảnh trung bình đưa cho generator ở agentic chỉ **775 token** so với **953 token** của `flat_rag.answer(k=6)` (do `tool_search(k=4)` chọn lọc gọn hơn). Judge trong vòng lặp agentic thường coi ngữ cảnh hiện có đã "đủ trả lời" ngay sau lượt tìm đầu tiên nên quyết định `answer` sớm (như ở `q11`), không chủ động đi tìm trang đối lập thứ hai hoặc gọi `follow_links`/`open_page` khi chưa bị ép thiếu thông tin rõ rệt.

## 4. Compiled wiki

* Dòng `CONFLICT:` (trích nguyên văn, `data/wiki/dependencies-security.md`): *"CONFLICT: PDF chart export requires importing PDFKit, with SVG-to-PDFKit optional [graph-nexus-about-security] vs PDF export through `chart.export()` needs no additional dependency, import, or script tag [graph-nexus-features-pdf-export]"*
* Trang gốc: `about-security` dòng 27 *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."* · `features-pdf-export` dòng 20 *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."* · `integrations-third-party-libraries` dòng 25 *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*
* Lint ghi 16 dòng; 15 dòng bắt đầu bằng `CONFLICT:`, 1 dòng (topic `time`) là dương tính giả do chứa chữ "not conflicting".
* Chi phí index wiki: **132 lời gọi**, 205 977 token vào / 70 459 ra, **$0.45**, 22 topic, 16 trang trùng.

Mâu thuẫn ở `dependencies-security.md` là có thật về mặt phát biểu tài liệu: `about-security` và `integrations-third-party-libraries` nêu việc xuất PDF dùng `PDFKit` (kèm `SVG-to-PDFKit` tùy chọn), trong khi `features-pdf-export` khẳng định PDF writer tích hợp sẵn trong Nexus và không cần thư viện/import/script tag bổ sung; ở dòng `CONFLICT:` này wiki đã nêu hai trang chính nhưng chưa gom đủ cả `integrations-third-party-libraries` vào cùng câu đối chiếu. Kiểm tay 3 dòng `CONFLICT:` (PDF ở `dependencies-security.md`, obfuscation ở `dependencies-security.md`, và lens vs grid ở `combos`): **2/3 là mâu thuẫn thật**. Ngoài PDF, dòng obfuscation cũng là mâu thuẫn thật: `about-security` dòng 22 viết *"Source code is obfuscated and minified before distribution"*, còn `timeline-js-obfuscation-requirements` dòng 12 viết *"Graph Nexus ships readable ES-module source and does not require obfuscation…"*; trong đó `combos` giữa `lens` và `grid` chủ yếu phản ánh hai chế độ hiển thị/cơ chế khác nhau hơn là mâu thuẫn trực tiếp, còn `time` là dương tính giả do cụm từ "not conflicting".

## 5. Knowledge graph

Đồ thị đầy đủ: **1160 node, 3905 cạnh** (bản `--no-llm`: 398 node / 1398 cạnh). Chi phí index: **110 lời gọi**, 113 200 / 75 280 token, **$0.98**.

| Lớp | Node | Quan hệ (số cạnh) |
| --- | --- | --- |
| deterministic | Page 110, Symbol 266, Section 11, Object 11 | MENTIONS 434 · LINKS_TO 347 · MEMBER_OF 256 · IN_SECTION 110 · NEXT 95 |
| llm (858 triple) | Feature 251, Option 124, Value 118, Component 111, Method 56, Library 38, Event 35, Mode 29 | CONFIGURED_BY 234 · PART_OF 227 · REQUIRES 161 · DEFAULT_IS 102 · ALTERNATIVE_TO 52 · IGNORES 36 · INCOMPATIBLE_WITH 30 · REPLACED_BY 16 |
| derived | – | MENTIONED_IN 1233 · RELATED 572 (bản `--no-llm`: 156) |

* Tỉ lệ triple bị loại: sai ontology **0%**, sai evidence **0%** (858/858 giữ lại; 854 evidence khớp nguyên văn, 4 qua ngưỡng ≥ 70% từ trùng — đều là đoạn code nhiều dòng).
* **3 triple hữu ích nhất (từ `out/triples.jsonl`):**
  1. `PDF chart export -[REQUIRES]-> PDFKit` [graph-nexus-about-security] — evidence: *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."* (một vế của mâu thuẫn q11)
  2. `chart.combo.open -[INCOMPATIBLE_WITH]-> map mode` [graph-nexus-basics-map-mode] — evidence: *"You can't open combos in map mode."*
  3. `serialized charts with parentId-created combos -[INCOMPATIBLE_WITH]-> Nexus versions older than 5.1` [graph-nexus-basics-combos] — evidence: *"Charts with combos created using this method which are serialized cannot be loaded in versions of Nexus older than 5.1."*
* **1 triple sai lọt qua bộ lọc:** `chart.combo.uncombine -[REQUIRES]-> combo with no parent` [graph-nexus-basics-combos] — evidence: *"The function moves all child nodes out of the combo, as long as the combo has no parent."* "Combo không có parent" là một **điều kiện** để `uncombine` chạy, không phải một thực thể mà `uncombine` cần; tail là cụm do LLM tự đặt, không có nguyên văn trên trang. Triple vẫn lọt vì `REQUIRES` thuộc ontology và evidence khớp nguyên văn — bộ lọc không kiểm tên thực thể hay nghĩa của quan hệ.

## 6. GraphRAG

q11 *"Does PDF export in Nexus require any third-party library?"* · seeds: `ent:pdf export`, `ent:nexus`, `page:…third-party-libraries`, `page:…about-security`, `page:…basics-architecture`.

|  | Node | Cạnh | Trang trong subgraph | Gold trong subgraph | Trang được gắn passage | Gold trong passage |
| --- | --- | --- | --- | --- | --- | --- |
| hub cut-off = 40 | 197 | 390 | 49 | 3/3 | pdf-export, chart-export, api, graph-nexus, about-security, integrations-webgl | 2/3 |
| không cut-off | 359 | 822 | 89 | 3/3 | (cùng 6 trang, đổi thứ tự) | 2/3 |
| flat top-6 | – | – | 6 | 3/3 | – | – |

Context ≈ 2800 token ở cả hai cấu hình (bị chặn bởi `MAX_FACTS=40`, `MAX_PAGES=6`). Điểm q11: flat / agentic / wiki / graph / hybrid đều 0.5.

So với top-6 của flat (chỉ lấy trực tiếp 6 chunk/trang khớp nhất), subgraph của `q11` mở rộng ra 49 trang và vẫn giữ đủ `3/3` gold pages, nhưng khi chọn `MAX_PAGES=6` theo số lần được fact trích dẫn, `integrations-third-party-libraries` bị đẩy ra ngoài vì ít fact được xếp hạng cao trỏ tới hơn so với các trang như `pdf-export`, `chart-export`, `api`, `graph-nexus` hay `about-security`. Việc bỏ hub cut-off làm subgraph phình từ 197 lên 359 node và 390 lên 822 cạnh (89 trang), nhưng kích thước context giữ nguyên ~2800 token và tập 6 trang passage không đổi (chỉ đổi thứ tự) vì `MAX_FACTS=40`, `MAX_PAGES=6` và `_edge_score` đã cắt lọc mạnh ở tầng ngữ cảnh — cho thấy hub cut-off chủ yếu kiểm soát chi phí duyệt đồ thị và độ phình của subgraph, còn việc chọn thông tin cuối cùng phụ thuộc quyết định vào xếp hạng fact và ngưỡng `MAX_FACTS`/`MAX_PAGES`.

## 7. Benchmark

25 câu · generator = judge = `gpt-6.2-sol` · 150/150 lượt, 0 lỗi (từ `out/benchmark.md`):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| closed_book | 36% | 0% | 5.39 | 1.0 | 51 / 172 | 0.0018 | 0 |
| flat | 88% | 93% | 2.84 | 1.0 | 999 / 59 | 0.0026 | 0 |
| agentic | 92% | 92% | 6.30 | 2.4 | 2154 / 209 | 0.0025 | 0 |
| wiki | 68% | 98% | 2.72 | 1.0 | 1775 / 57 | 0.0041 | 0 |
| graph | 80% | 85% | 2.66 | 1.0 | 2636 / 52 | 0.0058 | 0 |
| hybrid | 86% | 98% | 2.81 | 1.0 | 2812 / 59 | 0.0062 | 0 |

| type (n) | closed_book | flat | agentic | wiki | graph | hybrid |
| --- | --- | --- | --- | --- | --- | --- |
| single_hop (13) | 42% | 92% | 96% | 69% | 85% | 85% |
| multi_hop (4) | 50% | 88% | 88% | 88% | 75% | 88% |
| cross_component (3) | 50% | 83% | 83% | 50% | 67% | 100% |
| aggregation (2) | 0% | 75% | 100% | 25% | 75% | 75% |
| conflict (1) | 0% | 50% | 50% | 50% | 50% | 50% |
| unanswerable (2) | 0% | 100% | 100% | 100% | 100% | 100% |

Nhóm multi_hop + cross_component + conflict (8 câu): flat 81% · graph 69% · hybrid 88% (+6 điểm %, dưới ngưỡng bonus 15).

Bootstrap có cặp, 1000 lần lấy mẫu lại 25 câu, seed 17 (`python tools/bootstrap_ci.py`), hiệu accuracy so với flat:

| A − flat | agentic | hybrid | graph | wiki | closed_book |
| --- | --- | --- | --- | --- | --- |
| hiệu | +4% | −2% | −8% | −20% | −52% |
| 95% CI | [+0%, +10%] | [−8%, +4%] | [−16%, −2%] | [−36%, −6%] | [−64%, −38%] |

1. **Thắng theo loại câu hỏi:** `agentic` đạt tổng điểm cao nhất (92%) và thắng ở `aggregation` (100%, ví dụ `q07` đạt 1.0 nhờ 4 lượt tìm kiếm bổ sung) cùng `single_hop` (96%); `hybrid` đạt 100% ở `cross_component` (ví dụ `q14` chỉ `hybrid` đạt 1.0 trong khi `graph` đạt 0). Với `wiki` (68%), cả 3 câu bị 0 điểm (`q03`, `q19`, `q21`) đều từ chối trả lời (*"The documentation does not cover this."*), nhưng vì ba lý do khác nhau: ở `q03`, `layouts.md` có câu *"`chart.layout()` … uses Organic by default"* và *"Organic is force-directed"*, nhưng BM25 trên các chunk wiki chỉ lấy `Layouts > How to` mà không lấy đoạn mở đầu (lỗi retrieval); ở `q19`, chunk `build-typescript > Key facts` chứa thay đổi declarations từ 6.10 đã vào context nhưng generator không nối được lỗi *"Cannot find namespace 'GraphNexus'"* với thay đổi đó (lỗi generator); chỉ `q21` là thông tin thật sự mất khi biên dịch (không bài wiki nào có danh sách ngôn ngữ WebGL không hỗ trợ).
2. **Recall vs. accuracy:** Gold-page recall không giải thích được trọn vẹn accuracy. Ở `wiki`, `compile_wiki.answer` tính recall dựa trên các slug **được trích trong bài wiki** (không phải trang gốc mà generator đọc), nên recall đạt 98% nhưng accuracy chỉ 68%: recall cao không đảm bảo đúng chunk wiki được lấy (`q03`), generator dùng được chunk đã lấy (`q19`), hay chi tiết còn sót lại sau biên dịch (`q21`). Tương tự ở câu `q11` (`conflict`), `flat` đạt **recall 1.0** nhưng **điểm 0.5** vì câu trả lời chỉ nêu một phía chứ chưa đối chiếu đầy đủ các nguồn mâu thuẫn.
3. **Điểm hòa vốn:** Công thức điểm hòa vốn là `chi phí index / phần tiết kiệm chi phí mỗi câu so với flat` (`cost_index / (cost_flat - cost_system)`). Trên bảng hiện tại, `wiki` ($0.0041/câu vs $0.0026/câu) **đắt hơn** `flat` **+$0.0015/câu** và `graph` ($0.0058/câu vs $0.0026/câu) **đắt hơn** **+$0.0032/câu** (mẫu số âm: `−$0.0015` và `−$0.0032`). Vì mỗi câu hỏi đều làm chi phí tích lũy của `wiki` và `graph` **lớn hơn** `flat` thêm nữa (cộng thêm chi phí index ban đầu $0.45 và $0.98), **không tồn tại điểm hòa vốn về chi phí** so với `flat` nếu chỉ xét trực tiếp chi phí mỗi câu hiện tại.
4. **Kiểm tay 5 câu:** đồng ý với judge **4/5**. Đã kiểm `q01` closed_book (0), `q07` flat (0.5), `q11` hybrid (0.5), `q14` graph (0) — đồng ý; không đồng ý `q16` wiki (judge 0.5): câu trả lời nêu đúng `serialize` bỏ link aggregation và nhắc cả `aggregateLinks` options lẫn handler `link-aggregation`, chỉ lệch thứ tự áp lại trước/sau khi load và không nói rõ "lưu" handler (judge trừ điểm vì hai điểm này) — theo tôi judge quá khắt khe, câu này nên được 1.0. Việc dùng cùng `gpt-6.2-sol` cho cả generator và judge có thể tạo thiên lệch tự đánh giá / ưu ái cách diễn đạt quen thuộc của cùng họ mô hình (Zheng et al. 2023; Panickssery et al. 2024).
5. **Khoảng tin cậy bootstrap:** `agentic − flat` có hiệu trung bình `+4%` với 95% CI `[+0%, +10%]` — cận dưới chạm `0%` vì `agentic` không bị kém hơn `flat` ở câu nào và chỉ vượt lên ở một số câu như `q07` và `q16`, nhưng khoảng tin cậy vẫn chạm 0 nên chưa thể kết luận vượt trội thống kê mạnh trên mẫu 25 câu. Trong khi đó `graph` (`−8%`, `[-16%, -2%]`) và `wiki` (`−20%`, `[-36%, -6%]`) thấp hơn `flat` có ý nghĩa trên mẫu này.

**Giới hạn:** Đánh giá mới dừng ở bộ 25 câu cho 1 lần chạy mỗi cấu hình; generator và judge dùng chung một model (`gpt-6.2-sol`); chi phí tính theo bảng giá niêm yết Standard ngày 2026-12-02 và cache LLM phát lại latency/token gốc nên có thể khác với lần chạy lạnh hoàn toàn.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **Flat RAG (hoặc Agentic RAG khi ưu tiên độ chính xác trên câu hỏi tổng hợp/đa bước và chấp nhận độ trễ cao hơn)** làm phương án mặc định trước, vì **Flat RAG** đạt **88% accuracy** với độ trễ chỉ **2.84s**, chi phí thấp hơn (**$0.0026/câu**) và không tốn chi phí dựng chỉ mục đồ thị/wiki ban đầu (trong khi **Graph** và **Wiki** vừa tốn chi phí index $0.98/$0.45 vừa đắt hơn mỗi câu thêm +$0.0032/+$0.0015 nên không hòa vốn về chi phí so với **Flat RAG**). Nếu hệ thống có nhiều câu hỏi tổng hợp hoặc cần truy vết sâu nhiều bước trên tài liệu lớn, **Agentic RAG** (**92% accuracy**, **100% aggregation**) là lựa chọn đáng cân nhắc dù độ trễ tăng lên **6.30s**, còn **Graph/Hybrid** chỉ nên bật có chọn lọc cho các nhóm câu hỏi liên thành phần (`cross_component` đạt **100%** ở `hybrid`) sau khi đã lọc nhiễu extraction."*
