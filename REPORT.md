# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Cao Minh Quang · **MSSV:** 2A202603906 · **Provider / model:** `LLM_PROVIDER=openai` (OpenRouter), `MODEL_STRONG=nvidia/nemotron-3.5-super-vl:free`, `MODEL_FAST=nvidia/nemotron-3.5-lightning:free`

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống dùng chung generator (`flat_rag.generate`, cùng `ANSWER_SYSTEM`), chỉ ngữ cảnh khác nhau, nên chênh lệch accuracy đến từ retrieval/cách tổ chức tri thức chứ không từ prompt; judge chạy tách riêng và không tính vào chi phí. **Token song song:** mỗi thread có bộ đếm `Usage` riêng (`threading.local()`); trong `imap`, worker reset bộ đếm khi bắt đầu, xong thì `_merge` (dưới `_lock`) cộng vào bộ đếm của thread đã gọi `imap`. Benchmark chạy mỗi câu trên một thread nên số đo từng câu không lẫn nhau.
2. Header: `url, title, section, prev, next, links, symbols`; `slug` lấy từ tên file, thân là markdown. `next` → tool `follow_links` (Part 3), cạnh `NEXT` (5a). `links` → `follow_links`, cạnh `LINKS_TO` (5a), fact trong GraphRAG (6). `symbols` → cạnh `MENTIONS`/`MEMBER_OF` (5a), nền cho `RELATED` (5c), nhãn để chọn seed (6). `section` → `IN_SECTION`, điều kiện "chỉ so khác section" khi tìm trang gần trùng (4b).
3. Loại câu: single_hop, multi_hop, cross_component, aggregation, conflict, unanswerable. Dự đoán flat thua ở **multi_hop/cross_component** (một query khó kéo về 2–3 trang khác section), **conflict** (q11: chỉ thấy một phía), **aggregation** (top-6 không phủ đủ).

## 1. Khám phá corpus

110 trang, 443.612 ký tự (trung vị 2.836 ký tự/trang).

| Section | timeline-js | timeline-react | examples | features | installing | basics | best-practices | integrations | about | graph-nexus | site |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Số trang | 24 | 21 | 13 | 12 | 10 | 8 | 7 | 6 | 5 | 3 | 1 |

**Dài nhất:** `timeline-js-api` (41.246 ký tự), `timeline-react-api` (34.757) · **ngắn nhất:** `examples-teammessages` (105), `examples-projecttimeline` (119) · **Gần trùng** (Jaccard shingle 5 từ ≥ 0,5): 17 cặp, 16 cặp khác section đều là timeline-js ↔ timeline-react (cao nhất `handling-time` 0,98) · **Top symbol:** `Chart.load` 12 trang, `Chart.layout` 10, `Chart.foreground` 8; 76/110 trang không nhắc symbol nào · **Hub:** `graph-nexus-api` được 37 trang trỏ tới · **Mâu thuẫn:** `features-pdf-export` ghi *"None. The PDF writer is built into Nexus"*, ba trang khác ghi PDF export cần PDFKit.

Nhận xét: (1) **trùng lặp chiếm chỗ top-k** — với câu hỏi về Timeline, hai bản sao js/react có điểm BM25 gần bằng nhau nên top-6 bị lấp bởi nội dung lặp; (2) **thông tin rải nhiều trang** — 8/23 câu cần ≥ 2 trang gold, 6 câu có gold ở các section khác nhau; (3) **mâu thuẫn** — retrieval lấy một phía sẽ tự tin trả lời sai.

## 2. Chunking, BM25, flat RAG

`python -m tools.compare_chunking` (BM25, không gọi LLM), trên cả 23 câu answerable; `fixed` 499 chunk, `heading` 808 chunk (trung vị 386 ký tự).

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 kiểm tra WebGL | `integrations-webgl` | ✓ (hạng 1 là cửa sổ cắt ngang trang) | ✓ (hạng 1 là mục *"How to check if your environment supports WebGL"*) |
| q09 combo ↔ map mode | `basics-map-mode`, `basics-combos` | 1/2 | 1/2 |
| q10 3D view + map mode | `features-3d-view`, `basics-map-mode` | 1/2 | 1/2 |
| q11 PDF cần thư viện? | `pdf-export`, `about-security`, `third-party-libraries` | 2/3 (thiếu `pdf-export`) | **3/3** |
| q18 deprecation | `about-deprecation-process`, `installing-upgrading` | 1/2 | 1/2 |
| **23 câu** | | recall 0,92 · đủ gold 19/23 · MRR 0,862 | recall 0,93 · đủ gold 20/23 · **MRR 0,949** |

Ở mức "trang có lọt top-6", hai chiến lược gần hoà; khác biệt nằm ở **thứ hạng** (MRR của trang gold đầu tiên 0,949 vs 0,862) và việc chunk trúng là đúng mục cần đọc. Cả hai cùng trượt các câu cần ≥ 2 trang (q09, q10, q18): lỗi của retrieval một lần, không sửa được bằng chunking.

**Breadcrumb:** thân một mục thường không lặp lại tên chủ đề — mục Dependencies của trang PDF chỉ có *"None. The PDF writer is built into Nexus…"*, không có chữ "export". Ghép `PDF Export > Dependencies` vào đầu chunk đưa từ khoá của tiêu đề vào chunk. Ablation: bỏ breadcrumb thì recall@6 không đổi nhưng MRR giảm 0,949 → 0,886. **Tokenizer:** tài liệu viết `setMapMode`, `GraphNexus.webGLSupport()`, người hỏi viết "map mode", "WebGL support"; tách camelCase/dotted cho hai cách viết khớp nhau. Query `setMapMode`: tokenizer của lab trả `basics-map-mode` hạng 1, tokenizer thường trả **0 kết quả**. Nhưng trên 23 câu viết bằng ngôn ngữ tự nhiên, tokenizer thường nhỉnh hơn 1 câu (q10; recall 0,96 vs 0,93) vì token tách thêm làm loãng điểm ở các trang API dài — lợi ích phụ thuộc cách đặt câu hỏi.

## 3. Agentic loop

Search ban đầu top-4 → tối đa 4 bước *judge (fast) → tool*; dừng khi judge chọn `answer`, tool không thêm item mới (`stuck`), hoặc hết bước. Judge trả sai định dạng → gọi lại với ngân sách ×2 → vẫn lỗi thì `answer` với `sufficient=False`. Trace: `python -m tools.agentic_trace`.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (WebGL) | 1 | search(câu hỏi) → judge `sufficient=True` → answer | judge đủ |
| *(follow_links)* câu tự đặt: "Which pages does the map mode documentation link to, and what does the linked time bar page say about map mode?" | 4 | search → search → `open_page(basics-map-mode)` → lặp lại query bước 2 (+0 item) | stuck |
| q25 (Svelte) | 4 | search ×4 ("graph-nexus svelte installation" +4, "Nexus svelte integration" +4, "graph-nexus svelte" +4, "graph-nexus svelte integration" +0) → *"The documentation does not cover this."* | stuck |

**Judge không bao giờ chọn `follow_links`** (0/25 câu benchmark, kể cả câu tự đặt ở trên khi chính judge ghi `missing: "outbound links from map mode documentation"`); nó còn lặp lại query cũ dù prompt liệt kê lịch sử và cấm lặp — điều kiện `stuck` mới chặn được vòng lặp. Judge cũng **quá tự tin**: 21/25 câu dừng ở bước 1, kể cả q09/q10/q18 mới có 1/2 trang gold; ở q11 top-4 thiếu `pdf-export` mà judge vẫn báo đủ → *"Yes, PDF export requires PDFKit"*.

**Chi phí so với flat** (25 câu, benchmark): **2,2 lời gọi/câu vs 1** và **3.925 vs 1.426 token/câu (×2,8)**, latency 19,4 s vs 4,9 s; câu tốn nhất q25: 6 lời gọi, 18.198 token. Vì judge dừng sớm, agentic cho điểm trùng flat ở cả 25 câu: chi phí thêm không mua được gì trên corpus này.

## 4. Compiled wiki

16 cặp near-duplicate được ánh xạ timeline-react → timeline-js; mọi bài wiki trích nguồn `[slug]` từng dòng. **Build lần 1 hỏng:** model reasoning tiêu hết ngân sách token cho phần suy nghĩ → 12/110 trang 0 fact và **9/22 bài bị cắt cụt**; `export.md` dừng trước mục Conflicts nên không tìm ra mâu thuẫn PDF. Sửa: bài chưa tới `## Related topics` coi như chưa xong, thử tối đa 3 lần với ngân sách ×1/×2/×4. Build lần 2: 110/110 trang có fact, 22/22 bài đầy đủ, 12 dòng `CONFLICT:`.

- **Dòng `CONFLICT:` về PDF** (`data/wiki/export.md`): *"CONFLICT: The PDF writer is built into Nexus, requiring no extra dependencies, imports or script tag loading [graph-nexus-features-pdf-export] vs PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries]"*. **Kiểm tra trên trang gốc — có thật:** `graph-nexus-features-pdf-export.md` dòng 20: *"None. The PDF writer is built into Nexus, so there is nothing extra to install…"*; `graph-nexus-integrations-third-party-libraries.md` dòng 25: *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*; thêm `about-security` dòng 27 (*"requires importing PDFKit"*) và `installing-upgrading` dòng 74 (`pdfkit.standalone.js` *"Required for PDF export"*). Dòng này không vào `_lint.md` vì model không viết nó thành gạch đầu dòng. Trong các CONFLICT khác có dương tính giả, ví dụ "obfuscation bắt buộc" [best-practices-obfuscation-requirements] vs "không cần" [timeline-js-obfuscation-requirements] là hai sản phẩm khác nhau.
- **Chi phí index wiki** (`out/index_costs.json`, tổng 2 lần build): **267 lời gọi** (200 + 67), **433.665 token vào / 1.344.811 token ra**, ~12.066 s LLM, giá 0 (model free).

## 5. Knowledge graph

`python -m kb.graph_build`: **908 node, 3.781 cạnh** (bản `--no-llm`: 398 / 1.398). Thống kê: `python -m tools.graph_stats`.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node Page / Section / Symbol / Object | 110 / 11 / 266 / 11 | deterministic |
| `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 | deterministic |
| Node thực thể (Feature 125, Option 113, Value 71, Method 61, Component 57, Event 35, Library 31, Mode 17) | 510 | llm |
| `PART_OF` / `CONFIGURED_BY` / `REQUIRES` / `DEFAULT_IS` / `IGNORES` / `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `REPLACED_BY` | 299 / 197 / 103 / 74 / 31 / 30 / 16 / 15 | llm |
| `MENTIONED_IN` / `RELATED` | 990 / 784 | derived |

Chi phí lớp LLM: 143 lời gọi strong (110 trang + 33 lần gọi lại), 182.743 / 734.887 token vào/ra.

- **Tỉ lệ bị loại: sai ontology 0%, sai evidence 0%** (765/765 triple được giữ). Tuy nhiên 73/765 (9,5%) chỉ qua nhờ luật "≥ 70% từ trùng", không phải trích nguyên văn — bộ lọc chặn trích dẫn bịa, không chặn quan hệ suy diễn sai.
- **3 triple hữu ích nhất:** `view3d -[INCOMPATIBLE_WITH]-> Map mode` [features-3d-view] *"Map mode is always 2D: `view3d` is ignored while a map is shown"* (đáp án q10); `PDF export -[REQUIRES]-> PDFKit` từ 3 nguồn độc lập (một phía của q11); `scale wrapping -[INCOMPATIBLE_WITH]-> time series charts` [timeline-js-scales] (ràng buộc chỉ nằm trong một câu "Note").
- **Triple sai lọt lưới:** `w -[INCOMPATIBLE_WITH]-> e` [features-node-and-combo-styling], evidence *"Note that nodes with set width and height cannot be simultaneously enlarged."* Trích dẫn khớp nguyên văn nên qua bộ lọc, nhưng quan hệ vô nghĩa: câu nói về node có `w`/`h` không phóng to được, không phải hai thuộc tính xung khắc. Bộ lọc chỉ kiểm tra *trích dẫn có trong trang*, không kiểm tra *quan hệ đúng với trích dẫn*. Ontology cũng không biểu diễn được "X không cần gì": phía "built-in" của q11 chỉ thành `PDF export -[PART_OF]-> Nexus`.

## 6. GraphRAG

Seed = nhãn Symbol/thực thể khớp nguyên từ trong câu hỏi (dài trước, tối đa 8) + 3 trang BM25; BFS 2 bước cả cạnh vào/ra, bỏ cạnh cấu trúc, không đi xuyên node bậc > 40; tối đa 40 fact; 6 trang xếp theo *số fact trích trang + 5 × BM25 chuẩn hoá*, mỗi trang kèm chunk BM25 tốt nhất.

- **q11:** seed `ent:pdf export`, `ent:nexus`, `ent:party` (nhiễu từ "third-party") + 3 trang BM25. Subgraph 193 node / 468 cạnh, chạm 61 trang, **đủ 3 trang gold**. Ngữ cảnh: **`features-pdf-export` hạng 1**, `about-security`, `integrations-third-party-libraries`, `chart-export`, `…-webpack`, `image-formats`. Flat top-6 cũng có đủ 3 trang gold nhưng `pdf-export` chỉ ở hạng 6 (chunk *Introduction*); graph còn đặt fact `PDF export -[PART_OF]-> Nexus "The PDF writer is built into Nexus"` ngay trên `PDF export -[REQUIRES]-> PDFKit`.
- **Bỏ hub cut-off** (23 câu, không gọi LLM): subgraph trung bình **248 → 511 node, 646 → 1.530 cạnh**, trang gold trong subgraph 0,98 → 1,00 nhưng **trong ngữ cảnh vẫn 0,91**; 14/25 câu có ngữ cảnh giống hệt (q11: 307 node, cùng 3 trang gold ở top-3). Giới hạn 40 fact/6 trang đã lọc nhiễu từ các hub (`api-signatures` bậc 164, `obj:Chart` 69); ở 110 trang, cut-off chủ yếu tiết kiệm thời gian duyệt. Chưa đo điểm trả lời của 11 câu có ngữ cảnh khác.

## 7. Benchmark

6 hệ thống × 25 câu, 0 lỗi; `out/benchmark.md`, phân tích phụ `python -m tools.analyze_bench`.

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 18% | 0% | 10.27 | 1.0 | 58 / 786 | 0.0000 | 0 |
| flat | **90%** | 93% | **4.88** | 1.0 | 1037 / 389 | 0.0000 | 0 |
| agentic | **90%** | 92% | 19.38 | 2.2 | 1949 / 1976 | 0.0000 | 0 |
| wiki | 52% | 93% | 7.51 | 1.0 | 2840 / 625 | 0.0000 | 0 |
| graph | 76% | 91% | 6.23 | 1.0 | 2787 / 499 | 0.0000 | 0 |
| hybrid | 80% | **98%** | 6.20 | 1.0 | 2857 / 505 | 0.0000 | 0 |

Theo loại (flat / agentic / wiki / graph / hybrid): single_hop n=13 **96 / 96** / 58 / 77 / 77 · multi_hop n=4 **88 / 88** / 62 / **88 / 88** · cross_component n=3 **83 / 83** / 0 / 50 / **83** · aggregation n=2 **75 / 75** / 0 / **75 / 75** · conflict n=1 50 / 50 / **100** / 50 / 50 · unanswerable n=2: mọi hệ thống có retrieval 100. CI 95% bootstrap (1.000 lần, theo cặp) của hiệu so với flat: hybrid −10% [−22%, 0%], graph −14% [−30%, 0%], wiki −38% [−56%, −18%] → **chỉ wiki (và closed_book) kém flat có ý nghĩa**. Nhóm multi_hop + cross_component + conflict: flat 81%, hybrid 81%, graph 69% → không đạt bonus "graph thắng".

1. **Thắng theo loại.** *single_hop, cross_component:* **flat/agentic** — câu hỏi nêu thẳng tên API nên BM25 + heading đưa đúng mục lên đầu; graph thua vì 40 fact chiếm phần lớn ngữ cảnh và chunk gắn theo trang không chứa đáp án (q13, q19: graph 0, flat 1). Hybrid sửa được q14 và q20 cho graph (0 → 1) nhờ thêm chunk BM25. *conflict:* **chỉ wiki đúng q11**: *"The documentation contradicts itself… PDFKit [integrations-third-party-libraries], while… the PDF writer is built into Nexus [features-pdf-export]"*, vì CONFLICT đã được biên dịch sẵn; bốn hệ thống retrieval đều 0,5 dù có đủ 3 trang gold. *unanswerable:* mọi hệ thống có retrieval đều từ chối đúng; closed_book bịa cách cài Svelte (q25).
2. **Recall chỉ giải thích được một phần:** recall tách closed_book (0%) khỏi phần còn lại, nhưng giữa 5 hệ thống còn lại recall chỉ chênh 91–98% trong khi accuracy chênh 52–90%. Recall cao mà sai: **q11** (flat/graph/hybrid recall 1,0, điểm 0,5 — generator đi theo phía đông nguồn); **graph q13, q19** (recall 1,0, điểm 0); **wiki** recall 93% nhưng accuracy 52% và từ chối 6 câu trả lời được (q06, q09, q10, q15, q16, q21). Ví dụ q10: câu *"Map mode is always 2D"* nằm ở dòng 107/111 của trang 3D view, bước ghi chú chỉ đọc 6.000 ký tự đầu và giữ ≤ 10 fact nên mất từ đầu → *"The documentation does not cover this."* Biên dịch trước là nén có mất mát.
3. **Điểm hoà vốn** (theo token, vì giá = 0) = token index ÷ (token/câu của hệ thống so sánh − token/câu của wiki/graph). Token/câu: flat 1.426, agentic 3.925, wiki 3.465, graph 3.286; token index: wiki 1.778.476, graph 917.630. **So với flat: không bao giờ hoà vốn** — wiki/graph tốn thêm ~1.900–2.000 token mỗi câu và kém chính xác hơn. So với agentic: graph hoà vốn sau ~1.437 câu, wiki ~3.861 câu, nhưng chỉ có nghĩa nếu chúng chính xác bằng agentic. Với giá thật index còn đắt hơn, vì phần lớn là token ra (wiki 1,34 M ra / 0,43 M vào).
4. **Kiểm tra tay 5 câu** (seed 17, phủ điểm 0 / 0,5 / 1): q12-hybrid 0,5 (thiếu ý "export SVG để có Unicode"), q02-agentic 1, q10-flat 1, q11-hybrid 0,5 (chọn một phía), q10-wiki 0 (từ chối dù docs có đáp án) → **đồng ý 5/5**. Thiên lệch khi judge cùng model với generator: *self-preference* (Panickssery et al., 2024) — áp đều cho mọi hệ thống nhưng phóng đại khoảng cách với closed_book; *verbosity bias* (Zheng et al., 2023) — wiki/graph trả lời dài hơn (625/499 vs 389 token ra), nên nếu có thì thiên lệch có lợi cho chúng và khoảng cách thật với flat còn lớn hơn. Mẫu 5 câu chưa có câu trả lời dài/hedge nên chưa kiểm được thiên lệch độ dài.

Giới hạn: 25 câu (nhóm chỉ 1–4 câu, q11 là câu conflict duy nhất), một lần chạy, judge cùng model với generator, model free có reasoning (hay trả rỗng; wiki build 2 lần và vẫn mất fact do cắt 6.000 ký tự), giá = 0 nên chi phí chỉ so bằng token.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (BM25 + chunk theo heading)** làm đường trả lời, cộng **bước lint mâu thuẫn của wiki chạy offline**, vì…"*

Flat có accuracy cao nhất (90%, ngang agentic) với 1 lời gọi, ~1.400 token/câu, latency thấp nhất (4,9 s) và không tốn index; graph/hybrid không hơn flat có ý nghĩa (CI chạm 0) mà tốn gấp ~2,3 lần token mỗi câu cộng ~0,9 M token index, nên không bao giờ hoà vốn. Agentic chỉ đáng bật khi judge đủ khắt khe để phát hiện câu thiếu một nửa (ở đây 21/25 câu dừng ngay bước 1). Giá trị riêng của biên dịch trước là **phát hiện mâu thuẫn** — wiki là hệ thống duy nhất đúng q11 — nhưng làm đường trả lời nó mất fact (52%), nên tôi dùng nó để kiểm tra và sửa tài liệu nguồn. Kết luận đúng với corpus 110 trang và câu hỏi nêu thẳng tên API; với corpus lớn hoặc câu hỏi tổng hợp toàn cục cần đo lại graph/global summaries.

## Bonus — Global summaries (community reports)

`kb/global_summaries.py`: Louvain (`networkx.community.louvain_communities`, resolution 1,5, seed 42) trên graph đầy đủ, bỏ cạnh cấu trúc, giữ trọng số `RELATED` → **14 cộng đồng** có ≥ 2 trang (23–163 node). Model strong viết một báo cáo cho mỗi cộng đồng từ các triple LLM có evidence (≤ 80 triple, mỗi ý có `[slug]`, có mục Conflicts) → `out/communities.json`. Trả lời: lấy 4 báo cáo khớp nhất theo BM25 rồi dùng chung generator. Đây là biến thể rẻ của Global search (Microsoft hỏi model trên *mọi* cộng đồng rồi gộp, ~14 lời gọi/câu). Chi phí index thêm: 16 lời gọi, 44.449 / 75.937 token (ngoài chi phí graph). Chạy `python -m kb.benchmark --systems global` trên cả 25 câu.

| | flat | graph | global |
|---|---|---|---|
| aggregation (q07, q21) | 75% | 75% | **25%** |
| conflict (q11) | 50% | 50% | **100%** |
| tổng 25 câu | 90% | 76% | 38% |

- **q07** (centrality nào dùng hướng link): global là hệ thống duy nhất nêu được *"Betweenness (directed:true)"*, ý mà flat và graph đều bỏ sót, nhưng câu trả lời bị cắt sau 106 ký tự vì generator (model reasoning) dùng hết 2.048 token ra → 0,5.
- **q21** (năm ngôn ngữ WebGL không hỗ trợ): retrieval đúng (cộng đồng chứa `integrations-webgl` xếp hạng 1), nhưng danh sách 17 ngôn ngữ **không thành triple nào** khi trích graph, nên báo cáo cộng đồng không có nó → *"The documentation does not cover this."* (0). Global chỉ tổng hợp được những gì lớp triple giữ lại.
- **q11:** đúng (1,0) như wiki, nhờ mục Conflicts trong báo cáo cộng đồng.
- Kết luận: trên 2 câu aggregation, global summaries **không hơn** flat; 14 báo cáo nén 110 trang nên mất chi tiết (single_hop chỉ 23%). Như wiki, giá trị của chúng là tổng hợp và phát hiện mâu thuẫn, không phải tra cứu fact. Với 2 câu, không thể kết luận thống kê.
