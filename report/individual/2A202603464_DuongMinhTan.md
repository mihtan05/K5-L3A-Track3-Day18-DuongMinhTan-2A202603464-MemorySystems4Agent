# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Dương Minh Tân
- MSSV: 2A202603464
- Link repo: https://github.com/mihtan05/K5-L3A-Track3-Day18-DuongMinhTan-2A202603464-MemorySystems4Agent
- Commit code đã chạy: `d44fee3b1b3bb0f9dcbd6491a7f15b5e89a88ac3` (log core, student, bonus và benchmark offline chạy lại trên commit này; log live chạy trước commit, code giống hệt)
- Môi trường: Windows 11, Python 3.12.10, venv cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0)
- Chạy từ root: `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q`, `python lab/src/benchmark.py`

## Thiết kế CP1–CP3

**Ba lớp nhớ.** Short-term là các message gần nhất trong thread. Compact là `summary` của phần cũ, nằm trong RAM theo thread. Persistent là `User.md` theo user, đọc lại được từ instance mới. `AdvancedAgent` đọc fact từ file, không giữ bản sao trên RAM.

**Estimator.** `estimate_tokens` = số ký tự sau strip / 4, làm tròn lên; chuỗi rỗng = 0. Cả hai agent và benchmark dùng chung.

**Hồ sơ.** Mỗi fact một dòng `- Nhãn: giá trị` theo `PROFILE_FIELDS`. `UserProfileStore.remember` chỉ thay các dòng fact, giữ văn bản tự do. ID khớp `[a-z0-9_-]{1,64}` và không phải tên thiết bị Windows được dùng làm tên thư mục; ID khác dùng `u~` + 32 ký tự hex SHA-256. Cách này tránh thoát thư mục và tránh `A_B`/`a_b` dùng chung file trên Windows.

**Trích fact** (`_parse_message`). Tách câu, bỏ câu hỏi, tách mệnh đề, loại mệnh đề phủ định, quá khứ, giả định, câu đùa, chuyến công tác và chuyện người khác, rồi mới áp regex từng field.

- Correction: field một giá trị bị ghi đè. Vế rút gọn ("không phải trà mà là cà phê", "giờ chuyển sang X") lấy chủ đề từ vế trước.
- "Không còn X" xóa fact chỉ khi giá trị đang lưu đúng là X.
- "Đó chỉ là câu đùa" hoàn lại fact vừa nêu ở câu/vế ngay trước.
- Style gộp theo loại (độ dài, định dạng, ví dụ...), giá trị mới thắng trong cùng loại. Interests giữ tối đa 8 mục.

**Compact** (`CompactMemoryManager.append`). Khi summary + messages vượt ngưỡng và có message ngoài phần recent, phần cũ cùng summary trước được nén thành dòng fact và tối đa 6 trích đoạn 80 ký tự. Message recent giữ nguyên văn.

**Tách user/thread.** Lịch sử khóa theo cặp (user, thread). API counter chỉ nhận `thread_id` nên cộng các user dùng cùng tên thread.

## Hai bảng benchmark CP4

Nguồn: [lab/results/benchmark.txt](../../lab/results/benchmark.txt).

**Standard** (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2328 | 10053 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2390 | 18442 | 1.00 | 4.93 | 415 | 0 |

**Long-Context Stress** (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2663 | 21492 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2674 | 8434 | 1.00 | 5.00 | 286 | 12 |

- **Recall:** chuẩn hóa NFC + `casefold()`; đủ chuỗi = 1, một phần = 0.5, không có hoặc expected rỗng = 0.
- **Quality:** `4 × tỉ lệ chuỗi kỳ vọng có mặt + 1` nếu câu trả lời ≤ 80 token và không có "chưa có thông tin"; không trúng chuỗi nào = 0. Đây là so khớp chuỗi, không phải đánh giá ngữ nghĩa.
- **Agent tokens:** user + assistant mỗi lượt, mỗi message một lần, gồm lượt recall.
- **Prompt tokens:** Baseline = toàn bộ lịch sử thread + message hiện tại. Advanced = `User.md` + summary + recent, trong đó message hiện tại chỉ tính một lần. Không có system prompt.
- **Compactions và memory growth:** cộng mọi thread train/recall và mọi user của suite.
- **State sạch:** mỗi agent trong mỗi suite dùng một `TemporaryDirectory` riêng. Chạy hai lần, so bằng `diff`: giống hệt.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline đạt 0 ở cả hai suite vì mỗi câu recall nằm ở thread mới. Advanced tạo lại instance vẫn nhớ vì fact nằm trong `User.md` (`test_cross_session_recall`).

**Hội thoại ngắn.** Ở Standard, Advanced tốn gấp 1,83 lần prompt của Baseline (18442 so với 10053) và không compact lần nào vì các thread chưa vượt ngưỡng 600 token. Phần tăng đến từ việc đọc `User.md` ở mọi lượt, kể cả lượt không cần. Đổi lại recall từ 0 lên 1.

**Thread dài.** Ở Stress, Advanced giảm khoảng 61% prompt (8434 so với 21492) nhờ 12 lần compact, trong khi agent tokens gần bằng nhau (2674 và 2663). Agent tokens không phản ánh chi phí xử lý lại lịch sử.

**Memory growth.** `User.md` là 415 và 286 byte sau mỗi suite. Kích thước bị chặn bởi 8 field và 8 interests, nhưng độ dài từng giá trị vẫn phụ thuộc lời người dùng.

**Giới hạn**

- Regex tiếng Việt chỉ bao phủ một số cách nói; nghề ngoài danh sách `_JOB` chỉ nhận khi nói rõ "nghề... là X". Nhiều nghề tự do sẽ bị bỏ sót.
- Câu đùa chỉ được rút lại trong cùng message. "Đùa thôi" ở lượt sau không hoàn lại fact đã ghi.
- "Mình đang ở Hà Nội, họp hai ngày" có thể bị hiểu là nơi ở vì từ "họp" nằm ở vế khác.
- "Mình làm bác sĩ ở Huế" chỉ lưu nghề, không lưu nơi ở.
- "Mình thích mì Quảng" bị xếp vào mối quan tâm kỹ thuật vì có chữ hoa.
- Fact sai trong `User.md` sẽ lặp lại ở mọi phiên. Summary giữ fact nhưng mất chi tiết: ở Stress, phần lớn nội dung bốn bản tin chỉ còn trích đoạn 80 ký tự.
- Recall theo chuỗi không phát hiện giá trị cũ đứng cạnh giá trị mới. Vì vậy test correction so bằng cả dict fact.
- Token là ước lượng, không phải hóa đơn API.

**Test cá nhân** ([pytest-student.txt](../../lab/results/pytest-student.txt): 30 pass, gồm 12 test bonus; [pytest-core.txt](../../lab/results/pytest-core.txt): 27 pass). Bốn test cốt lõi kiểm CRUD, compact, recall qua phiên và prompt load. Ca ngoài dataset gồm 12 chuỗi correction/nhiễu, user ID dễ trùng file, hai user chung tên thread, message hiện tại tính một lần và giữ văn bản tự do trong `User.md`.

Đã thử cố ý làm sai ba chỗ trên bản sao repo, chạy test cá nhân:

| Thay đổi sai | Kết quả |
|---|---|
| Nén không kế thừa summary cũ | 1 fail (`test_compact_trigger`) |
| Baseline dùng chung thread | 2 fail (`test_cross_session_recall`, `test_compact_reduces_prompt_load...`) |
| Advanced không đọc hồ sơ | 1 fail (`test_cross_session_recall`) |

**Một lỗi đã gặp.** Bản đầu đạt recall Standard 0.93. Regex nhận câu hỏi bỏ qua hoa/thường nên "AI" bị coi là từ để hỏi "ai": câu "Mình ở Đà Nẵng và đang làm backend engineer cho startup AI." bị bỏ cả câu và "AI ứng dụng" không được lưu. Sửa bằng cách so đúng hoa/thường, recall Standard lên 1.00, và thêm ca `"Mình làm backend engineer cho startup AI."` vào test cá nhân.

## Bonus và tự đánh giá

Test bonus: [test_bonus.py](../../lab/tests/student/test_bonus.py), log [pytest-bonus.txt](../../lab/results/pytest-bonus.txt). Các bảng core ở trên không đổi sau khi thêm bonus (so `diff` với log cũ).

### B1 — Confidence threshold

`confidence()` chấm từng mệnh đề: 0.4 nếu người dùng rào đón ("có lẽ", "hình như", "không chắc"...), 0.95 nếu nêu thẳng tên/nghề/nơi sống, 0.8 cho phần còn lại. Mệnh đề dưới `LabConfig.confidence_threshold` (mặc định 0.7) không được ghi, kể cả khi đó là lời rút lại fact.

| Hồ sơ có "Huế", người dùng nói | Ngưỡng 0.0 | Ngưỡng 0.7 |
|---|---|---|
| "Có lẽ mình sống ở Vinh." | Vinh | Huế |
| "Mình sống ở Vinh, nhưng không chắc." | Vinh | Huế |
| "Mình chuyển vào Cần Thơ sống rồi." | (không so) | Cần Thơ |

Giới hạn: điểm là luật theo từ khóa, chưa hiệu chỉnh bằng dữ liệu. Ngưỡng cấu hình áp cho `User.md`; summary luôn dùng ngưỡng mặc định 0.7.

### B2 — Memory decay

Chỉ `interests` bị decay; tên, nơi ở, nghề, style... không bị. Độ mạnh = `số lần nhắc × 0.5^(số ngày từ lần nhắc cuối / 30)`; dưới 0.25 thì bỏ khỏi `User.md`. Số lần nhắc và thời điểm nằm ở `decay.json` cạnh `User.md`, nên không làm dài prompt. Đồng hồ được truyền vào nên test xác định.

| Chu kỳ 30 ngày | Ngày 59 | Ngày 61 | Ngày 121 |
|---|---|---|---|
| Nhắc 1 lần (Rust) | còn | quên | quên |
| Nhắc 4 lần (Kafka) | còn | còn | quên |
| Tắt decay (`half_life_days=None`, test ở ngày 1000) | còn | còn | còn |

Tác động recall: hỏi về sở thích đã decay sẽ trả "chưa có thông tin" dù fact có thể còn đúng; mục bị bỏ không khôi phục được cho tới khi người dùng nhắc lại. Benchmark chạy trong vài giây nên decay không ảnh hưởng hai bảng. `decay.json` không nằm trong cột memory growth (cột này chỉ đo `User.md`).

### B3 — Live mode

`_maybe_build_langchain_agent` gọi `build_chat_model(config.model)`. Trích fact, `User.md` và compact vẫn chạy bằng code CP1, nên live chỉ khác offline ở bước sinh câu trả lời và có thêm system prompt. Chạy thật với Ollama `qwen2.5:3b` trên máy cá nhân (RTX 3050 4 GB), dữ liệu giả lập của đề; không dùng API key nên log không có secret. Nguồn: [benchmark-live.txt](../../lab/results/benchmark-live.txt).

| Suite | Agent | Agent tokens | Prompt tokens (ước lượng) | Prompt tokens (provider báo) | Recall | Quality | Compactions | Thời gian |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | Baseline offline | 2328 | 10053 | – | 0.00 | 0.00 | 0 | – |
| Standard | Advanced offline | 2390 | 18442 | – | 1.00 | 4.93 | 0 | – |
| Standard | Baseline live | 3340 | 21801 | 29551 | 0.04 | 0.21 | 0 | 41 s |
| Standard | Advanced live | 3777 | 30535 | 44716 | 0.96 | 4.86 | 0 | 53 s |
| Stress | Baseline offline | 2663 | 21492 | – | 0.00 | 0.00 | 0 | – |
| Stress | Advanced offline | 2674 | 8434 | – | 1.00 | 5.00 | 12 | – |
| Stress | Baseline live | 3161 | 28443 | 34998 | 0.00 | 0.00 | 0 | 27 s |
| Stress | Advanced live | 5756 | 15480 | 19209 | 0.83 | 4.67 | 27 | 86 s |

- Kết luận chính giữ nguyên khi live: Advanced nhớ qua phiên, và ở thread dài dùng ít prompt hơn Baseline (19209 so với 34998 token provider báo).
- Recall live thấp hơn offline dù hồ sơ giống nhau (cùng memory growth), tức phần mất nằm ở bước model sinh câu trả lời.
- Baseline live 0.04 ứng với một câu được 0.5 trên 14 câu. Câu hỏi conv-05 chứa sẵn "DũngCT" nên model có thể chỉ lặp lại câu hỏi; chưa kiểm tra từng câu.
- Ước lượng ký tự/4 thấp hơn số provider báo 19–32% trong các lần chạy này.
- Câu trả lời dài hơn làm Advanced live compact nhiều hơn (27 so với 12).
- Chi phí: chạy local nên không có phí API; trả giá bằng GPU và thời gian. Với API trả tiền, nhân token provider báo với đơn giá.
- Rủi ro: hồ sơ được đưa vào system prompt nên nội dung người dùng có thể mang prompt injection (đã đặt trong thẻ và ghi rõ là dữ liệu, chỉ giảm rủi ro); dùng provider cloud sẽ gửi hồ sơ ra ngoài; model có thể bịa; kết quả phụ thuộc model và chỉ chạy một lần.

Tái hiện (môi trường riêng, cần Ollama):

```bash
python -m venv ../venv-live && ../venv-live/Scripts/python -m pip install -r lab/config/requirements-live.txt
ollama pull qwen2.5:3b
LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:3b ../venv-live/Scripts/python lab/src/benchmark.py --live
```

**Tự chấm bonus: 8/10**

| Mã | Điểm | Lý do |
|---|---:|---|
| B1 | 2/3 | Có đối chứng ngưỡng 0.0/0.7; điểm tin cậy là luật từ khóa chưa hiệu chỉnh, summary chưa theo ngưỡng cấu hình |
| B2 | 3/3 | Test thời gian và tần suất xác định, có đối chứng tắt decay, đã nêu nguy cơ quên fact còn đúng |
| B3 | 3/4 | Chạy thật, có so offline/live, chi phí và rủi ro; mới một model, một lần chạy |

**Tự chấm bắt buộc: 97/100**

| Mã | Điểm | Lý do |
|---|---:|---|
| C1 | 5/5 | Một estimator dùng chung, test `cp1` pass |
| C2 | 10/10 | CRUD, edit một lần, chống thoát thư mục và trùng file |
| C3 | 15/15 | Giữ recent, kế thừa summary, giảm khoảng 61% prompt ở Stress |
| C4 | 10/10 | Nhớ cùng thread, quên thread mới, không tạo `User.md` |
| C5 | 15/15 | Đọc lại từ instance mới; prompt gồm profile, summary, recent |
| C6 | 8/10 | Test correction/nhiễu pass, nhưng còn cách nói regex xử lý sai (mục Giới hạn) |
| C7 | 10/10 | Đủ 6 cột, công thức và phạm vi đo ghi rõ |
| C8 | 10/10 | Đúng giao thức, hai lần chạy giống hệt |
| C9 | 5/5 | Bốn test có assertion, ba phép phá thử đều bị bắt |
| C10 | 9/10 | Đủ mục và log; summary mất chi tiết và giới hạn heuristic chưa được đo định lượng |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Claude Opus 5.5). AI viết code bốn module CP1–CP4, phần bonus B1–B3, test cá nhân, chạy test/benchmark và soạn nháp báo cáo này theo yêu cầu của sinh viên.
- **Nguồn:** tài liệu trong `docs/` và helper `lab/src/vi_text.py`. Không dùng code từ `docs/references/examples/`.
- **Kiểm chứng đã chạy:** autograder, test cá nhân, benchmark hai lần, ba phép phá thử ở trên, đọc `User.md` và summary sau mỗi suite, `check_frozen.py`.
- **Phần AI soạn:** bảng tự chấm và các mục dưới đây do AI đề xuất từ kết quả chạy; sinh viên rà lại trước khi nộp.
- **Khó khăn:** phân biệt fact với câu hỏi, câu đùa và chuyến công tác trong tiếng Việt bằng luật; đính chính lược chủ ngữ ("giờ chuyển sang X"); regex nhận nhầm "AI" là từ để hỏi "ai"; từ rào đón bị tách khỏi mệnh đề chứa fact ("Hình như | giờ mình chuyển...").
- **Quyết định thiết kế và lý do:**
  - Fact có cấu trúc thay vì ghi chú nguyên văn, để correction ghi đè giá trị cũ thay vì trả cả hai.
  - Khóa lịch sử theo (user, thread), vì hai user có thể dùng cùng tên thread.
  - Nén giữ dòng fact và trích đoạn ngắn, vì giữ nguyên văn phần cũ không làm giảm prompt.
  - Hash user ID không an toàn thay vì thay ký tự, để `a/b` và `a_b` không trùng file.
  - Chỉ decay sở thích, vì quên tên hoặc nghề gây hại hơn lợi ích giảm kích thước.
