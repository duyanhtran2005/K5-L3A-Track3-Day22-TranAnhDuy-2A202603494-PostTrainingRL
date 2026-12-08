"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
from statistics import mean

from .prompting import prompt_hash


def _passrates_by_id(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(field), str) and row[field] for field in ("id", "family")
        ):
            raise ValueError("Dòng calibration thiếu ID hoặc họ hợp lệ.")
        count, samples = row.get("c"), row.get("n", 8)
        if type(count) is not int or not 0 <= count <= 8 or type(samples) is not int or samples != 8:
            raise ValueError("Calibration cần số lượt đúng nguyên trên tám mẫu.")
        if row["id"] in by_id:
            raise ValueError("Calibration có ID trùng.")
        by_id[row["id"]] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi.")
    position = 0

    def skip_space():
        nonlocal position
        while position < len(expr) and expr[position].isspace():
            position += 1

    def atom():
        nonlocal position
        skip_space()
        if position < len(expr) and expr[position] == "(":
            position += 1
            value = expression(0)
            skip_space()
            if position == len(expr) or expr[position] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng.")
            position += 1
            return value

        start = position
        if position < len(expr) and expr[position] == "-":
            position += 1
        start_digits = position
        while position < len(expr) and "0" <= expr[position] <= "9":
            position += 1
        if start_digits == position:
            raise ValueError("Cần một số nguyên thập phân ASCII.")
        return str(int(expr[start:position]))

    precedence = {"+": 1, "-": 1, "*": 2}

    def expression(min_precedence):
        nonlocal position
        left = atom()
        skip_space()
        while position < len(expr):
            operator = expr[position]
            priority = precedence.get(operator, -1)
            if priority < min_precedence:
                break
            position += 1
            right = expression(priority + 1)
            if operator in {"+", "*"} and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
            skip_space()
        return left

    try:
        result = expression(0)
    except RecursionError as error:
        raise ValueError("Biểu thức lồng quá sâu.") from error
    if position != len(expr):
        raise ValueError("Biểu thức có ký tự hoặc toán tử ngoài miền.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(heldout_families, (tuple, list)) or not all(
        isinstance(family, str) and family for family in heldout_families
    ):
        raise ValueError("Danh sách họ held-out không hợp lệ.")
    heldout_families = set(heldout_families)
    splits = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    candidates = []
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(field), str) and row[field] for field in ("id", "family", "expr", "split")
        ):
            raise ValueError("Dòng bài toán thiếu trường hoặc sai kiểu.")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError("Prompt phải là danh sách message có role và content dạng chuỗi.")
        original_split = row["split"]
        split = "heldout" if row["family"] in heldout_families else original_split
        if original_split not in priority or (split == "heldout" and row["family"] not in heldout_families):
            raise ValueError("Split không hợp lệ với họ bài.")
        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            prompt_digest = prompt_hash(prompt)
            fingerprint = expr_fingerprint(row["expr"])
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng bài toán không thể chuẩn hóa.") from error
        candidates.append((row["id"], priority[split], canonical_row, split, prompt_digest, fingerprint, row))

    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, split, prompt_digest, fingerprint, row in sorted(
        candidates, key=lambda candidate: candidate[:3]
    ):
        if task_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_exprs:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_exprs.add(fingerprint)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Cần 0 ≤ p ≤ 1 và G nguyên dương.")
    p = float(p)
    return p ** G + (1.0 - p) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (
        type(n) is not int or n < 0
        or type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8
        or type(per_family) is not bool
    ):
        raise ValueError("Tham số chọn ID ngoài miền.")
    rates = _passrates_by_id(passrates)
    eligible = sorted(
        (task_id for task_id, row in rates.items() if lo <= row["c"] <= hi),
        key=lambda task_id: (abs(rates[task_id]["c"] - 4), task_id),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ ID trong khoảng calibration.")
    if not per_family:
        return eligible[:n]

    by_family = defaultdict(deque)
    for task_id in eligible:
        by_family[rates[task_id]["family"]].append(task_id)
    queues = deque(by_family[family] for family in sorted(by_family))
    selected = []
    for _ in range(n):
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    rates = _passrates_by_id(passrates)
    if type(G) is not int or G < 1 or not isinstance(ids, list):
        raise ValueError("Cần G nguyên dương và danh sách ID.")
    if any(not isinstance(task_id, str) or task_id not in rates for task_id in ids):
        raise ValueError("ID thiếu hoặc sai kiểu.")
    if len(ids) != len(set(ids)):
        raise ValueError("Danh sách dự đoán có ID lặp.")
    if not ids:
        return 0.0
    return mean(zero_std_prob(rates[task_id]["c"] / 8, G) for task_id in ids)
