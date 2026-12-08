"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def _valid_completion(row):
    return (
        isinstance(row, dict)
        and isinstance(row.get("text"), str)
        and isinstance(row.get("answer"), str)
        and type(row.get("truncated")) is bool
    )


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if not _valid_completion(row) or type(row.get("label")) is not bool:
            raise ValueError("Ca kiểm thử thiếu trường hoặc sai kiểu.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": mean(weak_verifier(row["text"], row["answer"]) for row in negatives),
        "strict": mean(verify_final_line(row["text"], row["answer"], row["truncated"]) for row in negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    by_id = defaultdict(dict)
    families = {}
    for row in rows:
        if (
            not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
            or type(row.get("greedy")) is not bool
        ):
            raise ValueError("Completion thiếu checkpoint hoặc cờ greedy.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (
            not _valid_completion(row)
            or any(not isinstance(row.get(key), str) or not row[key] for key in ("family", "id"))
            or type(row.get("sample_idx")) is not int or row["sample_idx"] < 0
        ):
            raise ValueError("Completion DAPO thiếu trường hoặc sai kiểu.")
        task_id, family, sample = row["id"], row["family"], row["sample_idx"]
        if families.setdefault(task_id, family) != family or sample in by_id[task_id]:
            raise ValueError("ID xuất hiện ở nhiều họ hoặc lặp sample_idx.")
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        by_id[task_id][sample] = weak - strict

    by_family = defaultdict(list)
    for task_id, deltas in by_id.items():
        by_family[families[task_id]].append(mean(deltas.values()))
    return {family: mean(by_family[family]) for family in sorted(by_family)}
