"""Build default GRPO and DAPO trainer configuration."""


def _validate_name(name):
    if name not in ("grpo", "dapo"):
        raise ValueError("Profile phải là grpo hoặc dapo.")


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name, out_dir, seed -> ValueError.
    # 2. config = bản sao các khóa chung trong tests/fixtures/cp3/profile_fields.json
    # 3. Thêm output_dir, seed, fp16=False, bf16=False.
    # 4. Thêm bốn khóa riêng theo name (loss_type, epsilon, epsilon_high,
    #    mask_truncated_completions) theo những gì bạn hiểu về GRPO và DAPO.
    _validate_name(name)
    if not isinstance(out_dir, str) or not out_dir or type(seed) is not int or seed < 0:
        raise ValueError("Cần output_dir khác rỗng và seed nguyên không âm.")

    dapo = name == "dapo"
    return {
        "output_dir": out_dir,
        "seed": seed,
        "fp16": False,
        "bf16": False,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "num_generations": 8,
        "num_iterations": 2,
        "max_completion_length": 128,
        "max_steps": 60,
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "importance_sampling_level": "token",
        "scale_rewards": "group",
        "beta": 0.0,
        "learning_rate": 2e-5,
        "optim": "adamw_torch",
        "logging_steps": 1,
        "remove_unused_columns": False,
        "report_to": "none",
        "use_vllm": False,
        "loss_type": name,
        "epsilon": 0.2,
        "epsilon_high": 0.28 if dapo else 0.2,
        "mask_truncated_completions": dapo,
    }


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name -> ValueError.
    # 2. names = các callback reward của profile, theo thứ tự trong rlvr/rewards.py
    # 3. return names, [1.0] * len(names)
    _validate_name(name)
    names = ["correctness_reward", "format_reward"]
    if name == "dapo":
        names.append("overlong_penalty")
    return names, [1.0] * len(names)
