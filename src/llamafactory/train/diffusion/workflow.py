"""Multi-GPU Diffusion SFT entry (single-block & staircase all-blocks, text & multimodal, FlexAttention)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from ...extras.logging import get_logger
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler
from .adapter import _unwrap_ddp, _unwrap_model, get_diffusion_adapter
from .loss import (
    SelfConditioner,
    _get_conditioner,
    diffusion_all_blocks_step,
    diffusion_batch_step,
    prepare_conversion_training,
    step_self_cond_decision,
)


logger = get_logger(__name__)


class DiffusionJsonl(Dataset):
    """Lazy JSONL dataset supporting both text-only and multimodal (image + text) rows."""

    def __init__(
        self,
        path: str,
        tokenizer,
        prompt_len: int,
        response_len: int,
        *,
        processor=None,
        max_image_side: int = 768,
        eos_id: int | None = None,
    ):
        self.path = Path(path)
        self.root_dir = self.path.parent
        self.tokenizer = tokenizer
        self.processor = processor
        self.prompt_len = prompt_len
        self.response_len = response_len
        self.max_image_side = max_image_side
        self.eos_id = eos_id if eos_id is not None else int(tokenizer.eos_token_id or 1)
        self.offsets: list[int] = []
        with self.path.open("rb") as handle:
            while True:
                pos = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(pos)

    def __len__(self) -> int:
        return len(self.offsets)

    def _open_image(self, ref: str):
        from PIL import Image

        p = Path(ref)
        if not p.is_absolute():
            p = self.root_dir / p
        img = Image.open(p).convert("RGB")
        if self.max_image_side > 0 and max(img.size) > self.max_image_side:
            img.thumbnail((self.max_image_side, self.max_image_side))
        return img

    def _finalize_response(self, response_text: str) -> list[int]:
        ids = self.tokenizer.encode(response_text, add_special_tokens=False)
        if not ids:
            return [self.eos_id]
        ids = ids[: self.response_len]
        if ids[-1] != self.eos_id and len(ids) < self.response_len:
            ids.append(self.eos_id)
        return ids

    def _safe_multimodal_prompt_cut(self, full_prompt: list[int], encoded: dict) -> int:
        cut = self.prompt_len
        if len(full_prompt) <= cut:
            return len(full_prompt)
        min_keep = 0
        if encoded.get("mm_token_type_ids") is not None:
            mm_pos = (encoded["mm_token_type_ids"][0] > 0).nonzero(as_tuple=False).flatten()
            if mm_pos.numel() > 0:
                min_keep = int(mm_pos[-1].item()) + 1
        else:
            mm_ids = {
                int(tid)
                for tid in (
                    getattr(self.processor, "image_token_id", None),
                    getattr(self.processor, "video_token_id", None),
                    getattr(self.tokenizer, "image_token_id", None),
                    getattr(self.tokenizer, "video_token_id", None),
                )
                if tid is not None
            }
            if mm_ids:
                for idx, tok in enumerate(full_prompt):
                    if tok in mm_ids:
                        min_keep = idx + 1
        return max(cut, min_keep)

    def __getitem__(self, index: int):
        with self.path.open("rb") as handle:
            handle.seek(self.offsets[index])
            raw_line = handle.readline().decode("utf-8")
        row = json.loads(raw_line)

        img_refs = row.get("images")
        if img_refs is None and row.get("image"):
            img_refs = [row["image"]]
        if img_refs and self.processor is not None:
            pil_images = [self._open_image(r) for r in img_refs]
            user_text = str(row.get("user") or row.get("question") or row.get("prompt") or "Describe this image.")
            system_text = str(row.get("system") or "")
            messages: list[dict] = []
            if system_text:
                messages.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
            user_content = [{"type": "image", "image": img} for img in pil_images]
            user_content.append({"type": "text", "text": user_text})
            messages.append({"role": "user", "content": user_content})
            encoded = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            full_prompt = encoded["input_ids"][0].tolist()
            cut = self._safe_multimodal_prompt_cut(full_prompt, encoded)
            prompt = full_prompt[:cut]
            response_text = str(row.get("response") or row.get("answer") or "")
            response = self._finalize_response(response_text)
            mm = None
            if encoded.get("pixel_values") is not None and encoded.get("image_grid_thw") is not None:
                mm = {
                    "pixel_values": encoded["pixel_values"],
                    "image_grid_thw": encoded["image_grid_thw"],
                }
                if encoded.get("mm_token_type_ids") is not None:
                    mm["mm_token_type_ids"] = encoded["mm_token_type_ids"][0][: len(prompt)]
            if not prompt:
                prompt = [self.tokenizer.bos_token_id or 2]
            return {
                "prompt": torch.tensor(prompt, dtype=torch.long),
                "response": torch.tensor(response, dtype=torch.long),
                "multimodal": mm,
            }

        prompt = self.tokenizer.encode(row["prompt"], add_special_tokens=False)[: self.prompt_len]
        response = self._finalize_response(str(row.get("response") or ""))
        if not prompt:
            prompt = [self.tokenizer.bos_token_id or 2]
        return {
            "prompt": torch.tensor(prompt, dtype=torch.long),
            "response": torch.tensor(response, dtype=torch.long),
            "multimodal": None,
        }


class DiffusionTrainer(Seq2SeqTrainer):
    def __init__(
        self,
        *args,
        canvas_size: int,
        num_canvases: int,
        pad_id: int,
        eos_id: int,
        training_mode: str = "single-block",
        max_train_blocks: int = 6,
        encoder_loss_weight: float = 0.0,
        pad_seq_len_divisible: int | None = None,
        ce_chunk_size: int = 256,
        finetuning_args=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if training_mode not in ("single-block", "all-blocks"):
            raise ValueError(f"Unknown diffusion training_mode: {training_mode}")
        self.canvas_size = int(canvas_size)
        self.num_canvases = int(num_canvases)
        self.pad_id = int(pad_id)
        self.eos_id = int(eos_id)
        self.training_mode = training_mode
        self.max_train_blocks = int(max_train_blocks)
        self.encoder_loss_weight = float(encoder_loss_weight)
        self.pad_seq_len_divisible = pad_seq_len_divisible
        self.ce_chunk_size = int(ce_chunk_size)
        self.finetuning_args = finetuning_args
        self._sc_microstep = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        del return_outputs, num_items_in_batch
        prompts, responses = inputs["prompt"], inputs["response"]
        mm_list = inputs.get("multimodal")
        mm_arg = mm_list if (mm_list is not None and any(x is not None for x in mm_list)) else None

        # Under multi-GPU (DDP/FSDP/DeepSpeed), synchronize the 50% self-conditioning branch
        # identically across all ranks via a deterministic step-seeded hash (zero collective cost).
        use_sc: bool | None = None
        if int(getattr(self.args, "world_size", 1)) > 1:
            self._sc_microstep += 1
            seed = int(getattr(self.args, "seed", 42))
            use_sc = step_self_cond_decision(self._sc_microstep, seed=seed, prob=0.5)

        if self.training_mode == "all-blocks":
            loss, _ = diffusion_all_blocks_step(
                model,
                prompts,
                responses,
                canvas_size=self.canvas_size,
                num_canvases=self.num_canvases,
                pad_id=self.pad_id,
                eos_id=self.eos_id,
                max_train_blocks=self.max_train_blocks,
                multimodal_inputs=mm_arg,
                encoder_loss_weight=self.encoder_loss_weight,
                pad_seq_len_divisible=self.pad_seq_len_divisible,
                ce_chunk_size=self.ce_chunk_size,
                use_self_cond=use_sc,
            )
            return loss
        loss, _ = diffusion_batch_step(
            model,
            prompts,
            responses,
            canvas_size=self.canvas_size,
            num_canvases=self.num_canvases,
            pad_id=self.pad_id,
            eos_id=self.eos_id,
            multimodal_inputs=mm_arg,
            encoder_loss_weight=self.encoder_loss_weight,
            pad_seq_len_divisible=self.pad_seq_len_divisible,
            ce_chunk_size=self.ce_chunk_size,
            use_self_cond=use_sc,
        )
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        del prediction_loss_only, ignore_keys
        with torch.no_grad():
            loss = self.compute_loss(model, inputs)
        return (loss.detach(), None, None)

    def get_decay_parameter_names(self, model) -> list[str]:
        names = super().get_decay_parameter_names(model)
        extra = [
            name
            for name, param in model.named_parameters()
            if param.requires_grad and "self_conditioner" in name and name not in names and "bias" not in name
        ]
        return names + extra

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            target_model = model if model is not None else self.model
            use_master = bool(getattr(self.finetuning_args, "diffusion_master_weights", True))
            has_bf16_trainable = any(
                p.requires_grad and p.dtype == torch.bfloat16 for p in target_model.parameters()
            )
            is_sharded = bool(getattr(self.args, "deepspeed", None) or getattr(self.args, "fsdp", None))
            world_size = int(getattr(self.args, "world_size", 1))
            if (
                use_master
                and has_bf16_trainable
                and getattr(self.finetuning_args, "finetuning_type", "lora") == "full"
                and not is_sharded
            ):
                from .precision import GpuMasterAdamW, MasterAdamW

                decay_names = set(self.get_decay_parameter_names(target_model))
                decay_params = [
                    p for n, p in target_model.named_parameters() if p.requires_grad and n in decay_names
                ]
                nodecay_params = [
                    p for n, p in target_model.named_parameters() if p.requires_grad and n not in decay_names
                ]
                groups = [
                    {"params": decay_params, "weight_decay": self.args.weight_decay},
                    {"params": nodecay_params, "weight_decay": 0.0},
                ]
                opt_cls = GpuMasterAdamW if world_size > 1 else MasterAdamW
                self.optimizer = opt_cls(
                    [g for g in groups if g["params"]],
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                    weight_decay=self.args.weight_decay,
                )
            else:
                self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer(model)

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    def _save(self, output_dir: str | None = None, state_dict=None):
        super()._save(output_dir, state_dict=state_dict)
        if not self.args.should_save:
            return
        target_dir = Path(output_dir or self.args.output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = _unwrap_ddp(self.model)
        conditioner = _get_conditioner(unwrapped)
        raw_cond = getattr(conditioner, "modules_to_save", None)
        if raw_cond is not None and "default" in raw_cond:
            conditioner = raw_cond["default"]
        from safetensors.torch import save_file

        save_file(
            {k: v.detach().cpu().contiguous() for k, v in conditioner.state_dict().items()},
            str(target_dir / "self_conditioner.safetensors"),
        )


def _load_conditioner_weights(conditioner: SelfConditioner, *dirs: str | None) -> bool:
    from safetensors import safe_open
    from safetensors.torch import load_file

    for d in dirs:
        if not d:
            continue
        p = Path(d)
        if not p.is_dir():
            continue
        sc_file = p / "self_conditioner.safetensors"
        if sc_file.is_file():
            conditioner.load_state_dict(load_file(str(sc_file)), strict=True)
            logger.info_rank0(f"Loaded self_conditioner from {sc_file}")
            return True
        for candidate in sorted(p.glob("*.safetensors")):
            with safe_open(str(candidate), framework="pt", device="cpu") as f:
                keys = [k for k in f.keys() if "self_conditioner." in k]
                if keys:
                    sub = {}
                    for k in keys:
                        short = k.split("self_conditioner.", 1)[1]
                        if short.startswith("modules_to_save.default."):
                            short = short[len("modules_to_save.default.") :]
                        if not short.startswith("original_module."):
                            sub[short] = f.get_tensor(k)
                    if sub:
                        conditioner.load_state_dict(sub, strict=True)
                        logger.info_rank0(f"Loaded self_conditioner from {candidate}")
                        return True
    return False


def _dataset_name(value, default: str = "train") -> str:
    if value is None or value == "":
        return default
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else default
    return str(value).split(",")[0]


def _split_path(data_args, name: str) -> str:
    root = Path(data_args.dataset_dir)
    path = root / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Diffusion JSONL not found: {path}")
    return str(path)


def _configure_attention_backend(model, attn_impl: str | None) -> None:
    if not attn_impl:
        return
    base = _unwrap_model(model)
    if attn_impl == "flex_attention" and not torch.cuda.is_available():
        logger.warning_rank0("flex_attention requested without CUDA; falling back to sdpa.")
        attn_impl = "sdpa"
    if hasattr(base, "set_attn_implementation"):
        base.set_attn_implementation(attn_impl)
        logger.info_rank0(f"Configured diffusion attention backend: {attn_impl}")


def run_diffusion(model_args, data_args, training_args, finetuning_args, generating_args=None, callbacks=None):
    """Section 4 conversion training with multi-GPU, all-blocks, multimodal, and FlexAttention support."""
    del generating_args
    from ...model import load_model, load_tokenizer

    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    processor = tokenizer_module.get("processor")
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    attn_impl = getattr(finetuning_args, "diffusion_attn_implementation", None)
    _configure_attention_backend(model, attn_impl)

    adapter = get_diffusion_adapter(model)
    pad_id, eos_id, _ = adapter.resolve_special_ids(tokenizer)

    base = _unwrap_model(model)
    text_config = getattr(base.config, "text_config", base.config)
    hidden = int(getattr(text_config, "hidden_size", 0) or base.config.hidden_size)
    intermediate = int(getattr(text_config, "intermediate_size", 0) or hidden * 4)
    param = next(model.parameters())
    conditioner = SelfConditioner(hidden, intermediate).to(device=param.device, dtype=param.dtype)
    _load_conditioner_weights(
        conditioner,
        getattr(training_args, "resume_from_checkpoint", None),
        getattr(model_args, "model_name_or_path", None),
    )

    is_peft = getattr(model, "peft_config", None) is not None
    if is_peft:
        try:
            from peft.utils.other import ModulesToSaveWrapper
        except ImportError:
            from peft.tuners.tuners_utils import ModulesToSaveWrapper

        model.base_model.model.self_conditioner = ModulesToSaveWrapper(conditioner, adapter_name="default")
    else:
        model.self_conditioner = conditioner
        if training_args.do_train:
            prepare_conversion_training(model)

    if bool(getattr(finetuning_args, "diffusion_freeze_vision", True)):
        frozen = adapter.freeze_vision(model)
        if frozen > 0:
            logger.info_rank0(f"Frozen diffusion vision encoder params: {frozen}")

    prompt_len = int(getattr(data_args, "cutoff_len", 1024))
    canvas_size = int(getattr(finetuning_args, "diffusion_canvas_size", 256))
    num_canvases = int(getattr(finetuning_args, "diffusion_num_canvases", 18))
    training_mode = str(getattr(finetuning_args, "diffusion_training_mode", "single-block"))
    max_train_blocks = int(getattr(finetuning_args, "diffusion_max_train_blocks", 6))
    encoder_loss_weight = float(getattr(finetuning_args, "diffusion_encoder_loss_weight", 0.0))
    pad_seq_len_divisible = getattr(finetuning_args, "diffusion_pad_seq_len_divisible", None)
    ce_chunk_size = int(getattr(finetuning_args, "diffusion_ce_chunk_size", 256))

    train_name = _dataset_name(data_args.dataset, "train")
    train_data = DiffusionJsonl(
        _split_path(data_args, train_name),
        tokenizer,
        prompt_len,
        canvas_size * num_canvases,
        processor=processor,
        eos_id=eos_id,
    )
    eval_data = None
    if training_args.do_eval and data_args.eval_dataset:
        eval_data = DiffusionJsonl(
            _split_path(data_args, _dataset_name(data_args.eval_dataset, "valid")),
            tokenizer,
            prompt_len,
            canvas_size * num_canvases,
            processor=processor,
            eos_id=eos_id,
        )
    logger.info_rank0(
        f"Diffusion rows: train={len(train_data)} eval={0 if eval_data is None else len(eval_data)} "
        f"mode={training_mode} canvas={canvas_size} max_train_blocks={max_train_blocks}"
    )

    trainer = DiffusionTrainer(
        model=model,
        args=training_args if isinstance(training_args, Seq2SeqTrainingArguments) else training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=lambda features: {
            "prompt": [row["prompt"] for row in features],
            "response": [row["response"] for row in features],
            "multimodal": [row.get("multimodal") for row in features],
        },
        processing_class=tokenizer,
        callbacks=callbacks,
        canvas_size=canvas_size,
        num_canvases=num_canvases,
        pad_id=pad_id,
        eos_id=eos_id,
        training_mode=training_mode,
        max_train_blocks=max_train_blocks,
        encoder_loss_weight=encoder_loss_weight,
        pad_seq_len_divisible=pad_seq_len_divisible,
        ce_chunk_size=ce_chunk_size,
        finetuning_args=finetuning_args,
    )
    if training_args.do_train:
        trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
