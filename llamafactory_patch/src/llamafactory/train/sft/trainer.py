# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, patch_accelerator_for_fp8, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments, TrainingArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
        # Configure FP8 environment if enabled
        training_args: TrainingArguments = kwargs.get("args")
        if training_args.fp8:
            configure_fp8_environment(training_args)
            if getattr(training_args, "fp8_backend", "auto") == "te":
                patch_accelerator_for_fp8()

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        elif finetuning_args.use_eaft_loss:
            from ..trainer_utils import eaft_loss_func

            self.compute_loss_func = lambda outputs, labels, num_items_in_batch=None: eaft_loss_func(
                outputs, labels, num_items_in_batch, finetuning_args.eaft_alpha
            )

        if training_args.fp8 and hasattr(self, "accelerator"):  # verify FP8 status after trainer initialization
            verify_fp8_status(self.accelerator, training_args)

        self._last_seg_log_step: int | None = None
        self._seg_log_buffer_step: int | None = None
        self._seg_log_buffer: dict[str, float | int] = {}

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    def _get_group_learning_rates(self) -> dict[str, float]:
        if self.optimizer is None:
            return {}

        lr_groups = {
            "default_lr": [],
            "seg_projector_lr": [],
            "sam_mask_decoder_lr": [],
        }
        for group in getattr(self.optimizer, "param_groups", []):
            group_name = group.get("group_name")
            group_lr = group.get("lr")
            if group_lr is None:
                continue

            if isinstance(group_name, str) and group_name.startswith("seg_projector_"):
                lr_groups["seg_projector_lr"].append(float(group_lr))
            elif isinstance(group_name, str) and group_name.startswith("sam_mask_decoder_"):
                lr_groups["sam_mask_decoder_lr"].append(float(group_lr))
            else:
                lr_groups["default_lr"].append(float(group_lr))

        return {key: max(values) for key, values in lr_groups.items() if values}

    def _get_seg_loss_scale(self) -> float:
        warmup_ratio = float(getattr(self.finetuning_args, "seg_loss_warmup_ratio", 0.0) or 0.0)
        start_scale = float(getattr(self.finetuning_args, "seg_loss_warmup_start_scale", 1.0) or 1.0)
        if warmup_ratio <= 0.0:
            return 1.0

        total_steps = int(getattr(self.state, "max_steps", 0) or 0)
        if total_steps <= 0:
            total_steps = int(getattr(self.args, "max_steps", 0) or 0)
        if total_steps <= 0:
            return 1.0

        warmup_steps = max(1, int(round(float(total_steps) * warmup_ratio)))
        current_step = int(getattr(self.state, "global_step", 0) or 0)
        progress = min(max(float(current_step) / float(warmup_steps), 0.0), 1.0)
        return float(start_scale + (1.0 - start_scale) * progress)

    def _flush_seg_log_buffer(self, step: int) -> None:
        if self._seg_log_buffer_step is None or self._seg_log_buffer_step == step:
            return

        num_microbatches = int(self._seg_log_buffer.get("num_microbatches", 0) or 0)
        num_seg_microbatches = int(self._seg_log_buffer.get("num_seg_microbatches", 0) or 0)
        if num_microbatches <= 0:
            self._seg_log_buffer = {}
            self._seg_log_buffer_step = step
            return

        log_payload: dict[str, float | int] = {}
        log_payload["text_loss"] = float(self._seg_log_buffer.get("text_loss_sum", 0.0) or 0.0) / float(num_microbatches)
        log_payload["seg_num_valid"] = int(self._seg_log_buffer.get("seg_num_valid_sum", 0) or 0)

        if num_seg_microbatches > 0:
            log_payload["seg_bce_loss"] = float(self._seg_log_buffer.get("seg_bce_loss_sum", 0.0) or 0.0) / float(
                num_seg_microbatches
            )
            log_payload["seg_dice_loss"] = float(
                self._seg_log_buffer.get("seg_dice_loss_sum", 0.0) or 0.0
            ) / float(num_seg_microbatches)
        else:
            log_payload["seg_bce_loss"] = 0.0
            log_payload["seg_dice_loss"] = 0.0

        if "seg_loss_scale_last" in self._seg_log_buffer:
            log_payload["seg_loss_scale"] = float(self._seg_log_buffer["seg_loss_scale_last"])
        if "seg_backprop_scale_last" in self._seg_log_buffer:
            log_payload["seg_backprop_scale"] = float(self._seg_log_buffer["seg_backprop_scale_last"])

        log_payload.update(self._get_group_learning_rates())
        self.log(log_payload)
        self._last_seg_log_step = self._seg_log_buffer_step
        self._seg_log_buffer = {}
        self._seg_log_buffer_step = step

    def _update_seg_log_buffer(self, step: int, outputs: dict[str, Any]) -> None:
        if self._seg_log_buffer_step is None:
            self._seg_log_buffer_step = step
        elif self._seg_log_buffer_step != step:
            self._flush_seg_log_buffer(step)

        self._seg_log_buffer["num_microbatches"] = int(self._seg_log_buffer.get("num_microbatches", 0) or 0) + 1

        text_loss = outputs.get("text_loss")
        if torch.is_tensor(text_loss) and text_loss.numel() == 1:
            text_loss = float(text_loss.detach().float().cpu().item())
        elif isinstance(text_loss, (float, int)):
            text_loss = float(text_loss)
        else:
            text_loss = 0.0
        self._seg_log_buffer["text_loss_sum"] = float(self._seg_log_buffer.get("text_loss_sum", 0.0) or 0.0) + text_loss

        seg_num_valid = outputs.get("seg_num_valid")
        if isinstance(seg_num_valid, torch.Tensor) and seg_num_valid.numel() == 1:
            seg_num_valid = int(seg_num_valid.detach().cpu().item())
        elif isinstance(seg_num_valid, int):
            seg_num_valid = int(seg_num_valid)
        else:
            seg_num_valid = 0
        self._seg_log_buffer["seg_num_valid_sum"] = int(self._seg_log_buffer.get("seg_num_valid_sum", 0) or 0) + seg_num_valid

        if seg_num_valid > 0:
            self._seg_log_buffer["num_seg_microbatches"] = int(
                self._seg_log_buffer.get("num_seg_microbatches", 0) or 0
            ) + 1
            for key in ("seg_bce_loss", "seg_dice_loss"):
                value = outputs.get(key)
                if torch.is_tensor(value) and value.numel() == 1:
                    value = float(value.detach().float().cpu().item())
                elif isinstance(value, (float, int)):
                    value = float(value)
                else:
                    value = 0.0
                sum_key = f"{key}_sum"
                self._seg_log_buffer[sum_key] = float(self._seg_log_buffer.get(sum_key, 0.0) or 0.0) + value

        for key in ("seg_loss_scale", "seg_backprop_scale"):
            value = outputs.get(key)
            if torch.is_tensor(value) and value.numel() == 1:
                value = float(value.detach().float().cpu().item())
            elif isinstance(value, (float, int)):
                value = float(value)
            else:
                continue
            self._seg_log_buffer[f"{key}_last"] = value

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        return_outputs = kwargs.pop("return_outputs", False)
        inputs = dict(inputs)
        if model.training:
            inputs["seg_loss_scale"] = self._get_seg_loss_scale()

        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, *args, **kwargs)

        current_step = int(getattr(self.state, "global_step", 0))
        if model.training and isinstance(outputs, dict):
            self._update_seg_log_buffer(current_step, outputs)

        return (loss, outputs) if return_outputs else loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
