from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel


SEG_FORWARD_KEYS = {
    "seg_masks",
    "seg_valid_region_masks",
    "seg_mask_hw",
    "seg_valid",
    "sam_feat_0",
    "sam_feat_1",
    "sam_feat_2",
    "sam_feat_0_valid",
    "sam_feat_1_valid",
    "sam_feat_2_valid",
    "seg_token_indices",
}


class QwenVLWithSAM(PreTrainedModel, GenerationMixin):
    base_model_prefix = "qwen_model"
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flash_attn_2 = True
    _supports_flex_attn = True
    supports_gradient_checkpointing = True

    def __init__(self, base_model: PreTrainedModel, sam_model: PreTrainedModel, model_args: Any) -> None:
        super().__init__(base_model.config)
        self.qwen_model = base_model
        self.generation_config = getattr(base_model, "generation_config", None)
        self.main_input_name = getattr(base_model, "main_input_name", "input_ids")

        hidden_size = getattr(base_model.config, "hidden_size", None)
        if hidden_size is None and hasattr(base_model.config, "text_config"):
            hidden_size = getattr(base_model.config.text_config, "hidden_size", None)

        if hidden_size is None:
            raise ValueError("Cannot infer Qwen hidden size for segmentation projector.")

        projector_hidden = model_args.seg_projector_hidden_size or hidden_size
        self.seg_projector = nn.Sequential(
            nn.Linear(hidden_size, projector_hidden),
            nn.ReLU(),
            nn.Linear(projector_hidden, 256),
        )

        self.sam_shared_image_embedding = sam_model.shared_image_embedding
        self.sam_prompt_encoder = sam_model.prompt_encoder
        self.sam_mask_decoder = sam_model.mask_decoder

        self.use_sam_head = bool(model_args.use_sam_head)
        self.seg_loss_weight = float(model_args.seg_loss_weight)
        self.seg_bce_weight = float(model_args.seg_bce_weight)
        self.seg_dice_weight = float(model_args.seg_dice_weight)
        self.seg_backprop_scale = float(getattr(model_args, "seg_backprop_scale", 1.0))
        self.seg_loss_eps = 1e-6

        if model_args.freeze_sam_prompt_encoder:
            self.sam_shared_image_embedding.requires_grad_(False)
            self.sam_prompt_encoder.requires_grad_(False)

    def get_input_embeddings(self):
        return self.qwen_model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.qwen_model.get_output_embeddings()

    def set_input_embeddings(self, value):
        return self.qwen_model.set_input_embeddings(value)

    def set_output_embeddings(self, value):
        return self.qwen_model.set_output_embeddings(value)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return self.qwen_model.prepare_inputs_for_generation(*args, **kwargs)

    def _reorder_cache(self, *args, **kwargs):
        return self.qwen_model._reorder_cache(*args, **kwargs)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.qwen_model, "gradient_checkpointing_enable"):
            return self.qwen_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
            )
        raise ValueError(f"{self.qwen_model.__class__.__name__} does not support gradient checkpointing.")

    def gradient_checkpointing_disable(self):
        if hasattr(self.qwen_model, "gradient_checkpointing_disable"):
            return self.qwen_model.gradient_checkpointing_disable()
        return None

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(getattr(self.qwen_model, "is_gradient_checkpointing", False))

    def get_rope_index(self, *args, **kwargs):
        if hasattr(self.qwen_model, "get_rope_index"):
            return self.qwen_model.get_rope_index(*args, **kwargs)
        if hasattr(self.qwen_model, "model") and hasattr(self.qwen_model.model, "get_rope_index"):
            return self.qwen_model.model.get_rope_index(*args, **kwargs)
        raise AttributeError("Underlying model does not provide get_rope_index.")

    def generate(self, *args, **kwargs):
        clean_kwargs = {k: v for k, v in kwargs.items() if k not in SEG_FORWARD_KEYS}
        return self.qwen_model.generate(*args, **clean_kwargs)

    def _get_image_wide_positional_embeddings(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        size = self.sam_prompt_encoder.image_embedding_size
        grid = torch.ones(size, device=device, dtype=dtype)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / size[0]
        x_embed = x_embed / size[1]
        positional_embedding = self.sam_shared_image_embedding(torch.stack([x_embed, y_embed], dim=-1))
        return positional_embedding.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)

    @staticmethod
    def _unwrap_trainable_module(module: nn.Module) -> nn.Module:
        # PEFT may wrap modules_to_save inside AuxiliaryTrainingWrapper / ModulesToSaveWrapper,
        # whose forward assumes a first positional tensor argument. We need the actual trainable
        # underlying module because SAM decoder is invoked with keyword-only structured inputs.
        modules_to_save = getattr(module, "modules_to_save", None)
        if modules_to_save is not None:
            candidate_names = []

            active_adapters = getattr(module, "active_adapters", None)
            if isinstance(active_adapters, str):
                candidate_names.append(active_adapters)
            elif active_adapters is not None:
                candidate_names.extend([name for name in active_adapters if isinstance(name, str)])

            active_adapter = getattr(module, "active_adapter", None)
            if isinstance(active_adapter, str):
                candidate_names.append(active_adapter)

            for name in candidate_names:
                if name in modules_to_save:
                    return modules_to_save[name]

            # Some PEFT versions keep active adapter metadata desynced temporarily.
            # In that case, pick the first saved adapter module rather than falling
            # back to frozen original_module.
            if len(modules_to_save) > 0:
                first_name = next(iter(modules_to_save.keys()))
                return modules_to_save[first_name]

        if hasattr(module, "original_module"):
            return getattr(module, "original_module")

        return module

    @staticmethod
    def _build_zero_dependency_loss(*modules: nn.Module) -> torch.Tensor | None:
        zero_loss = None
        seen_param_ids: set[int] = set()

        def _accumulate_from(module_obj: nn.Module) -> None:
            nonlocal zero_loss
            for param in module_obj.parameters():
                if (not param.requires_grad) or (id(param) in seen_param_ids):
                    continue
                seen_param_ids.add(id(param))
                # Use at most one element to minimize overhead while still creating
                # a dependency on the parameter for DDP unused-parameter detection.
                term = param.reshape(-1)[:1].float().sum() * 0.0
                zero_loss = term if zero_loss is None else zero_loss + term

        for module in modules:
            _accumulate_from(module)

            unwrapped_module = QwenVLWithSAM._unwrap_trainable_module(module)
            if unwrapped_module is not module:
                _accumulate_from(unwrapped_module)

            modules_to_save = getattr(module, "modules_to_save", None)
            if modules_to_save is not None:
                for saved_module in modules_to_save.values():
                    _accumulate_from(saved_module)

        return zero_loss

    @staticmethod
    def _scale_gradient(tensor: torch.Tensor, scale: float) -> torch.Tensor:
        if scale >= 1.0:
            return tensor
        scale_tensor = tensor.new_tensor(float(scale))
        return tensor.detach() + (tensor - tensor.detach()) * scale_tensor

    def _compute_segmentation_losses(
        self,
        hidden_states: torch.Tensor,
        seg_masks: torch.Tensor,
        seg_valid_region_masks: torch.Tensor,
        seg_mask_hw: torch.Tensor,
        seg_valid: torch.Tensor,
        sam_feat_0: torch.Tensor,
        sam_feat_1: torch.Tensor,
        sam_feat_2: torch.Tensor,
        sam_feat_0_valid: torch.Tensor,
        sam_feat_1_valid: torch.Tensor,
        sam_feat_2_valid: torch.Tensor,
        seg_token_indices: torch.Tensor,
        seg_backprop_scale: float = 1.0,
    ) -> dict[str, Any]:
        device = hidden_states.device
        valid = seg_valid.to(device=device, dtype=torch.bool)
        valid = valid & sam_feat_0_valid.to(device=device, dtype=torch.bool)
        valid = valid & sam_feat_1_valid.to(device=device, dtype=torch.bool)
        valid = valid & sam_feat_2_valid.to(device=device, dtype=torch.bool)
        valid = valid & (seg_token_indices.to(device=device) >= 0)
        valid = valid & (seg_token_indices.to(device=device) < hidden_states.size(1))

        if not torch.any(valid):
            zero = hidden_states.new_zeros(())
            return {
                "seg_loss": zero,
                "seg_bce_loss": zero,
                "seg_dice_loss": zero,
                "seg_mask_logits": None,
                "seg_batch_indices": None,
                "seg_num_valid": 0,
            }

        batch_indices = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        token_indices = seg_token_indices.to(device=device, dtype=torch.long)[batch_indices]
        seg_hidden = hidden_states[batch_indices, token_indices]
        seg_hidden = self._scale_gradient(seg_hidden, seg_backprop_scale)

        projector_module = self._unwrap_trainable_module(self.seg_projector)
        projector_param = next(projector_module.parameters())
        seg_hidden = seg_hidden.to(device=projector_param.device, dtype=projector_param.dtype)
        prompt_embeddings = projector_module(seg_hidden)
        prompt_embeddings = prompt_embeddings.unsqueeze(1).unsqueeze(1)

        decoder_module = self._unwrap_trainable_module(self.sam_mask_decoder)
        decoder_param = next(decoder_module.parameters())
        decoder_device = decoder_param.device
        decoder_dtype = decoder_param.dtype
        image_embeddings = sam_feat_2[batch_indices].to(device=decoder_device, dtype=decoder_dtype)
        high_resolution_features = [
            sam_feat_0[batch_indices].to(device=decoder_device, dtype=decoder_dtype),
            sam_feat_1[batch_indices].to(device=decoder_device, dtype=decoder_dtype),
        ]

        dense_prompt_embeddings = self.sam_prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
            batch_indices.size(0),
            -1,
            self.sam_prompt_encoder.image_embedding_size[0],
            self.sam_prompt_encoder.image_embedding_size[1],
        )
        dense_prompt_embeddings = dense_prompt_embeddings.to(device=decoder_device, dtype=decoder_dtype)
        image_positional_embeddings = self._get_image_wide_positional_embeddings(
            batch_size=batch_indices.size(0), device=decoder_device, dtype=decoder_dtype
        )

        low_res_masks, _, _, _ = decoder_module(
            image_embeddings=image_embeddings,
            image_positional_embeddings=image_positional_embeddings,
            sparse_prompt_embeddings=prompt_embeddings.to(dtype=decoder_dtype),
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=False,
            high_resolution_features=high_resolution_features,
        )

        pred_mask_logits = low_res_masks[:, 0, 0].unsqueeze(1).to(dtype=torch.float32)
        gt_masks = seg_masks[batch_indices].to(device=device, dtype=torch.float32)
        valid_region_masks = seg_valid_region_masks[batch_indices].to(device=device, dtype=torch.float32)

        if pred_mask_logits.shape[-2:] != gt_masks.shape[-2:]:
            pred_mask_logits = F.interpolate(
                pred_mask_logits,
                size=gt_masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        if valid_region_masks.shape[-2:] != gt_masks.shape[-2:]:
            valid_region_masks = F.interpolate(valid_region_masks, size=gt_masks.shape[-2:], mode="nearest")

        bce_map = F.binary_cross_entropy_with_logits(pred_mask_logits, gt_masks, reduction="none")
        valid_pixel_count = valid_region_masks.sum().clamp_min(1.0)
        bce_loss = (bce_map * valid_region_masks).sum() / valid_pixel_count

        pred_probs = pred_mask_logits.sigmoid()
        intersection = (pred_probs * gt_masks * valid_region_masks).sum(dim=(1, 2, 3))
        denominator = (
            (pred_probs * valid_region_masks).sum(dim=(1, 2, 3))
            + (gt_masks * valid_region_masks).sum(dim=(1, 2, 3))
        ).clamp_min(self.seg_loss_eps)
        dice_loss = 1.0 - ((2.0 * intersection + self.seg_loss_eps) / (denominator + self.seg_loss_eps))
        dice_loss = dice_loss.mean()

        seg_loss = self.seg_bce_weight * bce_loss + self.seg_dice_weight * dice_loss
        return {
            "seg_loss": seg_loss,
            "seg_bce_loss": bce_loss,
            "seg_dice_loss": dice_loss,
            "seg_mask_logits": pred_mask_logits,
            "seg_batch_indices": batch_indices,
            "seg_num_valid": int(batch_indices.numel()),
        }

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        seg_masks: torch.Tensor | None = None,
        seg_valid_region_masks: torch.Tensor | None = None,
        seg_mask_hw: torch.Tensor | None = None,
        seg_valid: torch.Tensor | None = None,
        sam_feat_0: torch.Tensor | None = None,
        sam_feat_1: torch.Tensor | None = None,
        sam_feat_2: torch.Tensor | None = None,
        sam_feat_0_valid: torch.Tensor | None = None,
        sam_feat_1_valid: torch.Tensor | None = None,
        sam_feat_2_valid: torch.Tensor | None = None,
        seg_token_indices: torch.Tensor | None = None,
        seg_loss_scale: float | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        kwargs = dict(kwargs)
        kwargs.pop("output_hidden_states", None)
        kwargs.pop("return_dict", None)

        base_outputs = self.qwen_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )

        text_loss = getattr(base_outputs, "loss", None)
        total_loss = text_loss

        result = dict(base_outputs)
        result["text_loss"] = text_loss
        seg_loss_scale = 1.0 if seg_loss_scale is None else float(seg_loss_scale)
        result["seg_loss_scale"] = seg_loss_scale
        result["seg_backprop_scale"] = float(self.seg_backprop_scale)

        can_compute_seg = all(
            item is not None
            for item in (
                seg_masks,
                seg_valid_region_masks,
                seg_mask_hw,
                seg_valid,
                sam_feat_0,
                sam_feat_1,
                sam_feat_2,
                sam_feat_0_valid,
                sam_feat_1_valid,
                sam_feat_2_valid,
                seg_token_indices,
            )
        )

        if self.use_sam_head and can_compute_seg:
            seg_outputs = self._compute_segmentation_losses(
                hidden_states=base_outputs.hidden_states[-1],
                seg_masks=seg_masks,
                seg_valid_region_masks=seg_valid_region_masks,
                seg_mask_hw=seg_mask_hw,
                seg_valid=seg_valid,
                sam_feat_0=sam_feat_0,
                sam_feat_1=sam_feat_1,
                sam_feat_2=sam_feat_2,
                sam_feat_0_valid=sam_feat_0_valid,
                sam_feat_1_valid=sam_feat_1_valid,
                sam_feat_2_valid=sam_feat_2_valid,
                seg_token_indices=seg_token_indices,
                seg_backprop_scale=self.seg_backprop_scale,
            )
            weighted_seg_loss = seg_loss_scale * self.seg_loss_weight * seg_outputs["seg_loss"]
            zero_dependency = self._build_zero_dependency_loss(self.seg_projector, self.sam_mask_decoder)
            if zero_dependency is not None:
                weighted_seg_loss = weighted_seg_loss + zero_dependency.to(
                    device=weighted_seg_loss.device, dtype=weighted_seg_loss.dtype
                )
            total_loss = weighted_seg_loss if total_loss is None else total_loss + weighted_seg_loss
            result.update(seg_outputs)
            result["weighted_seg_loss"] = weighted_seg_loss
        else:
            zero = base_outputs.logits.new_zeros(())
            if self.use_sam_head:
                zero_dependency = self._build_zero_dependency_loss(self.seg_projector, self.sam_mask_decoder)
                if zero_dependency is not None:
                    zero = zero + zero_dependency.to(device=zero.device, dtype=zero.dtype)
                    total_loss = zero if total_loss is None else total_loss + zero.to(
                        device=total_loss.device, dtype=total_loss.dtype
                    )
            result["seg_loss"] = zero
            result["seg_bce_loss"] = zero
            result["seg_dice_loss"] = zero
            result["weighted_seg_loss"] = zero
            result["seg_mask_logits"] = None
            result["seg_batch_indices"] = None
            result["seg_num_valid"] = 0

        result["loss"] = total_loss
        return result
