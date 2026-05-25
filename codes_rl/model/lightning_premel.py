import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from tqdm import tqdm

import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from codes.model.modeling_backbone import BackboneEncoder, BackboneMatcher
from codes_rl.model.actor_critic import PReMELPolicy, ModalityDropoutAugmentation


class LightningForPReMEL(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.save_hyperparameters(args)

        self.encoder = BackboneEncoder(args)
        self.matcher = BackboneMatcher(args)

        self.label_smoothing = getattr(args, "label_smoothing", 0)
        self.loss_fct = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        self.loaded_pretrained_backbone = False
        pretrained_path = getattr(args, "pretrained_backbone", None)
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"[PReMEL] Loading pretrained backbone from {pretrained_path}")
            ckpt = torch.load(pretrained_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt)
            backbone_state = {}
            for k, v in state.items():
                clean_k = k
                for prefix in ("module.", "model."):
                    if clean_k.startswith(prefix):
                        clean_k = clean_k[len(prefix) :]
                if clean_k.startswith("encoder.") or clean_k.startswith("matcher."):
                    backbone_state[clean_k] = v
            if backbone_state:
                missing, unexpected = self.load_state_dict(backbone_state, strict=False)
                print(
                    f"[PReMEL] Loaded {len(backbone_state) - len(unexpected)} backbone params, "
                    f"{len(missing)} missing (RL policy), {len(unexpected)} unexpected"
                )
                self.loaded_pretrained_backbone = True
            else:
                print("[PReMEL] WARNING: No matching backbone keys found in checkpoint")
        elif pretrained_path:
            print(f"[PReMEL] Pretrained backbone not found: {pretrained_path}")
            print("[PReMEL] Starting from scratch with supervised backbone warmup.")
        else:
            print("[PReMEL] No pretrained backbone configured.")
            print("[PReMEL] Starting from scratch with supervised backbone warmup.")

        text_dim = args.model.input_hidden_dim
        image_dim = args.model.dv
        rl_hidden = getattr(args, "rl_hidden_dim", 128)
        self.policy = PReMELPolicy(text_dim, image_dim, rl_hidden)

        configured_warmup_epochs = getattr(args, "backbone_warmup_epochs", 10)
        scratch_warmup_epochs = getattr(args, "scratch_backbone_warmup_epochs", 10)
        if self.loaded_pretrained_backbone:
            self.warmup_epochs = configured_warmup_epochs
            self.backbone_lr = self.args.lr
        else:
            self.warmup_epochs = max(configured_warmup_epochs, scratch_warmup_epochs)
            self.backbone_lr = getattr(args, "scratch_backbone_lr", self.args.lr)
            print(
                f"[PReMEL] Scratch mode: warmup_epochs={self.warmup_epochs}, "
                f"backbone_lr={self.backbone_lr}"
            )
        self.rl_actor_lr = getattr(args, "rl_actor_lr", 1e-4)
        self.rl_critic_lr = getattr(args, "rl_critic_lr", 5e-4)
        self.entropy_coef = getattr(args, "entropy_coef", 0.1)
        self.critic_coef = getattr(args, "critic_coef", 0.5)
        self.ortho_coef = getattr(args, "ortho_coef", 0.001)
        self.min_entropy = getattr(args, "min_entropy", 0.3)
        self.max_grad_norm = getattr(args, "max_grad_norm", 0.5)
        self.rl_blend_alpha = getattr(args, "rl_blend_alpha", 0.25)
        self.rl_blend_warmup_epochs = getattr(args, "rl_blend_warmup_epochs", 4)
        self.rl_training_objective = getattr(
            args, "rl_training_objective", "actor_critic"
        )
        self.rl_policy_variant = getattr(args, "rl_policy_variant", "premel")
        self.rl_use_signal_stats = bool(getattr(args, "rl_use_signal_stats", True))
        self.rl_use_shared_private = bool(getattr(args, "rl_use_shared_private", True))
        self.rl_reward_mode = getattr(args, "rl_reward_mode", "mixed")
        self.rl_reward_weights = getattr(args, "rl_reward_weights", None)
        self.rl_signal_mask = getattr(args, "rl_signal_mask", None)
        self.rl_fixed_weights = getattr(args, "rl_fixed_weights", None)
        self.cache_entity_embeds_fp16 = bool(
            getattr(args, "cache_entity_embeds_fp16", False)
        )
        self.pairwise_margin = getattr(args, "pairwise_margin", 0.2)
        print(
            f"[PReMEL] objective={self.rl_training_objective}, "
            f"variant={self.rl_policy_variant}, "
            f"use_signal_stats={self.rl_use_signal_stats}, "
            f"use_shared_private={self.rl_use_shared_private}, "
            f"reward_mode={self.rl_reward_mode}, "
            f"signal_mask={self.rl_signal_mask}, "
            f"fixed_weights={self.rl_fixed_weights}, "
            f"cache_entity_embeds_fp16={self.cache_entity_embeds_fp16}"
        )

        self.tau_start = getattr(args, "gumbel_tau_start", 1.0)
        self.tau_end = getattr(args, "gumbel_tau_end", 0.1)
        self.total_epochs = args.trainer.get("max_epochs", 30)

        self.modality_dropout = ModalityDropoutAugmentation(
            p_max=getattr(args, "p_drop_max", 0.3),
            total_epochs=self.total_epochs,
        )

        self.rl_phase = False
        self.automatic_optimization = False

    def configure_optimizers(self):
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]

        backbone_params = [
            {
                "params": [
                    p
                    for n, p in list(self.encoder.named_parameters())
                    + list(self.matcher.named_parameters())
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 1e-4,
            },
            {
                "params": [
                    p
                    for n, p in list(self.encoder.named_parameters())
                    + list(self.matcher.named_parameters())
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        opt_backbone = torch.optim.AdamW(backbone_params, lr=self.backbone_lr)

        actor_params = [
            p for n, p in self.policy.named_parameters() if not n.startswith("critic.")
        ]
        opt_actor = torch.optim.Adam(actor_params, lr=self.rl_actor_lr)

        opt_critic = torch.optim.Adam(
            self.policy.critic.parameters(), lr=self.rl_critic_lr
        )

        return [opt_backbone, opt_actor, opt_critic]

    def on_train_epoch_start(self):
        epoch = self.current_epoch
        if epoch >= self.warmup_epochs and not self.rl_phase:
            self.rl_phase = True

            opt_bb = self.optimizers()[0]
            for pg in opt_bb.param_groups:
                pg["lr"] = pg["lr"] * 0.1
            print(
                f"[PReMEL] Epoch {epoch}: Phase B — Actor-Critic RL training "
                f"(backbone lr * 0.1, tau: {self._get_tau(epoch):.3f})"
            )

        if self.rl_phase:
            tau = self._get_tau(epoch)
            p_drop = self.modality_dropout.get_drop_prob(epoch)
            self.log("rl/tau", tau)
            self.log("rl/p_drop", p_drop)

    def _compute_dense_reward(self, fused_scores, labels):
        with torch.no_grad():
            rank = (
                torch.argsort(torch.argsort(fused_scores, -1, descending=True), -1) + 1
            )
            correct_rank = rank[torch.arange(fused_scores.size(0)), labels].float()

            binary_reward = (correct_rank == 1).float() * 2 - 1

            rank_reward = 1.0 / torch.sqrt(correct_rank)

            mrr_reward = 1.0 / correct_rank

            mode = str(self.rl_reward_mode).lower()
            if mode in ("binary", "binary_hit1", "hit1"):
                reward = binary_reward
            elif mode in ("rank", "rank_only"):
                reward = rank_reward
            elif mode in ("mrr", "mrr_only"):
                reward = mrr_reward
            else:
                weights = self._reward_weights()
                reward = (
                    weights[0] * binary_reward
                    + weights[1] * rank_reward
                    + weights[2] * mrr_reward
                )
        return reward, correct_rank

    def _reward_weights(self):
        weights = self.rl_reward_weights
        if weights is None:
            return (0.4, 0.4, 0.2)
        if hasattr(weights, "get") and not isinstance(weights, (list, tuple)):
            values = (
                float(weights.get("binary", 0.0)),
                float(weights.get("rank", 0.0)),
                float(weights.get("mrr", 0.0)),
            )
        else:
            values = tuple(float(x) for x in weights)
            if len(values) != 3:
                raise ValueError(
                    f"rl_reward_weights must have 3 values, got {len(values)}"
                )
        total = sum(values)
        if total <= 0:
            raise ValueError(
                f"rl_reward_weights must sum to a positive value, got {values}"
            )
        return tuple(v / total for v in values)

    def _get_sup_loss_weight(self, epoch):
        if epoch < self.warmup_epochs:
            return 0.0
        elif epoch < self.warmup_epochs + 5:
            return 0.15
        else:
            return 0.05

    def _get_adaptive_entropy_coef(self, entropy_val):
        if entropy_val < self.min_entropy:
            return min(self.entropy_coef * 2.0, 0.5)
        return self.entropy_coef

    def _get_tau(self, epoch):
        if epoch < self.warmup_epochs:
            return self.tau_start
        progress = (epoch - self.warmup_epochs) / max(
            self.total_epochs - self.warmup_epochs - 1, 1
        )
        progress = min(progress, 1.0)
        return self.tau_end + (self.tau_start - self.tau_end) * (1 - progress) ** 2

    def _get_blend_alpha(self, epoch):
        if epoch < self.warmup_epochs:
            return 0.0
        progress = (epoch - self.warmup_epochs + 1) / max(
            self.rl_blend_warmup_epochs, 1
        )
        return self.rl_blend_alpha * min(progress, 1.0)

    def _policy_forward(
        self, h_text, h_image, scores_t, scores_v, scores_c, tau, sample=True
    ):
        return self.policy(
            h_text,
            h_image,
            scores_t,
            scores_v,
            scores_c,
            tau=tau,
            use_signal_stats=self.rl_use_signal_stats,
            use_shared_private=self.rl_use_shared_private,
            fusion_variant=self.rl_policy_variant,
            sample=sample,
            signal_mask=self.rl_signal_mask,
            fixed_weights=self.rl_fixed_weights,
        )

    def _pairwise_hinge_loss(self, scores, labels):
        pos = scores[
            torch.arange(scores.size(0), device=scores.device), labels
        ].unsqueeze(1)
        margin_loss = F.relu(self.pairwise_margin - pos + scores)
        mask = torch.ones_like(margin_loss, dtype=torch.bool)
        mask[torch.arange(scores.size(0), device=scores.device), labels] = False
        return margin_loss[mask].mean()

    def training_step(self, batch, batch_idx):
        opt_bb, opt_actor, opt_critic = self.optimizers()

        ent_batch, men_batch = {}, {}
        for k, v in batch.items():
            if k.startswith("ent_"):
                ent_batch[k[4:]] = v
            else:
                men_batch[k] = v
        ent_empty_img_flag = ent_batch.pop("empty_img_flag", None)

        epoch = self.current_epoch

        if not self.rl_phase:

            m_te, m_ie, m_ts, m_ip, *_ = self.encoder(**men_batch)
            e_te, e_ie, e_ts, e_ip, *_ = self.encoder(**ent_batch)
            labels = torch.arange(m_te.size(0), device=m_te.device)

            logits, (text_s, image_s, cross_s, _) = self.matcher(
                e_te,
                e_ts,
                m_te,
                m_ts,
                e_ie,
                e_ip,
                m_ie,
                m_ip,
                use_jeiu=False,
            )

            loss = self.loss_fct(logits, labels)
            loss += self.loss_fct(text_s, labels)
            loss += self.loss_fct(image_s, labels)
            loss += self.loss_fct(cross_s, labels)

            opt_bb.zero_grad()
            self.manual_backward(loss)
            opt_bb.step()
            self.log("Train/warmup_loss", loss.item(), prog_bar=True)

        else:

            tau = self._get_tau(epoch)

            men_pixel_values_aug, drop_mask = self.modality_dropout.augment(
                men_batch["pixel_values"], ent_batch["pixel_values"], epoch
            )
            men_batch_aug = dict(men_batch)
            men_batch_aug["pixel_values"] = men_pixel_values_aug

            m_te, m_ie, m_ts, m_ip, *_ = self.encoder(**men_batch_aug)
            e_te, e_ie, e_ts, e_ip, *_ = self.encoder(**ent_batch)

            base_scores, (text_s, image_s, cross_s, _) = self.matcher(
                e_te,
                e_ts,
                m_te,
                m_ts,
                e_ie,
                e_ip,
                m_ie,
                m_ip,
                use_jeiu=False,
            )

            labels = torch.arange(m_te.size(0), device=m_te.device)

            sample_policy = self.rl_training_objective in ("actor_critic", "reinforce")
            policy_scores, actor_out = self._policy_forward(
                m_te,
                m_ie,
                text_s,
                image_s,
                cross_s,
                tau=tau,
                sample=sample_policy,
            )
            blend_alpha = self._get_blend_alpha(epoch)
            fused_scores = (1 - blend_alpha) * base_scores + blend_alpha * policy_scores

            ortho_loss = (
                self.policy.orthogonality_loss()
                if self.rl_use_shared_private
                else torch.tensor(0.0, device=fused_scores.device)
            )
            sup_weight = self._get_sup_loss_weight(epoch)
            sup_loss = self.loss_fct(fused_scores, labels)
            entropy_bonus = actor_out["entropy"].mean()
            entropy_coef = self._get_adaptive_entropy_coef(entropy_bonus.item())

            if self.rl_training_objective in (
                "supervised_ce",
                "listnet",
                "pairwise_hinge",
            ):
                rewards, correct_rank = self._compute_dense_reward(fused_scores, labels)
                actor_loss = torch.tensor(0.0, device=fused_scores.device)
                critic_loss = torch.tensor(0.0, device=fused_scores.device)
                if self.rl_training_objective == "pairwise_hinge":
                    task_loss = self._pairwise_hinge_loss(fused_scores, labels)
                else:
                    task_loss = sup_loss
                total_loss = task_loss + self.ortho_coef * ortho_loss
            else:

                rewards, correct_rank = self._compute_dense_reward(fused_scores, labels)

                if self.rl_training_objective == "reinforce":
                    values = torch.zeros_like(rewards)
                    critic_loss = torch.tensor(0.0, device=fused_scores.device)
                else:
                    values = self.policy.get_value(actor_out["state"])
                    critic_loss = F.mse_loss(values, rewards)

                advantage = rewards - values.detach()
                adv_mean = advantage.mean()
                adv_std = advantage.std() + 1e-8
                advantage = (advantage - adv_mean) / adv_std

                actor_loss = -(advantage * actor_out["log_prob"]).mean()
                actor_loss = actor_loss - entropy_coef * entropy_bonus

                total_loss = (
                    sup_weight * sup_loss
                    + actor_loss
                    + self.ortho_coef * ortho_loss
                    + self.critic_coef * critic_loss
                )

            opt_bb.zero_grad()
            opt_actor.zero_grad()
            opt_critic.zero_grad()
            self.manual_backward(total_loss)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for n, p in self.policy.named_parameters()
                    if not n.startswith("critic.")
                ],
                self.max_grad_norm,
            )

            opt_bb.step()
            opt_actor.step()
            if self.rl_training_objective == "actor_critic":
                opt_critic.step()

            with torch.no_grad():
                w = actor_out["weights"].mean(dim=0)
                hits1 = (fused_scores.argmax(dim=-1) == labels).float().mean()

            self.log("Train/actor_loss", actor_loss.item())
            self.log("Train/critic_loss", critic_loss.item())
            self.log("Train/sup_loss", sup_loss.item())
            self.log("Train/entropy", entropy_bonus.item())
            self.log("Train/ortho_loss", ortho_loss.item())
            self.log("Train/hits1_train", hits1.item())
            self.log("Train/w_text", w[0].item())
            self.log("Train/w_visual", w[1].item())
            self.log("Train/w_cross", w[2].item())
            self.log("Train/reward_mean", rewards.mean().item())
            self.log("Train/drop_rate", drop_mask.float().mean().item())
            self.log("Train/tau", tau)
            self.log("Train/blend_alpha", blend_alpha)
            self.log(
                "Train/grad_norm",
                grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
            )
            self.log("Train/sup_weight", sup_weight)
            self.log("Train/entropy_coef", entropy_coef)

    def on_validation_start(self):
        self._update_entity_embeds()

    def on_test_start(self):
        if (
            self._reuse_val_entity_embeds_for_test()
            and getattr(self, "entity_text_embeds", None) is not None
        ):
            print("[PReMEL] Reusing validation entity embeddings for test.")
            return
        self._update_entity_embeds()

    def _reuse_val_entity_embeds_for_test(self):
        return bool(getattr(self.args, "reuse_val_entity_embeds_for_test", False))

    def _low_memory_entity_cache(self):
        return (
            bool(getattr(self.args, "eval_low_memory_entity_cache", False))
            and self._eval_candidate_topk() > 0
        )

    def _update_entity_embeds(self):
        dl = self.trainer.datamodule.entity_dataloader()
        te_list, ie_list, ts_list, ip_list = [], [], [], []
        with torch.inference_mode():
            for b in tqdm(dl, desc="UpdateEmbed", total=len(dl)):
                b = pl.utilities.move_data_to_device(b, self.device)
                te, ie, ts, ip, *_ = self.encoder(**b)
                if self.cache_entity_embeds_fp16:
                    te_list.append(te.detach().half().cpu())
                    if not self._low_memory_entity_cache():
                        ie_list.append(ie.detach().half().cpu())
                        ts_list.append(ts.detach().half().cpu())
                        ip_list.append(ip.detach().half().cpu())
                else:
                    te_list.append(te.detach().cpu())
                    if not self._low_memory_entity_cache():
                        ie_list.append(ie.detach().cpu())
                        ts_list.append(ts.detach().cpu())
                        ip_list.append(ip.detach().cpu())
        self.entity_text_embeds = torch.cat(te_list)
        if self._low_memory_entity_cache():
            self.entity_image_embeds = None
            self.entity_text_seq_tokens = None
            self.entity_image_patch_tokens = None
            print(
                "[PReMEL] Low-memory eval cache: kept only entity text embeddings for candidate recall."
            )
        else:
            self.entity_image_embeds = torch.cat(ie_list)
            self.entity_text_seq_tokens = torch.cat(ts_list)
            self.entity_image_patch_tokens = torch.cat(ip_list)

    def _eval_candidate_topk(self):
        return int(getattr(self.args.data, "eval_candidate_topk", 0) or 0)

    def _eval_prefilter_chunk_size(self):
        fallback = getattr(self.args.data, "eval_chunk_size", 2000)
        return max(
            1,
            int(
                getattr(self.args.data, "eval_prefilter_chunk_size", fallback)
                or fallback
            ),
        )

    def _select_eval_candidates(self, mention_text_embeds, answer):
        topk = self._eval_candidate_topk()
        num_ent = int(self.entity_text_embeds.size(0))
        if topk <= 0 or topk >= num_ent:
            return None, answer.to(device=mention_text_embeds.device, dtype=torch.long)

        topk = min(topk, num_ent)
        chunk = self._eval_prefilter_chunk_size()
        device = mention_text_embeds.device
        dtype = mention_text_embeds.dtype
        answer = answer.to(device=device, dtype=torch.long)

        top_scores, top_indices = [], []
        for start in range(0, num_ent, chunk):
            end = min(start + chunk, num_ent)
            c_ete = self.entity_text_embeds[start:end].to(device=device, dtype=dtype)
            scores = torch.matmul(mention_text_embeds, c_ete.transpose(0, 1))
            k = min(topk, scores.size(-1))
            values, indices = torch.topk(scores, k=k, dim=-1)
            top_scores.append(values)
            top_indices.append(indices + start)

        scores = torch.cat(top_scores, dim=-1)
        indices = torch.cat(top_indices, dim=-1)
        k = min(topk, scores.size(-1))
        _, selected = torch.topk(scores, k=k, dim=-1)
        topk_indices = torch.gather(indices, dim=-1, index=selected)

        candidate_ids = torch.unique(
            torch.cat([topk_indices.reshape(-1), answer.reshape(-1)]),
            sorted=True,
        )
        labels = torch.searchsorted(candidate_ids, answer)
        return candidate_ids, labels

    def _encode_candidate_entity_ids(
        self, entity_ids, device, text_dtype, image_dtype, token_dtype, patch_dtype
    ):
        datamodule = self.trainer.datamodule
        ids = [int(item) for item in entity_ids.detach().cpu().tolist()]
        batch_size = max(
            1, int(getattr(self.args.data, "embed_update_batch_size", 128))
        )
        te_list, ie_list, ts_list, ip_list = [], [], [], []
        with torch.inference_mode():
            for start in range(0, len(ids), batch_size):
                samples = [
                    datamodule.kb_id2entity[idx]
                    for idx in ids[start : start + batch_size]
                ]
                batch = datamodule.entity_collator(samples)
                batch = pl.utilities.move_data_to_device(batch, device)
                te, ie, ts, ip, *_ = self.encoder(**batch)
                te_list.append(te.detach())
                ie_list.append(ie.detach())
                ts_list.append(ts.detach())
                ip_list.append(ip.detach())
        return (
            torch.cat(te_list).to(device=device, dtype=text_dtype),
            torch.cat(ie_list).to(device=device, dtype=image_dtype),
            torch.cat(ts_list).to(device=device, dtype=token_dtype),
            torch.cat(ip_list).to(device=device, dtype=patch_dtype),
        )

    def _entity_cache_chunk(
        self,
        start,
        end,
        candidate_ids,
        device,
        text_dtype,
        image_dtype,
        token_dtype,
        patch_dtype,
    ):
        if candidate_ids is None:
            c_ete = self.entity_text_embeds[start:end]
            c_eie = self.entity_image_embeds[start:end]
            c_ets = self.entity_text_seq_tokens[start:end]
            c_eip = self.entity_image_patch_tokens[start:end]
        elif self._low_memory_entity_cache():
            return self._encode_candidate_entity_ids(
                candidate_ids[start:end],
                device,
                text_dtype,
                image_dtype,
                token_dtype,
                patch_dtype,
            )
        else:
            ids = candidate_ids[start:end].detach().cpu()
            c_ete = self.entity_text_embeds[ids]
            c_eie = self.entity_image_embeds[ids]
            c_ets = self.entity_text_seq_tokens[ids]
            c_eip = self.entity_image_patch_tokens[ids]
        return (
            c_ete.to(device=device, dtype=text_dtype),
            c_eie.to(device=device, dtype=image_dtype),
            c_ets.to(device=device, dtype=token_dtype),
            c_eip.to(device=device, dtype=patch_dtype),
        )

    def _eval_step(self, batch):
        answer = batch.pop("answer")
        bs = int(answer.size(0))
        m_te, m_ie, m_ts, m_ip, *_ = self.encoder(**batch)

        base_scores_all = []
        text_scores_all = []
        image_scores_all = []
        cross_scores_all = []
        chunk = self.args.data.eval_chunk_size
        candidate_ids, labels = self._select_eval_candidates(m_te, answer)
        num_ent = (
            int(self.entity_text_embeds.size(0))
            if candidate_ids is None
            else int(candidate_ids.numel())
        )

        for i in range(math.ceil(num_ent / chunk)):
            s, e = i * chunk, (i + 1) * chunk
            c_ete, c_eie, c_ets, c_eip = self._entity_cache_chunk(
                s,
                min(e, num_ent),
                candidate_ids,
                m_te.device,
                m_te.dtype,
                m_ie.dtype,
                m_ts.dtype,
                m_ip.dtype,
            )

            c_score, (t_s, i_s, c_s, _) = self.matcher(
                c_ete, c_ets, m_te, m_ts, c_eie, c_eip, m_ie, m_ip
            )

            base_scores_all.append(c_score)
            text_scores_all.append(t_s)
            image_scores_all.append(i_s)
            cross_scores_all.append(c_s)

        base_full = torch.cat(base_scores_all, dim=-1)
        text_full = torch.cat(text_scores_all, dim=-1)
        image_full = torch.cat(image_scores_all, dim=-1)
        cross_full = torch.cat(cross_scores_all, dim=-1)

        if self.rl_phase:
            with torch.no_grad():
                fused_scores, actor_out = self._policy_forward(
                    m_te,
                    m_ie,
                    text_full,
                    image_full,
                    cross_full,
                    tau=0.1,
                    sample=False,
                )
                blend_alpha = self._get_blend_alpha(self.current_epoch)
                fused_scores = (
                    1 - blend_alpha
                ) * base_full + blend_alpha * fused_scores
                weights = actor_out["weights"]
        else:

            fused_scores = base_full
            weights = None

        labels = labels.to(device=fused_scores.device, dtype=torch.long)
        target_scores = fused_scores[
            torch.arange(bs, device=fused_scores.device), labels
        ].unsqueeze(-1)
        tgt_rank = (fused_scores > target_scores).sum(dim=-1).add(1).detach().cpu()
        result = dict(rank=tgt_rank)
        if weights is not None:
            result["weights"] = weights.detach().cpu()
        return result

    def validation_step(self, batch, batch_idx):
        return self._eval_step(batch)

    def test_step(self, batch, batch_idx):
        return self._eval_step(batch)

    def validation_epoch_end(self, outputs):
        self._log_metrics(outputs, "Val")
        max_epochs = (
            getattr(self.trainer, "max_epochs", 0) if self.trainer is not None else 0
        )
        is_final_validation = bool(max_epochs and self.current_epoch + 1 >= max_epochs)
        if not (self._reuse_val_entity_embeds_for_test() and is_final_validation):
            self.entity_text_embeds = self.entity_image_embeds = None
            self.entity_text_seq_tokens = self.entity_image_patch_tokens = None

    def test_epoch_end(self, outputs):
        self._log_metrics(outputs, "Test")

        if outputs and "weights" in outputs[0]:
            all_weights = torch.cat(
                [o["weights"] for o in outputs if "weights" in o], dim=0
            )
            mean_w = all_weights.mean(dim=0)
            print(
                f"[PReMEL] Test weight distribution: "
                f"w_t={mean_w[0]:.3f}, w_v={mean_w[1]:.3f}, w_c={mean_w[2]:.3f}"
            )
        self.entity_text_embeds = self.entity_image_embeds = None
        self.entity_text_seq_tokens = self.entity_image_patch_tokens = None

    def _log_metrics(self, outputs, prefix):
        ranks = np.concatenate([o["rank"] for o in outputs])
        self.log(f"{prefix}/hits1", (ranks <= 1).mean())
        self.log(f"{prefix}/hits3", (ranks <= 3).mean())
        self.log(f"{prefix}/hits5", (ranks <= 5).mean())
        self.log(f"{prefix}/hits10", (ranks <= 10).mean())
        self.log(f"{prefix}/hits20", (ranks <= 20).mean())
        self.log(f"{prefix}/mr", ranks.mean())
        self.log(f"{prefix}/mrr", (1.0 / ranks).mean())
        weight_outputs = [o["weights"] for o in outputs if "weights" in o]
        if weight_outputs:
            mean_w = torch.cat(weight_outputs, dim=0).mean(dim=0)
            self.log(f"{prefix}/w_text", mean_w[0].item())
            self.log(f"{prefix}/w_visual", mean_w[1].item())
            self.log(f"{prefix}/w_cross", mean_w[2].item())
