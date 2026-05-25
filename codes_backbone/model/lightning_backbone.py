import os
import time
import math
import numpy as np
import torch
import pytorch_lightning as pl
from tqdm import tqdm
from codes_backbone.model.modeling_backbone import BackboneEncoder, BackboneMatcher


class LightningForBackbone(pl.LightningModule):
    def __init__(self, args):
        super(LightningForBackbone, self).__init__()
        self.args = args
        self.save_hyperparameters(args)

        self.encoder = BackboneEncoder(args)
        self.matcher = BackboneMatcher(args)

        self.label_smoothing = getattr(args, "label_smoothing", 0)
        self.loss_fct = torch.nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        self.ablation_switches = {
            "USE_TEXT_LOSS": True,
            "USE_IMAGE_LOSS": False,
            "USE_CROSS_LOSS": False,
            "USE_COTEXT_LOSS": False,
            "USE_TGLU_MODULE": True,
            "USE_VDLU_MODULE": True,
            "USE_CMFU_MODULE": True,
            "USE_JEIU_MODULE": True,
            "USE_OVERALL": True,
        }

        disabled_components = self._parse_ablation_args(args)

        for disabled_component in disabled_components:
            if disabled_component in self.ablation_switches:
                self.ablation_switches[disabled_component] = False
                print(f"[消融实验] 禁用组件: {disabled_component}")
            else:
                print(f"[消融实验] 警告: 未知组件 '{disabled_component}'，已跳过")

        if disabled_components:
            print(f"[消融实验] 当前开关状态: {self.ablation_switches}")
        else:
            print("[消融实验] 运行完整模型（无消融）")

    @staticmethod
    def _parse_ablation_args(args):
        import os

        raw = None

        env_val = os.environ.get("BACKBONE_ABLATION_COMPONENTS", "").strip()
        if env_val and env_val.upper() != "NONE":
            raw = env_val

        if raw is None and hasattr(args, "ablation") and args.ablation is not None:
            ablation_obj = args.ablation
            if hasattr(ablation_obj, "disabled_component"):
                raw = ablation_obj.disabled_component
            elif isinstance(ablation_obj, str):
                raw = ablation_obj
            elif isinstance(ablation_obj, (list, tuple)):
                raw = ablation_obj

        if raw is None:
            return []

        if isinstance(raw, str):
            parts = [
                c.strip()
                for c in raw.split(",")
                if c.strip() and c.strip().upper() != "NONE"
            ]
            return parts

        if isinstance(raw, (list, tuple)):
            return [str(c).strip() for c in raw if str(c).strip().upper() != "NONE"]

        return []

    def training_step(self, batch):
        USE_TEXT_LOSS = self.ablation_switches["USE_TEXT_LOSS"]
        USE_IMAGE_LOSS = self.ablation_switches["USE_IMAGE_LOSS"]
        USE_CROSS_LOSS = self.ablation_switches["USE_CROSS_LOSS"]
        USE_COTEXT_LOSS = self.ablation_switches["USE_COTEXT_LOSS"]

        USE_TGLU_MODULE = self.ablation_switches["USE_TGLU_MODULE"]
        USE_VDLU_MODULE = self.ablation_switches["USE_VDLU_MODULE"]
        USE_CMFU_MODULE = self.ablation_switches["USE_CMFU_MODULE"]
        USE_JEIU_MODULE = self.ablation_switches["USE_JEIU_MODULE"]

        USE_OVERALL = self.ablation_switches["USE_OVERALL"]

        ent_batch = {}
        mention_batch = {}
        for k, v in batch.items():
            if k.startswith("ent_"):
                ent_batch[k.replace("ent_", "")] = v
            else:
                mention_batch[k] = v

        ent_batch.pop("empty_img_flag", None)

        (
            mention_text_embeds,
            mention_image_embeds,
            mention_text_seq_tokens,
            mention_image_patch_tokens,
            co_text_embeds,
            co_text_seq_tokens,
        ) = self.encoder(**mention_batch)
        (
            entity_text_embeds,
            entity_image_embeds,
            entity_text_seq_tokens,
            entity_image_patch_tokens,
            *_,
        ) = self.encoder(**ent_batch)

        logits, (text_logits, image_logits, image_text_logits, co_text_logits) = (
            self.matcher(
                entity_text_embeds,
                entity_text_seq_tokens,
                mention_text_embeds,
                mention_text_seq_tokens,
                entity_image_embeds,
                entity_image_patch_tokens,
                mention_image_embeds,
                mention_image_patch_tokens,
                co_text_embeds,
                co_text_seq_tokens,
                use_tglu=USE_TGLU_MODULE,
                use_vdlu=USE_VDLU_MODULE,
                use_cmfu=USE_CMFU_MODULE,
                use_jeiu=USE_JEIU_MODULE,
                use_overall=USE_OVERALL,
            )
        )

        labels = (
            torch.arange(len(mention_text_embeds)).long().to(mention_text_embeds.device)
        )

        text_loss = self.loss_fct(text_logits, labels)
        image_loss = self.loss_fct(image_logits, labels)
        image_text_loss = self.loss_fct(image_text_logits, labels)
        overall_loss = self.loss_fct(logits, labels)

        if isinstance(co_text_logits, torch.Tensor):
            co_text_loss = self.loss_fct(co_text_logits, labels)
        else:
            co_text_loss = torch.tensor(0.0, device=labels.device)

        loss_components = []

        if USE_OVERALL:
            loss_components.append(overall_loss)
            self.log(
                "Train/overall_loss",
                overall_loss.detach().cpu().item(),
                on_epoch=True,
                prog_bar=False,
            )
        else:
            self.log("Train/overall_loss", 0.0, on_epoch=True, prog_bar=False)

        if USE_TEXT_LOSS and USE_TGLU_MODULE:
            loss_components.append(text_loss)
            self.log(
                "Train/text_loss",
                text_loss.detach().cpu().item(),
                on_epoch=True,
                prog_bar=False,
            )
        else:
            self.log("Train/text_loss", 0.0, on_epoch=True, prog_bar=False)

        if USE_IMAGE_LOSS and USE_VDLU_MODULE:
            loss_components.append(image_loss)
            self.log(
                "Train/image_loss",
                image_loss.detach().cpu().item(),
                on_epoch=True,
                prog_bar=False,
            )
        else:
            self.log("Train/image_loss", 0.0, on_epoch=True, prog_bar=False)

        if USE_CROSS_LOSS and USE_CMFU_MODULE:
            loss_components.append(image_text_loss)
            self.log(
                "Train/image_text_loss",
                image_text_loss.detach().cpu().item(),
                on_epoch=True,
                prog_bar=False,
            )
        else:
            self.log("Train/image_text_loss", 0.0, on_epoch=True, prog_bar=False)

        if (
            USE_COTEXT_LOSS
            and USE_JEIU_MODULE
            and isinstance(co_text_logits, torch.Tensor)
        ):
            loss_components.append(co_text_loss)
            self.log(
                "Train/co_text_loss",
                co_text_loss.detach().cpu().item(),
                on_epoch=True,
                prog_bar=False,
            )
        else:
            self.log("Train/co_text_loss", 0.0, on_epoch=True, prog_bar=False)

        loss = sum(loss_components)
        self.log("Train/loss", loss.detach().cpu().item(), on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        answer = batch.pop("answer")
        batch_size = len(answer)
        (
            mention_text_embeds,
            mention_image_embeds,
            mention_text_seq_tokens,
            mention_image_patch_tokens,
            *_,
        ) = self.encoder(**batch)

        scores = []
        chunk_size = self.args.data.eval_chunk_size
        for idx in range(math.ceil(self.args.data.num_entity / chunk_size)):
            start_pos = idx * chunk_size
            end_pos = (idx + 1) * chunk_size

            chunk_entity_text_embeds = self.entity_text_embeds[start_pos:end_pos].to(
                mention_text_embeds.device
            )
            chunk_entity_image_embeds = self.entity_image_embeds[start_pos:end_pos].to(
                mention_text_embeds.device
            )
            chunk_entity_text_seq_tokens = self.entity_text_seq_tokens[
                start_pos:end_pos
            ].to(mention_text_embeds.device)
            chunk_entity_image_patch_tokens = self.entity_image_patch_tokens[
                start_pos:end_pos
            ].to(mention_text_embeds.device)

            chunk_score, _ = self.matcher(
                chunk_entity_text_embeds,
                chunk_entity_text_seq_tokens,
                mention_text_embeds,
                mention_text_seq_tokens,
                chunk_entity_image_embeds,
                chunk_entity_image_patch_tokens,
                mention_image_embeds,
                mention_image_patch_tokens,
            )
            scores.append(chunk_score)

        scores = torch.concat(scores, dim=-1)
        rank = (
            torch.argsort(
                torch.argsort(scores, dim=-1, descending=True), dim=-1, descending=False
            )
            + 1
        )
        tgt_rank = rank[torch.arange(batch_size), answer].detach().cpu()
        return dict(rank=tgt_rank, all_rank=rank.detach().cpu().numpy())

    def on_validation_start(self):

        entity_dataloader = self.trainer.datamodule.entity_dataloader()
        outputs_text_embed = []
        outputs_image_embed = []
        outputs_text_seq_tokens = []
        outputs_image_patch_tokens = []

        with torch.no_grad():
            for batch in tqdm(
                entity_dataloader, desc="UpdateEmbed", total=len(entity_dataloader)
            ):
                batch = pl.utilities.move_data_to_device(batch, self.device)
                (
                    entity_text_embeds,
                    entity_image_embeds,
                    entity_text_seq_tokens,
                    entity_image_patch_tokens,
                    *_,
                ) = self.encoder(**batch)
                outputs_text_embed.append(entity_text_embeds.cpu())
                outputs_image_embed.append(entity_image_embeds.cpu())
                outputs_text_seq_tokens.append(entity_text_seq_tokens.cpu())
                outputs_image_patch_tokens.append(entity_image_patch_tokens.cpu())

        self.entity_text_embeds = torch.concat(outputs_text_embed, dim=0)
        self.entity_image_embeds = torch.concat(outputs_image_embed, dim=0)
        self.entity_text_seq_tokens = torch.concat(outputs_text_seq_tokens, dim=0)
        self.entity_image_patch_tokens = torch.concat(outputs_image_patch_tokens, dim=0)

    def validation_epoch_end(self, outputs):
        self.entity_text_embeds = None
        self.entity_image_embeds = None
        self.entity_text_seq_tokens = None
        self.entity_image_patch_tokens = None

        ranks = np.concatenate([_["rank"] for _ in outputs])
        hits20 = (ranks <= 20).mean()
        hits10 = (ranks <= 10).mean()
        hits5 = (ranks <= 5).mean()
        hits3 = (ranks <= 3).mean()
        hits1 = (ranks <= 1).mean()

        self.log("Val/hits20", hits20)
        self.log("Val/hits10", hits10)
        self.log("Val/hits5", hits5)
        self.log("Val/hits3", hits3)
        self.log("Val/hits1", hits1)
        self.log("Val/mr", ranks.mean())
        self.log("Val/mrr", (1.0 / ranks).mean())

    def test_step(self, batch, batch_idx, dataloader_idx=None):
        answer = batch.pop("answer")
        batch_size = len(answer)
        (
            mention_text_embeds,
            mention_image_embeds,
            mention_text_seq_tokens,
            mention_image_patch_tokens,
            *_,
        ) = self.encoder(**batch)

        scores = []
        chunk_size = self.args.data.eval_chunk_size
        for idx in range(math.ceil(self.args.data.num_entity / chunk_size)):
            start_pos = idx * chunk_size
            end_pos = (idx + 1) * chunk_size

            chunk_entity_text_embeds = self.entity_text_embeds[start_pos:end_pos].to(
                mention_text_embeds.device
            )
            chunk_entity_image_embeds = self.entity_image_embeds[start_pos:end_pos].to(
                mention_text_embeds.device
            )
            chunk_entity_text_seq_tokens = self.entity_text_seq_tokens[
                start_pos:end_pos
            ].to(mention_text_embeds.device)
            chunk_entity_image_patch_tokens = self.entity_image_patch_tokens[
                start_pos:end_pos
            ].to(mention_text_embeds.device)

            chunk_score, _ = self.matcher(
                chunk_entity_text_embeds,
                chunk_entity_text_seq_tokens,
                mention_text_embeds,
                mention_text_seq_tokens,
                chunk_entity_image_embeds,
                chunk_entity_image_patch_tokens,
                mention_image_embeds,
                mention_image_patch_tokens,
            )
            scores.append(chunk_score)

        scores = torch.concat(scores, dim=-1)
        rank = (
            torch.argsort(
                torch.argsort(scores, dim=-1, descending=True), dim=-1, descending=False
            )
            + 1
        )
        tgt_rank = rank[torch.arange(batch_size), answer].detach().cpu()

        result_dict = dict(
            rank=tgt_rank,
            all_rank=rank.detach().cpu().numpy(),
            scores=scores.detach().cpu().numpy(),
        )
        result_dict["_batch_data"] = {
            "batch_idx": batch_idx,
            "answer": answer.detach().cpu().numpy(),
        }
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                result_dict["_batch_data"][key] = value.detach().cpu().numpy()
            else:
                result_dict["_batch_data"][key] = value

        return result_dict

    def on_test_start(self):

        entity_dataloader = self.trainer.datamodule.entity_dataloader()
        outputs_text_embed = []
        outputs_image_embed = []
        outputs_text_seq_tokens = []
        outputs_image_patch_tokens = []

        with torch.no_grad():
            for batch in tqdm(
                entity_dataloader, desc="UpdateEmbed", total=len(entity_dataloader)
            ):
                batch = pl.utilities.move_data_to_device(batch, self.device)
                (
                    entity_text_embeds,
                    entity_image_embeds,
                    entity_text_seq_tokens,
                    entity_image_patch_tokens,
                    *_,
                ) = self.encoder(**batch)
                outputs_text_embed.append(entity_text_embeds.cpu())
                outputs_image_embed.append(entity_image_embeds.cpu())
                outputs_text_seq_tokens.append(entity_text_seq_tokens.cpu())
                outputs_image_patch_tokens.append(entity_image_patch_tokens.cpu())

        self.entity_text_embeds = torch.concat(outputs_text_embed, dim=0)
        self.entity_image_embeds = torch.concat(outputs_image_embed, dim=0)
        self.entity_text_seq_tokens = torch.concat(outputs_text_seq_tokens, dim=0)
        self.entity_image_patch_tokens = torch.concat(outputs_image_patch_tokens, dim=0)

    def test_epoch_end(self, outputs):
        self.entity_text_embeds = None
        self.entity_image_embeds = None
        self.entity_text_seq_tokens = None
        self.entity_image_patch_tokens = None

        ranks = np.concatenate([_["rank"] for _ in outputs])
        hits20 = (ranks <= 20).mean()
        hits10 = (ranks <= 10).mean()
        hits5 = (ranks <= 5).mean()
        hits3 = (ranks <= 3).mean()
        hits1 = (ranks <= 1).mean()

        self.log("Test/hits20", hits20)
        self.log("Test/hits10", hits10)
        self.log("Test/hits5", hits5)
        self.log("Test/hits3", hits3)
        self.log("Test/hits1", hits1)
        self.log("Test/mr", ranks.mean())
        self.log("Test/mrr", (1.0 / ranks).mean())

    def configure_optimizers(self):
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_params = [
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0001,
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(optimizer_grouped_params, lr=self.args.lr)
        return [optimizer]
