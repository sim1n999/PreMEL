import math
import torch
import torch.nn as nn
from transformers import CLIPModel


class BackboneEncoder(nn.Module):
    def __init__(self, args):

        super(BackboneEncoder, self).__init__()
        self.args = args
        self.weights = args.weights

        self.clip = CLIPModel.from_pretrained("model/clip-vit-base-patch32")

        self.image_cls_fc = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.dv
        )
        self.image_tokens_fc = nn.Linear(
            self.args.model.input_image_hidden_dim, self.args.model.dv
        )

        self.visual_dropout = nn.Dropout(self.args.model.visual_dropout)
        self.textual_dropout = nn.Dropout(self.args.model.text_dropout)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        pixel_values=None,
        co_input_ids=None,
        co_attention_mask=None,
    ):

        clip_output = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
        )

        text_embeds = clip_output.text_embeds
        image_embeds = clip_output.image_embeds

        text_seq_tokens = clip_output.text_model_output[0]
        image_patch_tokens = clip_output.vision_model_output[0]

        text_embeds = self.textual_dropout(text_embeds)
        text_seq_tokens = self.textual_dropout(text_seq_tokens)
        image_embeds = self.visual_dropout(image_embeds)
        image_patch_tokens = self.visual_dropout(image_patch_tokens)

        co_text_embeds = text_embeds
        co_text_seq_tokens = text_seq_tokens

        if co_input_ids is not None and co_input_ids.size(-1) > 0:

            co_clip_output = self.clip(
                input_ids=co_input_ids,
                attention_mask=co_attention_mask,
                pixel_values=pixel_values,
            )
            co_text_embeds = co_clip_output.text_embeds
            co_text_seq_tokens = co_clip_output.text_model_output[0]

        weight = self.weights
        text_embeds = (1 - weight) * text_embeds + weight * co_text_embeds
        text_seq_tokens = (1 - weight) * text_seq_tokens + weight * co_text_seq_tokens

        image_embeds = self.image_cls_fc(image_embeds)

        image_patch_tokens = self.image_tokens_fc(image_patch_tokens)

        return (
            text_embeds,
            image_embeds,
            text_seq_tokens,
            image_patch_tokens,
            co_text_embeds,
            co_text_seq_tokens,
        )


class TextBasedGlobalLocalUnit(nn.Module):
    def __init__(self, args):
        super(TextBasedGlobalLocalUnit, self).__init__()
        self.args = args

        self.fc_query = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.fc_key = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.fc_value = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.fc_cls = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.layer_norm = nn.LayerNorm(self.args.model.TGLU_hidden_dim)

        self.dropout = nn.Dropout(self.args.model.TGLU_dropout)

    def forward(
        self, entity_text_cls, entity_text_tokens, mention_text_cls, mention_text_tokens
    ):

        entity_cls_fc = self.fc_cls(entity_text_cls)

        entity_cls_fc = self.dropout(entity_cls_fc)
        entity_cls_fc = entity_cls_fc.unsqueeze(dim=1)

        query = self.fc_query(entity_text_tokens)
        key = self.fc_key(mention_text_tokens)
        value = self.fc_value(mention_text_tokens)

        query = self.dropout(query)
        key = self.dropout(key)
        value = self.dropout(value)

        query = query.unsqueeze(dim=1)
        key = key.unsqueeze(dim=0)
        value = value.unsqueeze(dim=0)

        attention_scores = torch.matmul(query, key.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.args.model.TGLU_hidden_dim)
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        context = torch.matmul(attention_probs, value)
        context = torch.mean(context, dim=-2)

        context = self.dropout(context)
        context = self.layer_norm(context)

        g2l_matching_score = torch.sum(entity_cls_fc * context, dim=-1)
        g2l_matching_score = g2l_matching_score.transpose(0, 1)
        g2g_matching_score = torch.matmul(
            mention_text_cls, entity_text_cls.transpose(-1, -2)
        )

        matching_score = (g2l_matching_score + g2g_matching_score) / 2

        return matching_score


class DUAL(nn.Module):
    def __init__(self, args):
        super(DUAL, self).__init__()
        self.args = args

        self.cls_fc = nn.Linear(self.args.model.dv, self.args.model.IDLU_hidden_dim)

        self.tokens_fc = nn.Linear(self.args.model.dv, self.args.model.IDLU_hidden_dim)
        self.fc = nn.Linear(
            self.args.model.IDLU_hidden_dim, self.args.model.IDLU_hidden_dim
        )

        self.gate_fc = nn.Linear(self.args.model.IDLU_hidden_dim, 1)
        self.activation = nn.Tanh()

        self.add_layer_norm = nn.LayerNorm(self.args.model.IDLU_hidden_dim)
        self.layer_norm = nn.LayerNorm(self.args.model.IDLU_hidden_dim)
        self.dropout = nn.Dropout(self.args.model.IDLU_dropout)

    def forward(self, query_cls, key_cls, value_tokens):

        query_cls = self.cls_fc(query_cls)
        key_cls = self.cls_fc(key_cls)
        value_tokens = self.tokens_fc(value_tokens)

        value_pooled = torch.mean(value_tokens, dim=-2)
        value = value_pooled.unsqueeze(dim=0)
        query = query_cls.unsqueeze(dim=1)
        context = self.add_layer_norm(value + query)
        context = self.fc(context)
        context = self.dropout(context)

        gate_value = self.activation(self.gate_fc(context))

        gate_value = self.dropout(gate_value)
        aggregated_value = (context * gate_value) + key_cls.unsqueeze(dim=0)
        aggregated_value = self.layer_norm(aggregated_value)

        query_cls = self.layer_norm(query)
        score = torch.sum(aggregated_value * query_cls, dim=-1)

        return score


class VisionBasedDualUnit(nn.Module):
    def __init__(self, args):
        super(VisionBasedDualUnit, self).__init__()
        self.args = args

        self.dual_ent2men = DUAL(self.args)
        self.dual_men2ent = DUAL(self.args)

    def forward(
        self,
        entity_image_cls,
        entity_image_tokens,
        mention_image_cls,
        mention_image_tokens,
    ):

        entity_to_mention_score = self.dual_ent2men(
            entity_image_cls, mention_image_cls, mention_image_tokens
        )
        mention_to_entity_score = self.dual_men2ent(
            mention_image_cls, entity_image_cls, entity_image_tokens
        )

        dual_score = (
            entity_to_mention_score.transpose(0, 1) + mention_to_entity_score
        ) / 2

        return dual_score


class CrossModalFusionUnit(nn.Module):
    def __init__(self, args):
        super(CrossModalFusionUnit, self).__init__()
        self.args = args
        self.text_fc = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.CMFU_hidden_dim
        )
        self.image_fc = nn.Linear(self.args.model.dv, self.args.model.CMFU_hidden_dim)
        self.gate_fc = nn.Linear(self.args.model.CMFU_hidden_dim, 1)
        self.gate_act = nn.Tanh()
        self.gate_layer_norm = nn.LayerNorm(self.args.model.CMFU_hidden_dim)
        self.context_layer_norm = nn.LayerNorm(self.args.model.CMFU_hidden_dim)
        self.dropout = nn.Dropout(self.args.model.CMFU_dropout)

    def forward(
        self,
        entity_text_cls,
        entity_image_tokens,
        mention_text_cls,
        mention_image_tokens,
    ):
        entity_text_cls = self.text_fc(entity_text_cls)
        entity_text_cls_ori = entity_text_cls
        mention_text_cls = self.text_fc(mention_text_cls)
        mention_text_cls_ori = mention_text_cls

        entity_image_tokens = self.image_fc(entity_image_tokens)
        mention_image_tokens = self.image_fc(mention_image_tokens)

        entity_text_cls = entity_text_cls.unsqueeze(dim=1)
        entity_cross_modal_score = torch.matmul(
            entity_text_cls, entity_image_tokens.transpose(-1, -2)
        )
        entity_cross_modal_probs = nn.Softmax(dim=-1)(entity_cross_modal_score)
        entity_context = torch.matmul(
            entity_cross_modal_probs, entity_image_tokens
        ).squeeze()
        entity_gate_score = self.gate_act(self.gate_fc(entity_text_cls_ori))

        entity_context = self.gate_layer_norm(
            self.dropout((entity_text_cls_ori * entity_gate_score) + entity_context)
        )

        mention_text_cls = mention_text_cls.unsqueeze(dim=1)
        mention_cross_modal_score = torch.matmul(
            mention_text_cls, mention_image_tokens.transpose(-1, -2)
        )
        mention_cross_modal_probs = nn.Softmax(dim=-1)(mention_cross_modal_score)
        mention_context = torch.matmul(
            mention_cross_modal_probs, mention_image_tokens
        ).squeeze()
        mention_gate_score = self.gate_act(self.gate_fc(mention_text_cls_ori))

        mention_context = self.gate_layer_norm(
            self.dropout((mention_text_cls_ori * mention_gate_score) + mention_context)
        )

        score = torch.matmul(mention_context, entity_context.transpose(-1, -2))

        return score


class JointEntityInteractionUnit(nn.Module):
    def __init__(self, args):
        super(JointEntityInteractionUnit, self).__init__()
        self.args = args

        self.fc_query = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.fc_key = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.fc_value = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.fc_cls = nn.Linear(
            self.args.model.input_hidden_dim, self.args.model.TGLU_hidden_dim
        )
        self.layer_norm = nn.LayerNorm(self.args.model.TGLU_hidden_dim)
        self.dropout = nn.Dropout(self.args.model.JEIU_dropout)

    def forward(self, entity_text_cls, entity_text_tokens, co_text_cls, co_text_tokens):

        entity_cls_fc = self.fc_cls(entity_text_cls)
        entity_cls_fc = entity_cls_fc.unsqueeze(dim=1)

        query = self.fc_query(entity_text_tokens)
        key = self.fc_key(co_text_tokens)
        value = self.fc_value(co_text_tokens)

        query = query.unsqueeze(dim=1)
        key = key.unsqueeze(dim=0)
        value = value.unsqueeze(dim=0)

        attention_scores = torch.matmul(query, key.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.args.model.TGLU_hidden_dim)
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        context = torch.matmul(attention_probs, value)
        context = torch.mean(context, dim=-2)
        context = self.dropout(context)
        context = self.layer_norm(context)

        g2l_matching_score = torch.sum(entity_cls_fc * context, dim=-1)
        g2l_matching_score = g2l_matching_score.transpose(0, 1)
        g2g_matching_score = torch.matmul(
            co_text_cls, entity_text_cls.transpose(-1, -2)
        )

        matching_score = (g2l_matching_score + g2g_matching_score) / 2

        return matching_score


class JointEntityInteractionUnitv1(nn.Module):
    def __init__(self, args):
        super(JointEntityInteractionUnitv1, self).__init__()
        self.args = args
        hidden_dim = self.args.model.TGLU_hidden_dim

        self.fc_query = nn.Linear(self.args.model.input_hidden_dim, hidden_dim)
        self.fc_key = nn.Linear(self.args.model.input_hidden_dim, hidden_dim)
        self.fc_value = nn.Linear(self.args.model.input_hidden_dim, hidden_dim)
        self.fc_cls = nn.Linear(self.args.model.input_hidden_dim, hidden_dim)

        self.graph_fc = nn.Linear(self.args.model.input_hidden_dim, hidden_dim)
        self.graph_att = nn.Parameter(torch.randn(hidden_dim, 1))

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(self.args.model.JEIU_dropout)

    def forward(self, entity_text_cls, entity_text_tokens, co_text_cls, co_text_tokens):

        entity_cls_fc = self.fc_cls(entity_text_cls)
        entity_cls_fc = entity_cls_fc.unsqueeze(1)

        query = self.fc_query(entity_text_tokens)
        key = self.fc_key(co_text_tokens)
        value = self.fc_value(co_text_tokens)

        query = query.unsqueeze(1)
        key = key.unsqueeze(0)
        value = value.unsqueeze(0)

        attn_scores = torch.matmul(query, key.transpose(-1, -2))
        attn_scores = attn_scores / math.sqrt(query.size(-1))
        attn_probs = torch.softmax(attn_scores, dim=-1)

        context = torch.matmul(attn_probs, value)
        context = torch.mean(context, dim=-2)

        co_nodes = torch.mean(co_text_tokens, dim=1)
        h = self.graph_fc(co_nodes)

        attn_scores_graph = torch.matmul(h, h.transpose(0, 1))
        attn_scores_graph = attn_scores_graph / math.sqrt(h.size(-1))
        attn_probs_graph = torch.softmax(attn_scores_graph, dim=-1)

        h_graph = torch.matmul(attn_probs_graph, h)

        context = context + h_graph.unsqueeze(0)

        context = self.dropout(context)
        context = self.layer_norm(context)

        g2l_matching_score = torch.sum(entity_cls_fc * context, dim=-1)
        g2l_matching_score = g2l_matching_score.transpose(0, 1)

        g2g_matching_score = torch.matmul(
            co_text_cls, entity_text_cls.transpose(-1, -2)
        )

        matching_score = (g2l_matching_score + g2g_matching_score) / 2
        return matching_score


class BackboneMatcher(nn.Module):
    def __init__(self, args):
        super(BackboneMatcher, self).__init__()
        self.args = args
        self.dynamic_loss = self.args.dynamic_loss
        self.tglu = TextBasedGlobalLocalUnit(self.args)
        self.vdlu = VisionBasedDualUnit(self.args)
        self.cmfu = CrossModalFusionUnit(self.args)

        self.jeiu = JointEntityInteractionUnitv1(self.args)

        self.text_cls_layernorm = nn.LayerNorm(self.args.model.dt)
        self.text_tokens_layernorm = nn.LayerNorm(self.args.model.dt)
        self.image_cls_layernorm = nn.LayerNorm(self.args.model.dv)
        self.image_tokens_layernorm = nn.LayerNorm(self.args.model.dv)

        self.para_weights_3 = nn.Parameter(torch.zeros(3))
        self.para_weights_4 = nn.Parameter(torch.zeros(4))

    def forward(
        self,
        entity_text_cls,
        entity_text_tokens,
        mention_text_cls,
        mention_text_tokens,
        entity_image_cls,
        entity_image_tokens,
        mention_image_cls,
        mention_image_tokens,
        co_text_cls=None,
        co_text_tokens=None,
        use_tglu=True,
        use_vdlu=True,
        use_cmfu=True,
        use_jeiu=True,
        use_overall=True,
    ):
        entity_text_cls = self.text_cls_layernorm(entity_text_cls)
        mention_text_cls = self.text_cls_layernorm(mention_text_cls)

        entity_text_tokens = self.text_tokens_layernorm(entity_text_tokens)
        mention_text_tokens = self.text_tokens_layernorm(mention_text_tokens)

        entity_image_cls = self.image_cls_layernorm(entity_image_cls)
        mention_image_cls = self.image_cls_layernorm(mention_image_cls)

        entity_image_tokens = self.image_tokens_layernorm(entity_image_tokens)
        mention_image_tokens = self.image_tokens_layernorm(mention_image_tokens)

        co_text_matching_score = 0
        if co_text_cls is not None and co_text_tokens is not None and use_jeiu:
            co_text_cls = self.text_cls_layernorm(co_text_cls)
            co_text_tokens = self.text_tokens_layernorm(co_text_tokens)
            co_text_matching_score = self.jeiu(
                entity_text_cls, entity_text_tokens, co_text_cls, co_text_tokens
            )

        batch_size = mention_text_cls.size(0)
        num_entity = entity_text_cls.size(0)
        device = mention_text_cls.device

        if use_tglu:
            text_matching_score = self.tglu(
                entity_text_cls,
                entity_text_tokens,
                mention_text_cls,
                mention_text_tokens,
            )
        else:

            text_matching_score = torch.zeros(batch_size, num_entity, device=device)

        if use_vdlu:
            image_matching_score = self.vdlu(
                entity_image_cls,
                entity_image_tokens,
                mention_image_cls,
                mention_image_tokens,
            )
        else:

            image_matching_score = torch.zeros(batch_size, num_entity, device=device)

        if use_cmfu:
            image_text_matching_score = self.cmfu(
                entity_text_cls,
                entity_image_tokens,
                mention_text_cls,
                mention_image_tokens,
            )
        else:

            image_text_matching_score = torch.zeros(
                batch_size, num_entity, device=device
            )

        available_scores = []
        if use_tglu:
            available_scores.append(text_matching_score)
        if use_vdlu:
            available_scores.append(image_matching_score)
        if use_cmfu:
            available_scores.append(image_text_matching_score)

        if available_scores:
            if not self.dynamic_loss:

                score = sum(available_scores) / len(available_scores)
            else:

                score = self._compute_dynamic_score(
                    text_matching_score,
                    image_matching_score,
                    image_text_matching_score,
                    co_text_matching_score,
                    use_tglu,
                    use_vdlu,
                    use_cmfu,
                )
        else:

            score = torch.randn(batch_size, num_entity, device=device) * 0.01

        return score, (
            text_matching_score,
            image_matching_score,
            image_text_matching_score,
            co_text_matching_score,
        )

    def _compute_dynamic_score(
        self,
        text_score,
        image_score,
        image_text_score,
        co_text_score,
        use_tglu,
        use_vdlu,
        use_cmfu,
    ):

        available_scores = []
        weight_indices = []

        if use_tglu:
            available_scores.append(text_score)
            weight_indices.append(0)
        if use_vdlu:
            available_scores.append(image_score)
            weight_indices.append(1)
        if use_cmfu:
            available_scores.append(image_text_score)
            weight_indices.append(2)

        if not available_scores:

            return torch.zeros_like(text_score)

        if isinstance(co_text_score, torch.Tensor):
            available_scores.append(co_text_score)
            weight_indices.append(3)

            para_weights = nn.functional.softmax(self.para_weights_4, dim=0)

            score = sum(available_scores) / len(available_scores)
        else:

            if len(available_scores) > 0:
                para_weights = nn.functional.softmax(self.para_weights_3, dim=0)

                selected_weights = para_weights[weight_indices]
                selected_weights = selected_weights / selected_weights.sum()

                scores_tensor = torch.stack(available_scores, dim=0)
                score = torch.sum(
                    selected_weights.view(-1, 1, 1) * scores_tensor, dim=0
                )
            else:
                score = torch.zeros_like(text_score)

        return score
