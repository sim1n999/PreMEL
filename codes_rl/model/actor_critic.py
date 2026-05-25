import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedPrivateProjector(nn.Module):

    def __init__(self, input_dim, output_dim=None):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim
        self.W_shared = nn.Linear(input_dim, output_dim)
        self.W_private = nn.Linear(input_dim, output_dim)
        nn.init.xavier_uniform_(self.W_shared.weight)
        nn.init.xavier_uniform_(self.W_private.weight)

    def forward(self, h):
        h_s = self.W_shared(h)
        h_p = self.W_private(h)
        return h_s, h_p

    def orthogonality_loss(self):
        return (
            torch.norm(self.W_shared.weight.t() @ self.W_private.weight, p="fro") ** 2
        )


class ActorNetwork(nn.Module):

    def __init__(self, text_dim=512, image_dim=96, signal_dim=6, hidden_dim=256):
        super().__init__()

        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.image_encoder = nn.Sequential(
            nn.Linear(image_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.signal_encoder = nn.Sequential(
            nn.Linear(signal_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(128 + 64 + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 3),
        )

        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, h_text, h_image, mu_s, sigma_s, tau=1.0, sample=True):

        text_feat = self.text_encoder(h_text)
        image_feat = self.image_encoder(h_image)
        signal_feat = self.signal_encoder(torch.cat([mu_s, sigma_s], dim=-1))

        state = torch.cat([text_feat, image_feat, signal_feat], dim=-1)
        logits = self.fusion(state)

        if self.training and sample:
            weights = F.gumbel_softmax(logits, tau=tau, hard=False, dim=-1)
        else:

            weights = F.softmax(logits, dim=-1)

        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(weights.argmax(dim=-1))
        entropy = dist.entropy()

        soft_weights = F.softmax(logits, dim=-1)

        return weights, log_prob, entropy, soft_weights


class SignalAttentionFusion(nn.Module):

    def __init__(self, hidden_dim=32):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, mu_s, sigma_s):
        stats = torch.stack([mu_s, sigma_s], dim=-1)
        logits = self.scorer(stats).squeeze(-1)
        weights = F.softmax(logits, dim=-1)
        return weights, logits


class CriticNetwork(nn.Module):

    def __init__(self, state_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        return self.net(state).squeeze(-1)


def compute_signal_stats(scores_t, scores_v, scores_c):
    mu_t = scores_t.mean(dim=-1)
    mu_v = scores_v.mean(dim=-1)
    mu_c = scores_c.mean(dim=-1)
    sigma_t = scores_t.std(dim=-1, unbiased=False)
    sigma_v = scores_v.std(dim=-1, unbiased=False)
    sigma_c = scores_c.std(dim=-1, unbiased=False)

    mu_s = torch.stack([mu_t, mu_v, mu_c], dim=-1)
    sigma_s = torch.stack([sigma_t, sigma_v, sigma_c], dim=-1)
    return mu_s, sigma_s


class ModalityDropoutAugmentation(nn.Module):

    def __init__(self, p_max=0.3, total_epochs=30):
        super().__init__()
        self.p_max = p_max
        self.total_epochs = total_epochs

    def get_drop_prob(self, epoch):
        return self.p_max * (1 + math.cos(math.pi * epoch / self.total_epochs)) / 2

    def augment(self, mention_pixel_values, entity_pixel_values, epoch):
        bs = mention_pixel_values.size(0)
        p = self.get_drop_prob(epoch)

        if p <= 0 or not self.training:
            return mention_pixel_values, torch.zeros(
                bs, dtype=torch.bool, device=mention_pixel_values.device
            )

        perm = torch.randperm(bs, device=mention_pixel_values.device)

        for i in range(bs):
            if perm[i] == i:
                perm[i] = (i + 1) % bs

        drop_mask = torch.rand(bs, device=mention_pixel_values.device) < p
        augmented = mention_pixel_values.clone()
        if drop_mask.any():
            replacement = entity_pixel_values[perm]
            augmented[drop_mask] = replacement[drop_mask]

        return augmented, drop_mask


class PReMELPolicy(nn.Module):

    def __init__(self, text_dim=512, image_dim=96, hidden_dim=128):
        super().__init__()

        self.text_shared_proj = SharedPrivateProjector(text_dim)
        self.text_private_proj = SharedPrivateProjector(text_dim)
        self.image_shared_proj = SharedPrivateProjector(image_dim)
        self.image_private_proj = SharedPrivateProjector(image_dim)

        state_dim = text_dim + image_dim + 6

        self.actor = ActorNetwork(
            text_dim=text_dim,
            image_dim=image_dim,
            hidden_dim=hidden_dim,
        )
        self.attention_fusion = SignalAttentionFusion(hidden_dim=32)
        self.critic = CriticNetwork(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
        )

    def orthogonality_loss(self):
        loss = 0.0
        loss += self.text_shared_proj.orthogonality_loss()
        loss += self.text_private_proj.orthogonality_loss()
        loss += self.image_shared_proj.orthogonality_loss()
        loss += self.image_private_proj.orthogonality_loss()
        return loss

    def decompose(self, h_text, h_image, use_shared_private=True):
        if not use_shared_private:
            return h_text, torch.zeros_like(h_text), h_image, torch.zeros_like(h_image)
        h_t_s, _ = self.text_shared_proj(h_text)
        _, h_t_p = self.text_private_proj(h_text)
        h_v_s, _ = self.image_shared_proj(h_image)
        _, h_v_p = self.image_private_proj(h_image)
        return h_t_s, h_t_p, h_v_s, h_v_p

    def compute_state(self, h_m_s, h_v_s, mu_s, sigma_s):
        return torch.cat([h_m_s, h_v_s, mu_s, sigma_s], dim=-1)

    def forward(
        self,
        h_text,
        h_image,
        scores_t,
        scores_v,
        scores_c,
        tau=1.0,
        use_signal_stats=True,
        use_shared_private=True,
        fusion_variant="premel",
        sample=True,
        signal_mask=None,
        fixed_weights=None,
        **kwargs,
    ):
        if signal_mask is not None:
            if not torch.is_tensor(signal_mask):
                signal_mask = list(signal_mask)
            mask = torch.as_tensor(
                signal_mask, device=scores_t.device, dtype=scores_t.dtype
            )
            if mask.numel() != 3:
                raise ValueError(f"signal_mask must have 3 values, got {mask.numel()}")
            scores_t = scores_t * mask[0]
            scores_v = scores_v * mask[1]
            scores_c = scores_c * mask[2]
        else:
            mask = None

        h_t_s, h_t_p, h_v_s, h_v_p = self.decompose(
            h_text, h_image, use_shared_private=use_shared_private
        )

        mu_s, sigma_s = compute_signal_stats(scores_t, scores_v, scores_c)
        if not use_signal_stats:
            mu_s = torch.zeros_like(mu_s)
            sigma_s = torch.zeros_like(sigma_s)

        if fixed_weights is not None:
            if not torch.is_tensor(fixed_weights):
                fixed_weights = list(fixed_weights)
            fixed = torch.as_tensor(
                fixed_weights, device=scores_t.device, dtype=scores_t.dtype
            )
            if fixed.numel() != 3:
                raise ValueError(
                    f"fixed_weights must have 3 values, got {fixed.numel()}"
                )
            fixed = fixed.clamp_min(0)
            if mask is not None:
                fixed = fixed * mask
            denom = fixed.sum().clamp_min(1e-8)
            fixed = fixed / denom
            weights = fixed.view(1, 3).expand(scores_t.size(0), -1)
            log_prob = torch.zeros(
                scores_t.size(0), device=scores_t.device, dtype=scores_t.dtype
            )
            entropy = torch.zeros(
                scores_t.size(0), device=scores_t.device, dtype=scores_t.dtype
            )
            soft_weights = weights
        elif fusion_variant == "attention":
            weights, logits = self.attention_fusion(mu_s, sigma_s)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = dist.log_prob(weights.argmax(dim=-1))
            entropy = dist.entropy()
            soft_weights = weights
        else:

            weights, log_prob, entropy, soft_weights = self.actor(
                h_t_s, h_v_s, mu_s, sigma_s, tau=tau, sample=sample
            )

        if mask is not None and fixed_weights is None:
            weights = weights * mask.view(1, 3)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            soft_weights = soft_weights * mask.view(1, 3)
            soft_weights = soft_weights / soft_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

        fused_scores = (
            weights[:, 0:1] * scores_t
            + weights[:, 1:2] * scores_v
            + weights[:, 2:3] * scores_c
        )

        state = self.compute_state(h_t_s, h_v_s, mu_s, sigma_s)
        actor_output = {
            "weights": weights,
            "soft_weights": soft_weights,
            "log_prob": log_prob,
            "entropy": entropy,
            "state": state,
            "mu_s": mu_s,
            "sigma_s": sigma_s,
            "h_t_s": h_t_s,
            "h_t_p": h_t_p,
            "h_v_s": h_v_s,
            "h_v_p": h_v_p,
        }
        return fused_scores, actor_output

    def get_value(self, state):
        return self.critic(state)
