from torch import nn

from src.loss.adversarial import generator_adversarial_loss
from src.loss.feature_matching import feature_matching_loss
from src.loss.mel import mel_loss


class HiFiGANLoss(nn.Module):
    def __init__(self, feature_matching_weight, mel_weight):
        super().__init__()
        self.feature_matching_weight = feature_matching_weight
        self.mel_weight = mel_weight

    def forward(self, fake_scores, real_features, fake_features, real_mel, fake_mel):
        adv = generator_adversarial_loss(fake_scores)
        fm = feature_matching_loss(real_features, fake_features)
        mel = mel_loss(real_mel, fake_mel)

        return {
            "loss": adv + self.feature_matching_weight * fm + self.mel_weight * mel,
            "loss_adv": adv,
            "loss_fm": fm,
            "loss_mel": mel,
        }
