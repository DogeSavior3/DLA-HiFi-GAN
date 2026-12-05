from torch import nn

from src.model.discriminator_blocks import PeriodDiscriminator, ScaleDiscriminator


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods, **block_params):
        super().__init__()
        self.discriminators = nn.ModuleList()
        for period in periods:
            self.discriminators.append(PeriodDiscriminator(period, **block_params))

    def forward(self, audio):
        scores = []
        features = []

        for discriminator in self.discriminators:
            period_scores, period_features = discriminator(audio)
            scores.append(period_scores)
            features.append(period_features)

        return scores, features


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, in_channels, layers, score_kernel_size, pool, norms):
        super().__init__()
        self.pool = nn.AvgPool1d(**pool)
        self.discriminators = nn.ModuleList()

        for norm in norms:
            discriminator = ScaleDiscriminator(in_channels, layers, score_kernel_size, norm=norm)
            self.discriminators.append(discriminator)

    def forward(self, audio):
        scores = []
        features = []

        for index, discriminator in enumerate(self.discriminators):
            if index > 0:
                audio = self.pool(audio)
            index_scores, index_features = discriminator(audio)
            scores.append(index_scores)
            features.append(index_features)

        return scores, features
