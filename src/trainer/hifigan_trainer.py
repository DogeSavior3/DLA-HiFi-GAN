import torch
from torch.nn.functional import pad

from src.loss.adversarial import discriminator_loss
from src.trainer.base_trainer import BaseTrainer


class HiFiGANTrainer(BaseTrainer):
    def __init__(self, *, mel_transform, segment_size, **kwargs):
        super().__init__(**kwargs)
        self.mel_transform = mel_transform.to(self.device)
        self.segment_size = segment_size
        self.discriminators = (self.model.mpd, self.model.msd)

    def process_batch(self, batch, metrics):
        batch = self.move_batch_to_device(batch)
        real, lengths = self._select_segments(batch["audio"], batch["audio_len"])
        mel = self.mel_transform(real)
        real = real.unsqueeze(1)
        fake = self.model(mel)

        if self.is_train:
            losses = self._train_batch(real, fake, mel)
        else:
            losses = self._eval_batch(real, fake, mel)

        batch.update(losses, reconstructed=fake, targets=real, audio_len=lengths)
        for name in self.config.writer.loss_names:
            metrics.update(name, batch[name].item())

        phase = "train" if self.is_train else "inference"
        for metric in self.metrics[phase]:
            metrics.update(metric.name, metric(**batch))
        return batch

    def _select_segments(self, audio, audio_len):
        if self.segment_size is None:
            hop_length = self.mel_transform.mel.hop_length
            return pad(audio, (0, (-audio.shape[-1]) % hop_length)), audio_len.tolist()

        segments = []
        lengths = []
        for waveform, length in zip(audio, audio_len.tolist(), strict=True):
            extra = max(0, length - self.segment_size)
            start = torch.randint(extra + 1, ()).item() if self.is_train else extra // 2

            segment = waveform[start : min(start + self.segment_size, length)]
            lengths.append(segment.numel())
            segments.append(pad(segment, (0, self.segment_size - segment.numel())))

        return torch.stack(segments), lengths

    def _discriminate(self, audio):
        scores = []
        features = []
        for discriminator in self.discriminators:
            branch_scores, branch_features = discriminator(audio)
            scores.extend(branch_scores)
            features.extend(branch_features)
        return scores, features

    def _train_batch(self, real, fake, mel):
        discriminator_optimizer = self.optimizers["discriminator"]
        generator_optimizer = self.optimizers["generator"]

        discriminator_optimizer.zero_grad()
        real_scores, _ = self._discriminate(real)
        fake_scores, _ = self._discriminate(fake.detach())
        loss_d = discriminator_loss(real_scores, fake_scores)
        loss_d.backward()
        discriminator_optimizer.step()

        with torch.no_grad():
            _, real_features = self._discriminate(real)
        fake_scores, fake_features = self._discriminate(fake)
        losses = self.criterion(
            fake_scores,
            real_features,
            fake_features,
            mel,
            self.mel_transform(fake.squeeze(1)),
        )

        generator_optimizer.zero_grad()
        losses["loss"].backward(inputs=tuple(self.model.generator.parameters()))
        generator_optimizer.step()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return dict(losses, loss_d=loss_d)

    @torch.no_grad()
    def _eval_batch(self, real, fake, mel):
        real_scores, real_features = self._discriminate(real)
        fake_scores, fake_features = self._discriminate(fake)
        losses = self.criterion(
            fake_scores,
            real_features,
            fake_features,
            mel,
            self.mel_transform(fake.squeeze(1)),
        )
        return dict(losses, loss_d=discriminator_loss(real_scores, fake_scores))

    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode == "train":
            return

        utterance_id = batch["id"][0]
        length = batch["audio_len"][0]
        sample_rate = self.mel_transform.mel.sample_rate

        self.writer.add_audio(
            f"{utterance_id}_original",
            batch["targets"][0, 0, :length],
            sample_rate=sample_rate,
        )
        self.writer.add_audio(
            f"{utterance_id}_generated",
            batch["reconstructed"][0, 0, :length],
            sample_rate=sample_rate,
        )
