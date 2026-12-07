import torch
from torch.nn.functional import pad
from torch.nn.utils import clip_grad_norm_

from src.logger.utils import plot_mel_comparison
from src.loss.adversarial import discriminator_loss
from src.trainer.base_trainer import BaseTrainer


class HiFiGANTrainer(BaseTrainer):
    def __init__(
        self,
        *,
        mel_transform,
        segment_size,
        discriminator_steps=1,
        generator_steps=1,
        discriminator_clip_norm=None,
        generator_clip_norm=None,
        utmos=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mel_transform = mel_transform.to(self.device)
        self.segment_size = segment_size
        self.discriminators = (self.model.mpd, self.model.msd)
        self.discriminator_steps = discriminator_steps
        self.generator_steps = generator_steps
        self.discriminator_clip_norm = discriminator_clip_norm
        self.generator_clip_norm = generator_clip_norm
        self.utmos = utmos

    def process_batch(self, batch, metrics):
        batch = self.move_batch_to_device(batch)
        real, lengths = self._select_segments(batch["audio"], batch["audio_len"])
        mel = self.mel_transform(real)
        real = real.unsqueeze(1)
        with torch.set_grad_enabled(self.is_train and self.generator_steps > 0):
            fake = self.model(mel)

        if self.is_train:
            losses, fake = self._train_batch(real, fake, mel)
        else:
            losses = self._eval_batch(real, fake, mel)

        batch.update(
            losses,
            reconstructed=fake,
            targets=real,
            full_audio_len=batch["audio_len"],
            audio_len=lengths,
        )
        for name in self.config.writer.loss_names:
            metrics.update(name, batch[name].item())

        phase = "train" if self.is_train else "inference"
        for metric in self.metrics[phase]:
            result = metric(**batch)
            value, count = result if isinstance(result, tuple) else (result, 1)
            if count:
                metrics.update(metric.name, value, n=count)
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
        for discriminator in self.discriminators:
            discriminator.train(self.discriminator_steps > 0)

        detached_fake = fake.detach()
        for _ in range(self.discriminator_steps):
            loss_d = self._discriminator_step(real, detached_fake)

        if not self.generator_steps:
            losses = self._eval_batch(real, fake, mel)
            if self.discriminator_steps:
                losses["loss_d"] = loss_d
            return losses, fake

        with torch.no_grad():
            real_scores, real_features = self._discriminate(real)
        for step in range(self.generator_steps):
            if step:
                fake = self.model(mel)
            losses, fake_scores = self._generator_step(fake, mel, real_features)

        if not self.discriminator_steps:
            with torch.no_grad():
                loss_d = discriminator_loss(real_scores, fake_scores)
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return dict(losses, loss_d=loss_d), fake

    def _discriminator_step(self, real, fake):
        optimizer = self.optimizers["discriminator"]
        optimizer.zero_grad()
        real_scores, _ = self._discriminate(real)
        fake_scores, _ = self._discriminate(fake)
        loss_d = discriminator_loss(real_scores, fake_scores)
        loss_d.backward()
        if self.discriminator_clip_norm is not None:
            parameters = (p for d in self.discriminators for p in d.parameters())
            clip_grad_norm_(parameters, self.discriminator_clip_norm)
        optimizer.step()
        return loss_d.detach()

    def _generator_step(self, fake, mel, real_features):
        optimizer = self.optimizers["generator"]
        fake_scores, fake_features = self._discriminate(fake)
        losses = self.criterion(
            fake_scores,
            real_features,
            fake_features,
            mel,
            self.mel_transform(fake.squeeze(1)),
        )

        optimizer.zero_grad()
        parameters = tuple(self.model.generator.parameters())
        losses["loss"].backward(inputs=parameters)
        if self.generator_clip_norm is not None:
            clip_grad_norm_(parameters, self.generator_clip_norm)
        optimizer.step()
        return losses, fake_scores

    @torch.no_grad()
    def _eval_batch(self, real, fake, mel):
        real_scores, real_features = self._discriminate(real)
        fake_scores, fake_features = self._discriminate(fake)
        fake_mel = self.mel_transform(fake.squeeze(1))
        losses = self.criterion(
            fake_scores,
            real_features,
            fake_features,
            mel,
            fake_mel,
        )
        return dict(
            losses,
            loss_d=discriminator_loss(real_scores, fake_scores),
            real_mel=mel[0],
            fake_mel=fake_mel[0],
        )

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
        image = plot_mel_comparison(batch["real_mel"], batch["fake_mel"])
        self.writer.add_image(f"{utterance_id}_mel_comparison", image)
        if "PESQ" in self.evaluation_metrics.keys():
            self.writer.add_scalar("PESQ_count", self.evaluation_metrics.count("PESQ"))
        if self.utmos is not None:
            self._log_utmos(batch)

    @torch.inference_mode()
    def _log_utmos(self, batch):
        scores = []
        hop_length = self.mel_transform.mel.hop_length
        for audio, length in zip(
            batch["audio"][: self.utmos.num_samples],
            batch["full_audio_len"][: self.utmos.num_samples].tolist(),
            strict=True,
        ):
            waveform = pad(audio[:length], (0, (-length) % hop_length))
            mel = self.mel_transform(waveform.unsqueeze(0))
            generated = self.model(mel)[0, 0, :length]
            scores.append(self.utmos(generated))
        self.writer.add_scalar("UTMOS", sum(scores) / len(scores))
