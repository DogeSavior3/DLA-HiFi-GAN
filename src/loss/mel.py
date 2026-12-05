from torch.nn import functional as F


def mel_loss(real_mel, fake_mel):
    return F.l1_loss(fake_mel, real_mel)
