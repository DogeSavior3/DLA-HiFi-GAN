from torch.nn import functional as F


def feature_matching_loss(real_features, fake_features):
    loss = 0.0
    for real_maps, fake_maps in zip(real_features, fake_features, strict=True):
        for real, fake in zip(real_maps[:-1], fake_maps[:-1], strict=True):
            loss = loss + F.l1_loss(fake, real.detach())
    return loss
