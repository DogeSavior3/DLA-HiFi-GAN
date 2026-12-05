def discriminator_loss(real_scores, fake_scores):
    loss = 0.0
    for real, fake in zip(real_scores, fake_scores, strict=True):
        loss = loss + (real - 1).square().mean() + fake.square().mean()
    return loss


def generator_adversarial_loss(fake_scores):
    loss = 0.0
    for fake in fake_scores:
        loss = loss + (fake - 1).square().mean()
    return loss
