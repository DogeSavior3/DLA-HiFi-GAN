def save_mel_plot(mel_path, output_path, *, sample_rate=22050, hop_length=256):
    import matplotlib.pyplot as plt
    import torch

    mel = torch.load(mel_path, map_location="cpu", weights_only=True).numpy()
    duration = mel.shape[-1] * hop_length / sample_rate
    figure, axis = plt.subplots(figsize=(11, 3), layout="constrained")
    image = axis.imshow(
        mel,
        aspect="auto",
        origin="lower",
        extent=(0, duration, 0, mel.shape[0]),
    )
    axis.set(xlabel="Time (s)", ylabel="Mel bin", title="Mel of our prompt")
    figure.colorbar(image, ax=axis, label="Log magnitude")
    figure.savefig(output_path, dpi=130)
    plt.close(figure)
