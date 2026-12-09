"""Name what is in the four example photos. Run prepare_photo_demo.py once first."""
import torch
from photo_model import HERE, load_model, prepare_image


def main():
    model, metadata = load_model()
    names = [photo["path"] for photo in metadata["photos"]]
    batch = torch.stack([prepare_image(HERE / name, metadata) for name in names])
    with torch.inference_mode():
        scores = model(batch)
    print("Input:", tuple(batch.shape), "Output:", tuple(scores.shape))
    for name, row in zip(names, scores):
        top = row.topk(3)
        print(f"\n{name}")
        for score, index in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {metadata['labels'][index]:20} {score:.3f}")


if __name__ == "__main__":
    main()
