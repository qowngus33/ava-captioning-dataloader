# AVA image captioning in PyTorch

[Open the notebook](ava_captioning_dataloader.ipynb) to explore how different people describe the same photograph. The notebook counts captions per image, plots sentence lengths, and samples one caption per image for a shuffled batch.

![A batch of AVA photographs with sampled captions](https://github.com/qowngus33/ava-captioning-dataloader/assets/83813866/354cee1c-142e-466e-9b24-d5929c8f2386)

## Reproduce the preview

1. Supply the AVA JPEGs and `AVA_caption/AVA_FULL_VALIDATION.json` separately. The notebook joins annotations to images by numeric image ID.
2. Open the notebook in Jupyter with PyTorch, torchvision, Pillow, NumPy, pandas, Matplotlib, and WordCloud installed.
3. Update the first JSON path and the later `fname` and `image_folder` variables to match your local files.
4. Run the cells in order. `AVACaptioningDataset` loads the images, and `plot_images(images)` displays ten samples in two rows.

The caption is selected at random, so repeated previews can show different descriptions for the same image.

## Check the image–caption pairs

Before loading the full dataset, verify that each numeric JPEG stem matches its entry in `images[].id` and has at least one matching `annotations[].image_id`. The notebook caches resized tensors in memory. A missing file leaves a `None` entry that can prevent PyTorch from assembling a batch.

After the cell that creates `train_loader`, inspect the first batch:

```python
images, labels = next(iter(train_loader))
assert images.shape[1:] == (3, 224, 224)
assert len(labels[0]) == len(images)
print(labels[0][0])
```

Each sample wraps its chosen caption in a one-element list. PyTorch groups those lists by position, so `labels[0][i]` belongs to `images[i]`.
