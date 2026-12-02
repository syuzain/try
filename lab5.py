

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import time
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models

st.set_page_config(
    page_title="Lab 5 | CPU Image Classifier (ResNet-18)",
    page_icon="🖼️",
    layout="wide",
)

DEVICE = torch.device("cpu")          
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))  
TOP_K = 5                             


@st.cache_resource(show_spinner="Loading ResNet-18 weights (first run only)...")
def load_model():
    """Load pretrained ResNet-18 on CPU in evaluation mode.

    Returns the model, the preprocessing transforms recommended for these
    weights, and the 1,000 ImageNet class names. Cached so it loads once.
    """
    weights = models.ResNet18_Weights.DEFAULT           
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()                                       
    preprocess = weights.transforms()                  
                                                       
    categories = weights.meta["categories"]            
    return model, preprocess, categories


def read_image(uploaded_file) -> Image.Image:
    """Open an uploaded file as an RGB PIL image (3 channels)."""
    return Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")


def classify(image: Image.Image, model, preprocess, categories, top_k: int = TOP_K):
    """Run one image through the model and return the top-k predictions.

    Returns (results DataFrame, input tensor, inference time in ms).
    """
    input_tensor = preprocess(image)                   
    input_batch = input_tensor.unsqueeze(0).to(DEVICE) 

    start = time.perf_counter()
    with torch.no_grad():                              
        logits = model(input_batch)                    
    elapsed_ms = (time.perf_counter() - start) * 1000

    probabilities = F.softmax(logits[0], dim=0)        
    top_prob, top_idx = torch.topk(probabilities, top_k)

    results = pd.DataFrame(
        {
            "Rank": range(1, top_k + 1),
            "Class": [categories[i] for i in top_idx.tolist()],
            "Probability": [round(p, 4) for p in top_prob.tolist()],
        }
    )
    return results, input_tensor, elapsed_ms


def tensor_to_display(tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalisation so the 224x224 model input can be shown."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def show_results(name: str, image: Image.Image, results: pd.DataFrame,
                 input_tensor: torch.Tensor, elapsed_ms: float):
    """Show the image, top-5 table, bar chart and the processing path."""
    top = results.iloc[0]
    col_img, col_res = st.columns([1, 1.3])

    with col_img:
        st.image(image, caption=f"{name}  ({image.width}x{image.height} px)",
                 width="stretch")

    with col_res:
        st.metric("Top-1 prediction", top["Class"], f"{top['Probability']:.2%}")
        st.caption(f"CPU inference time: {elapsed_ms:.1f} ms")

        st.markdown("**Top-5 predictions**")
        st.dataframe(
            results,
            hide_index=True,
            width="stretch",
            column_config={
                "Probability": st.column_config.ProgressColumn(
                    "Probability", min_value=0.0, max_value=1.0, format="%.4f"
                )
            },
        )
        st.markdown("**Prediction probabilities (bar chart)**")
        st.bar_chart(results.set_index("Class")["Probability"],
                     horizontal=True)

    with st.expander("Show the process path for this image"):
        pixels = np.asarray(image)
        st.markdown(
            f"""
1. **Input image (pixels)** - array of shape `{pixels.shape}` (H, W, C),
   `uint8` values from `{pixels.min()}` to `{pixels.max()}`.
2. **Preprocessing** - resize short side to 256, centre-crop 224x224,
   scale to [0, 1], normalise with ImageNet mean/std.
3. **Tensor** - shape `{tuple(input_tensor.shape)}` (C, H, W); after
   adding the batch dimension `[1, 3, 224, 224]`.
4. **ResNet-18 (CNN)** - convolution + residual blocks extract edges ->
   textures -> parts -> objects, then a fully connected layer gives 1,000 scores (logits).
5. **Softmax** - turns the 1,000 scores into probabilities that sum to 1.
6. **Top-5** - the five most probable ImageNet classes are reported.
"""
        )
        c1, c2 = st.columns(2)
        with c1:
            st.image(tensor_to_display(input_tensor),
                     caption="What the model receives (224x224 after crop)",
                     width="stretch")
        with c2:
            st.markdown("Top-left 5x5 pixel values of the **red** channel (0-255):")
            st.dataframe(pd.DataFrame(pixels[:5, :5, 0]), width="stretch")
            st.markdown("Mean intensity per channel:")
            st.dataframe(
                pd.DataFrame(
                    {"Channel": ["R", "G", "B"],
                     "Mean (0-255)": pixels.reshape(-1, 3).mean(axis=0).round(1)}
                ),
                hide_index=True, width="stretch",
            )


def main():
    st.title("CPU Image Classification with ResNet-18")
    st.write(
        "Upload one or more images. A **ResNet-18** convolutional neural network, "
        "pretrained on **ImageNet (1,000 classes)**, predicts what each image shows. "
        "Everything runs on **CPU** with **PyTorch** and **Streamlit**."
    )

    with st.sidebar:
        st.header("About this app")
        st.markdown(
            f"""
- **Model:** ResNet-18 (ImageNet-1K weights)
- **Device:** `{DEVICE.type.upper()}` only
- **PyTorch:** `{torch.__version__}`
- **Output:** top-{TOP_K} classes + probabilities
"""
        )
        st.caption(
            "ImageNet has 1,000 everyday classes (animals, vehicles, objects). "
            "Objects outside these classes are mapped to the closest one it knows."
        )

    model, preprocess, categories = load_model()

    uploaded_files = st.file_uploader(
        "Upload image(s) - JPG or PNG",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,     
    )

    if not uploaded_files:
        st.info("👆 Upload at least one image to start.")
        return

    summary_rows = []
    tabs = st.tabs([f.name for f in uploaded_files])
    for tab, file in zip(tabs, uploaded_files):
        with tab:
            try:
                image = read_image(file)
            except (UnidentifiedImageError, OSError) as exc:
                st.error(f"Could not read {file.name}: {exc}")
                continue

            with st.spinner(f"Classifying {file.name}..."):
                results, input_tensor, elapsed_ms = classify(
                    image, model, preprocess, categories
                )
            show_results(file.name, image, results, input_tensor, elapsed_ms)

            summary_rows.append(
                {
                    "Image": file.name,
                    "Top-1 class": results.iloc[0]["Class"],
                    "Top-1 probability": results.iloc[0]["Probability"],
                    "Top-2 class": results.iloc[1]["Class"],
                    "Top-2 probability": results.iloc[1]["Probability"],
                    "Inference (ms)": round(elapsed_ms, 1),
                }
            )

    if summary_rows:
        st.divider()
        st.subheader("Summary of all tested images")
        summary = pd.DataFrame(summary_rows)
        st.dataframe(summary, hide_index=True, width="stretch")
        st.download_button(
            "Download results as CSV",
            summary.to_csv(index=False).encode("utf-8"),
            file_name="lab5_results.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
    