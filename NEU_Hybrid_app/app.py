import hashlib
import html

import streamlit as st
from PIL import Image
from predictor import HybridPredictor

st.set_page_config(
    page_title="NEU Surface Defect Detection",
    page_icon="🔬",
    layout="wide",
)

# The six classes of the NEU surface defect dataset (hot-rolled steel strip)
DEFECTS = {
    "crazing": ("Cr", "Crazing", "A network of fine, shallow cracks spread across the surface."),
    "inclusion": ("In", "Inclusion", "Foreign, non-metallic material embedded in the steel surface."),
    "patches": ("Pa", "Patches", "Irregular areas that differ in tone or texture from their surroundings."),
    "pittedsurface": ("PS", "Pitted Surface", "Small cavities or pits scattered over the surface."),
    "rolledinscale": ("RS", "Rolled-in Scale", "Oxide scale pressed into the surface during rolling."),
    "scratches": ("Sc", "Scratches", "Linear marks caused by mechanical contact or friction."),
}


def find_defect(prediction):
    """Match the model output (full name or short code) to a known class."""
    key = "".join(c for c in str(prediction).lower() if c.isalnum())
    for name, info in DEFECTS.items():
        if key in (name, info[0].lower()):
            return name
    return None


st.markdown(
    """
<style>
.block-container { max-width: 1100px; padding-top: 3.5rem; }
.hero {
    padding: 28px 32px; border-radius: 16px; margin-bottom: 24px;
    border: 1px solid #2a3441;
    background: linear-gradient(135deg, #1b2431 0%, #111720 60%, #2a1c12 100%);
}
.hero h1 { margin: 0; padding: 0; font-size: 2rem; color: #f3f4f6; }
.hero p { margin: 8px 0 0; color: #9ca3af; }
.tag {
    display: inline-block; margin-bottom: 10px; font-size: .75rem;
    letter-spacing: .15em; font-weight: 700; color: #f59e0b;
}
.result {
    padding: 22px 24px; border-radius: 14px; background: #161d27;
    border: 1px solid #2a3441; border-left: 5px solid #f59e0b;
}
.result small { color: #9ca3af; letter-spacing: .12em; }
.result h2 { margin: 4px 0 8px; padding: 0; color: #fbbf24; }
.result p { margin: 0; color: #d1d5db; }
.grid {
    display: grid; gap: 12px;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
}
.card {
    padding: 14px 16px; border-radius: 12px;
    background: #161d27; border: 1px solid #2a3441;
}
.card b { display: block; color: #f59e0b; font-size: 1.3rem; }
.card span { color: #e5e7eb; font-size: .9rem; }
.card.active { border-color: #f59e0b; background: #2a2114; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <span class="tag">AUTOMATED VISUAL INSPECTION</span>
  <h1>NEU Surface Defect Detection</h1>
  <p>Upload a metal surface image to identify its defect type.</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    return HybridPredictor()


predictor = load_predictor()

left, right = st.columns(2, gap="large")
detected = None

with left:
    st.subheader("1. Input image")
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    image = None
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            image.load()
        except OSError:
            image = None
            st.error("This file could not be read as an image.")

    if image is not None:
        st.image(image, width="stretch")
        st.caption(
            f"{uploaded_file.name} · {image.width}×{image.height} px · mode {image.mode}"
        )

with right:
    st.subheader("2. Analysis")

    if image is None:
        st.info("Upload an image to start the inspection.")
    else:
        # Keeps each result tied to the image it was computed from
        file_key = hashlib.md5(uploaded_file.getvalue()).hexdigest()

        if st.button("🔍 Analyze Image", type="primary", width="stretch"):
            with st.spinner("Analyzing image..."):
                st.session_state["result"] = (file_key, predictor.predict(image))

        saved = st.session_state.get("result")
        if saved and saved[0] == file_key:
            prediction = saved[1]
            detected = find_defect(prediction)
            if detected:
                _, title, description = DEFECTS[detected]
            else:
                title, description = str(prediction), ""

            st.markdown(
                f"""
<div class="result">
  <small>PREDICTED DEFECT</small>
  <h2>{html.escape(title)}</h2>
  <p>{html.escape(description)}</p>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Ready. Press the button to run the model.")

st.divider()
st.subheader("Defect classes")

cards = "".join(
    f'<div class="card{" active" if name == detected else ""}">'
    f"<b>{code}</b><span>{title}</span></div>"
    for name, (code, title, _) in DEFECTS.items()
)
st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)
