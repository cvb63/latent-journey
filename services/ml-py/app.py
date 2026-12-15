from flask import Flask, jsonify, request
from flask_cors import CORS
import base64
import io
from PIL import Image
import sys
import whisper
import tempfile
import os
import requests
import torch
from transformers import CLIPProcessor, CLIPModel, AutoTokenizer, AutoModel
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

app = Flask(__name__)
CORS(app)

# Load models on startup
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")  # 39MB, fast on M2
print("Whisper model loaded successfully")

print("Loading CLIP model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    clip_model.to(device)
    print(f"CLIP model loaded successfully on {device}")
except Exception as e:
    print(f"Error loading CLIP model: {e}")
    # Fallback to a simpler approach
    clip_model = None
    clip_processor = None

print("Loading text embedding model...")
try:
    # Use a lightweight sentence transformer for text embeddings
    text_tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    text_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    text_model.to(device)
    print(f"Text embedding model loaded successfully on {device}")
except Exception as e:
    print(f"Error loading text embedding model: {e}")
    text_tokenizer = None
    text_model = None

SENTIENCE_URL = os.environ.get("SENTIENCE_URL", "http://localhost:8082")


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify(
        {"message": "I am ML service", "service": "ml-py", "status": "running"}
    )


@app.route("/healthz", methods=["GET"])
def healthz():
    from datetime import datetime

    return jsonify(
        {
            "status": "healthy",
            "service": "ml-py",
            "timestamp": datetime.now().isoformat(),
        }
    )


@app.route("/", methods=["GET"])
def root():
    return "I am ML service"


@app.route("/infer/text", methods=["POST"])
def infer_text_embedding():
    """Generate text embeddings for speech transcripts using sentence transformer"""
    data = request.get_json(force=True)
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "missing text"}), 400

    if not text_model or not text_tokenizer:
        return jsonify({"error": "Text embedding model not available"}), 500

    try:
        # Process text with sentence transformer
        inputs = text_tokenizer(
            text, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = text_model(**inputs)
            # Use mean pooling of the last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1)
            # Normalize embeddings
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        # Return embedding (first 128 dimensions for consistency with CLIP)
        embedding = embeddings[0].cpu().numpy().tolist()[:128]

        return jsonify(
            {"embedding": embedding, "text": text, "model": "all-MiniLM-L6-v2"}
        )

    except Exception as e:
        print(f"Text embedding processing error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/infer/clip", methods=["POST"])
def infer_clip():
    data = request.get_json(force=True)
    b64 = data.get("image_base64")
    if not b64:
        return jsonify({"error": "missing image_base64"}), 400

        # If CLIP model failed to load, return mock data
        if clip_model is None or clip_processor is None:
            print("ERROR: CLIP model or processor not loaded, returning mock data")
            import numpy as np

            return jsonify(
                {
                    "topk": [
                        {"label": "object", "score": 0.8},
                        {"label": "thing", "score": 0.6},
                        {"label": "item", "score": 0.4},
                    ],
                    "embedding": np.random.randn(128).tolist(),
                    "dominant_color": "unknown",
                    "affect_valence": 0.5,
                    "affect_arousal": 0.5,
                }
            )

    try:
        # decode image
        img_bytes = base64.b64decode(b64.split(",")[-1])
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        try:
            inputs = clip_processor(images=img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            print(f"Successfully processed image with CLIP processor")
        except Exception as clip_error:
            print(f"CLIP processing error: {clip_error}")
            import traceback

            traceback.print_exc()
            # Return mock data if CLIP fails
            import numpy as np

            return jsonify(
                {
                    "topk": [
                        {"label": "object", "score": 0.8},
                        {"label": "thing", "score": 0.6},
                        {"label": "item", "score": 0.4},
                    ],
                    "embedding": np.random.randn(128).tolist(),
                    "dominant_color": "unknown",
                    "affect_valence": 0.5,
                    "affect_arousal": 0.5,
                }
            )

        # Get image features
        print("Processing image with CLIP model...")
        with torch.no_grad():
            image_features = clip_model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            print(f"Successfully extracted image features: {image_features.shape}")

            # Get text features for comprehensive object detection
            text_labels = [
                # People and faces
                "a photo of a person",
                "a photo of a man",
                "a photo of a woman",
                "a photo of a human face",
                "a photo of someone smiling",
                "a photo of a person with glasses",
                "a photo of a person wearing a shirt",
                # Common objects
                "a photo of a banana",
                "a photo of an apple",
                "a photo of an orange",
                "a photo of a cup",
                "a photo of a book",
                "a photo of a phone",
                "a photo of a laptop",
                "a photo of a chair",
                "a photo of a table",
                "a photo of a car",
                "a photo of a dog",
                "a photo of a cat",
                "a photo of food",
                "a photo of a building",
                # Generic categories
                "a photo of furniture",
                "a photo of electronics",
                "a photo of clothing",
                "a photo of a room",
                "a photo of an indoor scene",
                "a photo of an outdoor scene",
                "a photo of nature",
                "a photo of a landscape",
                "a photo of a city",
                # Abstract concepts
                "a photo of something colorful",
                "a photo of something bright",
                "a photo of something dark",
                "a photo of something large",
                "a photo of something small",
                "a photo of something interesting",
                "a photo of something beautiful",
            ]

            # Get text features for color detection
            color_labels = [
                "a red colored object",
                "a blue colored object",
                "a green colored object",
                "a yellow colored object",
                "a orange colored object",
                "a purple colored object",
                "a pink colored object",
                "a brown colored object",
                "a black colored object",
                "a white colored object",
                "a gray colored object",
                "a silver colored object",
                "a gold colored object",
                "a beige colored object",
                "a navy colored object",
                "a maroon colored object",
                "a turquoise colored object",
                "a magenta colored object",
                "a cyan colored object",
                "a lime colored object",
                "a indigo colored object",
                "a violet colored object",
                "a tan colored object",
                "a olive colored object",
                "a coral colored object",
                "a salmon colored object",
                "a khaki colored object",
                "a burgundy colored object",
                "a crimson colored object",
                "a teal colored object",
            ]

            # Get text features for affect detection
            affect_labels = [
                "a happy and energetic scene",
                "a sad and calm scene",
                "a angry and intense scene",
                "a peaceful and relaxed scene",
                "a exciting and dynamic scene",
                "a boring and static scene",
                "a scary and tense scene",
                "a joyful and lively scene",
                "a melancholic and slow scene",
                "a aggressive and fast scene",
            ]

            # Process object detection
            print(f"Processing object detection with {len(text_labels)} labels...")
            text_inputs = clip_processor(
                text=text_labels, return_tensors="pt", padding=True
            )
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            text_features = clip_model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Calculate object similarities
            similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            values, indices = similarities[0].topk(5)
            print(
                f"Top 5 object detection results: {[(text_labels[idx], float(value)) for value, idx in zip(values, indices)]}"
            )

            # Format object results
            topk = []
            for i, (value, idx) in enumerate(zip(values, indices)):
                label = (
                    text_labels[idx]
                    .replace("a photo of ", "")
                    .replace("an ", "")
                    .replace("a ", "")
                )
                topk.append({"label": label, "score": float(value)})

            # Process color detection
            print(f"Processing color detection with {len(color_labels)} colors...")
            color_inputs = clip_processor(
                text=color_labels, return_tensors="pt", padding=True
            )
            color_inputs = {k: v.to(device) for k, v in color_inputs.items()}
            color_features = clip_model.get_text_features(**color_inputs)
            color_features = color_features / color_features.norm(dim=-1, keepdim=True)

            # Calculate color similarities
            color_similarities = (100.0 * image_features @ color_features.T).softmax(
                dim=-1
            )
            color_values, color_indices = color_similarities[0].topk(3)
            print(
                f"Top 3 color detection results: {[(color_labels[idx], float(value)) for value, idx in zip(color_values, color_indices)]}"
            )

            # Get the most likely color
            dominant_color = (
                color_labels[color_indices[0]]
                .replace("a ", "")
                .replace(" colored object", "")
            )
            print(f"Detected dominant color: {dominant_color}")

            # Process affect detection
            affect_inputs = clip_processor(
                text=affect_labels, return_tensors="pt", padding=True
            )
            affect_inputs = {k: v.to(device) for k, v in affect_inputs.items()}
            affect_features = clip_model.get_text_features(**affect_inputs)
            affect_features = affect_features / affect_features.norm(
                dim=-1, keepdim=True
            )

            # Calculate affect similarities
            affect_similarities = (100.0 * image_features @ affect_features.T).softmax(
                dim=-1
            )
            affect_values, affect_indices = affect_similarities[0].topk(1)

            # Get the most likely affect and convert to valence/arousal
            affect_scene = affect_labels[affect_indices[0]]

            # Map affect scenes to valence/arousal values
            if "happy" in affect_scene or "joyful" in affect_scene:
                valence, arousal = 0.8, 0.7
            elif "sad" in affect_scene or "melancholic" in affect_scene:
                valence, arousal = 0.2, 0.3
            elif "angry" in affect_scene or "aggressive" in affect_scene:
                valence, arousal = 0.3, 0.9
            elif "peaceful" in affect_scene or "calm" in affect_scene:
                valence, arousal = 0.7, 0.2
            elif "exciting" in affect_scene or "dynamic" in affect_scene:
                valence, arousal = 0.8, 0.8
            elif "boring" in affect_scene or "static" in affect_scene:
                valence, arousal = 0.4, 0.1
            elif "scary" in affect_scene or "tense" in affect_scene:
                valence, arousal = 0.1, 0.9
            else:
                # Default neutral
                valence, arousal = 0.5, 0.5

            # Return embedding (truncated for efficiency)
            embedding = (
                image_features[0].cpu().numpy().tolist()[:128]
            )  # First 128 dimensions

        return jsonify(
            {
                "topk": topk,
                "embedding": embedding,
                "dominant_color": dominant_color,
                "affect_valence": valence,
                "affect_arousal": arousal,
            }
        )

    except Exception as e:
        print(f"CLIP error: {e}")
        import traceback

        traceback.print_exc()
        return jsonify({"error": f"CLIP processing failed: {str(e)}"}), 500


@app.route("/infer/whisper", methods=["POST"])
def infer_whisper():
    data = request.get_json(force=True)
    audio_b64 = data.get("audio_base64")
    if not audio_b64:
        return jsonify({"error": "missing audio_base64"}), 400

    print(f"Received audio data, length: {len(audio_b64)}")

    try:
        # Decode audio from base64
        try:
            audio_bytes = base64.b64decode(audio_b64.split(",")[-1])
            print(f"Decoded audio bytes, length: {len(audio_bytes)}")
        except Exception as e:
            print(f"Base64 decode error: {e}")
            return jsonify({"error": f"Invalid base64 audio data: {str(e)}"}), 400

        # Check if audio data is not empty
        if len(audio_bytes) == 0:
            return jsonify({"error": "Empty audio data"}), 400

        # Save to temporary file with proper audio format
        # Try different formats based on the data
        if audio_bytes.startswith(b"data:audio/webm"):
            suffix = ".webm"
        elif audio_bytes.startswith(b"data:audio/wav"):
            suffix = ".wav"
        else:
            suffix = ".webm"  # Default to webm for MediaRecorder

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name
            print(f"Saved audio to: {tmp_path} (format: {suffix})")

        try:
            # Transcribe with Whisper
            print("Starting Whisper transcription...")
            result = whisper_model.transcribe(tmp_path)
            print(f"Whisper result: {result}")

            transcript = result.get("text", "").strip()
            if not transcript:
                print("Warning: Empty transcript from Whisper")
                transcript = "No speech detected"

            # Note: Gateway will handle sending transcript to Sentience

            return jsonify(
                {
                    "transcript": transcript,
                    "confidence": result.get("confidence", 0.9),
                    "language": result.get("language", "en"),
                }
            )
        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_path)
                print(f"Cleaned up temp file: {tmp_path}")
            except:
                pass

    except Exception as e:
        print(f"Whisper error: {e}")
        import traceback

        traceback.print_exc()
        return jsonify({"error": f"Whisper processing failed: {str(e)}"}), 500


@app.route("/reduce-dimensions", methods=["POST"])
def reduce_dimensions():
    """Reduce embeddings to 3D using PCA, t-SNE, or UMAP"""
    data = request.get_json(force=True)
    embeddings = data.get("embeddings", [])
    method = data.get("method", "pca")  # pca, tsne, umap
    n_components = data.get("n_components", 3)

    if not embeddings:
        return jsonify({"error": "missing embeddings"}), 400

    try:
        # First, validate and normalize all embeddings to the same length
        print(f"Received {len(embeddings)} embeddings")

        # Find the most common embedding length
        lengths = [len(emb) for emb in embeddings if isinstance(emb, list)]
        if not lengths:
            return jsonify({"error": "no valid embeddings"}), 400

        # Use the most common length, or the first one if all are different
        target_length = max(set(lengths), key=lengths.count) if lengths else lengths[0]
        print(f"Target embedding length: {target_length}")

        # Filter embeddings to only include those with the target length
        valid_embeddings = []
        for emb in embeddings:
            if isinstance(emb, list) and len(emb) == target_length:
                valid_embeddings.append(emb)

        if not valid_embeddings:
            return jsonify({"error": "no embeddings with consistent length"}), 400

        print(f"Using {len(valid_embeddings)} valid embeddings")

        # Convert to numpy array
        embeddings_array = np.array(valid_embeddings)
        n_samples = len(valid_embeddings)

        # Handle small datasets with simple projection
        if n_samples < 3:
            # For very small datasets, use simple random projection
            np.random.seed(42)
            if n_samples == 1:
                # Single point at origin
                reduced_embeddings = np.array([[0, 0, 0]])
            elif n_samples == 2:
                # Two points at opposite ends
                reduced_embeddings = np.array([[-1, 0, 0], [1, 0, 0]])
            else:
                # Fallback to random positions
                reduced_embeddings = np.random.randn(n_samples, n_components) * 0.5
        else:
            if method == "pca":
                reducer = PCA(n_components=n_components)
                reduced_embeddings = reducer.fit_transform(embeddings_array)
            elif method == "tsne":
                reducer = TSNE(
                    n_components=n_components,
                    random_state=42,
                    perplexity=min(30, len(embeddings) - 1),
                )
                reduced_embeddings = reducer.fit_transform(embeddings_array)
            elif method == "umap":
                # UMAP needs at least 3 points, use PCA for small datasets
                if n_samples < 3:
                    reducer = PCA(n_components=n_components)
                    reduced_embeddings = reducer.fit_transform(embeddings_array)
                else:
                    # Configure UMAP for small datasets
                    n_neighbors = min(15, n_samples - 1) if n_samples > 1 else 1
                    reducer = umap.UMAP(
                        n_components=n_components,
                        n_neighbors=n_neighbors,
                        random_state=42,
                        min_dist=0.1,  # Reduce min_dist for better small dataset handling
                        spread=1.0,  # Reduce spread for better small dataset handling
                    )
                    reduced_embeddings = reducer.fit_transform(embeddings_array)
            else:
                return (
                    jsonify({"error": "invalid method. Use 'pca', 'tsne', or 'umap'"}),
                    400,
                )

        # Prepare response
        response = {
            "reduced_embeddings": reduced_embeddings.tolist(),
            "method": method,
            "n_components": n_components,
        }

        # Add explained variance ratio if available
        if (
            n_samples >= 3
            and "reducer" in locals()
            and hasattr(reducer, "explained_variance_ratio_")
        ):
            response["explained_variance_ratio"] = (
                reducer.explained_variance_ratio_.tolist()
            )
        else:
            response["explained_variance_ratio"] = None

        return jsonify(response)

    except Exception as e:
        print(f"Dimension reduction error: {e}")
        import traceback

        traceback.print_exc()
        return jsonify({"error": f"Dimension reduction failed: {str(e)}"}), 500


if __name__ == "__main__":
    print("ML service starting on :8081")
    print("I am ML service")

    # Disable Flask request logging
    import logging

    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)

    # 0.0.0.0 = reachable from the LAN (e.g. the Android app); set BIND_ADDR=127.0.0.1 to restrict
    app.run(host=os.environ.get("BIND_ADDR", "0.0.0.0"), port=8081, debug=False)
