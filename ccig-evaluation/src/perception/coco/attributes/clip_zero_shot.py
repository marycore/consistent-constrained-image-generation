from __future__ import annotations

from PIL import Image

from ...top_p import nucleus
from .base import AttributeClassifier

# The phrases CLIP compares with the image, per property. "{label}" is the candidate value.
# "{context}" is the object's type, which is recognized first: "a photo of a red truck".
# These are for everyday objects. CLEVR has its own, for simple shapes.
_PROMPT_TEMPLATES: dict[str, list[str]] = {
    "shape": [
        "a photo of a {label}",
    ],

    "color": [
        "a photo of a {label} {context}",
        "a photo of a {label}-colored {context}",
        "a photo of a {label} object",
    ],

    "material": [
        "a photo of a {label} {context}",
        "a {context} made of {label}",
        "a photo of a {label} object",
    ],

    "pattern": [
        "a {label} object",
        "a photo of a {label} object",
    ],
}


def as_words(name: str) -> str:
    """The name of a value as CLIP should read it: 'wine glass', 'polka-dotted'."""
    return "polka-dotted" if name == "polka_dotted" else name.replace("_", " ")


class ClipZeroShotAttribute(AttributeClassifier):
    """
    Zero-shot attribute classification with CLIP.

    Classification uses:
      1. multiple prompt templates,
      2. optional multiple image views,
      3. averaging CLIP logits across templates/views,
      4. softmax only after the averaging.

    Example for color with context="cube":

        a red cube
        a blue cube
        a green cube
        ...

    The label with the highest CLIP score is selected.
    """

    name = "clip-zero-shot"
    default_checkpoint = "openai/clip-vit-large-patch14" # "openai/clip-vit-base-patch32"

    def __init__(
        self,
        property_name: str,
        labels: list[str],
        device: str | None = None,
        checkpoint: str | None = None,
    ) -> None:
        super().__init__(property_name, labels, device)

        self.property_name = property_name
        self.labels = labels

        self._templates = _PROMPT_TEMPLATES.get(
            property_name,
            ["a {label} object"],
        )

        from transformers import CLIPModel, CLIPProcessor

        checkpoint = checkpoint or self.default_checkpoint

        self._model = (
            CLIPModel
            .from_pretrained(checkpoint)
            .to(self.device)
            .eval()
        )

        self._processor = CLIPProcessor.from_pretrained(checkpoint)

    def _build_prompts(
        self,
        context: str | None = None,
        labels: list[str] | None = None,
    ) -> list[str]:
        """
        Build prompts in this order:

            template 1: label 1, label 2, ...
            template 2: label 1, label 2, ...
            ...

        Example:

            [
                "a red cube",
                "a blue cube",
                ...
                "a photo of a red cube",
                "a photo of a blue cube",
                ...
            ]
        """

        context = as_words(context or "object")

        prompts: list[str] = []

        for template in self._templates:
            for label in labels or self.labels:
                prompts.append(
                    template.format(
                        label=as_words(label),
                        context=context,
                    )
                )

        return prompts

    def _score_image(
        self,
        image: Image.Image,
        context: str | None = None,
        labels: list[str] | None = None,
    ):
        """
        Return CLIP logits with shape:

            [num_templates, num_labels]
        """

        import torch

        prompts = self._build_prompts(context, labels)

        inputs = self._processor(
            text=prompts,
            images=image.convert("RGB"),
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Shape before reshape:
        #
        # [1, num_templates * num_labels]
        #
        # Reshape to:
        #
        # [num_templates, num_labels]
        logits = outputs.logits_per_image[0]

        logits = logits.reshape(
            len(self._templates),
            len(labels or self.labels),
        )

        return logits

    def classify(
        self,
        crop: Image.Image,
        context: str | None = None,
    ) -> tuple[str, float]:
        """
        Classify one image using all prompt templates.
        """

        import torch

        logits = self._score_image(
            crop,
            context=context,
        )

        # Average the different prompt formulations.
        #
        # [num_templates, num_labels]
        #             ↓ mean
        # [num_labels]
        mean_logits = logits.mean(dim=0)

        # Only normalize AFTER averaging.
        probs = torch.softmax(mean_logits, dim=-1)

        best_idx = int(probs.argmax())

        return (
            self.labels[best_idx],
            float(probs[best_idx]),
        )

    def classify_ensemble(
        self,
        images: Sequence[Image.Image],
        context: str | None = None,
        labels: list[str] | None = None,
        top_p: float | None = None,
    ) -> tuple[str, float] | list[tuple[str, float]]:
        """
        Classify multiple views/crops of the same object.

        For each image:
            average prompt-template logits

        Then:
            average image-view logits

        Finally:
            softmax + argmax

        This is preferable to majority-voting the individual
        predicted labels.

        labels: choose only among these instead of all values of the property.
        """

        import torch

        if not images:
            raise ValueError("classify_ensemble() received no images")

        image_logits = []

        for image in images:
            logits = self._score_image(
                image,
                context=context,
                labels=labels,
            )

            # Average prompt templates for this particular view.
            mean_logits = logits.mean(dim=0)

            image_logits.append(mean_logits)

        # [num_views, num_labels]
        image_logits = torch.stack(image_logits)

        # Average evidence from all views.
        #
        # [num_views, num_labels]
        #          ↓
        # [num_labels]
        mean_logits = image_logits.mean(dim=0)

        # Convert final scores into probabilities.
        probs = torch.softmax(mean_logits, dim=-1)

        # With top_p, return the most likely values whose probabilities add up to top_p, as a list
        # of (value, confidence) pairs. Without it, only the best pair is returned, as before.
        if top_p is not None:
            return nucleus(list(zip((labels or self.labels), probs.tolist())), top_p)

        best_idx = int(probs.argmax())

        return (
            (labels or self.labels)[best_idx],
            float(probs[best_idx]),
        )
