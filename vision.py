import torch

from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)
from qwen_vl_utils import process_vision_info


class LocalVision:

    def __init__(self):

        model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

        self.model = (
            Qwen2_5_VLForConditionalGeneration
            .from_pretrained(
                model_id,
                torch_dtype=(
                    torch.float16
                    if torch.cuda.is_available()
                    else torch.float32
                ),
                device_map="auto",
                attn_implementation="sdpa"
            )
        )

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=1024 * 28 * 28
        )

        self.model.eval()

    def extract_text(self, img_path: str) -> str:

        with Image.open(img_path) as source:
            image = source.convert("RGB")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "Extract all visible text accurately "
                        "and describe relevant visual details. "
                        "Do not invent information."
                    )
                }
            ]
        }]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        image_inputs, video_inputs = (
            process_vision_info(messages)
        )

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False
            )

        trimmed_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                inputs.input_ids,
                generated_ids
            )
        ]

        return self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0].strip()
