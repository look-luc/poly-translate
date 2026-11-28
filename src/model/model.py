import torch
import torch.nn as nn
from transformers import (
    AutoFeatureExtractor,
    AutoModelForMultimodalLM,
    AutoProcessor,
    VideoMAEImageProcessor,
    VideoMAEModel,
    Wav2Vec2BertModel,
)


class System:
    def __init__(
        self,
        asr_model: str = "facebook/w2v-bert-2.0",
        sign_lang_model: str = "MCG-NJU/videomae-base",
        llm_backbone_model_name: str = "Qwen/Qwen3.6-27B",
    ) -> None:
        self.device: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

        # 1. Central multimodal LLM backbone
        self.llm_processor = AutoProcessor.from_pretrained(llm_backbone_model_name)
        self.llm_model = AutoModelForMultimodalLM.from_pretrained(
            llm_backbone_model_name,
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.llm_model.to(self.device)

        # 2. Speech encoder (w2v-bert-2.0 outputs frame-level hidden states)
        self.asr_feature_extractor = AutoFeatureExtractor.from_pretrained(asr_model)
        self.asr_model = Wav2Vec2BertModel.from_pretrained(asr_model).to(self.device)

        # 3. Continuous video encoder (use VideoMAEModel for features, not PreTraining)
        self.sign_image_processor = VideoMAEImageProcessor.from_pretrained(sign_lang_model)
        self.sign_video_model = VideoMAEModel.from_pretrained(sign_lang_model).to(self.device)

        # 4. Trainable projectors into Qwen3.6-27B's hidden space (5120)
        llm_hidden_dim = self.llm_model.config.text_config.hidden_size
        asr_hidden_dim = self.asr_model.config.hidden_size
        vid_hidden_dim = self.sign_video_model.config.hidden_size

        self.audio_projector = nn.Sequential(
            nn.Linear(asr_hidden_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        ).to(self.device)

        self.sign_projector = nn.Sequential(
            nn.Linear(vid_hidden_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        ).to(self.device)

        # 5. Custom Text-to-Pose module (to be trained/fine-tuned on target sign languages)
        self.text_to_pose_model = None

    def train(self):
        pass
